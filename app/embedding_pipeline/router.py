import time
from functools import lru_cache
from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from openai import OpenAIError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app import db
from app.embedding_pipeline.chunker import JSONStructuralChunker
from app.embedding_pipeline.embedder import OpenAIEmbedder, estimate_cost
from app.embedding_pipeline.schemas import (
    IngestRequest,
    IngestResponse,
    SearchRequest,
    SearchResponse,
    SearchResult,
)

router = APIRouter(tags=["embeddings"])
logger = structlog.get_logger()

CHUNK_TYPE = "budget_component"


@lru_cache
def get_embedder() -> OpenAIEmbedder:
    return OpenAIEmbedder()


Embedder = Annotated[OpenAIEmbedder, Depends(get_embedder)]
Session = Annotated[AsyncSession, Depends(db.get_session)]


async def _embed(embedder: OpenAIEmbedder, texts: list[str]) -> list[list[float]]:
    try:
        return await embedder.embed_many(texts)
    except OpenAIError as e:
        logger.error("embeddings.error", error=str(e))
        raise HTTPException(status_code=502, detail="Falló el proveedor de embeddings") from e


@router.post(
    "/embeddings/ingest",
    response_model=IngestResponse,
    responses={409: {"description": "Document already ingested"}},
)
async def ingest(req: IngestRequest, session: Session, embedder: Embedder):
    """Guarda el presupuesto y sus chunks con embedding en una sola transacción."""
    started = time.perf_counter()
    existing = await session.scalar(
        select(db.Document.id).where(db.Document.source_path == req.source_path)
    )
    if existing is not None:
        return JSONResponse(
            status_code=409,
            content={"detail": "Document already ingested", "document_id": existing},
        )

    budget = req.content
    chunks = JSONStructuralChunker().chunk(budget)
    # Un solo embeddings.create con todos los textos. Si falla, todavía no se
    # escribió nada: no quedan documentos sin chunks.
    vectors = await _embed(embedder, [c.text for c in chunks])

    document = db.Document(
        source_path=req.source_path,
        document_type=req.document_type,
        meta={
            "budget_id": budget.budget_id,
            "client": budget.client_metadata.name,
            "sector": budget.client_metadata.sector,
            "year": budget.year,
            "main_technology": budget.main_technology,
            "total_estimated_hours": budget.total_estimated_hours,
        },
    )
    document.chunks = [
        db.Chunk(chunk_type=CHUNK_TYPE, content=c.text, embedding=v, meta=c.metadata)
        for c, v in zip(chunks, vectors, strict=True)
    ]
    session.add(document)
    await session.commit()  # documents + chunks en la misma transacción

    tokens = sum(c.token_count for c in chunks)
    resp = IngestResponse(
        document_id=document.id,
        chunks_created=len(chunks),
        embedding_dimension=len(vectors[0]),
        total_tokens=tokens,
        estimated_cost_usd=round(estimate_cost(embedder.model, tokens), 8),
        ingestion_time_ms=round((time.perf_counter() - started) * 1000),
    )
    logger.info("embeddings.ingest", source_path=req.source_path, **resp.model_dump())
    return resp


@router.post("/search", response_model=SearchResponse)
async def search(req: SearchRequest, session: Session, embedder: Embedder) -> SearchResponse:
    """Los k chunks más cercanos a la consulta por distancia coseno (operador <=>)."""
    started = time.perf_counter()
    [query_vector] = await _embed(embedder, [req.query])

    distance = db.Chunk.embedding.cosine_distance(query_vector)
    stmt = (
        select(
            db.Chunk.id,
            db.Chunk.document_id,
            db.Chunk.chunk_type,
            db.Chunk.content,
            db.Chunk.meta,
            distance.label("distance"),
        )
        .where(db.Chunk.embedding.is_not(None))
        .order_by(distance)
        .limit(req.k)
    )
    rows = (await session.execute(stmt)).all()

    elapsed = round((time.perf_counter() - started) * 1000)
    logger.info("search", k=req.k, results=len(rows), search_time_ms=elapsed)
    return SearchResponse(
        query=req.query,
        k=req.k,
        search_time_ms=elapsed,
        results=[
            SearchResult(
                chunk_id=r.id,
                document_id=r.document_id,
                chunk_type=r.chunk_type,
                content=r.content,
                distance=round(r.distance, 4),
                metadata=r.meta,
            )
            for r in rows
        ],
    )
