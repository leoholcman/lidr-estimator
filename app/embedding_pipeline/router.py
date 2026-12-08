from functools import lru_cache
from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, HTTPException
from openai import OpenAIError

from app.embedding_pipeline.chunker import JSONStructuralChunker
from app.embedding_pipeline.embedder import OpenAIEmbedder, estimate_cost
from app.embedding_pipeline.schemas import (
    EmbeddedChunk,
    IngestRequest,
    IngestResponse,
    IngestStats,
)

router = APIRouter(prefix="/embeddings", tags=["embeddings"])
logger = structlog.get_logger()


@lru_cache
def get_embedder() -> OpenAIEmbedder:
    return OpenAIEmbedder()


@router.post("/ingest", response_model=IngestResponse)
async def ingest(
    req: IngestRequest, embedder: Annotated[OpenAIEmbedder, Depends(get_embedder)]
) -> IngestResponse:
    chunks = JSONStructuralChunker().chunk_many(req.budgets)
    try:
        vectors = await embedder.embed_many([c.text for c in chunks])
    except OpenAIError as e:
        logger.error("embeddings.ingest.error", error=str(e))
        raise HTTPException(status_code=502, detail="Falló el proveedor de embeddings") from e

    tokens = sum(c.token_count for c in chunks)
    stats = IngestStats(
        total_budgets=len(req.budgets),
        total_chunks=len(chunks),
        total_tokens=tokens,
        estimated_cost_usd=round(estimate_cost(embedder.model, tokens), 8),
    )
    logger.info("embeddings.ingest", **stats.model_dump())
    return IngestResponse(
        model=embedder.model,
        dimensions=len(vectors[0]) if vectors else embedder.dimensions,
        stats=stats,
        chunks=[
            EmbeddedChunk(**c.model_dump(), embedding=v)
            for c, v in zip(chunks, vectors, strict=True)
        ],
    )
