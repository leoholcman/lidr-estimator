"""Modelos del pipeline de embeddings.

Presupuesto (JSON) → chunks (un componente cada uno) → chunks con su vector.
"""

from typing import Literal

from pydantic import BaseModel, Field


class ClientMetadata(BaseModel):
    name: str
    sector: str
    country: str | None = None


class BudgetComponent(BaseModel):
    component_id: str
    name: str
    description: str
    tech_stack: list[str] = Field(default_factory=list)
    estimated_hours: float = Field(ge=0)
    complexity: Literal["low", "medium", "high"]
    dependencies: list[str] = Field(default_factory=list)


class Budget(BaseModel):
    budget_id: str
    client_metadata: ClientMetadata
    project_summary: str
    main_technology: str
    year: int
    total_estimated_hours: float = Field(ge=0)
    components: list[BudgetComponent] = Field(min_length=1)


class Chunk(BaseModel):
    """Un componente listo para embeber.

    `text` es lo que ve el modelo de embeddings (significado).
    `metadata` es lo que sirve para filtrar (números, fechas, categorías):
    los embeddings no entienden "más de 100 horas", un WHERE sí.
    """

    chunk_id: str
    budget_id: str
    text: str
    token_count: int
    metadata: dict


class IngestRequest(BaseModel):
    """Un presupuesto por request: se guarda como un documento con sus chunks."""

    source_path: str = Field(min_length=1, max_length=500)
    document_type: str = Field(default="historical_budget", max_length=50)
    content: Budget


class IngestResponse(BaseModel):
    document_id: int
    chunks_created: int
    embedding_dimension: int
    total_tokens: int
    estimated_cost_usd: float
    ingestion_time_ms: int


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=50)


class SearchResult(BaseModel):
    chunk_id: int
    document_id: int
    chunk_type: str
    content: str
    distance: float
    metadata: dict


class SearchResponse(BaseModel):
    query: str
    k: int
    search_time_ms: int
    results: list[SearchResult]
