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


class EmbeddedChunk(Chunk):
    embedding: list[float]


class IngestRequest(BaseModel):
    budgets: list[Budget] = Field(min_length=1)


class IngestStats(BaseModel):
    total_budgets: int
    total_chunks: int
    total_tokens: int
    estimated_cost_usd: float


class IngestResponse(BaseModel):
    model: str
    dimensions: int
    stats: IngestStats
    chunks: list[EmbeddedChunk]
