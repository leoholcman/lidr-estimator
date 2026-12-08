"""Chunking estructural de presupuestos JSON.

Regla: un componente = un chunk. El JSON ya trae la estructura, así que no hace
falta cortar por tamaño. Cada chunk arranca con un encabezado del presupuesto
padre: sin eso, "Push and email notifications" no dice de qué proyecto ni de
qué sector es (la misma idea que Contextual Retrieval).
"""

from functools import lru_cache

import tiktoken

from app.embedding_pipeline.schemas import Budget, BudgetComponent, Chunk

ENCODING = "cl100k_base"  # el tokenizer de text-embedding-3-*


@lru_cache
def _encoder() -> tiktoken.Encoding:
    return tiktoken.get_encoding(ENCODING)


def count_tokens(text: str) -> int:
    return len(_encoder().encode(text))


class JSONStructuralChunker:
    def chunk(self, budget: Budget) -> list[Chunk]:
        return [self._chunk_component(budget, c) for c in budget.components]

    def chunk_many(self, budgets: list[Budget]) -> list[Chunk]:
        return [chunk for b in budgets for chunk in self.chunk(b)]

    def _chunk_component(self, budget: Budget, comp: BudgetComponent) -> Chunk:
        text = self._render(budget, comp)
        return Chunk(
            chunk_id=f"{budget.budget_id}#{comp.component_id}",
            budget_id=budget.budget_id,
            text=text,
            token_count=count_tokens(text),
            metadata={
                "budget_id": budget.budget_id,
                "component_id": comp.component_id,
                "client": budget.client_metadata.name,
                "sector": budget.client_metadata.sector,
                "country": budget.client_metadata.country,
                "year": budget.year,
                "main_technology": budget.main_technology,
                "estimated_hours": comp.estimated_hours,
                "complexity": comp.complexity,
                "tech_stack": comp.tech_stack,
                "dependencies": comp.dependencies,
            },
        )

    @staticmethod
    def _render(budget: Budget, comp: BudgetComponent) -> str:
        # Texto legible, no json.dumps: llaves y comillas son ruido para el embedding.
        # Las horas no van al texto: son para filtrar, no para buscar por significado.
        lines = [
            f"Proyecto: {budget.project_summary}",
            f"Sector: {budget.client_metadata.sector}",
            f"Tecnología principal: {budget.main_technology}",
            f"Componente: {comp.name}",
            f"Descripción: {comp.description}",
        ]
        if comp.tech_stack:
            lines.append(f"Stack: {', '.join(comp.tech_stack)}")
        lines.append(f"Complejidad: {comp.complexity}")
        return "\n".join(lines)
