import json
from pathlib import Path

from app.embedding_pipeline.chunker import JSONStructuralChunker
from app.embedding_pipeline.schemas import Budget

DATA = Path(__file__).resolve().parents[1] / "data" / "budgets_sample.json"


def load_budgets() -> list[Budget]:
    return [Budget.model_validate(b) for b in json.loads(DATA.read_text())]


def test_un_componente_un_chunk():
    budgets = load_budgets()
    chunks = JSONStructuralChunker().chunk_many(budgets)
    assert len(chunks) == sum(len(b.components) for b in budgets)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_chunk_lleva_contexto_del_padre_y_metadata_aparte():
    budget = load_budgets()[0]
    chunk = JSONStructuralChunker().chunk(budget)[0]
    comp = budget.components[0]
    assert budget.project_summary in chunk.text
    assert comp.name in chunk.text
    assert chunk.metadata["estimated_hours"] == comp.estimated_hours
    assert chunk.metadata["year"] == budget.year
    assert "{" not in chunk.text  # texto legible, no json
    assert chunk.token_count > 0
