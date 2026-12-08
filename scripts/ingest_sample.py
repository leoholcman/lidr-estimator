"""Ingesta los 15 presupuestos de data/budgets_sample.json, uno por request.

Uso (con el servicio levantado):
    docker compose run --rm ai_service python scripts/ingest_sample.py
    uv run python scripts/ingest_sample.py          # contra localhost:8000

Si un presupuesto ya estaba, el endpoint devuelve 409 y se informa como "ya estaba".
"""

import json
import os
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "budgets_sample.json"
BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")


def main() -> None:
    budgets = json.loads(SAMPLE.read_text())
    created = chunks = 0
    with httpx.Client(base_url=BASE_URL, timeout=60) as client:
        for b in budgets:
            # un archivo con 15 presupuestos: el budget_id identifica cada uno
            source_path = f"data/budgets_sample.json#{b['budget_id']}"
            r = client.post(
                "/embeddings/ingest",
                json={
                    "source_path": source_path,
                    "document_type": "historical_budget",
                    "content": b,
                },
            )
            if r.status_code == 409:
                print(f"{b['budget_id']}: ya estaba (document_id={r.json()['document_id']})")
                continue
            r.raise_for_status()
            d = r.json()
            created += 1
            chunks += d["chunks_created"]
            print(
                f"{b['budget_id']}: document_id={d['document_id']} "
                f"chunks={d['chunks_created']} {d['ingestion_time_ms']} ms"
            )
    print(f"\n{created} documentos nuevos, {chunks} chunks")


if __name__ == "__main__":
    main()
