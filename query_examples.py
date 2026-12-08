"""Cinco consultas contra POST /search, cada una desde un ángulo distinto.

Uso:
    docker compose run --rm ai_service python query_examples.py
    uv run python query_examples.py                 # contra localhost:8000
"""

import os
import textwrap

import httpx

BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")
K = 5

QUERIES = [
    ("Componente directo conocido", "OAuth 2.0 authentication backend with JWT for a mobile bank"),
    (
        "Reformulación semántica",
        "secure backend service with token-based access control for banking applications",
    ),
    ("Dominio distinto", "mobile application for restaurant reservations"),
    ("Consulta ambigua", "integration with external system"),
    (
        "Consulta muy específica",
        "migration from monolith to microservices architecture using Kubernetes",
    ),
]


def first_line_after(content: str, label: str) -> str:
    for line in content.splitlines():
        if line.startswith(label):
            return line.removeprefix(label).strip()
    return ""


def main() -> None:
    with httpx.Client(base_url=BASE_URL, timeout=60) as client:
        for n, (angle, query) in enumerate(QUERIES, start=1):
            r = client.post("/search", json={"query": query, "k": K})
            r.raise_for_status()
            d = r.json()
            print(f'{"=" * 88}\n{n}. {angle}\n   "{query}"   ({d["search_time_ms"]} ms)\n')
            for res in d["results"]:
                comp = first_line_after(res["content"], "Componente:")
                desc = first_line_after(res["content"], "Descripción:")
                meta = res["metadata"]
                print(
                    f"   #{res['chunk_id']:<4} dist={res['distance']:.4f}  {res['chunk_type']}  "
                    f"[{meta.get('budget_id')} · {meta.get('sector')}]"
                )
                print(textwrap.indent(textwrap.shorten(f"{comp}: {desc}", 120), "         "))
            print()


if __name__ == "__main__":
    main()
