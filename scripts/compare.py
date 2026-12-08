"""Similitud coseno entre dos textos, calculada a mano (sin numpy).

Uso:
    uv run python scripts/compare.py --text-a "OAuth login" --text-b "SSO corporativo"
"""

import argparse
import asyncio
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.embedding_pipeline.embedder import OpenAIEmbedder


def dot(a: list[float], b: list[float]) -> float:
    total = 0.0
    for x, y in zip(a, b, strict=True):
        total += x * y
    return total


def norm(a: list[float]) -> float:
    return math.sqrt(dot(a, a))


def cosine(a: list[float], b: list[float]) -> float:
    # coseno = (a·b) / (|a|·|b|). Los vectores de OpenAI ya vienen con norma 1,
    # así que el resultado es casi igual al producto punto; igual lo dividimos.
    denom = norm(a) * norm(b)
    return dot(a, b) / denom if denom else 0.0


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--text-a", required=True)
    parser.add_argument("--text-b", required=True)
    args = parser.parse_args()

    embedder = OpenAIEmbedder()
    a, b = await embedder.embed_many([args.text_a, args.text_b])
    print(f"modelo:    {embedder.model} ({len(a)} dimensiones)")
    print(f"A:         {args.text_a}")
    print(f"B:         {args.text_b}")
    print(f"|A|, |B|:  {norm(a):.4f}, {norm(b):.4f}")
    print(f"coseno:    {cosine(a, b):.4f}")


if __name__ == "__main__":
    asyncio.run(main())
