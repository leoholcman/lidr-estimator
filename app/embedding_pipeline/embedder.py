"""Embeddings con OpenAI, en lote.

Una llamada con muchos textos es más rápida y barata (en overhead) que una por
texto. La API acepta hasta 2048 entradas por llamada; partimos en lotes más
chicos para no acercarnos al límite de tokens por request.
"""

from openai import AsyncOpenAI

from app.config import settings

# USD por millón de tokens (precios de lista de OpenAI)
PRICE_PER_MTOK = {
    "text-embedding-3-small": 0.02,
    "text-embedding-3-large": 0.13,
}
DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
}


def estimate_cost(model: str, tokens: int) -> float:
    return tokens * PRICE_PER_MTOK.get(model, 0.0) / 1_000_000


class OpenAIEmbedder:
    def __init__(
        self,
        model: str | None = None,
        client: AsyncOpenAI | None = None,
        batch_size: int = 100,
    ):
        self.model = model or settings.embedding_model
        self.client = client or AsyncOpenAI(api_key=settings.openai_api_key)
        self.batch_size = batch_size

    @property
    def dimensions(self) -> int:
        return DIMENSIONS.get(self.model, 0)

    async def embed(self, text: str) -> list[float]:
        return (await self.embed_many([text]))[0]

    async def embed_many(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            resp = await self.client.embeddings.create(model=self.model, input=batch)
            # la API devuelve un índice por entrada; ordenamos por las dudas
            vectors.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
        return vectors
