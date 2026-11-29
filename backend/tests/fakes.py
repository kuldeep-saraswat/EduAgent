"""Deterministic test doubles for embeddings (no network, no model download)."""

import hashlib
import math
import re

from app.services.embeddings.base import EmbeddingProvider

_WORD = re.compile(r"\w+")


def _bucket(token: str, dimension: int) -> int:
    return int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], "big") % dimension


class FakeEmbeddingProvider(EmbeddingProvider):
    """Hashed bag-of-words vectors, L2-normalised.

    Texts sharing words get high cosine similarity, so retrieval behaves
    sensibly in tests while staying fully deterministic.
    """

    name = "fake"

    def __init__(self, dimension: int = 64, model: str = "fake-embedding-v1") -> None:
        self._dimension = dimension
        self._model = model
        self.document_calls: list[int] = []  # number of texts per embed_documents call
        self.query_calls = 0
        self.closed = False
        self.fail_with: Exception | None = None

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dimension(self) -> int:
        return self._dimension

    def vector(self, text: str) -> list[float]:
        vec = [0.0] * self._dimension
        for token in _WORD.findall(text.lower()):
            vec[_bucket(token, self._dimension)] += 1.0
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0:
            vec[0] = 1.0
            return vec
        return [x / norm for x in vec]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.fail_with:
            raise self.fail_with
        self.document_calls.append(len(texts))
        return [self.vector(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        if self.fail_with:
            raise self.fail_with
        self.query_calls += 1
        return self.vector(text)

    async def aclose(self) -> None:
        self.closed = True
