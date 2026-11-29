"""Local embeddings with fastembed (ONNX Runtime, CPU, no PyTorch).

fastembed is imported lazily and the model is loaded on first use, so the
application starts without it and an OpenAI-only deployment never loads it.
The first load downloads the model (about 70 MB for bge-small) into
``EMBEDDING_CACHE_DIR``; offline machines must pre-populate that cache.
"""

import asyncio
import threading
from pathlib import Path
from typing import Any

from app.services.embeddings.base import (
    EmbeddingConfigurationError,
    EmbeddingProvider,
    EmbeddingResponseError,
    EmbeddingUnavailableError,
    check_vectors,
)


def _supported_models() -> dict[str, int]:
    from fastembed import TextEmbedding

    return {m["model"]: int(m["dim"]) for m in TextEmbedding.list_supported_models()}


class FastEmbedProvider(EmbeddingProvider):
    name = "fastembed"

    def __init__(self, model: str, cache_dir: Path, batch_size: int = 64) -> None:
        dims = _supported_models()
        if model not in dims:
            raise EmbeddingConfigurationError(
                f"Embedding model '{model}' is not supported by fastembed.",
                provider=self.name,
            )
        self._model_name = model
        self._dimension = dims[model]
        self._cache_dir = cache_dir
        self._batch_size = batch_size
        self._model: Any = None
        self._load_lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def _load(self) -> Any:
        with self._load_lock:
            if self._model is None:
                from fastembed import TextEmbedding

                try:
                    self._model = TextEmbedding(
                        model_name=self._model_name, cache_dir=str(self._cache_dir)
                    )
                except Exception as exc:  # noqa: BLE001 - download/IO/ONNX errors
                    raise EmbeddingUnavailableError(
                        "The local embedding model could not be loaded.",
                        provider=self.name,
                        debug_detail=type(exc).__name__,
                    ) from exc
            return self._model

    def _run(self, method: str, texts: list[str]) -> list[list[float]]:
        model = self._load()
        try:
            out = getattr(model, method)(texts, batch_size=self._batch_size)
            vectors = [[float(x) for x in v] for v in out]
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingResponseError(
                "Local embedding failed.", provider=self.name, debug_detail=type(exc).__name__
            ) from exc
        return check_vectors(vectors, len(texts), self._dimension, self.name)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return await asyncio.to_thread(self._run, "passage_embed", texts)

    async def embed_query(self, text: str) -> list[float]:
        return (await asyncio.to_thread(self._run, "query_embed", [text]))[0]
