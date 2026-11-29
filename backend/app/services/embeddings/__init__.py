"""Embedding provider abstraction (Phase 2)."""

from app.services.embeddings.base import (
    EmbeddingConfigurationError,
    EmbeddingError,
    EmbeddingProvider,
    EmbeddingResponseError,
    EmbeddingTimeoutError,
    EmbeddingUnavailableError,
)
from app.services.embeddings.factory import EmbeddingFactory, create_embedding_provider

__all__ = [
    "EmbeddingConfigurationError",
    "EmbeddingError",
    "EmbeddingFactory",
    "EmbeddingProvider",
    "EmbeddingResponseError",
    "EmbeddingTimeoutError",
    "EmbeddingUnavailableError",
    "create_embedding_provider",
]
