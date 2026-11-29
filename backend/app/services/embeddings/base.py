"""Provider-agnostic embedding interface and error hierarchy."""

import math
from abc import ABC, abstractmethod

from app.core.errors import ProviderError


class EmbeddingError(ProviderError):
    """Base class for embedding-layer errors (see ``ProviderError`` for fields)."""


class EmbeddingConfigurationError(EmbeddingError):
    """Missing or invalid embedding configuration (unknown model, missing key)."""


class EmbeddingUnavailableError(EmbeddingError):
    """The embedding backend could not be reached or the model could not be loaded."""


class EmbeddingTimeoutError(EmbeddingError):
    """The embedding backend did not respond in time."""


class EmbeddingResponseError(EmbeddingError):
    """The embedding backend returned an error or unusable vectors."""


class EmbeddingProvider(ABC):
    """Turns text into fixed-size vectors.

    ``embed_documents`` is for stored passages, ``embed_query`` for search
    queries (some models treat the two differently). Implementations must
    return exactly one vector of ``dimension`` floats per input, in order.
    """

    name: str

    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @property
    @abstractmethod
    def dimension(self) -> int: ...

    @abstractmethod
    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    @abstractmethod
    async def embed_query(self, text: str) -> list[float]: ...

    async def aclose(self) -> None:  # noqa: B027 - optional hook
        """Release resources held by the provider."""


def check_vectors(
    vectors: list[list[float]], expected_count: int, dimension: int, provider: str
) -> list[list[float]]:
    """Reject wrong counts, wrong sizes and non-finite values from a backend."""
    if len(vectors) != expected_count:
        raise EmbeddingResponseError(
            "The embedding backend returned an unexpected number of vectors.",
            provider=provider,
            debug_detail=f"expected={expected_count} got={len(vectors)}",
        )
    for vector in vectors:
        if len(vector) != dimension:
            raise EmbeddingResponseError(
                "The embedding backend returned vectors of the wrong size.",
                provider=provider,
                debug_detail=f"expected_dim={dimension} got_dim={len(vector)}",
            )
        if not all(math.isfinite(x) for x in vector):
            raise EmbeddingResponseError(
                "The embedding backend returned invalid vector values.",
                provider=provider,
                debug_detail="non-finite value",
            )
    return vectors
