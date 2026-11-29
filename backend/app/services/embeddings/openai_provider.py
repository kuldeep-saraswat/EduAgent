"""OpenAI embeddings via the official SDK. Paid: document text leaves the machine."""

import openai
from pydantic import SecretStr

from app.services.embeddings.base import (
    EmbeddingConfigurationError,
    EmbeddingProvider,
    EmbeddingResponseError,
    EmbeddingTimeoutError,
    EmbeddingUnavailableError,
    check_vectors,
)

OPENAI_EMBEDDING_DIMENSIONS: dict[str, int] = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}
MAX_INPUTS_PER_REQUEST = 2048  # OpenAI API limit per embeddings call


def _status_detail(exc: openai.APIStatusError) -> str:
    # Only status and request id: SDK messages can echo a masked API key.
    return f"status={exc.status_code} request_id={exc.request_id}"


class OpenAIEmbeddingProvider(EmbeddingProvider):
    name = "openai"

    def __init__(
        self,
        api_key: SecretStr | None,
        model: str,
        batch_size: int = 64,
        timeout_seconds: float = 60.0,
        client: openai.AsyncOpenAI | None = None,
    ) -> None:
        if model not in OPENAI_EMBEDDING_DIMENSIONS:
            raise EmbeddingConfigurationError(
                f"Embedding model '{model}' is not a known OpenAI embedding model.",
                provider=self.name,
            )
        if client is None and api_key is None:
            raise EmbeddingConfigurationError(
                "OpenAI embeddings are not configured: OPENAI_API_KEY is not set.",
                provider=self.name,
            )
        self._model_name = model
        self._dimension = OPENAI_EMBEDDING_DIMENSIONS[model]
        self._batch_size = min(batch_size, MAX_INPUTS_PER_REQUEST)
        self._client = client or openai.AsyncOpenAI(
            api_key=api_key.get_secret_value() if api_key else None,
            timeout=timeout_seconds,
            max_retries=1,
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        try:
            response = await self._client.embeddings.create(model=self._model_name, input=texts)
        except openai.APITimeoutError as exc:
            raise EmbeddingTimeoutError(
                "OpenAI embedding request timed out.", provider=self.name
            ) from exc
        except openai.APIConnectionError as exc:
            raise EmbeddingUnavailableError(
                "Could not connect to the OpenAI API.",
                provider=self.name,
                debug_detail=type(exc.__cause__ or exc).__name__,
            ) from exc
        except openai.AuthenticationError as exc:
            raise EmbeddingConfigurationError(
                "OpenAI rejected the API key. Check OPENAI_API_KEY.",
                provider=self.name,
                debug_detail=_status_detail(exc),
            ) from exc
        except openai.RateLimitError as exc:
            raise EmbeddingUnavailableError(
                "OpenAI rate limit or quota exceeded.",
                provider=self.name,
                debug_detail=_status_detail(exc),
            ) from exc
        except openai.APIStatusError as exc:
            raise EmbeddingResponseError(
                f"OpenAI embeddings API returned an error (HTTP {exc.status_code}).",
                provider=self.name,
                debug_detail=_status_detail(exc),
            ) from exc
        except openai.OpenAIError as exc:
            raise EmbeddingResponseError(
                "OpenAI embedding response could not be processed.",
                provider=self.name,
                debug_detail=type(exc).__name__,
            ) from exc
        items = sorted(response.data, key=lambda d: d.index)
        vectors = [list(map(float, item.embedding)) for item in items]
        return check_vectors(vectors, len(texts), self._dimension, self.name)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self._batch_size):
            vectors.extend(await self._embed(texts[i : i + self._batch_size]))
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([text]))[0]

    async def aclose(self) -> None:
        await self._client.close()
