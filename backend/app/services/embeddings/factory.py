"""Create the configured embedding provider. There is no silent fallback."""

from collections.abc import Callable

from app.core.config import Settings
from app.services.embeddings.base import EmbeddingProvider

EmbeddingFactory = Callable[[Settings], EmbeddingProvider]


def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    model = settings.resolved_embedding_model
    if settings.embedding_provider == "openai":
        from app.services.embeddings.openai_provider import OpenAIEmbeddingProvider

        return OpenAIEmbeddingProvider(
            api_key=settings.openai_api_key,
            model=model,
            batch_size=settings.embedding_batch_size,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    from app.services.embeddings.fastembed_provider import FastEmbedProvider

    return FastEmbedProvider(
        model=model,
        cache_dir=settings.resolved_embedding_cache_dir,
        batch_size=settings.embedding_batch_size,
    )
