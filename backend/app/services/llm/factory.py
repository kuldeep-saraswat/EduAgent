"""Create LLM providers from configuration."""

import asyncio
import logging
from collections.abc import Callable

from app.core.config import SUPPORTED_PROVIDERS, Settings
from app.services.llm.base import LLMProvider, UnsupportedProviderError
from app.services.llm.ollama_provider import OllamaProvider
from app.services.llm.openai_provider import OpenAIProvider

logger = logging.getLogger(__name__)

ProviderFactory = Callable[[Settings, str | None], LLMProvider]


def create_provider(settings: Settings, provider_name: str | None = None) -> LLMProvider:
    """Build the requested provider, or the configured default.

    There is deliberately no fallback: if the chosen provider is misconfigured
    or unsupported, an explicit error is raised.
    """
    name = (provider_name or settings.default_llm_provider).strip().lower()

    if name == "openai":
        return OpenAIProvider(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    if name == "ollama":
        return OllamaProvider(
            base_url=str(settings.ollama_base_url),
            model=settings.ollama_model,
            timeout_seconds=settings.llm_timeout_seconds,
            options=ollama_options(settings),
        )
    raise UnsupportedProviderError(
        f"Unsupported LLM provider '{name}'. Supported: {', '.join(SUPPORTED_PROVIDERS)}."
    )


def ollama_options(settings: Settings) -> dict[str, int | float]:
    """Ollama ``options`` built from settings (num_ctx only when set)."""
    options: dict[str, int | float] = {
        "num_predict": settings.ollama_num_predict,
        "temperature": settings.ollama_temperature,
    }
    if settings.ollama_num_ctx is not None:
        options["num_ctx"] = settings.ollama_num_ctx
    return options


class ProviderRegistry:
    """Creates each provider once and reuses it, so HTTP connection pools are shared.

    Construction is synchronous, so concurrent requests on the event loop cannot
    race to create duplicates. Call ``aclose`` on application shutdown.
    """

    def __init__(self, settings: Settings, factory: ProviderFactory = create_provider) -> None:
        self._settings = settings
        self._factory = factory
        self._providers: dict[str, LLMProvider] = {}

    def get(self, provider_name: str | None = None) -> LLMProvider:
        name = (provider_name or self._settings.default_llm_provider).strip().lower()
        if name not in self._providers:
            # Errors (unsupported / misconfigured) propagate and nothing is cached.
            self._providers[name] = self._factory(self._settings, name)
        return self._providers[name]

    async def aclose(self) -> None:
        providers, self._providers = list(self._providers.values()), {}
        results = await asyncio.gather(*(p.aclose() for p in providers), return_exceptions=True)
        for provider, result in zip(providers, results, strict=True):
            if isinstance(result, Exception):
                logger.warning(
                    "provider_close_failed",
                    extra={"provider": provider.name, "error_type": type(result).__name__},
                )
