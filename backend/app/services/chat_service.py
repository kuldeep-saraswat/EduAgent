"""Application services for the chat and provider-information endpoints."""

import logging
import time

from app.core.config import Settings
from app.schemas.chat import ChatRequest, ChatResponse
from app.schemas.system import ProviderInfo
from app.services.llm import ChatMessage, ProviderRegistry

logger = logging.getLogger(__name__)


async def run_test_chat(request: ChatRequest, registry: ProviderRegistry) -> ChatResponse:
    """Send a single user message to the selected provider.

    ``latency_ms`` measures only the provider ``generate`` call (network + model
    time), not request validation or provider construction.
    """
    provider = registry.get(request.provider)
    start = time.perf_counter()
    result = await provider.generate([ChatMessage(role="user", content=request.message)])
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    logger.info(
        "chat_test_completed",
        extra={"provider": result.provider, "model": result.model, "latency_ms": latency_ms},
    )
    return ChatResponse(
        response=result.content,
        provider=result.provider,
        model=result.model,
        latency_ms=latency_ms,
    )


def describe_providers(settings: Settings) -> list[ProviderInfo]:
    """Describe providers from configuration only: no clients, no network, no secrets."""
    return [
        ProviderInfo(
            name="openai",
            model=settings.openai_model,
            requires_api_key=True,
            status="configured" if settings.openai_configured else "missing_api_key",
        ),
        ProviderInfo(
            name="ollama",
            model=settings.ollama_model,
            requires_api_key=False,
            status="not_checked",
        ),
    ]
