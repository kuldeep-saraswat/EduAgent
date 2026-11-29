"""FastAPI application entrypoint."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from app import __version__
from app.api.routes import chat, health, models
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.schemas.system import ErrorResponse
from app.services.llm import (
    LLMError,
    ProviderConfigurationError,
    ProviderFactory,
    ProviderRegistry,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    UnsupportedProviderError,
    create_provider,
)

logger = logging.getLogger(__name__)

# Maps domain errors to HTTP status codes in one place, keeping routes thin.
# (UnsupportedProviderError is normally caught earlier as a 422 by request validation.)
_STATUS_BY_ERROR: dict[type[LLMError], int] = {
    UnsupportedProviderError: status.HTTP_400_BAD_REQUEST,
    ProviderConfigurationError: status.HTTP_503_SERVICE_UNAVAILABLE,
    ProviderUnavailableError: status.HTTP_503_SERVICE_UNAVAILABLE,
    ProviderTimeoutError: status.HTTP_504_GATEWAY_TIMEOUT,
    ProviderResponseError: status.HTTP_502_BAD_GATEWAY,
}

# Client-facing messages used when detailed errors must not be exposed.
_GENERIC_DETAIL: dict[type[LLMError], str] = {
    UnsupportedProviderError: "Unsupported LLM provider.",
    ProviderConfigurationError: "The LLM provider is not configured correctly.",
    ProviderUnavailableError: "The LLM provider is currently unavailable.",
    ProviderTimeoutError: "The LLM provider timed out.",
    ProviderResponseError: "The LLM provider returned an invalid response.",
}


def _lookup[T](table: dict[type[LLMError], T], exc: LLMError, default: T) -> T:
    return next((value for cls, value in table.items() if isinstance(exc, cls)), default)


def create_app(
    settings: Settings | None = None,
    provider_factory: ProviderFactory = create_provider,
) -> FastAPI:
    """Build the application.

    ``settings`` and ``provider_factory`` are injectable for tests; by default
    settings come from the environment and are validated at startup.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        resolved = settings or get_settings()  # Fails fast on invalid configuration.
        configure_logging(resolved.log_level)
        app.state.settings = resolved
        app.state.providers = ProviderRegistry(resolved, provider_factory)
        logger.info(
            "app_started",
            extra={
                "app_env": resolved.app_env,
                "default_provider": resolved.default_llm_provider,
                "chat_test_enabled": resolved.chat_test_enabled,
            },
        )
        try:
            yield
        finally:
            await app.state.providers.aclose()
            logger.info("app_stopped")

    app = FastAPI(title="EduAgent API", version=__version__, lifespan=lifespan)

    @app.exception_handler(LLMError)
    async def handle_llm_error(request: Request, exc: LLMError) -> JSONResponse:
        status_code = _lookup(_STATUS_BY_ERROR, exc, status.HTTP_500_INTERNAL_SERVER_ERROR)
        logger.warning(
            "llm_error",
            extra={
                "error_type": type(exc).__name__,
                "provider": exc.provider,
                "status_code": status_code,
                "detail": exc.message,
                "debug_detail": exc.debug_detail,
                "cause_type": type(exc.__cause__).__name__ if exc.__cause__ else None,
            },
        )
        app_settings: Settings = request.app.state.settings
        detail = (
            exc.message
            if app_settings.expose_error_details
            else _lookup(_GENERIC_DETAIL, exc, "LLM provider error.")
        )
        body = ErrorResponse(error=type(exc).__name__, detail=detail, provider=exc.provider)
        return JSONResponse(status_code=status_code, content=body.model_dump())

    app.include_router(health.router)
    app.include_router(models.router, prefix="/api/v1")
    app.include_router(chat.router, prefix="/api/v1")
    return app


app = create_app()
