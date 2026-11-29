"""FastAPI application entrypoint."""

import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app import __version__
from app.api.routes import chat, documents, health, models, rag
from app.api.upload_limit import UploadSizeLimitMiddleware
from app.core.config import Settings, get_settings
from app.core.errors import ProviderError
from app.core.logging import configure_logging
from app.services.embeddings import (
    EmbeddingConfigurationError,
    EmbeddingFactory,
    EmbeddingResponseError,
    EmbeddingTimeoutError,
    EmbeddingUnavailableError,
    create_embedding_provider,
)
from app.schemas.documents import DocumentErrorResponse
from app.schemas.system import ErrorResponse
from app.services.documents.chunker import TextChunker
from app.services.documents.errors import DocumentError, DuplicateDocumentError
from app.services.documents.ingestion import IngestionService
from app.services.documents.pdf_extractor import PdfExtractor
from app.services.rag.answer import AnswerService
from app.services.rag.retrieval import Retriever
from app.services.llm import (
    ProviderConfigurationError,
    ProviderFactory,
    ProviderRegistry,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    UnsupportedProviderError,
    create_provider,
)
from app.services.vectorstore import (
    QdrantClientFactory,
    QdrantStore,
    VectorStoreConfigurationError,
    VectorStoreResponseError,
    VectorStoreUnavailableError,
    create_qdrant_client,
)

logger = logging.getLogger(__name__)

# Maps provider errors (LLM now; embedding/vector store in later stages) to HTTP
# status codes in one place, keeping routes thin. Lookup is by isinstance in
# insertion order, so list subclasses before their bases.
# (UnsupportedProviderError is normally caught earlier as a 422 by request validation.)
_STATUS_BY_ERROR: dict[type[ProviderError], int] = {
    UnsupportedProviderError: status.HTTP_400_BAD_REQUEST,
    ProviderConfigurationError: status.HTTP_503_SERVICE_UNAVAILABLE,
    ProviderUnavailableError: status.HTTP_503_SERVICE_UNAVAILABLE,
    ProviderTimeoutError: status.HTTP_504_GATEWAY_TIMEOUT,
    ProviderResponseError: status.HTTP_502_BAD_GATEWAY,
    EmbeddingConfigurationError: status.HTTP_503_SERVICE_UNAVAILABLE,
    EmbeddingUnavailableError: status.HTTP_503_SERVICE_UNAVAILABLE,
    EmbeddingTimeoutError: status.HTTP_504_GATEWAY_TIMEOUT,
    EmbeddingResponseError: status.HTTP_502_BAD_GATEWAY,
    VectorStoreConfigurationError: status.HTTP_503_SERVICE_UNAVAILABLE,
    VectorStoreUnavailableError: status.HTTP_503_SERVICE_UNAVAILABLE,
    VectorStoreResponseError: status.HTTP_502_BAD_GATEWAY,
}

# Client-facing messages used when detailed errors must not be exposed.
_GENERIC_DETAIL: dict[type[ProviderError], str] = {
    UnsupportedProviderError: "Unsupported LLM provider.",
    ProviderConfigurationError: "The LLM provider is not configured correctly.",
    ProviderUnavailableError: "The LLM provider is currently unavailable.",
    ProviderTimeoutError: "The LLM provider timed out.",
    ProviderResponseError: "The LLM provider returned an invalid response.",
    EmbeddingConfigurationError: "The embedding provider is not configured correctly.",
    EmbeddingUnavailableError: "The embedding provider is currently unavailable.",
    EmbeddingTimeoutError: "The embedding provider timed out.",
    EmbeddingResponseError: "The embedding provider returned an invalid response.",
    VectorStoreConfigurationError: "The vector store is not configured correctly.",
    VectorStoreUnavailableError: "The vector store is currently unavailable.",
    VectorStoreResponseError: "The vector store returned an invalid response.",
}


# Document (client input) errors: messages are generic by design and safe in
# every environment. Unknown codes fall back to 422.
_DOCUMENT_STATUS: dict[str, int] = {
    "file_too_large": status.HTTP_413_CONTENT_TOO_LARGE,
    "unsupported_file_type": status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
    "duplicate_document": status.HTTP_409_CONFLICT,
    "document_not_found": status.HTTP_404_NOT_FOUND,
    "extraction_busy": status.HTTP_503_SERVICE_UNAVAILABLE,
}
DOCUMENTS_PATH = "/api/v1/documents"


def _lookup[T](table: dict[type[ProviderError], T], exc: ProviderError, default: T) -> T:
    return next((value for cls, value in table.items() if isinstance(exc, cls)), default)


# Only these keys of each validation error are returned. FastAPI's
# RequestValidationError.errors() takes no arguments and already contains the
# raw ``input`` (and ``ctx``, which can embed values), so pydantic's
# ``errors(include_input=False)`` cannot be used here; an allowlist is the
# equivalent and also keeps future keys out by default.
_SAFE_VALIDATION_KEYS = ("loc", "msg", "type")


def safe_validation_errors(errors: Sequence[Any]) -> list[dict[str, Any]]:
    """Strip submitted values from validation errors, keeping location, message, type."""
    return [
        {key: error[key] for key in _SAFE_VALIDATION_KEYS if key in error}
        for error in errors
        if isinstance(error, Mapping)
    ]


async def _close_all(app: FastAPI) -> None:
    for name in ("providers", "embedder", "vector_store"):
        resource = getattr(app.state, name, None)
        if resource is None:
            continue
        setattr(app.state, name, None)
        try:
            await resource.aclose()
        except Exception as exc:  # noqa: BLE001 - shutdown must continue
            logger.warning(
                "resource_close_failed", extra={"resource": name, "error_type": type(exc).__name__}
            )


def create_app(
    settings: Settings | None = None,
    provider_factory: ProviderFactory = create_provider,
    embedding_factory: EmbeddingFactory = create_embedding_provider,
    qdrant_client_factory: QdrantClientFactory = create_qdrant_client,
) -> FastAPI:
    """Build the application.

    ``settings`` and the factories are injectable for tests; by default
    settings come from the environment and are validated at startup.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        resolved = settings or get_settings()  # Fails fast on invalid configuration.
        configure_logging(resolved.log_level)
        app.state.settings = resolved
        app.state.providers = ProviderRegistry(resolved, provider_factory)
        # Embedding provider construction is cheap (fastembed loads its model
        # lazily); configuration errors fail startup.
        embedder = embedding_factory(resolved)
        app.state.embedder = embedder
        try:
            store = QdrantStore.from_settings(
                qdrant_client_factory(resolved),
                resolved,
                model=embedder.model_name,
                dimension=embedder.dimension,
            )
        except BaseException:
            await _close_all(app)
            raise
        app.state.vector_store = store
        app.state.ingestion = IngestionService(
            extractor=PdfExtractor.from_settings(resolved),
            chunker=TextChunker.from_settings(resolved),
            embedder=embedder,
            store=store,
        )
        app.state.retriever = Retriever.from_settings(resolved, embedder=embedder, store=store)
        app.state.answer_service = AnswerService(
            retriever=app.state.retriever, registry=app.state.providers
        )
        try:
            await store.ensure_collection()
        except VectorStoreConfigurationError:
            await _close_all(app)
            raise
        except VectorStoreUnavailableError:
            # Server mode with Qdrant down: start anyway; /health/ready reports
            # it and the collection is created on first use.
            logger.warning("vector_store_unavailable_at_startup")
        logger.info(
            "app_started",
            extra={
                "app_env": resolved.app_env,
                "default_provider": resolved.default_llm_provider,
                "chat_test_enabled": resolved.chat_test_enabled,
                "embedding_provider": embedder.name,
                "embedding_model": embedder.model_name,
                "qdrant_mode": resolved.qdrant_mode,
                "collection": store.collection,
            },
        )
        try:
            yield
        finally:
            await _close_all(app)
            logger.info("app_stopped")

    app = FastAPI(title="EduAgent API", version=__version__, lifespan=lifespan)

    def _upload_limit_mb() -> int | None:
        # Inactive until settings exist, and when the documents API is disabled
        # (the route must then look exactly like an unknown one: 404).
        current: Settings | None = getattr(app.state, "settings", None)
        if current is None or not current.feature_enabled("documents"):
            return None
        return current.max_upload_mb

    app.add_middleware(UploadSizeLimitMiddleware, path=DOCUMENTS_PATH, limit_mb=_upload_limit_mb)

    @app.exception_handler(DocumentError)
    async def handle_document_error(_: Request, exc: DocumentError) -> JSONResponse:
        status_code = _DOCUMENT_STATUS.get(exc.code, status.HTTP_422_UNPROCESSABLE_CONTENT)
        logger.info(
            "document_rejected",
            extra={
                "code": exc.code,
                "status_code": status_code,
                "debug_detail": exc.debug_detail,
            },
        )
        body = DocumentErrorResponse(
            error=exc.code,
            detail=exc.message,
            document_id=exc.document_id if isinstance(exc, DuplicateDocumentError) else None,
        )
        headers = {"Retry-After": "5"} if exc.code == "extraction_busy" else None
        return JSONResponse(
            status_code=status_code, content=body.model_dump(exclude_none=True), headers=headers
        )

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation_error(
        _: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Same status and {"detail": [...]} shape as FastAPI's default handler,
        # but submitted values are never reflected back. Nothing is logged here.
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"detail": jsonable_encoder(safe_validation_errors(exc.errors()))},
        )

    @app.exception_handler(ProviderError)
    async def handle_provider_error(request: Request, exc: ProviderError) -> JSONResponse:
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
            else _lookup(_GENERIC_DETAIL, exc, "Upstream provider error.")
        )
        body = ErrorResponse(error=type(exc).__name__, detail=detail, provider=exc.provider)
        return JSONResponse(status_code=status_code, content=body.model_dump())

    app.include_router(health.router)
    app.include_router(models.router, prefix="/api/v1")
    app.include_router(chat.router, prefix="/api/v1")
    app.include_router(documents.router, prefix="/api/v1")
    app.include_router(rag.router, prefix="/api/v1")
    return app


app = create_app()
