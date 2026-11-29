from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app import __version__
from app.schemas.system import HealthResponse, ReadinessResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness: the process is up. Never touches dependencies."""
    return HealthResponse(status="ok", version=__version__)


@router.get(
    "/health/ready",
    response_model=ReadinessResponse,
    responses={503: {"model": ReadinessResponse}},
)
async def ready(request: Request) -> JSONResponse:
    """Readiness: the vector store answers. Reports no configuration details.

    The embedding model is not loaded here (that can need a download).
    """
    store_ok = await request.app.state.vector_store.ping()
    body = ReadinessResponse(
        status="ready" if store_ok else "not_ready",
        checks={"vector_store": "ok" if store_ok else "unavailable"},
    )
    return JSONResponse(status_code=200 if store_ok else 503, content=body.model_dump())
