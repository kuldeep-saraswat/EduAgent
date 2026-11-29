"""Stage 0: shared ProviderError base and the generalised exception handler."""

from fastapi import APIRouter
from fastapi.testclient import TestClient

from app.core.errors import ProviderError
from app.main import create_app
from app.services.llm import LLMError, ProviderTimeoutError
from tests.conftest import make_settings


class FutureProviderError(ProviderError):
    """Stands in for an embedding/vector-store error family added in later stages."""


def test_llm_errors_are_provider_errors_with_unchanged_fields() -> None:
    err = ProviderTimeoutError("timed out", provider="ollama", debug_detail="ReadTimeout")

    assert isinstance(err, LLMError)
    assert isinstance(err, ProviderError)
    assert (err.message, err.provider, err.debug_detail) == ("timed out", "ollama", "ReadTimeout")
    assert str(err) == "timed out"


def _client(app_env: str) -> TestClient:
    app = create_app(make_settings(app_env=app_env, api_access_key="k"))
    router = APIRouter()

    @router.get("/boom")
    async def boom() -> None:
        raise FutureProviderError("Vector store at http://internal:6333 down", provider="qdrant")

    app.include_router(router)
    return TestClient(app)


def test_unmapped_provider_error_is_handled_as_500_with_safe_body() -> None:
    with _client("development") as client:
        response = client.get("/boom")

    assert response.status_code == 500
    assert response.json() == {
        "error": "FutureProviderError",
        "detail": "Vector store at http://internal:6333 down",
        "provider": "qdrant",
    }


def test_unmapped_provider_error_is_generic_in_production() -> None:
    with _client("production") as client:
        response = client.get("/boom")

    assert response.status_code == 500
    assert response.json()["detail"] == "Upstream provider error."
    assert "internal" not in response.text
