"""Stage 0: per-feature access guard shared by chat, documents and RAG endpoints."""

import pytest
from fastapi import APIRouter, Depends
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api.deps import require_feature_access
from app.main import create_app
from tests.conftest import STRONG_KEY, make_settings

FEATURES = ["documents", "rag"]
FLAG = {"documents": "documents_api_enabled", "rag": "rag_api_enabled"}


def _client(settings, feature: str) -> TestClient:
    """A real app plus a probe route guarded by ``feature`` (routes come in later stages)."""
    app = create_app(settings)
    router = APIRouter()

    @router.get("/probe", dependencies=[Depends(require_feature_access(feature))])
    async def probe() -> dict[str, bool]:
        return {"ok": True}

    app.include_router(router)
    return TestClient(app)


@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize(
    ("app_env", "flag", "enabled"),
    [
        ("development", None, True),
        ("test", None, True),
        ("development", False, False),
        ("staging", None, False),
        ("production", None, False),
        ("production", False, False),
    ],
)
def test_feature_defaults(feature: str, app_env: str, flag: bool | None, enabled: bool) -> None:
    settings = make_settings(app_env=app_env, api_access_key="k", **{FLAG[feature]: flag})

    assert settings.feature_enabled(feature) is enabled


@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize("app_env", ["staging", "production"])
def test_enabling_feature_outside_local_env_requires_key(feature: str, app_env: str) -> None:
    with pytest.raises(ValidationError, match=f"API_ACCESS_KEY is required.*{FLAG[feature].upper()}"):
        make_settings(app_env=app_env, **{FLAG[feature]: True})


def test_features_are_independent() -> None:
    s = make_settings(
        app_env="production", api_access_key=STRONG_KEY, documents_api_enabled=True
    )

    assert s.feature_enabled("documents") is True
    assert s.feature_enabled("rag") is False
    assert s.feature_enabled("chat_test") is False


@pytest.mark.parametrize("feature", FEATURES)
def test_disabled_feature_returns_plain_404(feature: str) -> None:
    with _client(make_settings(app_env="production", api_access_key="k"), feature) as client:
        response = client.get("/probe", headers={"X-API-Key": "k"})
        unknown = client.get("/nope")

    assert response.status_code == 404
    assert response.json() == unknown.json() == {"detail": "Not Found"}


@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize(
    ("headers", "status_code"),
    [({}, 401), ({"X-API-Key": "wrong"}, 401), ({"X-API-Key": STRONG_KEY}, 200)],
)
def test_enabled_feature_in_production_requires_key(
    feature: str, headers: dict, status_code: int
) -> None:
    settings = make_settings(
        app_env="production", api_access_key=STRONG_KEY, **{FLAG[feature]: True}
    )
    with _client(settings, feature) as client:
        response = client.get("/probe", headers=headers)

    assert response.status_code == status_code
    assert STRONG_KEY not in response.text


@pytest.mark.parametrize("feature", FEATURES)
def test_development_allows_unauthenticated_access(feature: str) -> None:
    with _client(make_settings(), feature) as client:
        assert client.get("/probe").status_code == 200


def test_guard_denies_production_without_key_even_if_validation_bypassed() -> None:
    from app.core.config import Settings

    unsafe = Settings.model_construct(
        **(make_settings().model_dump() | {"app_env": "production", "rag_api_enabled": True})
    )
    with _client(unsafe, "rag") as client:
        assert client.get("/probe").status_code == 404
