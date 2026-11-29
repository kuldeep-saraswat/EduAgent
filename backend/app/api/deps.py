"""FastAPI dependencies. Application state is created in the lifespan (see main.py)."""

import secrets
from collections.abc import Callable
from typing import Annotated

from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

from app.core.config import Feature, Settings, access_key_weakness
from app.services.llm import ProviderRegistry

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_provider_registry(request: Request) -> ProviderRegistry:
    return request.app.state.providers


SettingsDep = Annotated[Settings, Depends(get_app_settings)]


def require_feature_access(feature: Feature) -> Callable[..., None]:
    """Build a guard for endpoints that trigger LLM/embedding work (may cost money).

    Rules (identical for every feature):
    - Disabled feature -> plain 404, indistinguishable from an unknown route.
    - Outside development/test a strong API key (see ``access_key_weakness``) is
      mandatory. Settings validation already refuses to start without one; this
      check is defence in depth.
    - If API_ACCESS_KEY is set, X-API-Key must match (constant-time compare).
    """

    def guard(
        settings: SettingsDep,
        api_key: Annotated[str | None, Security(_api_key_header)],
    ) -> None:
        expected = settings.api_access_key
        if not settings.feature_enabled(feature) or (
            settings.requires_api_auth
            and (expected is None or access_key_weakness(expected.get_secret_value()))
        ):
            raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Not Found")
        if expected is not None and (
            api_key is None
            or not secrets.compare_digest(api_key.encode(), expected.get_secret_value().encode())
        ):
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED,
                detail="Missing or invalid API key.",
                headers={"WWW-Authenticate": "ApiKey"},
            )

    guard.__name__ = f"require_{feature}_access"
    return guard


require_chat_test_access = require_feature_access("chat_test")
