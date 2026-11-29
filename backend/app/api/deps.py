"""FastAPI dependencies. Application state is created in the lifespan (see main.py)."""

import secrets
from typing import Annotated

from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

from app.core.config import Settings
from app.services.llm import ProviderRegistry

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_provider_registry(request: Request) -> ProviderRegistry:
    return request.app.state.providers


SettingsDep = Annotated[Settings, Depends(get_app_settings)]


def require_chat_test_access(
    settings: SettingsDep,
    api_key: Annotated[str | None, Security(_api_key_header)],
) -> None:
    """Guard endpoints that trigger LLM calls (and therefore may cost money).

    Settings validation already refuses to start a non-local deployment with the
    endpoint enabled and no key; the checks here are defence in depth.
    """
    expected = settings.api_access_key
    if not settings.chat_test_enabled or (settings.requires_api_auth and expected is None):
        # Plain 404, identical to an unknown route: reveals no configuration.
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
