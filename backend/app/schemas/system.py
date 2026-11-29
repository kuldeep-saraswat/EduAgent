"""Schemas for health and provider-information endpoints."""

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    version: str


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    checks: dict[str, Literal["ok", "unavailable"]]


ProviderStatus = Literal["configured", "missing_api_key", "not_checked"]


class ProviderInfo(BaseModel):
    name: str
    model: str
    requires_api_key: bool
    status: ProviderStatus = Field(
        description=(
            "Static configuration status. 'configured': required credentials are set "
            "(validity is not checked). 'missing_api_key': cannot be used until a key is "
            "set. 'not_checked': no credentials needed; server reachability and model "
            "availability are not probed by this endpoint."
        )
    )


class ModelsResponse(BaseModel):
    default_provider: str
    providers: list[ProviderInfo]


class ErrorResponse(BaseModel):
    error: str
    detail: str
    provider: str | None = None
