"""Centralised application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, HttpUrl, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = Literal["openai", "ollama"]
SUPPORTED_PROVIDERS: tuple[str, ...] = ("openai", "ollama")

# backend/.env, resolved from this file so the working directory does not matter.
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    """Application settings.

    Values are read from environment variables (case-insensitive) and from
    ``backend/.env`` if it exists; environment variables take precedence.
    Secrets are ``SecretStr`` so they are masked in ``repr()`` and dumps.
    """

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: Literal["development", "test", "staging", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    default_llm_provider: ProviderName = "ollama"
    llm_timeout_seconds: float = Field(default=60.0, gt=0, le=600)

    openai_api_key: SecretStr | None = None
    openai_model: str = Field(default="gpt-4o-mini", min_length=1)

    ollama_base_url: HttpUrl = HttpUrl("http://localhost:11434")
    ollama_model: str = Field(default="llama3.2", min_length=1)

    # Access control for endpoints that trigger (potentially paid) LLM calls.
    # None = enabled only in development/test. In staging/production it must be
    # explicitly enabled AND requires API_ACCESS_KEY (enforced at startup).
    chat_test_endpoint_enabled: bool | None = None
    # Callers must send it in the X-API-Key header. Mandatory outside development/test.
    api_access_key: SecretStr | None = None

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_log_level(cls, value: object) -> object:
        return value.upper() if isinstance(value, str) else value

    @field_validator("default_llm_provider", mode="before")
    @classmethod
    def _lower_provider(cls, value: object) -> object:
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator(
        "openai_api_key", "api_access_key", "chat_test_endpoint_enabled", mode="before"
    )
    @classmethod
    def _blank_is_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _require_key_for_default_openai(self) -> "Settings":
        if self.default_llm_provider == "openai" and self.openai_api_key is None:
            raise ValueError(
                "OPENAI_API_KEY is required when DEFAULT_LLM_PROVIDER=openai. "
                "Set it in your environment or backend/.env, or choose "
                "DEFAULT_LLM_PROVIDER=ollama."
            )
        return self

    @model_validator(mode="after")
    def _require_access_key_when_exposed(self) -> "Settings":
        if self.chat_test_enabled and self.requires_api_auth and self.api_access_key is None:
            raise ValueError(
                f"API_ACCESS_KEY is required when the chat test endpoint is enabled in "
                f"APP_ENV={self.app_env}. Set API_ACCESS_KEY or unset "
                "CHAT_TEST_ENDPOINT_ENABLED."
            )
        return self

    @property
    def is_local_env(self) -> bool:
        return self.app_env in ("development", "test")

    @property
    def requires_api_auth(self) -> bool:
        """Unauthenticated access to LLM-calling endpoints is only allowed locally."""
        return not self.is_local_env

    @property
    def openai_configured(self) -> bool:
        return self.openai_api_key is not None

    @property
    def chat_test_enabled(self) -> bool:
        if self.chat_test_endpoint_enabled is not None:
            return self.chat_test_endpoint_enabled
        return self.is_local_env

    @property
    def expose_error_details(self) -> bool:
        """Detailed provider errors (URLs, model names, hints) only outside staging/prod."""
        return self.is_local_env


@lru_cache
def get_settings() -> Settings:
    """Return the cached settings instance."""
    return Settings()
