"""Centralised application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, HttpUrl, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = Literal["openai", "ollama"]
SUPPORTED_PROVIDERS: tuple[str, ...] = ("openai", "ollama")

EmbeddingProviderName = Literal["fastembed", "openai"]
DEFAULT_EMBEDDING_MODELS: dict[str, str] = {
    "fastembed": "BAAI/bge-small-en-v1.5",
    "openai": "text-embedding-3-small",
}

# Default RETRIEVAL_MIN_SCORE per embedding model, from backend/eval runs
# (see docs/EVALUATION.md). Models without a measured value use the untuned
# fallback. Cosine-score ranges differ a lot between models.
TUNED_MIN_SCORES: dict[str, float] = {"BAAI/bge-small-en-v1.5": 0.55}
UNTUNED_MIN_SCORE = 0.3

# Features that trigger (potentially paid) LLM or embedding work and are guarded.
Feature = Literal["chat_test", "documents", "rag"]

# backend/ directory, resolved from this file so the working directory does not matter.
BACKEND_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = BACKEND_DIR / ".env"
QDRANT_MEMORY = ":memory:"


class Settings(BaseSettings):
    """Application settings.

    Values are read from environment variables (case-insensitive) and from
    ``backend/.env`` if it exists; environment variables take precedence.
    Secrets are ``SecretStr`` so they are masked in ``repr()`` and dumps.
    Relative filesystem paths are resolved against ``backend/``.
    """

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
        # Never echo raw input (which includes secrets) in ValidationError text,
        # tracebacks or logs when configuration is invalid.
        hide_input_in_errors=True,
    )

    # --- Application -------------------------------------------------------
    app_env: Literal["development", "test", "staging", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # --- LLM providers -----------------------------------------------------
    default_llm_provider: ProviderName = "ollama"
    llm_timeout_seconds: float = Field(default=60.0, gt=0, le=600)

    openai_api_key: SecretStr | None = None
    openai_model: str = Field(default="gpt-4o-mini", min_length=1)

    ollama_base_url: HttpUrl = HttpUrl("http://localhost:11434")
    ollama_model: str = Field(default="llama3.2", min_length=1)
    # Generation options sent with every Ollama request. num_predict caps the
    # reply length so a runaway generation fails fast (done_reason=length)
    # instead of running until the timeout. temperature=0 keeps answers
    # repeatable. num_ctx unset = the Ollama server's default context window.
    ollama_num_predict: int = Field(default=512, gt=0, le=8192)
    ollama_temperature: float = Field(default=0.0, ge=0, le=2)
    ollama_num_ctx: int | None = Field(default=None, ge=512, le=131072)

    # --- Access control ----------------------------------------------------
    # Per-feature switches. None = enabled only in development/test. In
    # staging/production a feature must be explicitly enabled AND requires
    # API_ACCESS_KEY (enforced at startup).
    chat_test_endpoint_enabled: bool | None = None
    documents_api_enabled: bool | None = None
    rag_api_enabled: bool | None = None
    # Callers must send it in the X-API-Key header. Mandatory outside development/test.
    api_access_key: SecretStr | None = None

    # --- Embeddings (Phase 2) ----------------------------------------------
    embedding_provider: EmbeddingProviderName = "fastembed"
    # None = provider default (see DEFAULT_EMBEDDING_MODELS).
    embedding_model: str | None = Field(default=None, min_length=1)
    embedding_cache_dir: Path = Path("data/models")
    embedding_batch_size: int = Field(default=64, ge=1, le=2048)

    # --- Qdrant (Phase 2) --------------------------------------------------
    # QDRANT_URL set -> Qdrant server. Otherwise embedded local mode at
    # QDRANT_PATH (single process only), or ":memory:" (tests).
    qdrant_url: HttpUrl | None = None
    qdrant_api_key: SecretStr | None = None
    qdrant_path: str = "data/qdrant"
    qdrant_collection_prefix: str = Field(
        default="eduagent_chunks", pattern=r"^[A-Za-z0-9_-]{1,64}$"
    )
    qdrant_timeout_seconds: float = Field(default=10.0, gt=0, le=300)

    # --- Document ingestion limits (Phase 2) -------------------------------
    max_upload_mb: int = Field(default=20, ge=1, le=200)
    max_pdf_pages: int = Field(default=300, ge=1, le=5000)
    max_extracted_chars: int = Field(default=2_000_000, ge=1_000, le=50_000_000)
    pdf_processing_timeout_seconds: float = Field(default=60.0, gt=0, le=1800)
    # Extraction threads allowed at once (including timed-out ones still running).
    max_concurrent_pdf_extractions: int = Field(default=2, ge=1, le=16)

    # --- Chunking (Phase 2) ------------------------------------------------
    chunk_size: int = Field(default=1000, ge=100, le=8000)
    chunk_overlap: int = Field(default=150, ge=0, le=4000)

    # --- Retrieval (Phase 2) -----------------------------------------------
    retrieval_top_k: int = Field(default=5, ge=1, le=100)
    retrieval_max_top_k: int = Field(default=20, ge=1, le=100)
    # None = model-specific tuned default (TUNED_MIN_SCORES), else 0.3.
    retrieval_min_score: float | None = Field(default=None, ge=-1.0, le=1.0)

    # --- Validators --------------------------------------------------------

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_log_level(cls, value: object) -> object:
        return value.upper() if isinstance(value, str) else value

    @field_validator("default_llm_provider", "embedding_provider", mode="before")
    @classmethod
    def _lower_provider(cls, value: object) -> object:
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator(
        "openai_api_key",
        "api_access_key",
        "qdrant_api_key",
        "qdrant_url",
        "embedding_model",
        "chat_test_endpoint_enabled",
        "documents_api_enabled",
        "rag_api_enabled",
        "retrieval_min_score",
        "ollama_num_ctx",
        mode="before",
    )
    @classmethod
    def _blank_is_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _require_openai_key_where_used(self) -> "Settings":
        if self.openai_api_key is not None:
            return self
        if self.default_llm_provider == "openai":
            raise ValueError(
                "OPENAI_API_KEY is required when DEFAULT_LLM_PROVIDER=openai. "
                "Set it in your environment or backend/.env, or choose "
                "DEFAULT_LLM_PROVIDER=ollama."
            )
        if self.embedding_provider == "openai":
            raise ValueError(
                "OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai. "
                "Set it, or choose EMBEDDING_PROVIDER=fastembed."
            )
        return self

    @model_validator(mode="after")
    def _require_strong_access_key_when_exposed(self) -> "Settings":
        if not self.requires_api_auth:
            return self  # development/test: unchanged, any (or no) key is accepted
        exposed = [f for f in ("chat_test", "documents", "rag") if self.feature_enabled(f)]
        if not exposed:
            return self
        names = ", ".join(_FEATURE_FLAGS[f].upper() for f in exposed)
        if self.api_access_key is None:
            raise ValueError(
                f"API_ACCESS_KEY is required when an LLM/document endpoint is enabled in "
                f"APP_ENV={self.app_env} (enabled: {names}). Set API_ACCESS_KEY or unset "
                "those flags."
            )
        # The problem description never includes the key itself.
        problem = access_key_weakness(self.api_access_key.get_secret_value())
        if problem:
            raise ValueError(
                f"API_ACCESS_KEY is not acceptable in APP_ENV={self.app_env}: {problem}. "
                "Generate one with: python -c \"import secrets; print(secrets.token_urlsafe(32))\""
            )
        return self

    @model_validator(mode="after")
    def _check_phase2_consistency(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"CHUNK_OVERLAP ({self.chunk_overlap}) must be smaller than "
                f"CHUNK_SIZE ({self.chunk_size})."
            )
        if self.retrieval_top_k > self.retrieval_max_top_k:
            raise ValueError(
                f"RETRIEVAL_TOP_K ({self.retrieval_top_k}) must not exceed "
                f"RETRIEVAL_MAX_TOP_K ({self.retrieval_max_top_k})."
            )
        if self.qdrant_api_key is not None and self.qdrant_url is None:
            raise ValueError(
                "QDRANT_API_KEY is set but QDRANT_URL is empty. The API key is only used "
                "with a Qdrant server; set QDRANT_URL or remove QDRANT_API_KEY."
            )
        if not self.qdrant_path.strip():
            raise ValueError("QDRANT_PATH must not be empty.")
        return self

    # --- Derived values ----------------------------------------------------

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

    def feature_enabled(self, feature: Feature) -> bool:
        explicit: bool | None = getattr(self, _FEATURE_FLAGS[feature])
        return self.is_local_env if explicit is None else explicit

    @property
    def chat_test_enabled(self) -> bool:
        return self.feature_enabled("chat_test")

    @property
    def expose_error_details(self) -> bool:
        """Detailed provider errors (URLs, model names, hints) only outside staging/prod."""
        return self.is_local_env

    @property
    def resolved_embedding_model(self) -> str:
        return self.embedding_model or DEFAULT_EMBEDDING_MODELS[self.embedding_provider]

    @property
    def resolved_embedding_cache_dir(self) -> Path:
        return _resolve_backend_path(self.embedding_cache_dir)

    @property
    def resolved_retrieval_min_score(self) -> float:
        if self.retrieval_min_score is not None:
            return self.retrieval_min_score
        return TUNED_MIN_SCORES.get(self.resolved_embedding_model, UNTUNED_MIN_SCORE)

    @property
    def qdrant_mode(self) -> Literal["server", "memory", "local"]:
        if self.qdrant_url is not None:
            return "server"
        return "memory" if self.qdrant_path == QDRANT_MEMORY else "local"

    @property
    def resolved_qdrant_path(self) -> Path | None:
        """On-disk path for local mode; None for server or in-memory modes."""
        if self.qdrant_mode != "local":
            return None
        return _resolve_backend_path(Path(self.qdrant_path))

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


_FEATURE_FLAGS: dict[str, str] = {
    "chat_test": "chat_test_endpoint_enabled",
    "documents": "documents_api_enabled",
    "rag": "rag_api_enabled",
}


MIN_ACCESS_KEY_LENGTH = 32
MIN_ACCESS_KEY_DISTINCT_CHARS = 8
# Compared after lowercasing and removing non-alphanumerics, so "Change-Me",
# "change_me" and "CHANGEME" all match. A key containing any of these is rejected.
_PLACEHOLDER_FRAGMENTS: tuple[str, ...] = (
    "changeme",
    "yourapikey",
    "apikeyhere",
    "replaceme",
    "placeholder",
    "example",
    "password",
    "secret",
    "test",
)


def access_key_weakness(key: str) -> str | None:
    """Return why ``key`` is unacceptable for staging/production, or None if it is fine.

    The returned description never contains the key or any part of it.
    """
    stripped = key.strip()
    if not stripped:
        return "it is empty"
    if len(stripped) < MIN_ACCESS_KEY_LENGTH:
        return f"it must be at least {MIN_ACCESS_KEY_LENGTH} characters"
    normalized = "".join(ch for ch in stripped.lower() if ch.isalnum())
    if any(fragment in normalized for fragment in _PLACEHOLDER_FRAGMENTS):
        return "it looks like a placeholder value"
    if len(set(stripped)) < MIN_ACCESS_KEY_DISTINCT_CHARS:
        return "it is too repetitive"
    return None


def _resolve_backend_path(path: Path) -> Path:
    return path if path.is_absolute() else (BACKEND_DIR / path).resolve()


@lru_cache
def get_settings() -> Settings:
    """Return the cached settings instance."""
    return Settings()
