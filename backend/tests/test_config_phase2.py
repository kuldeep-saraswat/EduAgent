"""Stage 0: Phase 2 configuration (embeddings, Qdrant, limits, chunking, retrieval)."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import BACKEND_DIR, Settings
from tests.conftest import make_settings


def test_phase2_defaults() -> None:
    # Raw Settings: make_settings() switches tests to in-memory Qdrant.
    s = Settings(_env_file=None)  # type: ignore[call-arg]

    assert s.embedding_provider == "fastembed"
    assert s.resolved_embedding_model == "BAAI/bge-small-en-v1.5"
    assert s.qdrant_mode == "local"
    assert s.resolved_qdrant_path == BACKEND_DIR / "data" / "qdrant"
    assert s.resolved_embedding_cache_dir == BACKEND_DIR / "data" / "models"
    assert s.qdrant_collection_prefix == "eduagent_chunks"
    assert s.max_upload_bytes == 20 * 1024 * 1024
    assert (s.max_pdf_pages, s.max_extracted_chars) == (300, 2_000_000)
    assert (s.chunk_size, s.chunk_overlap) == (1000, 150)
    assert (s.retrieval_top_k, s.retrieval_max_top_k) == (5, 20)
    # Unset: the tuned value for the default model (Stage 8 evaluation).
    assert s.retrieval_min_score is None
    assert s.resolved_retrieval_min_score == 0.55


def test_openai_embedding_model_default_and_override() -> None:
    s = make_settings(embedding_provider="OpenAI", openai_api_key="sk-x")
    assert s.resolved_embedding_model == "text-embedding-3-small"

    s = make_settings(embedding_model="BAAI/bge-base-en-v1.5")
    assert s.resolved_embedding_model == "BAAI/bge-base-en-v1.5"


def test_openai_embeddings_require_key() -> None:
    with pytest.raises(ValidationError, match="OPENAI_API_KEY is required when EMBEDDING_PROVIDER"):
        make_settings(embedding_provider="openai")


@pytest.mark.parametrize(
    ("overrides", "mode"),
    [
        ({}, "local"),
        ({"qdrant_path": ":memory:"}, "memory"),
        ({"qdrant_url": "http://qdrant:6333"}, "server"),
        ({"qdrant_url": "https://q.example.com", "qdrant_api_key": "qk"}, "server"),
    ],
)
def test_qdrant_mode(overrides: dict, mode: str) -> None:
    s = Settings(_env_file=None, **overrides)  # type: ignore[call-arg]

    assert s.qdrant_mode == mode
    assert (s.resolved_qdrant_path is not None) == (mode == "local")


def test_absolute_qdrant_path_is_kept(tmp_path: Path) -> None:
    assert make_settings(qdrant_path=str(tmp_path)).resolved_qdrant_path == tmp_path


def test_qdrant_api_key_without_url_is_rejected() -> None:
    with pytest.raises(ValidationError, match="QDRANT_API_KEY is set but QDRANT_URL is empty"):
        make_settings(qdrant_api_key="qk")


def test_qdrant_api_key_is_masked() -> None:
    s = make_settings(qdrant_url="https://q.example.com", qdrant_api_key="qdrant-secret")

    assert "qdrant-secret" not in repr(s)
    assert "qdrant-secret" not in s.model_dump_json()


@pytest.mark.parametrize(
    "overrides",
    [
        {"chunk_size": 500, "chunk_overlap": 500},
        {"chunk_size": 500, "chunk_overlap": 600},
    ],
)
def test_chunk_overlap_must_be_smaller_than_size(overrides: dict) -> None:
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP"):
        make_settings(**overrides)


def test_top_k_cannot_exceed_max() -> None:
    with pytest.raises(ValidationError, match="RETRIEVAL_TOP_K"):
        make_settings(retrieval_top_k=30, retrieval_max_top_k=20)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("embedding_provider", "sentence-transformers"),
        ("qdrant_collection_prefix", "bad name!"),
        ("qdrant_collection_prefix", ""),
        ("qdrant_url", "not a url"),
        ("qdrant_path", "   "),
        ("max_upload_mb", 0),
        ("max_upload_mb", 201),
        ("max_pdf_pages", 0),
        ("pdf_processing_timeout_seconds", 0),
        ("chunk_size", 50),
        ("retrieval_top_k", 0),
        ("retrieval_min_score", 1.5),
        ("embedding_batch_size", 0),
    ],
)
def test_invalid_phase2_values_are_rejected(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        make_settings(**{field: value})


def test_retrieval_min_score_is_configurable_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RETRIEVAL_MIN_SCORE", "0.42")

    assert Settings(_env_file=None).retrieval_min_score == 0.42  # type: ignore[call-arg]


def test_env_example_loads_with_phase2_settings() -> None:
    s = Settings(_env_file=BACKEND_DIR / ".env.example")  # type: ignore[call-arg]

    assert s.embedding_provider == "fastembed"
    assert s.embedding_model is None
    assert s.qdrant_url is None
    assert s.qdrant_api_key is None
    assert s.documents_api_enabled is None
    assert s.rag_api_enabled is None
    assert s.qdrant_mode == "local"


def test_min_score_falls_back_to_untuned_for_unmeasured_models() -> None:
    s = make_settings(embedding_provider="openai", openai_api_key="sk-x")
    assert s.resolved_retrieval_min_score == 0.3


@pytest.mark.parametrize("value", [0.0, -1.0, 0.9])
def test_explicit_min_score_overrides_tuned_default(value: float) -> None:
    assert make_settings(retrieval_min_score=value).resolved_retrieval_min_score == value


def test_blank_min_score_means_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RETRIEVAL_MIN_SCORE", "")
    assert Settings(_env_file=None).resolved_retrieval_min_score == 0.55  # type: ignore[call-arg]
