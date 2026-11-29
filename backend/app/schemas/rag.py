"""Schemas for /api/v1/rag."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from app.core.config import ProviderName
from app.schemas.documents import DOCUMENT_ID_PATTERN, SUBJECT_PATTERN

MAX_QUERY_CHARS = 2000
MAX_DOCUMENT_FILTER = 50

DocumentId = Annotated[str, StringConstraints(pattern=DOCUMENT_ID_PATTERN)]


class _Filters(BaseModel):
    # Queries are user content: never echoed in validation errors.
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    top_k: int | None = Field(default=None, ge=1, le=100, description="Defaults to RETRIEVAL_TOP_K; capped by RETRIEVAL_MAX_TOP_K.")
    subject: str | None = Field(default=None, pattern=SUBJECT_PATTERN)
    document_ids: list[DocumentId] | None = Field(default=None, max_length=MAX_DOCUMENT_FILTER)

    @field_validator("subject")
    @classmethod
    def _normalise_subject(cls, value: str | None) -> str | None:
        return value.strip().lower() if value else value


class SearchRequest(_Filters):
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)

    @field_validator("query")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank")
        return value.strip()


class SourceInfo(BaseModel):
    document_id: str
    filename: str
    title: str
    subject: str | None
    page_number: int
    chunk_index: int


class SearchResult(BaseModel):
    text: str
    score: float
    source: SourceInfo


class SearchResponse(BaseModel):
    results: list[SearchResult]
    min_score: float
    retrieval_ms: float


class AskRequest(_Filters):
    question: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    provider: ProviderName | None = None

    @field_validator("question")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()


class Citation(BaseModel):
    n: int = Field(description="Source number as used in the answer's [n] markers.")
    source: SourceInfo
    snippet: str


class AskResponse(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    answer: str
    answerable: bool
    grounded: bool = Field(
        description="True only when the answer cites at least one retrieved source and every "
        "citation maps to a retrieved source. Citations show which sources the answer drew "
        "on; they do not prove that every statement in it is supported."
    )
    citations: list[Citation]
    provider: str | None
    model: str | None
    retrieval_ms: float
    generation_ms: float | None
