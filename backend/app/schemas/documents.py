"""Schemas for the document API."""

from pydantic import BaseModel

DOCUMENT_ID_PATTERN = r"^[0-9a-f]{64}$"
SUBJECT_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9 _.-]{0,63}$"


class DocumentResponse(BaseModel):
    document_id: str
    filename: str
    title: str
    subject: str | None
    page_count: int
    chunk_count: int
    embedding_model: str
    ingested_at: str
    failed_pages: list[int]


class DocumentListResponse(BaseModel):
    documents: list[DocumentResponse]


class DocumentErrorResponse(BaseModel):
    error: str
    detail: str
    document_id: str | None = None
