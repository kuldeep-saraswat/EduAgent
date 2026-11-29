"""Ingestion: validate -> extract -> clean -> chunk -> embed -> upsert.

Consistency rules
-----------------
* Identity is the SHA-256 of the uploaded bytes (``document_id``). An already
  indexed document is rejected with ``DuplicateDocumentError`` (HTTP 409)
  before any extraction or embedding work, so no embedding cost is repeated.
* Concurrent uploads of the same bytes: within one process, an in-flight set
  rejects the second upload with 409 too. Across processes (Qdrant server
  mode with several workers) both may pass the check and both pay for
  embeddings; because point IDs are deterministic, they write the SAME
  points, so the index never contains duplicates. Only the cost is doubled.
* Everything is embedded before anything is written, so an embedding failure
  leaves nothing behind. If an upsert fails part-way, the document's points
  are deleted (compensation) and the original error is raised.
* The raw PDF is only held in memory for the request and then discarded.
"""

import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from app.services.documents.chunker import TextChunker
from app.services.documents.errors import (
    DocumentNotFoundError,
    DuplicateDocumentError,
    NoExtractableTextError,
)
from app.services.documents.pdf_extractor import PdfExtractor
from app.services.documents.text_cleaner import clean_pages
from app.services.documents.validation import validate_pdf
from app.services.embeddings import EmbeddingProvider
from app.services.vectorstore import QdrantStore

logger = logging.getLogger(__name__)

UPSERT_BATCH = 256


@dataclass(frozen=True)
class DocumentRecord:
    document_id: str
    filename: str
    title: str
    subject: str | None
    page_count: int
    chunk_count: int
    embedding_model: str
    ingested_at: str
    failed_pages: list[int] = field(default_factory=list)

    @classmethod
    def from_payload(cls, p: dict[str, Any]) -> "DocumentRecord":
        return cls(
            document_id=p["document_id"],
            filename=p.get("filename", ""),
            title=p.get("title", ""),
            subject=p.get("subject"),
            page_count=int(p.get("page_count", 0)),
            chunk_count=int(p.get("chunk_count", 0)),
            embedding_model=p.get("embedding_model", ""),
            ingested_at=p.get("ingested_at", ""),
            failed_pages=list(p.get("failed_pages", [])),
        )


class IngestionService:
    def __init__(
        self,
        *,
        extractor: PdfExtractor,
        chunker: TextChunker,
        embedder: EmbeddingProvider,
        store: QdrantStore,
    ) -> None:
        self._extractor = extractor
        self._chunker = chunker
        self._embedder = embedder
        self._store = store
        self._in_flight: set[str] = set()

    async def ingest(
        self,
        *,
        filename: str | None,
        content_type: str | None,
        data: bytes,
        subject: str | None = None,
        title: str | None = None,
    ) -> DocumentRecord:
        validated = validate_pdf(filename, content_type, data)
        doc_id = validated.document_id
        if doc_id in self._in_flight or await self._store.count_document(doc_id):
            raise DuplicateDocumentError(doc_id)
        self._in_flight.add(doc_id)
        try:
            return await self._ingest(validated.filename, doc_id, data, subject, title)
        finally:
            self._in_flight.discard(doc_id)

    async def _ingest(
        self, filename: str, doc_id: str, data: bytes, subject: str | None, title: str | None
    ) -> DocumentRecord:
        started = time.perf_counter()
        extracted = await self._extractor.extract_async(data)
        chunks = self._chunker.chunk_pages(clean_pages(extracted.pages))
        if not chunks:
            raise NoExtractableTextError(
                "No usable text remained after cleaning. Scanned or image-only PDFs are "
                "not supported (OCR is not available)."
            )
        extracted_at = time.perf_counter()

        vectors = await self._embedder.embed_documents([c.text for c in chunks])
        embedded_at = time.perf_counter()

        record = DocumentRecord(
            document_id=doc_id,
            filename=filename,
            title=title or extracted.title or filename,
            subject=subject,
            page_count=extracted.page_count,
            chunk_count=len(chunks),
            embedding_model=self._embedder.model_name,
            ingested_at=datetime.now(UTC).isoformat(timespec="seconds"),
            failed_pages=extracted.failed_pages,
        )
        base = {
            "document_id": doc_id,
            "filename": record.filename,
            "title": record.title,
            "subject": subject,
            "page_count": record.page_count,
            "chunk_count": record.chunk_count,
            "embedding_model": record.embedding_model,
            "ingested_at": record.ingested_at,
            "failed_pages": record.failed_pages,
        }
        payloads = [
            base
            | {
                "page_number": c.page_number,
                "chunk_index": c.chunk_index,
                "char_start": c.char_start,
                "char_end": c.char_end,
                "text": c.text,
            }
            for c in chunks
        ]
        try:
            for i in range(0, len(chunks), UPSERT_BATCH):
                await self._store.upsert(
                    doc_id, vectors[i : i + UPSERT_BATCH], payloads[i : i + UPSERT_BATCH]
                )
        except Exception:
            await self._compensate(doc_id)
            raise

        logger.info(
            "document_ingested",
            extra={
                "document_id": doc_id,
                "page_count": record.page_count,
                "chunk_count": record.chunk_count,
                "failed_pages": len(record.failed_pages),
                "extract_ms": round((extracted_at - started) * 1000, 1),
                "embed_ms": round((embedded_at - extracted_at) * 1000, 1),
                "total_ms": round((time.perf_counter() - started) * 1000, 1),
            },
        )
        return record

    async def _compensate(self, doc_id: str) -> None:
        try:
            await self._store.delete_document(doc_id)
        except Exception as exc:  # noqa: BLE001 - original error is re-raised by caller
            logger.error(
                "ingestion_cleanup_failed",
                extra={"document_id": doc_id, "error_type": type(exc).__name__},
            )

    async def list_documents(self) -> list[DocumentRecord]:
        records = [DocumentRecord.from_payload(p) for p in await self._store.list_documents()]
        return sorted(records, key=lambda r: (r.ingested_at, r.document_id), reverse=True)

    async def delete(self, document_id: str) -> None:
        if not await self._store.delete_document(document_id):
            raise DocumentNotFoundError("Document not found.")
        logger.info("document_deleted", extra={"document_id": document_id})
