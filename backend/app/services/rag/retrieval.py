"""Semantic retrieval: embed the query, search Qdrant, return sourced chunks.

``RETRIEVAL_MIN_SCORE`` (cosine similarity) drops weak matches. Unless set
explicitly, a per-model value measured with ``backend/eval`` is used (0.3 for
models not yet measured). It only filters clearly unrelated queries; the
LLM's instruction to refuse uncovered questions handles the rest.
Queries are never logged, only their length.
"""

import logging
import time
from dataclasses import dataclass

from app.core.config import Settings
from app.services.embeddings import EmbeddingProvider
from app.services.vectorstore import QdrantStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    score: float
    document_id: str
    filename: str
    title: str
    subject: str | None
    page_number: int
    chunk_index: int
    char_start: int
    char_end: int


class Retriever:
    def __init__(
        self, *, embedder: EmbeddingProvider, store: QdrantStore, min_score: float
    ) -> None:
        self._embedder = embedder
        self._store = store
        self.min_score = min_score

    @classmethod
    def from_settings(
        cls, settings: Settings, *, embedder: EmbeddingProvider, store: QdrantStore
    ) -> "Retriever":
        return cls(embedder=embedder, store=store, min_score=settings.resolved_retrieval_min_score)

    async def search(
        self,
        query: str,
        *,
        top_k: int,
        subject: str | None = None,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        started = time.perf_counter()
        vector = await self._embedder.embed_query(query)
        hits = await self._store.search(
            vector,
            limit=top_k,
            score_threshold=self.min_score,
            subject=subject,
            document_ids=document_ids,
        )
        results = [
            RetrievedChunk(
                text=h.payload.get("text", ""),
                score=h.score,
                document_id=h.payload["document_id"],
                filename=h.payload.get("filename", ""),
                title=h.payload.get("title", ""),
                subject=h.payload.get("subject"),
                page_number=int(h.payload["page_number"]),
                chunk_index=int(h.payload["chunk_index"]),
                char_start=int(h.payload.get("char_start", 0)),
                char_end=int(h.payload.get("char_end", 0)),
            )
            for h in hits
        ]
        logger.info(
            "retrieval_completed",
            extra={
                "query_chars": len(query),
                "top_k": top_k,
                "results": len(results),
                "top_score": round(results[0].score, 4) if results else None,
                "retrieval_ms": round((time.perf_counter() - started) * 1000, 1),
            },
        )
        return results
