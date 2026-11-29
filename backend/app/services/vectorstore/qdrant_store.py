"""Qdrant-backed chunk store (one concrete backend, no abstract interface).

Collection design
-----------------
* One collection per embedding model: ``{QDRANT_COLLECTION_PREFIX}__{model slug}``.
  Vectors from different models are never mixed; changing the model creates a
  new, empty collection and leaves the old one untouched.
* Single unnamed vector, cosine distance, ``size = embedder.dimension``.
* An existing collection with a different vector size is a configuration
  error. It is never deleted or recreated automatically.
* Point IDs are ``uuid5(NAMESPACE, f"{document_id}:{chunk_index}")``, so
  re-upserting the same document is idempotent and two concurrent uploads of
  the same bytes write the same points instead of duplicates.
* Payload indexes (document_id, subject, chunk_index) are created only in
  server mode; Qdrant's embedded local mode ignores them.

Modes: ``QDRANT_URL`` (server), ``QDRANT_PATH`` (embedded on-disk, one process
only: a second process cannot open the same folder), or ``:memory:`` (tests).
"""

import asyncio
import logging
import re
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qm
from qdrant_client.http.exceptions import UnexpectedResponse

from app.core.config import Settings
from app.core.errors import ProviderError

logger = logging.getLogger(__name__)

POINT_NAMESPACE = uuid.UUID("5f1c3c1e-2b0a-4d8e-9a57-6e0c1f7d2a10")
MAX_LISTED_DOCUMENTS = 1000
_T = TypeVar("_T")


class VectorStoreError(ProviderError):
    """Base class for vector-store errors."""


class VectorStoreConfigurationError(VectorStoreError):
    """Collection or storage configuration is unusable (e.g. vector size mismatch)."""


class VectorStoreUnavailableError(VectorStoreError):
    """Qdrant could not be reached or failed while processing the request."""


class VectorStoreResponseError(VectorStoreError):
    """Qdrant returned an unexpected error response."""


@dataclass(frozen=True)
class SearchHit:
    score: float
    payload: dict[str, Any]


def collection_name_for(prefix: str, model: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "-", model).strip("-").lower() or "model"
    return f"{prefix}__{slug}"


def point_id(document_id: str, chunk_index: int) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, f"{document_id}:{chunk_index}"))


QdrantClientFactory = Callable[[Settings], AsyncQdrantClient]


def create_qdrant_client(settings: Settings) -> AsyncQdrantClient:
    timeout = int(settings.qdrant_timeout_seconds)
    if settings.qdrant_mode == "server":
        api_key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
        return AsyncQdrantClient(url=str(settings.qdrant_url), api_key=api_key, timeout=timeout)
    if settings.qdrant_mode == "memory":
        return AsyncQdrantClient(location=":memory:")
    path = settings.resolved_qdrant_path
    assert path is not None
    path.mkdir(parents=True, exist_ok=True)
    try:
        return AsyncQdrantClient(path=str(path))
    except RuntimeError as exc:
        raise VectorStoreConfigurationError(
            "Qdrant local storage is already in use by another process. Local mode "
            "supports a single process; use QDRANT_URL for multiple workers.",
            provider="qdrant",
            debug_detail=type(exc).__name__,
        ) from exc


def _document_filter(document_id: str) -> qm.Filter:
    return qm.Filter(
        must=[qm.FieldCondition(key="document_id", match=qm.MatchValue(value=document_id))]
    )


class QdrantStore:
    def __init__(
        self, client: AsyncQdrantClient, *, collection: str, dimension: int, server_mode: bool
    ) -> None:
        self._client = client
        self.collection = collection
        self.dimension = dimension
        self._server_mode = server_mode
        self._ready = False
        self._lock = asyncio.Lock()

    @classmethod
    def from_settings(
        cls, client: AsyncQdrantClient, settings: Settings, *, model: str, dimension: int
    ) -> "QdrantStore":
        return cls(
            client,
            collection=collection_name_for(settings.qdrant_collection_prefix, model),
            dimension=dimension,
            server_mode=settings.qdrant_mode == "server",
        )

    # ------------------------------------------------------------- plumbing

    async def _call(self, op: str, fn: Callable[[], Awaitable[_T]]) -> _T:
        try:
            return await fn()
        except VectorStoreError:
            raise
        except UnexpectedResponse as exc:
            raise VectorStoreResponseError(
                "The vector store returned an error.",
                provider="qdrant",
                debug_detail=f"{op}: status={exc.status_code}",
            ) from exc
        except Exception as exc:  # noqa: BLE001 - connection, timeout, local-mode errors
            raise VectorStoreUnavailableError(
                "The vector store is currently unavailable.",
                provider="qdrant",
                debug_detail=f"{op}: {type(exc).__name__}",
            ) from exc

    async def ensure_collection(self) -> None:
        """Create the collection if missing; fail on a vector-size mismatch."""
        if self._ready:
            return
        async with self._lock:
            if self._ready:
                return
            exists = await self._call(
                "collection_exists", lambda: self._client.collection_exists(self.collection)
            )
            if exists:
                info = await self._call(
                    "get_collection", lambda: self._client.get_collection(self.collection)
                )
                size = getattr(info.config.params.vectors, "size", None)
                if size != self.dimension:
                    raise VectorStoreConfigurationError(
                        "The vector collection was created for a different embedding size. "
                        "It is never deleted automatically; change QDRANT_COLLECTION_PREFIX "
                        "or remove the collection manually.",
                        provider="qdrant",
                        debug_detail=f"collection={self.collection} existing={size} "
                        f"expected={self.dimension}",
                    )
            else:
                await self._call(
                    "create_collection",
                    lambda: self._client.create_collection(
                        self.collection,
                        vectors_config=qm.VectorParams(
                            size=self.dimension, distance=qm.Distance.COSINE
                        ),
                    ),
                )
                logger.info("vector_collection_created", extra={"collection": self.collection})
            if self._server_mode:
                for field, schema in (
                    ("document_id", qm.PayloadSchemaType.KEYWORD),
                    ("subject", qm.PayloadSchemaType.KEYWORD),
                    ("chunk_index", qm.PayloadSchemaType.INTEGER),
                ):
                    await self._call(
                        "create_payload_index",
                        lambda f=field, s=schema: self._client.create_payload_index(
                            self.collection, field_name=f, field_schema=s
                        ),
                    )
            self._ready = True

    # ------------------------------------------------------------ operations

    async def ping(self) -> bool:
        try:
            await self._client.get_collections()
        except Exception:  # noqa: BLE001
            return False
        return True

    async def upsert(
        self, document_id: str, vectors: list[list[float]], payloads: list[dict[str, Any]]
    ) -> None:
        await self.ensure_collection()
        points = [
            qm.PointStruct(id=point_id(document_id, p["chunk_index"]), vector=v, payload=p)
            for v, p in zip(vectors, payloads, strict=True)
        ]
        await self._call(
            "upsert", lambda: self._client.upsert(self.collection, points=points, wait=True)
        )

    async def count_document(self, document_id: str) -> int:
        await self.ensure_collection()
        result = await self._call(
            "count",
            lambda: self._client.count(
                self.collection, count_filter=_document_filter(document_id), exact=True
            ),
        )
        return result.count

    async def delete_document(self, document_id: str) -> int:
        """Delete every point of a document; return how many existed."""
        existing = await self.count_document(document_id)
        if existing:
            await self._call(
                "delete",
                lambda: self._client.delete(
                    self.collection,
                    points_selector=qm.FilterSelector(filter=_document_filter(document_id)),
                    wait=True,
                ),
            )
        return existing

    async def get_document(self, document_id: str) -> dict[str, Any] | None:
        """Payload of the document's first chunk, or None if not indexed."""
        await self.ensure_collection()
        flt = qm.Filter(
            must=[
                qm.FieldCondition(key="document_id", match=qm.MatchValue(value=document_id)),
                qm.FieldCondition(key="chunk_index", match=qm.MatchValue(value=0)),
            ]
        )
        points, _ = await self._call(
            "scroll",
            lambda: self._client.scroll(
                self.collection, scroll_filter=flt, limit=1, with_payload=True, with_vectors=False
            ),
        )
        return dict(points[0].payload or {}) if points else None

    async def list_documents(self) -> list[dict[str, Any]]:
        """First-chunk payloads of up to MAX_LISTED_DOCUMENTS documents."""
        await self.ensure_collection()
        flt = qm.Filter(
            must=[qm.FieldCondition(key="chunk_index", match=qm.MatchValue(value=0))]
        )
        out: list[dict[str, Any]] = []
        offset = None
        while len(out) < MAX_LISTED_DOCUMENTS:
            points, offset = await self._call(
                "scroll",
                lambda o=offset: self._client.scroll(
                    self.collection,
                    scroll_filter=flt,
                    limit=min(256, MAX_LISTED_DOCUMENTS - len(out)),
                    offset=o,
                    with_payload=True,
                    with_vectors=False,
                ),
            )
            out.extend(dict(p.payload or {}) for p in points)
            if offset is None:
                break
        return out

    async def search(
        self,
        vector: list[float],
        *,
        limit: int,
        score_threshold: float | None = None,
        subject: str | None = None,
        document_ids: list[str] | None = None,
    ) -> list[SearchHit]:
        await self.ensure_collection()
        must: list[qm.Condition] = []
        if subject is not None:
            must.append(qm.FieldCondition(key="subject", match=qm.MatchValue(value=subject)))
        if document_ids:
            must.append(qm.FieldCondition(key="document_id", match=qm.MatchAny(any=document_ids)))
        result = await self._call(
            "query_points",
            lambda: self._client.query_points(
                self.collection,
                query=vector,
                limit=limit,
                query_filter=qm.Filter(must=must) if must else None,
                score_threshold=score_threshold,
                with_payload=True,
                with_vectors=False,
            ),
        )
        return [SearchHit(score=float(p.score), payload=dict(p.payload or {})) for p in result.points]

    async def aclose(self) -> None:
        await self._client.close()
