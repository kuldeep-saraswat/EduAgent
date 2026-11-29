"""Stage 4: Qdrant store against a REAL AsyncQdrantClient (:memory: and on-disk)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse

from app.main import create_app
from app.services.vectorstore import (
    QdrantStore,
    VectorStoreConfigurationError,
    VectorStoreResponseError,
    VectorStoreUnavailableError,
    collection_name_for,
    create_qdrant_client,
    point_id,
)
from tests.conftest import make_settings
from tests.fakes import FakeEmbeddingProvider

DIM = 8
DOC_A = "a" * 64
DOC_B = "b" * 64


def vec(*hot: int) -> list[float]:
    v = [0.0] * DIM
    for i in hot:
        v[i] = 1.0
    return v


def payload(doc: str, idx: int, subject: str = "physics", **extra) -> dict:
    return {"document_id": doc, "chunk_index": idx, "subject": subject, "text": f"t{idx}", **extra}


@pytest.fixture(params=["memory", "disk"])
async def store(request, tmp_path):
    client = (
        AsyncQdrantClient(location=":memory:")
        if request.param == "memory"
        else AsyncQdrantClient(path=str(tmp_path / "qdrant"))
    )
    s = QdrantStore(client, collection="test__fake", dimension=DIM, server_mode=False)
    yield s
    await s.aclose()


# --------------------------------------------------------------------------- #
# Naming and ids
# --------------------------------------------------------------------------- #


def test_collection_name_per_model() -> None:
    assert collection_name_for("eduagent_chunks", "BAAI/bge-small-en-v1.5") == (
        "eduagent_chunks__baai-bge-small-en-v1-5"
    )
    assert collection_name_for("p", "text-embedding-3-small") == "p__text-embedding-3-small"


def test_point_ids_are_deterministic_and_distinct() -> None:
    assert point_id(DOC_A, 0) == point_id(DOC_A, 0)
    assert len({point_id(DOC_A, 0), point_id(DOC_A, 1), point_id(DOC_B, 0)}) == 3


# --------------------------------------------------------------------------- #
# Real client behaviour (both modes)
# --------------------------------------------------------------------------- #


async def test_creates_collection_once(store: QdrantStore) -> None:
    await store.ensure_collection()
    await store.ensure_collection()

    info = await store._client.get_collection(store.collection)
    assert info.config.params.vectors.size == DIM


async def test_dimension_mismatch_is_an_error_and_never_deletes(store: QdrantStore) -> None:
    await store.upsert(DOC_A, [vec(0)], [payload(DOC_A, 0)])
    other = QdrantStore(store._client, collection=store.collection, dimension=DIM * 2,
                        server_mode=False)

    with pytest.raises(VectorStoreConfigurationError) as exc:
        await other.ensure_collection()

    assert f"existing={DIM}" in exc.value.debug_detail
    assert await store.count_document(DOC_A) == 1  # data untouched


async def test_upsert_is_idempotent(store: QdrantStore) -> None:
    vectors = [vec(0), vec(1), vec(2)]
    payloads = [payload(DOC_A, i) for i in range(3)]

    await store.upsert(DOC_A, vectors, payloads)
    await store.upsert(DOC_A, vectors, payloads)

    assert await store.count_document(DOC_A) == 3


async def test_search_ranks_filters_and_thresholds(store: QdrantStore) -> None:
    await store.upsert(DOC_A, [vec(0), vec(1)], [payload(DOC_A, 0), payload(DOC_A, 1)])
    await store.upsert(DOC_B, [vec(0, 1)], [payload(DOC_B, 0, subject="chemistry")])

    hits = await store.search(vec(0), limit=5)
    assert hits[0].payload["document_id"] == DOC_A and hits[0].payload["chunk_index"] == 0
    assert hits[0].score == pytest.approx(1.0)

    chem = await store.search(vec(0), limit=5, subject="chemistry")
    assert [h.payload["document_id"] for h in chem] == [DOC_B]

    only_b = await store.search(vec(0), limit=5, document_ids=[DOC_B])
    assert {h.payload["document_id"] for h in only_b} == {DOC_B}

    strict = await store.search(vec(0), limit=5, score_threshold=0.9)
    assert [(h.payload["document_id"], h.payload["chunk_index"]) for h in strict] == [(DOC_A, 0)]

    assert len(await store.search(vec(0), limit=1)) == 1


async def test_get_list_and_delete(store: QdrantStore) -> None:
    await store.upsert(DOC_A, [vec(0), vec(1)], [payload(DOC_A, 0, filename="a.pdf"),
                                                 payload(DOC_A, 1)])
    await store.upsert(DOC_B, [vec(2)], [payload(DOC_B, 0, filename="b.pdf")])

    assert (await store.get_document(DOC_A))["filename"] == "a.pdf"
    assert await store.get_document("c" * 64) is None
    assert sorted(d["filename"] for d in await store.list_documents()) == ["a.pdf", "b.pdf"]

    assert await store.delete_document(DOC_A) == 2
    assert await store.delete_document(DOC_A) == 0
    assert await store.count_document(DOC_A) == 0
    assert [d["document_id"] for d in await store.list_documents()] == [DOC_B]


async def test_list_documents_pages_through_scroll(store: QdrantStore) -> None:
    for i in range(300):
        doc = f"{i:064d}"
        await store.upsert(doc, [vec(i % DIM)], [payload(doc, 0)])

    assert len(await store.list_documents()) == 300


async def test_search_on_empty_collection(store: QdrantStore) -> None:
    assert await store.search(vec(0), limit=5) == []


async def test_ping(store: QdrantStore) -> None:
    assert await store.ping() is True


async def test_disk_mode_persists_across_reopen(tmp_path) -> None:
    path = str(tmp_path / "q")
    first = QdrantStore(AsyncQdrantClient(path=path), collection="c", dimension=DIM,
                        server_mode=False)
    await first.upsert(DOC_A, [vec(0)], [payload(DOC_A, 0)])
    await first.aclose()

    second = QdrantStore(AsyncQdrantClient(path=path), collection="c", dimension=DIM,
                         server_mode=False)
    try:
        assert await second.count_document(DOC_A) == 1
    finally:
        await second.aclose()


# qdrant-client leaks the lock-file handle when the second open fails (library
# behaviour, see ARCHITECTURE.md); the warning is expected in this test only.
@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_local_mode_second_client_is_a_clear_configuration_error(tmp_path) -> None:
    settings = make_settings(qdrant_path=str(tmp_path / "locked"))
    first = create_qdrant_client(settings)
    try:
        with pytest.raises(VectorStoreConfigurationError, match="single process"):
            create_qdrant_client(settings)
    finally:
        import asyncio

        asyncio.run(first.close())


# --------------------------------------------------------------------------- #
# Server mode and error translation (mocked client)
# --------------------------------------------------------------------------- #


def _mock_client(**overrides) -> SimpleNamespace:
    base = {
        "collection_exists": AsyncMock(return_value=False),
        "create_collection": AsyncMock(),
        "create_payload_index": AsyncMock(),
        "get_collections": AsyncMock(),
        "close": AsyncMock(),
    }
    return SimpleNamespace(**(base | overrides))


async def test_server_mode_creates_payload_indexes() -> None:
    client = _mock_client()
    store = QdrantStore(client, collection="c", dimension=DIM, server_mode=True)

    await store.ensure_collection()

    fields = [c.kwargs["field_name"] for c in client.create_payload_index.await_args_list]
    assert fields == ["document_id", "subject", "chunk_index"]


async def test_local_mode_skips_payload_indexes() -> None:
    client = _mock_client()
    await QdrantStore(client, collection="c", dimension=DIM, server_mode=False).ensure_collection()

    client.create_payload_index.assert_not_awaited()


async def test_connection_failure_is_unavailable_and_retried_later() -> None:
    client = _mock_client(collection_exists=AsyncMock(side_effect=ConnectionError("refused")))
    store = QdrantStore(client, collection="c", dimension=DIM, server_mode=True)

    with pytest.raises(VectorStoreUnavailableError) as exc:
        await store.ensure_collection()
    assert exc.value.debug_detail == "collection_exists: ConnectionError"

    client.collection_exists = AsyncMock(return_value=False)
    await store.ensure_collection()  # recovers once Qdrant is back
    client.create_collection.assert_awaited_once()


async def test_unexpected_response_is_response_error() -> None:
    err = UnexpectedResponse(status_code=500, reason_phrase="err", content=b"secret-ish body",
                             headers={})
    client = _mock_client(collection_exists=AsyncMock(side_effect=err))
    store = QdrantStore(client, collection="c", dimension=DIM, server_mode=True)

    with pytest.raises(VectorStoreResponseError) as exc:
        await store.ensure_collection()
    assert "secret-ish" not in exc.value.message + exc.value.debug_detail


async def test_ping_false_when_unreachable() -> None:
    client = _mock_client(get_collections=AsyncMock(side_effect=OSError()))
    assert await QdrantStore(client, collection="c", dimension=DIM, server_mode=True).ping() is False


# --------------------------------------------------------------------------- #
# Application wiring
# --------------------------------------------------------------------------- #


def test_app_creates_collection_and_reports_ready(client_factory) -> None:
    client = client_factory()

    store = client.app.state.vector_store
    assert store.collection == "eduagent_chunks__fake-embedding-v1"
    assert client.get("/health/ready").json() == {
        "status": "ready",
        "checks": {"vector_store": "ok"},
    }
    assert client.get("/health").status_code == 200


def test_readiness_503_when_store_down(client_factory) -> None:
    client = client_factory()
    client.app.state.vector_store.ping = AsyncMock(return_value=False)

    response = client.get("/health/ready")

    assert response.status_code == 503
    assert response.json() == {"status": "not_ready", "checks": {"vector_store": "unavailable"}}


def test_startup_fails_on_dimension_mismatch(tmp_path) -> None:
    from fastapi.testclient import TestClient

    settings = make_settings(qdrant_path=str(tmp_path / "q"))
    with TestClient(create_app(settings, embedding_factory=lambda _s: FakeEmbeddingProvider(8))):
        pass

    embedder = FakeEmbeddingProvider(16)
    app = create_app(settings, embedding_factory=lambda _s: embedder)
    with pytest.raises(VectorStoreConfigurationError), TestClient(app):
        pass
    assert embedder.closed  # resources released on failed startup


def test_startup_tolerates_unreachable_server(monkeypatch) -> None:
    from fastapi.testclient import TestClient

    client = _mock_client(collection_exists=AsyncMock(side_effect=ConnectionError()),
                          get_collections=AsyncMock(side_effect=ConnectionError()))
    app = create_app(
        make_settings(qdrant_url="http://qdrant.invalid:6333"),
        embedding_factory=lambda _s: FakeEmbeddingProvider(),
        qdrant_client_factory=lambda _s: client,
    )
    warnings: list[str] = []
    monkeypatch.setattr("app.main.logger.warning", lambda msg, *a, **k: warnings.append(msg))
    with TestClient(app) as tc:
        assert tc.get("/health/ready").status_code == 503
    assert "vector_store_unavailable_at_startup" in warnings
    client.close.assert_awaited()


def test_shutdown_closes_embedder_and_store(client_factory) -> None:
    embedder = FakeEmbeddingProvider()
    tc = client_factory(embedder=embedder)
    store = tc.app.state.vector_store
    store.aclose = AsyncMock()

    tc.__exit__(None, None, None)

    assert embedder.closed
    store.aclose.assert_awaited_once()
