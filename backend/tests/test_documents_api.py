"""Stage 5: ingestion pipeline and /api/v1/documents (real app, :memory: Qdrant)."""

import asyncio
import hashlib
import json
import logging
from unittest.mock import AsyncMock

import pytest

from app.services.documents.chunker import TextChunker
from app.services.documents.errors import DuplicateDocumentError
from app.services.documents.ingestion import IngestionService
from app.services.documents.pdf_extractor import PdfExtractor
from app.services.embeddings import EmbeddingUnavailableError
from app.services.vectorstore import QdrantStore, VectorStoreUnavailableError
from tests.conftest import STRONG_KEY, make_settings
from tests.fakes import FakeEmbeddingProvider
from tests.pdf_factory import encrypted_pdf, image_only_pdf, text_pdf

URL = "/api/v1/documents"
PAGES = [
    "Kinematics. Velocity is the rate of change of displacement with time. " * 20,
    "",
    "Thermodynamics. The first law states that energy is conserved in every process. " * 20,
]
PDF = text_pdf(PAGES, title="Physics Notes")
DOC_ID = hashlib.sha256(PDF).hexdigest()


def upload(client, data: bytes = PDF, name: str = "notes.pdf", ctype: str = "application/pdf",
           **form):
    return client.post(URL, files={"file": (name, data, ctype)}, data=form)


# --------------------------------------------------------------------------- #
# Happy path
# --------------------------------------------------------------------------- #


def test_upload_list_delete_round_trip(client_factory) -> None:
    embedder = FakeEmbeddingProvider()
    client = client_factory(embedder=embedder)

    response = upload(client, subject="Physics", title="  My   notes ")

    assert response.status_code == 201
    body = response.json()
    assert body["document_id"] == DOC_ID
    assert body["filename"] == "notes.pdf"
    assert body["title"] == "My notes"
    assert body["subject"] == "physics"
    assert body["page_count"] == 3
    assert body["chunk_count"] >= 2
    assert body["embedding_model"] == "fake-embedding-v1"
    assert body["failed_pages"] == []
    assert sum(embedder.document_calls) == body["chunk_count"]

    listed = client.get(URL).json()["documents"]
    assert [d["document_id"] for d in listed] == [DOC_ID]
    assert listed[0]["chunk_count"] == body["chunk_count"]

    assert client.delete(f"{URL}/{DOC_ID}").status_code == 204
    assert client.get(URL).json() == {"documents": []}
    assert client.delete(f"{URL}/{DOC_ID}").status_code == 404


def test_title_defaults_to_pdf_metadata_then_filename(client_factory) -> None:
    client = client_factory()

    assert upload(client).json()["title"] == "Physics Notes"
    assert upload(client, text_pdf(["Untitled content about optics. " * 5]),
                  name="optics.pdf").json()["title"] == "optics.pdf"


async def test_chunk_payloads_are_page_accurate() -> None:
    store = QdrantStore(__import__("qdrant_client").AsyncQdrantClient(location=":memory:"),
                        collection="c", dimension=64, server_mode=False)
    service = IngestionService(
        extractor=PdfExtractor(max_pages=10, max_chars=100_000, timeout_seconds=30),
        chunker=TextChunker(chunk_size=300, chunk_overlap=50),
        embedder=FakeEmbeddingProvider(),
        store=store,
    )
    record = await service.ingest(filename="n.pdf", content_type=None, data=PDF)

    points, _ = await store._client.scroll("c", limit=1000, with_payload=True)
    payloads = sorted((p.payload for p in points), key=lambda p: p["chunk_index"])
    assert [p["chunk_index"] for p in payloads] == list(range(record.chunk_count))
    assert {p["page_number"] for p in payloads} == {1, 3}  # blank page 2 has no chunks
    for p in payloads:
        # Page 1 is about displacement, page 3 about energy: no chunk mixes them.
        assert ("energy" in p["text"]) == (p["page_number"] == 3)
        assert ("displacement" in p["text"]) == (p["page_number"] == 1)
        assert p["char_end"] - p["char_start"] == len(p["text"])
        assert p["document_id"] == DOC_ID and p["embedding_model"] == "fake-embedding-v1"
    await store.aclose()


# --------------------------------------------------------------------------- #
# Rejections
# --------------------------------------------------------------------------- #


def test_duplicate_returns_409_with_existing_id_and_no_new_embeddings(client_factory) -> None:
    embedder = FakeEmbeddingProvider()
    client = client_factory(embedder=embedder)
    upload(client)
    calls_before = list(embedder.document_calls)

    response = upload(client, name="renamed.pdf")

    assert response.status_code == 409
    assert response.json() == {
        "error": "duplicate_document",
        "detail": "This document has already been uploaded.",
        "document_id": DOC_ID,
    }
    assert embedder.document_calls == calls_before


async def test_concurrent_duplicate_in_same_process_is_rejected() -> None:
    gate = asyncio.Event()

    class SlowEmbedder(FakeEmbeddingProvider):
        async def embed_documents(self, texts):
            await gate.wait()
            return await super().embed_documents(texts)

    store = QdrantStore(__import__("qdrant_client").AsyncQdrantClient(location=":memory:"),
                        collection="c", dimension=64, server_mode=False)
    embedder = SlowEmbedder()
    service = IngestionService(
        extractor=PdfExtractor(max_pages=10, max_chars=100_000, timeout_seconds=30),
        chunker=TextChunker(chunk_size=1000, chunk_overlap=150), embedder=embedder, store=store,
    )
    first = asyncio.create_task(service.ingest(filename="a.pdf", content_type=None, data=PDF))
    await asyncio.sleep(0.2)

    with pytest.raises(DuplicateDocumentError):
        await service.ingest(filename="b.pdf", content_type=None, data=PDF)

    gate.set()
    await first
    assert len(embedder.document_calls) == 1
    await store.aclose()


@pytest.mark.parametrize(
    ("data", "name", "ctype", "status", "code"),
    [
        (PDF, "notes.txt", "application/pdf", 415, "unsupported_file_type"),
        (PDF, "notes.pdf", "image/png", 415, "unsupported_file_type"),
        (b"\x89PNG\r\n\x1a\n" + b"0" * 100, "photo.pdf", "application/pdf", 415,
         "unsupported_file_type"),
        (b"", "empty.pdf", "application/pdf", 422, "empty_file"),
        (PDF[:200], "cut.pdf", "application/pdf", 422, "malformed_pdf"),
        (encrypted_pdf(PDF, user_password="pw"), "lock.pdf", "application/pdf", 422,
         "encrypted_pdf"),
        (image_only_pdf(), "scan.pdf", "application/pdf", 422, "no_extractable_text"),
    ],
)
def test_bad_uploads(client_factory, data, name, ctype, status, code) -> None:
    embedder = FakeEmbeddingProvider()
    client = client_factory(embedder=embedder)

    response = upload(client, data, name, ctype)

    assert response.status_code == status
    assert response.json()["error"] == code
    assert embedder.document_calls == []
    assert client.get(URL).json() == {"documents": []}


def test_too_many_pages(client_factory) -> None:
    client = client_factory(make_settings(max_pdf_pages=2))
    response = upload(client)
    assert (response.status_code, response.json()["error"]) == (422, "too_many_pages")


def test_oversized_chunked_upload_is_413_end_to_end(client_factory) -> None:
    # TestClient buffers the body; the streaming abort itself is tested at ASGI level below.
    client = client_factory(make_settings(max_upload_mb=1))
    big = b"%PDF-1.4\n" + b"0" * (2 * 1024 * 1024)

    def chunks():
        for i in range(0, len(big), 64 * 1024):
            yield big[i : i + 64 * 1024]

    boundary = "XBOUNDARYX"
    head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
            f"filename=\"big.pdf\"\r\nContent-Type: application/pdf\r\n\r\n").encode()
    tail = f"\r\n--{boundary}--\r\n".encode()

    def body():
        yield head
        yield from chunks()
        yield tail

    response = client.post(URL, content=body(),
                           headers={"content-type": f"multipart/form-data; boundary={boundary}"})

    assert response.status_code == 413
    assert "1 MB" in response.json()["detail"]


def test_declared_oversize_rejected_before_reading(client_factory) -> None:
    client = client_factory(make_settings(max_upload_mb=1))
    big = b"%PDF-1.4\n" + b"0" * (2 * 1024 * 1024)

    response = upload(client, big, "big.pdf")

    assert response.status_code == 413
    assert response.json()["error"] == "file_too_large"


def test_file_just_over_limit_rejected_by_route(client_factory) -> None:
    client = client_factory(make_settings(max_upload_mb=1))
    data = b"%PDF-1.4\n" + b"0" * (1024 * 1024)  # > 1 MB but within multipart overhead

    response = upload(client, data, "edge.pdf")

    assert (response.status_code, response.json()["error"]) == (413, "file_too_large")


@pytest.mark.parametrize("subject", ["", "a" * 65, "phys/../x", "<script>"])
def test_invalid_subject_is_422_without_echo(client_factory, subject: str) -> None:
    client = client_factory()
    response = upload(client, subject=subject)

    if subject == "":
        assert response.status_code == 201  # empty form field = not provided
        return
    assert response.status_code == 422
    assert subject not in response.text


def test_missing_file_is_422(client_factory) -> None:
    assert client_factory().post(URL, data={"subject": "x"}).status_code == 422


@pytest.mark.parametrize("bad", ["abc", "G" * 64, "a" * 63])
def test_delete_validates_document_id(client_factory, bad: str) -> None:
    assert client_factory().delete(f"{URL}/{bad}").status_code == 422


def test_busy_extractor_returns_503_with_retry_after(client_factory) -> None:
    from app.services.documents.errors import ExtractionBusyError

    client = client_factory()
    client.app.state.ingestion._extractor.extract_async = AsyncMock(
        side_effect=ExtractionBusyError("The server is busy processing other documents.")
    )

    response = upload(client)

    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"


# --------------------------------------------------------------------------- #
# Failure consistency
# --------------------------------------------------------------------------- #


def test_embedding_failure_writes_nothing(client_factory) -> None:
    embedder = FakeEmbeddingProvider()
    embedder.fail_with = EmbeddingUnavailableError("down", provider="fake")
    client = client_factory(embedder=embedder)

    response = upload(client)

    assert response.status_code == 503
    assert client.get(URL).json() == {"documents": []}


def test_partial_upsert_failure_is_rolled_back(client_factory, monkeypatch) -> None:
    client = client_factory(make_settings(chunk_size=200, chunk_overlap=20))
    store: QdrantStore = client.app.state.vector_store
    real_upsert = store.upsert
    calls = {"n": 0}

    async def flaky(document_id, vectors, payloads):
        calls["n"] += 1
        if calls["n"] == 2:
            raise VectorStoreUnavailableError("down", provider="qdrant")
        await real_upsert(document_id, vectors, payloads)

    monkeypatch.setattr("app.services.documents.ingestion.UPSERT_BATCH", 3)
    store.upsert = flaky

    response = upload(client)

    assert response.status_code == 503
    assert calls["n"] == 2
    store.upsert = real_upsert
    assert client.get(URL).json() == {"documents": []}
    assert upload(client).status_code == 201  # a retry is not treated as a duplicate


# --------------------------------------------------------------------------- #
# Access control and privacy
# --------------------------------------------------------------------------- #


def test_documents_api_disabled_is_plain_404_even_for_large_bodies(client_factory) -> None:
    client = client_factory(make_settings(documents_api_enabled=False, max_upload_mb=1))

    for response in (
        upload(client),
        upload(client, b"%PDF-" + b"0" * (2 * 1024 * 1024)),
        client.get(URL),
    ):
        assert (response.status_code, response.json()) == (404, {"detail": "Not Found"})


def test_production_requires_key(client_factory) -> None:
    settings = make_settings(app_env="production", documents_api_enabled=True,
                             api_access_key=STRONG_KEY)
    client = client_factory(settings)

    assert upload(client).status_code == 401
    assert client.get(URL).status_code == 401
    ok = client.get(URL, headers={"X-API-Key": STRONG_KEY})
    assert ok.status_code == 200


def test_production_error_messages_are_generic(client_factory) -> None:
    settings = make_settings(app_env="production", documents_api_enabled=True,
                             api_access_key=STRONG_KEY)
    embedder = FakeEmbeddingProvider()
    embedder.fail_with = EmbeddingUnavailableError("internal host 10.0.0.5 down", provider="fake")
    client = client_factory(settings, embedder=embedder)

    response = client.post(URL, files={"file": ("n.pdf", PDF, "application/pdf")},
                           headers={"X-API-Key": STRONG_KEY})

    assert response.status_code == 503
    assert "10.0.0.5" not in response.text


def test_logs_never_contain_document_text(client_factory, capsys) -> None:
    client = client_factory(make_settings(log_level="DEBUG"))
    marker = "ZEBRAMARKER"
    pdf = text_pdf([f"{marker} content about refraction of light in glass. " * 10])

    assert upload(client, pdf, "m.pdf").status_code == 201
    assert upload(client, pdf, "m.pdf").status_code == 409

    logs = capsys.readouterr().out
    assert "document_ingested" in logs
    assert marker not in logs
    events = [json.loads(line) for line in logs.splitlines() if line.startswith("{")]
    assert any(e.get("message") == "document_rejected" and e.get("code") == "duplicate_document"
               for e in events)
    assert logging.getLogger().level == logging.DEBUG


# --------------------------------------------------------------------------- #
# Streaming body limit at the ASGI level (TestClient buffers bodies, so the
# middleware is exercised directly here)
# --------------------------------------------------------------------------- #


def _asgi_upload(total_bytes: int, chunk: int = 64 * 1024, content_length: bool = False):
    boundary = "B0UNDARY"
    head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
            f"filename=\"big.pdf\"\r\nContent-Type: application/pdf\r\n\r\n%PDF-1.4\n").encode()
    pieces = [head] + [b"0" * chunk] * (total_bytes // chunk) + [f"\r\n--{boundary}--\r\n".encode()]
    headers = [(b"content-type", f"multipart/form-data; boundary={boundary}".encode())]
    if content_length:
        headers.append((b"content-length", str(sum(map(len, pieces))).encode()))
    scope = {"type": "http", "method": "POST", "path": URL, "raw_path": URL.encode(),
             "query_string": b"", "headers": headers, "scheme": "http", "http_version": "1.1",
             "server": ("test", 80), "client": ("test", 1), "root_path": ""}
    state = {"pulled": 0}

    async def receive():
        i = state["pulled"]
        state["pulled"] += 1
        if i >= len(pieces):
            return {"type": "http.disconnect"}
        return {"type": "http.request", "body": pieces[i], "more_body": i < len(pieces) - 1}

    sent: list[dict] = []

    async def send(message):
        sent.append(message)

    return scope, receive, send, sent, state, len(pieces)


def _bare_app(**overrides):
    from app.main import create_app

    app = create_app(make_settings(**overrides))
    app.state.settings = make_settings(**overrides)  # no lifespan needed for this path
    return app


async def test_streaming_upload_aborted_early_with_413() -> None:
    app = _bare_app(max_upload_mb=1)
    scope, receive, send, sent, state, total = _asgi_upload(20 * 1024 * 1024)

    await app(scope, receive, send)

    assert sent[0]["status"] == 413
    assert b"file_too_large" in sent[1]["body"] or b"maximum upload size" in sent[1]["body"]
    # Stopped after ~1 MB + overhead, not after reading all 20 MB.
    assert state["pulled"] < 25 < total


async def test_declared_length_rejected_without_reading_body() -> None:
    app = _bare_app(max_upload_mb=1)
    scope, receive, send, sent, state, _ = _asgi_upload(5 * 1024 * 1024, content_length=True)

    await app(scope, receive, send)

    assert sent[0]["status"] == 413
    assert state["pulled"] == 0


async def test_middleware_inactive_when_documents_disabled() -> None:
    app = _bare_app(max_upload_mb=1, documents_api_enabled=False)
    scope, receive, send, sent, state, _ = _asgi_upload(3 * 1024 * 1024, content_length=True)

    await app(scope, receive, send)

    assert sent[0]["status"] == 404
