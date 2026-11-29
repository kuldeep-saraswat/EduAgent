"""Stage 6: retrieval and POST /api/v1/rag/search."""

import hashlib
import json

import pytest

from tests.conftest import STRONG_KEY, make_settings
from tests.fakes import FakeEmbeddingProvider
from tests.pdf_factory import text_pdf

SEARCH = "/api/v1/rag/search"
PHYSICS = text_pdf([
    "Newton's second law states that force equals mass times acceleration.",
    "Ohm's law: voltage equals current times resistance in a conductor.",
])
CHEMISTRY = text_pdf([
    "An acid donates protons while a base accepts protons in solution.",
    "Covalent bonds form when atoms share electron pairs.",
])
PHYS_ID = hashlib.sha256(PHYSICS).hexdigest()
CHEM_ID = hashlib.sha256(CHEMISTRY).hexdigest()


@pytest.fixture
def client(client_factory):
    c = client_factory(make_settings(retrieval_min_score=0.1))
    for data, name, subject in ((PHYSICS, "physics.pdf", "physics"),
                                (CHEMISTRY, "chem.pdf", "chemistry")):
        r = c.post("/api/v1/documents", files={"file": (name, data, "application/pdf")},
                   data={"subject": subject})
        assert r.status_code == 201, r.text
    return c


def test_search_returns_best_chunk_with_full_source(client) -> None:
    response = client.post(SEARCH, json={"query": "force mass acceleration Newton"})

    assert response.status_code == 200
    body = response.json()
    top = body["results"][0]
    assert "force equals mass" in top["text"]
    assert top["source"] == {
        "document_id": PHYS_ID,
        "filename": "physics.pdf",
        "title": "physics.pdf",
        "subject": "physics",
        "page_number": 1,
        "chunk_index": 0,
    }
    assert body["min_score"] == 0.1
    scores = [r["score"] for r in body["results"]]
    assert scores == sorted(scores, reverse=True)
    assert all(s >= 0.1 for s in scores)


def test_page_numbers_point_at_the_right_page(client) -> None:
    top = client.post(SEARCH, json={"query": "voltage current resistance Ohm"}).json()["results"][0]

    assert (top["source"]["filename"], top["source"]["page_number"]) == ("physics.pdf", 2)


def test_subject_filter(client) -> None:
    results = client.post(
        SEARCH, json={"query": "force mass acceleration protons", "subject": "Chemistry"}
    ).json()["results"]

    assert results and {r["source"]["subject"] for r in results} == {"chemistry"}


def test_document_filter(client) -> None:
    results = client.post(
        SEARCH, json={"query": "law protons bonds force", "document_ids": [CHEM_ID]}
    ).json()["results"]

    assert results and {r["source"]["document_id"] for r in results} == {CHEM_ID}


def test_top_k_limits_results(client) -> None:
    body = {"query": "law acid bonds force voltage", "top_k": 1}
    assert len(client.post(SEARCH, json=body).json()["results"]) == 1


def test_score_threshold_drops_irrelevant_results(client_factory) -> None:
    c = client_factory(make_settings(retrieval_min_score=0.95))
    c.post("/api/v1/documents", files={"file": ("p.pdf", PHYSICS, "application/pdf")})

    assert c.post(SEARCH, json={"query": "photosynthesis chlorophyll"}).json()["results"] == []


def test_empty_index_returns_no_results(client_factory) -> None:
    assert client_factory().post(SEARCH, json={"query": "anything"}).json()["results"] == []


@pytest.mark.parametrize(
    "body",
    [
        {"query": ""},
        {"query": "   "},
        {"query": "x" * 2001},
        {"query": "q", "top_k": 0},
        {"query": "q", "top_k": 101},
        {"query": "q", "subject": "<bad>"},
        {"query": "q", "document_ids": ["not-a-hash"]},
        {"query": "q", "document_ids": ["a" * 64] * 51},
        {"query": "q", "unexpected": 1},
        {},
    ],
)
def test_invalid_requests_are_422(client_factory, body: dict) -> None:
    response = client_factory().post(SEARCH, json=body)

    assert response.status_code == 422
    assert all(set(e) <= {"loc", "msg", "type"} for e in response.json()["detail"])
    assert "x" * 50 not in json.dumps(response.json())


def test_top_k_above_configured_maximum_is_422(client_factory) -> None:
    c = client_factory(make_settings(retrieval_max_top_k=5, retrieval_top_k=3))

    response = c.post(SEARCH, json={"query": "q", "top_k": 6})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "top_k"]


def test_default_top_k_from_settings(client_factory) -> None:
    c = client_factory(make_settings(retrieval_top_k=1, retrieval_min_score=-1.0))
    c.post("/api/v1/documents", files={"file": ("p.pdf", PHYSICS, "application/pdf")})

    assert len(c.post(SEARCH, json={"query": "law"}).json()["results"]) == 1


def test_rag_disabled_is_404(client_factory) -> None:
    c = client_factory(make_settings(rag_api_enabled=False))
    assert c.post(SEARCH, json={"query": "q"}).json() == {"detail": "Not Found"}


def test_production_requires_key(client_factory) -> None:
    c = client_factory(make_settings(app_env="production", rag_api_enabled=True,
                                     api_access_key=STRONG_KEY))

    assert c.post(SEARCH, json={"query": "q"}).status_code == 401
    assert c.post(SEARCH, json={"query": "q"}, headers={"X-API-Key": STRONG_KEY}).status_code == 200


def test_embedding_failure_maps_to_503(client_factory) -> None:
    from app.services.embeddings import EmbeddingUnavailableError

    embedder = FakeEmbeddingProvider()
    c = client_factory(embedder=embedder)
    embedder.fail_with = EmbeddingUnavailableError("down", provider="fake")

    assert c.post(SEARCH, json={"query": "q"}).status_code == 503


def test_queries_are_not_logged(client_factory, capsys) -> None:
    # Client built inside the test: the app's log handler binds stdout at startup.
    c = client_factory()
    c.post(SEARCH, json={"query": "SECRETQUERYWORD force"})

    logs = capsys.readouterr().out
    assert "retrieval_completed" in logs
    assert "SECRETQUERYWORD" not in logs
