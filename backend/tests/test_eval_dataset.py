"""Stage 8: the evaluation dataset stays internally consistent (no model, no LLM)."""

import pytest

from eval.common import load_corpus, load_questions, render_pdf
from eval.eval_answers import overlap


def test_questions_reference_existing_documents_and_pages() -> None:
    docs = {d.name: d for d in load_corpus()}
    questions = load_questions()

    assert len(docs) == 3
    assert len({q.id for q in questions}) == len(questions) == 26
    for q in questions:
        if q.answerable:
            assert q.expected_document in docs, q.id
            assert q.expected_pages, q.id
            assert all(1 <= p <= len(docs[q.expected_document].pages) for p in q.expected_pages)
            assert q.reference_answer
        else:
            assert q.expected_document is None and q.expected_pages == []
    assert sum(not q.answerable for q in questions) == 5


def test_corpus_pages_are_non_trivial() -> None:
    for doc in load_corpus():
        assert len(doc.pages) == 4
        assert all(len(page) > 200 for page in doc.pages)


def test_corpus_pdf_round_trips_through_extraction() -> None:
    from app.services.documents.pdf_extractor import PdfExtractor

    doc = load_corpus()[0]
    try:
        data = render_pdf(doc)
    except SystemExit:
        pytest.skip("no Unicode font available on this machine")

    extracted = PdfExtractor(max_pages=10, max_chars=100_000, timeout_seconds=30).extract(data)
    assert extracted.page_count == len(doc.pages)


def test_overlap_metric() -> None:
    assert overlap("V = IR always", "V = IR") == 1.0
    assert overlap("nothing shared", "V = IR") == 0.0


async def test_recording_transport_keeps_last_reply() -> None:
    import json

    import httpx

    from eval.eval_answers import RecordingTransport

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": '{"answerable": false}'},
                                         "done_reason": "stop", "eval_count": 7})

    transport = RecordingTransport(httpx.MockTransport(handler))
    async with httpx.AsyncClient(transport=transport, base_url="http://x") as client:
        response = await client.post("/api/chat", json={})
    assert json.loads(response.json()["message"]["content"]) == {"answerable": False}
    assert transport.last == {"raw_output": '{"answerable": false}', "done_reason": "stop",
                              "output_tokens": 7}


def test_source_map_records_ordered_citation_numbers_without_text() -> None:
    from app.services.rag.retrieval import RetrievedChunk
    from eval.eval_answers import source_map, sources_fields

    def chunk(doc: str, page: int, score: float) -> RetrievedChunk:
        return RetrievedChunk(text="SECRET SOURCE TEXT", score=score, document_id=doc,
                              filename=f"{doc}.pdf", title="T", subject=None,
                              page_number=page, chunk_index=page - 1, char_start=0, char_end=1)

    chunks = [chunk("a" * 64, 4, 0.81234), chunk("b" * 64, 1, 0.7)]
    mapped = source_map(chunks, {"a" * 64: "mechanics"})

    assert mapped == [
        {"n": 1, "document": "mechanics", "filename": "aaaa" * 16 + ".pdf", "page": 4,
         "chunk_index": 3, "score": 0.8123},
        {"n": 2, "document": "b" * 64, "filename": "bbbb" * 16 + ".pdf", "page": 1,
         "chunk_index": 0, "score": 0.7},
    ]
    fields = sources_fields(chunks, {})
    assert fields["sources"] == 2 and fields["top_score"] == 0.8123
    assert "SECRET" not in str(fields)
    assert sources_fields([], {}) == {"sources": 0, "top_score": None, "sources_sent": []}


async def test_recording_retriever_keeps_what_the_answer_service_saw() -> None:
    from unittest.mock import AsyncMock

    from app.services.rag.retrieval import Retriever
    from eval.eval_answers import RecordingRetriever

    retriever = RecordingRetriever(embedder=None, store=None, min_score=0.5)
    sentinel = [object()]
    original = Retriever.search
    Retriever.search = AsyncMock(return_value=sentinel)
    try:
        assert await retriever.search("q", top_k=5) is sentinel
    finally:
        Retriever.search = original
    assert retriever.last is sentinel


def _rchunk(text: str, page: int):
    from app.services.rag.retrieval import RetrievedChunk

    return RetrievedChunk(text=text, score=0.8, document_id="d", filename="f.pdf", title="T",
                          subject=None, page_number=page, chunk_index=page - 1,
                          char_start=0, char_end=len(text))


def test_citation_precise_requires_every_citation_to_be_expected() -> None:
    from eval.eval_answers import citation_precise

    assert citation_precise([("mechanics", 2)], "mechanics", [2])
    assert not citation_precise([("mechanics", 2), ("mechanics", 4)], "mechanics", [2])
    assert not citation_precise([], "mechanics", [2])


def test_support_check_flags_wrong_source_number() -> None:
    from eval.eval_answers import support_check

    chunks = [_rchunk("Joule's law of heating: the heat produced in a resistor is H = I²Rt.", 4),
              _rchunk("Ohm's law states V = IR for a conductor at constant temperature.", 1)]
    answer = "The heat produced in a resistor is given by H = I²Rt [2]."

    wrong = support_check(answer, chunks, [2])
    assert wrong["best_support_source"] == 1 and wrong["cited_best_supported"] is False
    assert support_check(answer, chunks, [1])["cited_best_supported"] is True
    assert "Joule" not in str(wrong)  # no source text in the report
    assert support_check("", chunks, [1])["cited_best_supported"] is None


def test_transport_keeps_first_raw_reply_on_retry() -> None:
    import asyncio

    import httpx

    from eval.eval_answers import RecordingTransport

    replies = iter(['{"first": 1}', '{"second": 2}'])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": next(replies)}})

    async def two_calls() -> RecordingTransport:
        transport = RecordingTransport(httpx.MockTransport(handler))
        async with httpx.AsyncClient(transport=transport, base_url="http://x") as client:
            await client.post("/api/chat", json={})
            assert "first_raw_output" not in transport.recorded()
            await client.post("/api/chat", json={})
        return transport

    transport = asyncio.run(two_calls())
    recorded = transport.recorded()
    assert recorded["raw_output"] == '{"second": 2}'
    assert recorded["first_raw_output"] == '{"first": 1}'
    transport.reset()
    assert transport.recorded() == {}


def test_support_check_zero_overlap_is_unsupported() -> None:
    from eval.eval_answers import support_check

    chunks = [_rchunk("Ohm's law states V = IR.", 1), _rchunk("Newton's law F = ma.", 2)]
    result = support_check("Photosynthesis happens in chloroplasts [1].", chunks, [1])

    assert result["cited_best_supported"] is False
    assert result["best_support_source"] is None
    assert support_check("Photosynthesis happens [1].", chunks, [])["cited_best_supported"] is None
