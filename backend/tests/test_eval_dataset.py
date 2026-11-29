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
