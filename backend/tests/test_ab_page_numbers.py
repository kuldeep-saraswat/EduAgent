"""Offline tests for the page-number A/B experiment (no model, no network)."""

import json
from datetime import UTC, datetime

import pytest

from app.services.llm import ChatMessage
from app.services.rag.answer import GroundedAnswer
from app.services.rag.prompts import SYSTEM_PROMPT, build_messages
from app.services.rag.retrieval import RetrievedChunk
from eval import ab_page_numbers as ab
from eval.common import Question


def _chunk(text: str, page: int, title: str = "Mechanics: Study Notes") -> RetrievedChunk:
    return RetrievedChunk(text=text, score=0.8, document_id="d", filename="f.pdf", title=title,
                          subject=None, page_number=page, chunk_index=page - 1,
                          char_start=0, char_end=len(text))


CHUNKS = [
    _chunk("Newton's second law: F = ma. See page 9 of the textbook.", 2),
    _chunk("Gravitation: F = Gm1m2/r^2.", 4),
    _chunk("Work and power, page 3 summary: P = W/t.", 3, title="Notes (Class 11), page set"),
]
QUESTION = "State Newton's second law of motion."


def test_variant_b_removes_only_tag_and_label_pages() -> None:
    variants = ab.build_variants(QUESTION, CHUNKS)
    a_user, b_user = variants["A"][1].content, variants["B"][1].content

    assert variants["A"] == build_messages(QUESTION, CHUNKS)  # A is exactly production
    assert variants["A"][0].content == variants["B"][0].content == SYSTEM_PROMPT
    assert '<source id="1" document="Mechanics: Study Notes" page="2">' in a_user
    assert '<source id="1" document="Mechanics: Study Notes">' in b_user
    assert "[1] (Mechanics: Study Notes, page 2):" in a_user
    assert "[1] (Mechanics: Study Notes):" in b_user
    # A title containing ", page" keeps it; only the trailing page number goes.
    assert "[3] (Notes (Class 11), page set):" in b_user
    # Page-like text inside sources is untouched.
    assert "See page 9 of the textbook." in b_user and "page 3 summary" in b_user
    assert 'page="' not in b_user
    assert variants["removed"] == [' page="2"', ", page 2", ' page="4"', ", page 4",
                                   ' page="3"', ", page 3"]
    assert "You may cite sources [1] to [3]." in b_user and b_user.endswith(QUESTION)


def test_verify_rejects_any_other_difference() -> None:
    variants = ab.build_variants(QUESTION, CHUNKS)
    a, b, removed = variants["A"], variants["B"], variants["removed"]

    tampered_text = [b[0], ChatMessage(role="user", content=b[1].content.replace("F = ma", "F=ma"))]
    with pytest.raises(ab.ExperimentSetupError):
        ab.verify_variants(a, tampered_text, removed, QUESTION, CHUNKS)

    other_system = [ChatMessage(role="system", content="x"), b[1]]
    with pytest.raises(ab.ExperimentSetupError):
        ab.verify_variants(a, other_system, removed, QUESTION, CHUNKS)

    with pytest.raises(ab.ExperimentSetupError):
        ab.verify_variants(a, a, [], QUESTION, CHUNKS)  # nothing removed

    renumbered = [b[0], ChatMessage(role="user", content=b[1].content.replace("[2] (", "[9] ("))]
    with pytest.raises(ab.ExperimentSetupError):
        ab.verify_variants(a, renumbered, removed, QUESTION, CHUNKS)


SOURCES = [ab.SourceRef(1, "mechanics", 2), ab.SourceRef(2, "mechanics", 4),
           ab.SourceRef(3, "mechanics", 1)]
Q = Question(id="m3", question=QUESTION, expected_document="mechanics", expected_pages=[2],
             answerable=True, reference_answer="F = ma")


def test_choice_scored_separately_from_validation() -> None:
    wrong = GroundedAnswer(answerable=True, answer="F = ma [2].", cited_sources=[2])
    right_listed_only = GroundedAnswer(answerable=True, answer="F = ma.", cited_sources=[1])
    mixed = GroundedAnswer(answerable=True, answer="F = ma [1] [2].", cited_sources=[1])

    w = ab.score_choice(wrong, SOURCES, Q)
    assert (w["selected"], w["choice_correct"]) == ([2], False)
    assert w["selected_pages"] == [("mechanics", 4)]

    r = ab.score_choice(right_listed_only, SOURCES, Q)
    assert r["inline"] == [] and r["choice_correct"] is True and r["choice_precise"] is True
    chunks = [_chunk("F = ma", 2), _chunk("x", 4), _chunk("y", 1)]
    assert ab.validation_status(right_listed_only, chunks).startswith("rejected")  # no inline
    assert ab.validation_status(wrong, chunks) == "ok"  # valid format, wrong source

    m = ab.score_choice(mixed, SOURCES, Q)
    assert m["choice_correct"] is True and m["choice_precise"] is False
    assert ab.expected_numbers(SOURCES, Q) == [1]


def test_out_of_range_and_missing_replies() -> None:
    bad = GroundedAnswer(answerable=True, answer="F = ma [7].", cited_sources=[7])
    s = ab.score_choice(bad, SOURCES, Q)
    assert s["out_of_range"] == [7] and s["choice_correct"] is False
    assert ab.score_choice(None, SOURCES, Q)["choice_correct"] is False
    assert ab.validation_status(None, []) == "no_structured_output"


def test_copied_label_detected_in_either_variant() -> None:
    variants = ab.build_variants(QUESTION, CHUNKS)
    b_user = variants["B"][1].content
    assert ab.copies_label("[1] (Mechanics: Study Notes): F = ma", b_user)
    assert not ab.copies_label("F = ma [1].", b_user)


def test_report_is_new_and_never_overwritten(tmp_path) -> None:
    path = ab.report_path("qwen2.5:3b", datetime(2026, 12, 1, 10, 15, 0, tzinfo=UTC))
    assert path.name == "ab_page_numbers_qwen2.5-3b_20261201T101500Z.json"
    target = tmp_path / path.name
    ab.write_new_report(target, {"x": 1})
    assert json.loads(target.read_text(encoding="utf-8")) == {"x": 1}
    with pytest.raises(FileExistsError):
        ab.write_new_report(target, {"x": 2})
    assert json.loads(target.read_text(encoding="utf-8")) == {"x": 1}


def test_selects_the_six_questions_from_the_real_dataset() -> None:
    from eval.common import load_questions

    selected = ab.select_questions(load_questions())
    assert [q.id for q in selected] == ["m3", "m6", "c1", "m4", "m5", "c4"]
    with pytest.raises(ab.ExperimentSetupError):
        ab.select_questions([q for q in load_questions() if q.id != "m6"])


def test_refuses_to_run_without_live(monkeypatch) -> None:
    monkeypatch.setattr("sys.argv", ["ab_page_numbers"])
    with pytest.raises(SystemExit) as exc:
        ab.main()
    assert exc.value.code == 2
