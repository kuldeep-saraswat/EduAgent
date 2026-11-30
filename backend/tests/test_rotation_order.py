"""Offline tests for the source-order rotation experiment (no model, no network)."""

import json
from datetime import UTC, datetime

import pytest

from app.services.llm import ChatMessage
from app.services.rag.prompts import build_messages
from app.services.rag.retrieval import RetrievedChunk
from eval import rotation_order as ro
from eval.ab_page_numbers import ExperimentSetupError, SourceRef, expected_numbers, write_new_report
from eval.common import Question


def _chunk(text: str, page: int, doc: str = "d") -> RetrievedChunk:
    return RetrievedChunk(text=text, score=0.8, document_id=doc, filename="f.pdf",
                          title="Notes", subject=None, page_number=page, chunk_index=page - 1,
                          char_start=0, char_end=len(text))


CHUNKS = [_chunk("Correct: F = ma.", 2), _chunk("Distractor: gravitation.", 4),
          _chunk("Other: kinematics.", 1), _chunk("More: work.", 3), _chunk("Last: Kirchhoff.", 5)]
QUESTION = "State Newton's second law of motion."


def test_move_keeps_relative_order_of_the_rest() -> None:
    assert ro.move([0, 1, 2, 3, 4], 0, 3) == [1, 2, 0, 3, 4]
    assert ro.move([0, 1, 2, 3, 4], 2, 1) == [2, 0, 1, 3, 4]
    assert ro.move([0, 1, 2], 2, 3) == [0, 1, 2]


def test_target_orders_for_the_three_targets() -> None:
    # m6: correct [2], previously chose [3]
    m6 = ro.target_orders(5, correct_n=2, wrong_n=3)
    assert m6["move_correct_to_wrong_number"] == [0, 2, 1, 3, 4]  # correct now at [3]
    assert m6["move_wrong_to_first"] == [2, 0, 1, 3, 4]           # distractor now at [1]
    # c1: correct [1], previously chose [3], only 3 sources
    c1 = ro.target_orders(3, correct_n=1, wrong_n=3)
    assert c1["move_correct_to_wrong_number"] == [1, 2, 0]
    assert c1["move_wrong_to_first"] == [2, 0, 1]
    # m3: correct [1], previously chose [2]; "to first" would equal the swap, so the
    # second order moves the wrong source to the LAST position instead.
    m3 = ro.target_orders(5, correct_n=1, wrong_n=2)
    assert m3 == {"move_correct_to_wrong_number": [1, 0, 2, 3, 4],   # orig 2,1,3,4,5
                  "move_wrong_to_last": [0, 2, 3, 4, 1]}             # orig 1,3,4,5,2
    assert len({tuple(o) for o in m3.values()}) == 2
    for orders in (m6, c1):
        assert set(orders) == {"move_correct_to_wrong_number", "move_wrong_to_first"}
    assert ro.control_orders(4) == {"original": [0, 1, 2, 3], "reversed": [3, 2, 1, 0]}


def test_reordered_prompt_renumbers_and_keeps_content() -> None:
    order = [1, 0, 2, 3, 4]
    original = build_messages(QUESTION, CHUNKS)
    reordered = build_messages(QUESTION, ro.reorder(CHUNKS, order))
    ro.verify_reordered(original, reordered, order)  # does not raise

    user = reordered[1].content
    assert '<source id="1" document="Notes" page="4">\n[1] (Notes, page 4):\nDistractor' in user
    assert '<source id="2" document="Notes" page="2">\n[2] (Notes, page 2):\nCorrect' in user
    assert "You may cite sources [1] to [5]." in user and user.endswith(QUESTION)


def test_verify_rejects_content_or_other_changes() -> None:
    order = [1, 0, 2, 3, 4]
    original = build_messages(QUESTION, CHUNKS)
    reordered = build_messages(QUESTION, ro.reorder(CHUNKS, order))

    edited = [reordered[0], ChatMessage(role="user",
                                        content=reordered[1].content.replace("F = ma", "F=ma"))]
    with pytest.raises(ExperimentSetupError):
        ro.verify_reordered(original, edited, order)
    with pytest.raises(ExperimentSetupError):  # claimed order does not match the prompt
        ro.verify_reordered(original, reordered, [0, 1, 2, 3, 4])
    with pytest.raises(ExperimentSetupError):
        ro.verify_reordered(original, [ChatMessage(role="system", content="x"), reordered[1]],
                            order)
    other_question = build_messages("Another question?", ro.reorder(CHUNKS, order))
    with pytest.raises(ExperimentSetupError):
        ro.verify_reordered(original, other_question, order)
    with pytest.raises(ExperimentSetupError):
        ro.reorder(CHUNKS, [0, 0, 1, 2, 3])


def test_expected_source_mapping_follows_the_new_order() -> None:
    q = Question(id="m3", question=QUESTION, expected_document="mechanics", expected_pages=[2],
                 answerable=True, reference_answer="F = ma")
    sources = [SourceRef(1, "mechanics", 2), SourceRef(2, "mechanics", 4),
               SourceRef(3, "mechanics", 1)]
    order = [1, 2, 0]
    new = [SourceRef(k, sources[i].document, sources[i].page) for k, i in enumerate(order, 1)]
    assert expected_numbers(sources, q) == [1]
    assert expected_numbers(new, q) == [3]


def test_classification_of_target_choices() -> None:
    order = [1, 0, 2, 3, 4]  # new [1] = original 2 (distractor), new [2] = original 1 (correct)
    # Same number as before ([2]) now holds the correct source.
    assert ro.classify_target([2], order, correct_n=1, wrong_n=2) == \
        "correct_content+same_number_as_before"
    # Follows the distractor's content to its new position [1].
    assert ro.classify_target([1], order, correct_n=1, wrong_n=2) == "follows_distractor_content"
    assert ro.classify_target([3], order, correct_n=1, wrong_n=2) == "other_source"
    # m3 second order: distractor (orig 2) moved to [5]; correct (orig 1) stays at [1].
    last = [0, 2, 3, 4, 1]
    assert ro.classify_target([5], last, 1, 2) == "follows_distractor_content"
    assert ro.classify_target([2], last, 1, 2) == "same_number_as_before"  # now orig 3
    assert ro.classify_target([1], last, 1, 2) == "correct_content"
    assert ro.classify_target([], order, 1, 2) == "multiple_or_none"
    assert ro.classify_target([9], order, 1, 2) == "out_of_range"


def test_previous_wrong_numbers_from_completed_ab_report() -> None:
    report = json.loads(ro.AB_REPORT.read_text(encoding="utf-8"))
    assert ro.previous_wrong_numbers(report) == {"m3": 2, "m6": 3, "c1": 3}
    report["summary"]["m3"]["B_selected"] = [1]
    with pytest.raises(ExperimentSetupError):
        ro.previous_wrong_numbers(report)


def test_report_name_is_new_and_create_only(tmp_path) -> None:
    path = ro.report_path("qwen2.5:3b", datetime(2026, 12, 1, 9, 0, 0, tzinfo=UTC))
    assert path.name == "rotation_order_qwen2.5-3b_20261201T090000Z.json"
    target = tmp_path / path.name
    write_new_report(target, {"a": 1})
    with pytest.raises(FileExistsError):
        write_new_report(target, {"a": 2})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 1}


def test_refuses_to_run_without_live(monkeypatch) -> None:
    monkeypatch.setattr("sys.argv", ["rotation_order"])
    with pytest.raises(SystemExit) as exc:
        ro.main()
    assert exc.value.code == 2
