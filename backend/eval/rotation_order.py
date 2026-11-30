"""Evaluation-only source-order rotation experiment for citation selection.

    cd backend
    python -m eval.rotation_order --live

Question: when the model cites the wrong source (m3, m6, c1), does it emit a
particular NUMBER regardless of what sits there (number priming), or does it
follow the CONTENT of a particular distractor source (content confusion)?

The same retrieved chunks are sent in different orders. Nothing else changes:
system prompt, question, chunk texts, model, schema and generation options are
identical; sources are renumbered 1..N by ``prompts.build_messages``. This is
verified before any model call.

Orders (``original`` index lists, 0-based, into the retrieved order):
* targets: ``move_correct_to_wrong_number`` (the correct source moves to the
  number the model previously chose) and ``move_wrong_to_first`` (the source
  it previously chose moves to [1]); other sources keep their relative order.
  When both rules yield the same order (m3: correct [1], previous choice
  [2]), the second order is ``move_wrong_to_last`` instead: the source it
  previously chose moves to the last position.
* controls: ``original`` and ``reversed``.

The previously chosen wrong numbers come from the completed A/B report, where
variants A and B agreed. Direct ``llm.generate`` calls, no retry; choice is
scored separately from validation (as in eval.ab_page_numbers, which is reused
unchanged). Results go to a NEW create-only report.
"""

import argparse
import asyncio
import json
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from qdrant_client import AsyncQdrantClient

from app.core.config import Settings
from app.core.errors import ProviderError
from app.services.documents.chunker import TextChunker
from app.services.documents.ingestion import IngestionService
from app.services.documents.pdf_extractor import PdfExtractor
from app.services.embeddings import create_embedding_provider
from app.services.llm import ChatMessage, ProviderRegistry
from app.services.llm.factory import ollama_options
from app.services.rag.answer import GroundedAnswer
from app.services.rag.prompts import build_messages
from app.services.rag.retrieval import RetrievedChunk, Retriever
from app.services.vectorstore import QdrantStore
from eval.ab_page_numbers import (
    BASELINE_REPORT,
    CONTROLS,
    TARGETS,
    ExperimentSetupError,
    SourceRef,
    copies_label,
    digest,
    expected_numbers,
    score_choice,
    select_questions,
    validation_status,
    write_new_report,
)
from eval.common import REPORTS_DIR, Question, load_corpus, load_questions, render_pdf
from eval.eval_answers import RecordingTransport, recording_factory

AB_REPORT = REPORTS_DIR / "ab_page_numbers_qwen2.5-3b_20261130T052436Z.json"
_BLOCK = re.compile(r'<source id="(\d+)"( [^>\n]*)>\n\[(\d+)\] (\([^\n]*\):)\n(.*?)\n</source>',
                    re.DOTALL)


# --------------------------------------------------------------------------- #
# Orders (pure, tested offline)
# --------------------------------------------------------------------------- #


def move(order: list[int], item: int, position: int) -> list[int]:
    """Move ``item`` to 1-based ``position``; the others keep their relative order."""
    rest = [i for i in order if i != item]
    return rest[: position - 1] + [item] + rest[position - 1:]


def target_orders(n: int, correct_n: int, wrong_n: int) -> dict[str, list[int]]:
    """0-based original indices per order, for a target question."""
    base = list(range(n))
    first = move(base, correct_n - 1, wrong_n)
    second = move(base, wrong_n - 1, 1)
    if second != first:
        return {"move_correct_to_wrong_number": first, "move_wrong_to_first": second}
    # Both rules give the same swap when correct is [1] and the wrong choice is [2]
    # (m3). Move the wrong source to the LAST position instead, so the two calls differ.
    return {"move_correct_to_wrong_number": first, "move_wrong_to_last": move(base, wrong_n - 1, n)}


def control_orders(n: int) -> dict[str, list[int]]:
    return {"original": list(range(n)), "reversed": list(range(n))[::-1]}


def reorder(chunks: list[RetrievedChunk], order: list[int]) -> list[RetrievedChunk]:
    if sorted(order) != list(range(len(chunks))):
        raise ExperimentSetupError(f"not a permutation: {order}")
    return [chunks[i] for i in order]


# --------------------------------------------------------------------------- #
# Verification: only order and numbering may differ (pure, tested offline)
# --------------------------------------------------------------------------- #


def _split(user: str) -> tuple[str, list[tuple[str, str, str]], str]:
    """(text before the first block, [(attrs, label body, source text)], text after)."""
    blocks = list(_BLOCK.finditer(user))
    if not blocks:
        raise ExperimentSetupError("no source blocks found")
    for k, m in enumerate(blocks, start=1):
        if m.group(1) != str(k) or m.group(3) != str(k):
            raise ExperimentSetupError(f"block {k} is not numbered {k} in tag and label")
    head, tail = user[: blocks[0].start()], user[blocks[-1].end():]
    return head, [(m.group(2), m.group(4), m.group(5)) for m in blocks], tail


def verify_reordered(original: list[ChatMessage], reordered: list[ChatMessage],
                     order: list[int]) -> None:
    if original[0] != reordered[0]:
        raise ExperimentSetupError("system prompts differ")
    head_o, blocks_o, tail_o = _split(original[1].content)
    head_r, blocks_r, tail_r = _split(reordered[1].content)
    if (head_o, tail_o) != (head_r, tail_r):
        raise ExperimentSetupError("text outside the source blocks differs")
    if len(blocks_o) != len(blocks_r) or sorted(order) != list(range(len(blocks_o))):
        raise ExperimentSetupError("source count differs or order is not a permutation")
    for k, i in enumerate(order):
        if blocks_r[k] != blocks_o[i]:
            raise ExperimentSetupError(f"source at new position {k + 1} is not original {i + 1}")


# --------------------------------------------------------------------------- #
# Interpretation helpers (pure, tested offline)
# --------------------------------------------------------------------------- #


def classify_target(selected: list[int], order: list[int], correct_n: int, wrong_n: int) -> str:
    """How a target's choice relates to the hypotheses, for one reordered call."""
    if len(selected) != 1:
        return "multiple_or_none"
    new_n = selected[0]
    if not 1 <= new_n <= len(order):
        return "out_of_range"
    original_n = order[new_n - 1] + 1
    labels = []
    if original_n == correct_n:
        labels.append("correct_content")
    if original_n == wrong_n:
        labels.append("follows_distractor_content")
    if new_n == wrong_n:
        labels.append("same_number_as_before")
    return "+".join(labels) or "other_source"


def previous_wrong_numbers(ab_report: dict) -> dict[str, int]:
    out = {}
    for qid in TARGETS:
        s = ab_report["summary"][qid]
        if s["A_selected"] != s["B_selected"] or len(s["A_selected"]) != 1:
            raise ExperimentSetupError(f"{qid}: A/B report has no single agreed wrong number")
        out[qid] = s["A_selected"][0]
    return out


def report_path(model: str, now: datetime) -> Path:
    slug = re.sub(r"[^A-Za-z0-9.]+", "-", model)
    return REPORTS_DIR / f"rotation_order_{slug}_{now.strftime('%Y%m%dT%H%M%SZ')}.json"


def plan_orders(q: Question, n: int, sources: list[SourceRef],
                wrong: dict[str, int]) -> dict[str, list[int]]:
    if q.id in CONTROLS:
        return control_orders(n)
    (correct_n,) = expected_numbers(sources, q)
    return target_orders(n, correct_n, wrong[q.id])


# --------------------------------------------------------------------------- #
# Live run
# --------------------------------------------------------------------------- #


async def run() -> dict:
    settings = Settings(qdrant_path=":memory:")
    if settings.default_llm_provider != "ollama":
        raise ExperimentSetupError("this experiment targets Ollama (DEFAULT_LLM_PROVIDER=ollama)")
    wrong = previous_wrong_numbers(json.loads(AB_REPORT.read_text(encoding="utf-8")))
    baseline = json.loads(BASELINE_REPORT.read_text(encoding="utf-8"))
    baseline_sources = {r["id"]: [(s["document"], s["page"]) for s in r.get("sources_sent", [])]
                        for r in baseline["per_question"]}

    embedder = create_embedding_provider(settings)
    store = QdrantStore(AsyncQdrantClient(location=":memory:"), collection="eval",
                        dimension=embedder.dimension, server_mode=False)
    ingestion = IngestionService(extractor=PdfExtractor.from_settings(settings),
                                 chunker=TextChunker.from_settings(settings),
                                 embedder=embedder, store=store)
    names: dict[str, str] = {}
    for doc in load_corpus():
        record = await ingestion.ingest(filename=f"{doc.name}.pdf",
                                        content_type="application/pdf", data=render_pdf(doc))
        names[record.document_id] = doc.name
    retriever = Retriever.from_settings(settings, embedder=embedder, store=store)

    # Build and verify every prompt BEFORE the first model call.
    plan = []
    for q in select_questions(load_questions()):
        chunks = await retriever.search(q.question, top_k=settings.retrieval_top_k)
        sources = [SourceRef(n, names[c.document_id], c.page_number)
                   for n, c in enumerate(chunks, start=1)]
        if [(s.document, s.page) for s in sources] != baseline_sources.get(q.id):
            raise ExperimentSetupError(f"{q.id}: sources differ from {BASELINE_REPORT.name}")
        original = build_messages(q.question, chunks)
        seen: dict[tuple[int, ...], str] = {}
        for name, order in plan_orders(q, len(chunks), sources, wrong).items():
            messages = build_messages(q.question, reorder(chunks, order))
            verify_reordered(original, messages, order)
            plan.append((q, chunks, sources, name, order, messages, seen.get(tuple(order))))
            seen.setdefault(tuple(order), name)

    transport = RecordingTransport()
    registry = ProviderRegistry(settings, factory=recording_factory(transport))
    llm = registry.get("ollama")
    rows = []
    try:
        for q, chunks, sources, name, order, messages, identical_to in plan:
            new_sources = [SourceRef(k, sources[i].document, sources[i].page)
                           for k, i in enumerate(order, start=1)]
            reordered = reorder(chunks, order)
            transport.reset()
            started = time.perf_counter()
            row: dict = {
                "id": q.id, "role": "target" if q.id in TARGETS else "control",
                "order_name": name, "identical_to": identical_to,
                "order_original_numbers": [i + 1 for i in order],
                "expected_document": q.expected_document, "expected_pages": q.expected_pages,
                "expected_numbers": expected_numbers(new_sources, q),
                "source_mapping": [{"n": s.n, "original_n": i + 1, "document": s.document,
                                    "page": s.page} for s, i in zip(new_sources, order, strict=True)],
                "messages_sha256": digest(messages),
                "system_prompt": messages[0].content, "user_message": messages[1].content,
            }
            parsed = None
            try:
                response = await llm.generate(messages, schema=GroundedAnswer)
                parsed = response.parsed if isinstance(response.parsed, GroundedAnswer) else None
            except ProviderError as exc:
                row |= {"error": type(exc).__name__, "error_message": str(exc),
                        "error_detail": exc.debug_detail}
            choice = score_choice(parsed, new_sources, q)
            row |= {
                "elapsed_s": round(time.perf_counter() - started, 1),
                **transport.recorded(),
                "answerable": parsed.answerable if parsed else None,
                "answer": parsed.answer if parsed else None,
                **choice,
                "selected_original_numbers": [order[n - 1] + 1 for n in choice["selected"]
                                              if 1 <= n <= len(order)],
                "validation": validation_status(parsed, reordered),
                "copies_shown_label": copies_label(parsed.answer, messages[1].content)
                if parsed else None,
            }
            if q.id in TARGETS:
                (correct_n,) = expected_numbers(sources, q)
                row["classification"] = classify_target(choice["selected"], order, correct_n,
                                                        wrong[q.id])
            rows.append(row)
            print(f"  {q.id:3} {name:30} selected={row['selected']} "
                  f"(original {row['selected_original_numbers']}) "
                  f"expected={row['expected_numbers']} correct={row['choice_correct']} "
                  f"{row.get('classification', '')}")
    finally:
        await registry.aclose()
        await transport.aclose()
        await embedder.aclose()
        await store.aclose()

    return {
        "experiment": "rotation_order",
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": settings.ollama_model,
        "ollama_options": ollama_options(settings),
        "timeout_s": settings.llm_timeout_seconds,
        "embedding_model": embedder.model_name,
        "min_score": settings.resolved_retrieval_min_score,
        "top_k": settings.retrieval_top_k,
        "baseline_report": BASELINE_REPORT.name,
        "ab_report": AB_REPORT.name,
        "previous_wrong_numbers": wrong,
        "design": {
            "targets": list(TARGETS), "controls": list(CONTROLS),
            "orders": "targets: move_correct_to_wrong_number, move_wrong_to_first "
                      "(m3: move_wrong_to_last, since moving to first equals the swap); "
                      "controls: original, reversed",
            "prompt": "production build_messages on the reordered chunks; only source order "
                      "and numbering differ (verified)",
            "calls": "direct llm.generate, no retry",
            "classification": "same_number_as_before = number priming; "
                              "follows_distractor_content = content confusion",
        },
        "controls_correct_in_all_orders": all(
            r["choice_correct"] for r in rows if r["role"] == "control"),
        "per_call": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true", help="required: makes 12 real Ollama calls")
    args = parser.parse_args()
    if not args.live:
        parser.error("this script calls a real LLM (12 calls); pass --live to confirm")
    report = asyncio.run(run())
    path = report_path(report["model"], datetime.now(UTC))
    write_new_report(path, report)
    print(f"Controls correct in all orders: {report['controls_correct_in_all_orders']}")
    print(f"Report: {path}")


if __name__ == "__main__":
    sys.exit(main())
