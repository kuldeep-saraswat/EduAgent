"""Evaluation-only A/B experiment: do page numbers in the prompt confuse source numbers?

    cd backend
    python -m eval.ab_page_numbers --live

Hypothesis (docs/EVALUATION.md): in m3 and m6 the model cites the number
equal to the correct source's PAGE. This script sends each selected question
twice, directly to the model (no retry):

* A: the exact production messages (``prompts.build_messages``).
* B: the same messages with page numbers removed from the source tags
  (``page="N"``) and the visible labels (``, page N``) only. The system
  prompt, source numbering, order and text, the "You may cite" line and the
  question are identical; this is verified before any call.

Citation-number choice is scored separately from validation/formatting: a
reply whose ``cited_sources`` points at the right source but lacks an inline
marker has a correct choice and a failed validation.

Production code, the dataset and existing reports are not changed. Results
go to a NEW file, eval/reports/ab_page_numbers_<model>_<UTC timestamp>.json,
opened in create-only mode.
"""

import argparse
import asyncio
import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass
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
from app.services.rag.answer import AnswerService, GroundedAnswer, inline_citations
from app.services.rag.prompts import _neutralise, build_messages
from app.services.rag.retrieval import RetrievedChunk, Retriever
from app.services.vectorstore import QdrantStore
from eval.common import REPORTS_DIR, Question, load_corpus, load_questions, render_pdf
from eval.eval_answers import RecordingTransport, recording_factory, source_map

TARGETS = ("m3", "m6", "c1")
CONTROLS = ("m4", "m5", "c4")
QUESTION_IDS = TARGETS + CONTROLS
BASELINE_REPORT = REPORTS_DIR / "answers_ollama.json"

_TAG_LINE = re.compile(r'^(<source id="\d+" document="[^"]*")( page="\d+")(>)$')
_LABEL_LINE = re.compile(r"^(\[\d+\] \(.*)(, page \d+)(\):)$")
_REMOVABLE = re.compile(r'^( page="\d+"|, page \d+)$')


class ExperimentSetupError(Exception):
    """Raised before any model call when the A/B inputs are not as required."""


# --------------------------------------------------------------------------- #
# Variant B and its verification (pure, tested offline)
# --------------------------------------------------------------------------- #


def strip_page_numbers(user: str) -> tuple[str, list[str]]:
    """Remove page numbers from source tag lines and the label line after each.

    Only a tag line and the line directly after it are touched, so page-like
    text inside a source ("see page 4") is never changed.
    Returns the new text and the removed substrings, in order.
    """
    lines = user.split("\n")
    removed: list[str] = []
    for i, line in enumerate(lines):
        tag = _TAG_LINE.match(line)
        if not tag:
            continue
        lines[i] = tag.group(1) + tag.group(3)
        removed.append(tag.group(2))
        if i + 1 < len(lines):
            label = _LABEL_LINE.match(lines[i + 1])
            if label:
                lines[i + 1] = label.group(1) + label.group(3)
                removed.append(label.group(2))
    return "\n".join(lines), removed


def build_variants(question: str, chunks: list[RetrievedChunk]) -> dict:
    a = build_messages(question, chunks)
    b_user, removed = strip_page_numbers(a[1].content)
    b = [a[0], ChatMessage(role="user", content=b_user)]
    verify_variants(a, b, removed, question, chunks)
    return {"A": a, "B": b, "removed": removed}


def verify_variants(a: list[ChatMessage], b: list[ChatMessage], removed: list[str],
                    question: str, chunks: list[RetrievedChunk]) -> None:
    """Page numbers in tags and labels must be the ONLY difference."""
    n = len(chunks)
    if a[0] != b[0] or a[0].role != "system":
        raise ExperimentSetupError("system prompts differ")
    if len(removed) != 2 * n or not all(_REMOVABLE.match(r) for r in removed):
        raise ExperimentSetupError(f"expected {2 * n} page removals, got {removed!r}")
    a_lines, b_lines = a[1].content.split("\n"), b[1].content.split("\n")
    if len(a_lines) != len(b_lines):
        raise ExperimentSetupError("line count differs")
    diffs = [(x, y) for x, y in zip(a_lines, b_lines, strict=True) if x != y]
    if len(diffs) != 2 * n:
        raise ExperimentSetupError(f"expected {2 * n} changed lines, got {len(diffs)}")
    for (x, y), piece in zip(diffs, removed, strict=True):
        if x.replace(piece, "", 1) != y:
            raise ExperimentSetupError("a changed line differs by more than its page number")
    for user in (a[1].content, b[1].content):
        for k, c in enumerate(chunks, start=1):
            if f'<source id="{k}" ' not in user or f"\n[{k}] (" not in user:
                raise ExperimentSetupError(f"source {k} numbering missing")
            if _neutralise(c.text) not in user:
                raise ExperimentSetupError(f"source {k} text changed")
        if not user.endswith(_neutralise(question)):
            raise ExperimentSetupError("question changed")


# --------------------------------------------------------------------------- #
# Scoring (pure, tested offline)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SourceRef:
    n: int
    document: str
    page: int


def expected_numbers(sources: list[SourceRef], q: Question) -> list[int]:
    return [s.n for s in sources
            if s.document == q.expected_document and s.page in q.expected_pages]


def score_choice(parsed: GroundedAnswer | None, sources: list[SourceRef], q: Question) -> dict:
    """Which source numbers did the model choose, and are they the expected ones?

    Selected = inline markers plus ``cited_sources`` (as production combines
    them). Scored independently of validation: a correct number listed only
    in ``cited_sources`` is a correct choice.
    """
    if parsed is None:
        return {"inline": [], "cited_sources": [], "selected": [], "out_of_range": [],
                "selected_pages": [], "choice_correct": False, "choice_precise": False}
    inline = inline_citations(parsed.answer)
    selected = sorted(set(inline) | set(parsed.cited_sources))
    by_n = {s.n: s for s in sources}
    in_range = [n for n in selected if n in by_n]
    expected = set(expected_numbers(sources, q))
    return {
        "inline": inline,
        "cited_sources": list(parsed.cited_sources),
        "selected": selected,
        "out_of_range": [n for n in selected if n not in by_n],
        "selected_pages": [(by_n[n].document, by_n[n].page) for n in in_range],
        "choice_correct": any(n in expected for n in in_range),
        "choice_precise": bool(selected) and all(n in expected for n in selected),
    }


def validation_status(parsed: GroundedAnswer | None, chunks: list[RetrievedChunk]) -> str:
    """Production validation verdict for this single reply (no retry)."""
    if parsed is None:
        return "no_structured_output"
    try:
        AnswerService._validate(parsed, chunks, "ollama")
    except ProviderError as exc:
        return f"rejected: {exc.debug_detail or exc.message}"
    return "ok"


def copies_label(answer: str, user_message: str) -> bool:
    """Did the answer reproduce any label line actually shown in this variant?"""
    squash = lambda s: re.sub(r"\s+", "", s).casefold()  # noqa: E731
    labels = [line for line in user_message.split("\n") if re.match(r"^\[\d+\] \(.*\):$", line)]
    return any(squash(label) in squash(answer) for label in labels)


def digest(messages: list[ChatMessage]) -> str:
    payload = json.dumps([m.model_dump() for m in messages], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def report_path(model: str, now: datetime) -> Path:
    slug = re.sub(r"[^A-Za-z0-9.]+", "-", model)
    return REPORTS_DIR / f"ab_page_numbers_{slug}_{now.strftime('%Y%m%dT%H%M%SZ')}.json"


def write_new_report(path: Path, report: dict) -> None:
    path.parent.mkdir(exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:  # never overwrites
        fh.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


def select_questions(questions: list[Question]) -> list[Question]:
    by_id = {q.id: q for q in questions}
    missing = [i for i in QUESTION_IDS if i not in by_id]
    if missing:
        raise ExperimentSetupError(f"questions missing from dataset: {missing}")
    return [by_id[i] for i in QUESTION_IDS]


# --------------------------------------------------------------------------- #
# Live run
# --------------------------------------------------------------------------- #


async def run() -> dict:
    settings = Settings(qdrant_path=":memory:")
    if settings.default_llm_provider != "ollama":
        raise ExperimentSetupError("this experiment targets Ollama (DEFAULT_LLM_PROVIDER=ollama)")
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
        plan.append((q, chunks, sources, build_variants(q.question, chunks)))

    transport = RecordingTransport()
    registry = ProviderRegistry(settings, factory=recording_factory(transport))
    llm = registry.get("ollama")
    rows = []
    try:
        for i, (q, chunks, sources, variants) in enumerate(plan):
            order = ("A", "B") if i % 2 == 0 else ("B", "A")
            for position, variant in enumerate(order, start=1):
                messages = variants[variant]
                transport.reset()
                started = time.perf_counter()
                row: dict = {
                    "id": q.id, "role": "target" if q.id in TARGETS else "control",
                    "variant": variant, "call_order": position,
                    "expected_document": q.expected_document,
                    "expected_pages": q.expected_pages,
                    "expected_numbers": expected_numbers(sources, q),
                    "sources_sent": source_map(chunks, names),
                    "messages_sha256": digest(messages),
                    "system_prompt": messages[0].content,
                    "user_message": messages[1].content,
                }
                parsed = None
                try:
                    response = await llm.generate(messages, schema=GroundedAnswer)
                    parsed = response.parsed if isinstance(response.parsed, GroundedAnswer) else None
                except ProviderError as exc:
                    row |= {"error": type(exc).__name__, "error_message": str(exc),
                            "error_detail": exc.debug_detail}
                row |= {
                    "elapsed_s": round(time.perf_counter() - started, 1),
                    **transport.recorded(),
                    "answerable": parsed.answerable if parsed else None,
                    "answer": parsed.answer if parsed else None,
                    **score_choice(parsed, sources, q),
                    "validation": validation_status(parsed, chunks),
                    "copies_shown_label": copies_label(parsed.answer, messages[1].content)
                    if parsed else None,
                }
                rows.append(row)
                print(f"  {q.id:3} {variant}  selected={row['selected']} "
                      f"expected={row['expected_numbers']} correct={row['choice_correct']} "
                      f"validation={row['validation']}")
    finally:
        await registry.aclose()
        await transport.aclose()
        await embedder.aclose()
        await store.aclose()

    summary = {}
    for q, *_ in plan:
        a = next(r for r in rows if r["id"] == q.id and r["variant"] == "A")
        b = next(r for r in rows if r["id"] == q.id and r["variant"] == "B")
        summary[q.id] = {
            "role": a["role"], "expected": a["expected_numbers"],
            "A_selected": a["selected"], "B_selected": b["selected"],
            "A_correct": a["choice_correct"], "B_correct": b["choice_correct"],
            "A_validation": a["validation"], "B_validation": b["validation"],
            "changed": a["selected"] != b["selected"],
        }
    return {
        "experiment": "ab_page_numbers",
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": settings.ollama_model,
        "ollama_options": ollama_options(settings),
        "timeout_s": settings.llm_timeout_seconds,
        "embedding_model": embedder.model_name,
        "min_score": settings.resolved_retrieval_min_score,
        "top_k": settings.retrieval_top_k,
        "baseline_report": BASELINE_REPORT.name,
        "design": {
            "targets": list(TARGETS), "controls": list(CONTROLS),
            "A": "exact production messages", "B": "page numbers removed from source tags and labels",
            "system_prompt": "identical in A and B (still describes labels as '[n] (Title, page p):')",
            "calls": "direct llm.generate, no retry; order alternates A/B per question",
            "scoring": "choice (inline + cited_sources) scored separately from validation",
        },
        "summary": summary,
        "controls_correct_in_both": all(
            summary[i]["A_correct"] and summary[i]["B_correct"] for i in CONTROLS),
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
    print(f"Controls correct in both variants: {report['controls_correct_in_both']}")
    print(f"Report: {path}")


if __name__ == "__main__":
    sys.exit(main())
