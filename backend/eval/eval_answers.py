"""Answer evaluation against a LIVE LLM (opt-in; may cost money with OpenAI).

    cd backend
    python -m eval.eval_answers --live [--provider ollama|openai]

Measures, per question:
* answerable questions: answered and grounded, citation correctness (a cited
  source is on an expected page of the expected document), word overlap
  with the reference answer (a rough signal only, not a quality score);
* unanswerable questions: refusal accuracy (answerable=false);
* errors (e.g. invalid citations rejected with ProviderResponseError), with
  the error message and debug detail.

For diagnosis each row also records the ordered list of sources sent to the
model (citation number, document, file and page, so "[2]" can be traced to
an exact page; never the source text), their top score, the generation time,
the number of LLM calls (2 when the citation retry ran) and, for Ollama, the raw model reply (truncated),
its done_reason and its output token count. The report is a LOCAL file; it
contains model output generated from the evaluation corpus only.

Citation metrics: answered_and_grounded (structural: valid source numbers
cited), citation_correct (at least one citation on an expected page),
citation_precision (every citation on an expected page) and
cited_best_supported (lexical proxy: a cited source is the one sharing the
most content words with the answer; ties count, a best score of 0 does not).

Nothing is claimed without a recorded run: results go to eval/reports/.
"""

import argparse
import asyncio
import json
import re
import sys
import time
from datetime import UTC, datetime

import httpx
from qdrant_client import AsyncQdrantClient

from app.core.config import Settings
from app.core.errors import ProviderError
from app.services.documents.chunker import TextChunker
from app.services.documents.ingestion import IngestionService
from app.services.documents.pdf_extractor import PdfExtractor
from app.services.embeddings import create_embedding_provider
from app.services.llm import LLMProvider, ProviderRegistry
from app.services.llm.factory import create_provider, ollama_options
from app.services.llm.ollama_provider import OllamaProvider
from app.services.rag.answer import AnswerService
from app.services.rag.retrieval import RetrievedChunk, Retriever
from app.services.vectorstore import QdrantStore
from eval.common import load_corpus, load_questions, render_pdf, write_report

_WORD = re.compile(r"\w+")
_MARKER_TEXT = re.compile(r"\[[\d,\s]+\]")
RAW_CHARS = 2000


class RecordingTransport(httpx.AsyncBaseTransport):
    """Keeps the last Ollama /api/chat reply so failed answers can be inspected."""

    def __init__(self, inner: httpx.AsyncBaseTransport | None = None) -> None:
        self._inner = inner or httpx.AsyncHTTPTransport()
        self.last: dict | None = None
        self.first: dict | None = None
        self.calls = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await self._inner.handle_async_request(request)
        await response.aread()
        self.calls += 1
        try:
            body = json.loads(response.content)
            self.last = {
                "raw_output": str(body.get("message", {}).get("content", ""))[:RAW_CHARS],
                "done_reason": body.get("done_reason"),
                "output_tokens": body.get("eval_count"),
            }
        except (ValueError, AttributeError):
            self.last = {"raw_output": response.text[:RAW_CHARS]}
        if self.calls == 1:
            self.first = self.last
        return response

    def reset(self) -> None:
        self.last, self.first, self.calls = None, None, 0

    def recorded(self) -> dict:
        """Last reply fields, plus the first raw reply when a retry happened."""
        fields = dict(self.last or {})
        if self.calls > 1 and self.first:
            fields["first_raw_output"] = self.first.get("raw_output")
        return fields

    async def aclose(self) -> None:
        await self._inner.aclose()


class RecordingRetriever(Retriever):
    """Keeps the exact, ordered chunk list the answer service sent to the model."""

    last: list[RetrievedChunk] = []

    async def search(self, *args, **kwargs) -> list[RetrievedChunk]:
        self.last = await super().search(*args, **kwargs)
        return self.last


def source_map(chunks: list[RetrievedChunk], names: dict[str, str]) -> list[dict]:
    """Citation number -> document and page, in prompt order (no source text)."""
    return [
        {"n": n, "document": names.get(c.document_id, c.document_id), "filename": c.filename,
         "page": c.page_number, "chunk_index": c.chunk_index, "score": round(c.score, 4)}
        for n, c in enumerate(chunks, start=1)
    ]


def sources_fields(chunks: list[RetrievedChunk], names: dict[str, str]) -> dict:
    return {
        "sources": len(chunks),
        "top_score": round(chunks[0].score, 4) if chunks else None,
        "sources_sent": source_map(chunks, names),
    }


def recording_factory(transport: RecordingTransport):
    def factory(settings: Settings, name: str | None) -> LLMProvider:
        name = (name or settings.default_llm_provider).strip().lower()
        if name != "ollama":
            return create_provider(settings, name)
        return OllamaProvider(
            base_url=str(settings.ollama_base_url),
            model=settings.ollama_model,
            timeout_seconds=settings.llm_timeout_seconds,
            transport=transport,
            options=ollama_options(settings),
        )
    return factory


_STOP = frozenset(
    "the and for are was were with that this from its which into than then when where "
    "what how does each per has have been being also only".split()
)


def _terms(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if len(w) > 2 and w not in _STOP}


def citation_precise(cited: list[tuple[str, int]], expected_document: str | None,
                     expected_pages: list[int]) -> bool:
    """Stricter than citation_correct: there is a citation and EVERY one is expected."""
    return bool(cited) and all(d == expected_document and p in expected_pages for d, p in cited)


def support_check(answer: str, chunks: list[RetrievedChunk], cited_ns: list[int]) -> dict:
    """Lexical support proxy: is a cited source the best word-overlap match for the answer?

    Score per source = share of the answer's content words found in that source.
    A cited source that ties for the best score counts as supported; a best
    score of 0 counts as unsupported. This is a rough signal, not proof of
    semantic support. No text is returned.
    """
    words = _terms(_MARKER_TEXT.sub(" ", answer))
    if not words or not chunks:
        return {"support_scores": {}, "best_support_source": None, "cited_best_supported": None}
    scores = {n: round(len(words & _terms(c.text)) / len(words), 3)
              for n, c in enumerate(chunks, start=1)}
    best = max(scores.values())
    if best == 0:  # the answer shares no content words with any source: no support
        return {"support_scores": scores, "best_support_source": None,
                "cited_best_supported": False if cited_ns else None}
    best_n = min(n for n, v in scores.items() if v == best)
    return {
        "support_scores": scores,
        "best_support_source": best_n,
        "cited_best_supported": any(scores.get(n) == best for n in cited_ns) if cited_ns else None,
    }


def overlap(answer: str, reference: str) -> float:
    ref = set(_WORD.findall(reference.lower()))
    return round(len(ref & set(_WORD.findall(answer.lower()))) / len(ref), 3) if ref else 0.0


async def run(provider: str | None) -> dict:
    settings = Settings(qdrant_path=":memory:")
    embedder = create_embedding_provider(settings)
    store = QdrantStore(AsyncQdrantClient(location=":memory:"), collection="eval",
                        dimension=embedder.dimension, server_mode=False)
    ingestion = IngestionService(
        extractor=PdfExtractor.from_settings(settings),
        chunker=TextChunker.from_settings(settings),
        embedder=embedder,
        store=store,
    )
    names: dict[str, str] = {}
    for doc in load_corpus():
        record = await ingestion.ingest(filename=f"{doc.name}.pdf",
                                        content_type="application/pdf", data=render_pdf(doc))
        names[record.document_id] = doc.name

    transport = RecordingTransport()
    registry = ProviderRegistry(settings, factory=recording_factory(transport))
    retriever = RecordingRetriever(embedder=embedder, store=store,
                                   min_score=settings.resolved_retrieval_min_score)
    service = AnswerService(retriever=retriever, registry=registry)
    rows = []
    try:
        for q in load_questions():
            row: dict = {"id": q.id, "answerable_expected": q.answerable}
            retriever.last = []
            transport.reset()
            started = time.perf_counter()
            try:
                result = await service.ask(q.question, top_k=settings.retrieval_top_k,
                                           provider=provider)
            except ProviderError as exc:
                row |= {
                    **sources_fields(retriever.last, names),
                    "llm_calls": transport.calls,
                    "error": type(exc).__name__,
                    "error_message": str(exc),
                    "error_detail": exc.debug_detail,
                    "elapsed_s": round(time.perf_counter() - started, 1),
                    **transport.recorded(),
                }
                rows.append(row)
                continue
            cited = [(names[c.chunk.document_id], c.chunk.page_number) for c in result.citations]
            row |= {
                **sources_fields(retriever.last, names),
                "llm_calls": transport.calls,
                "citation_retry": result.citation_retry,
                "answerable": result.answerable,
                "grounded": result.grounded,
                "llm_called": result.generation_ms is not None,
                "citations": cited,
                "citation_correct": any(
                    d == q.expected_document and p in q.expected_pages for d, p in cited
                ) if q.answerable else None,
                "citation_precise": citation_precise(cited, q.expected_document,
                                                     q.expected_pages) if q.answerable else None,
                **(support_check(result.answer, retriever.last,
                                 [c.n for c in result.citations])
                   if result.answerable else {}),
                "reference_overlap": overlap(result.answer, q.reference_answer)
                if q.answerable and q.reference_answer else None,
                "model": result.model,
                "answer": result.answer,
                "elapsed_s": round(time.perf_counter() - started, 1),
                **transport.recorded(),
            }
            rows.append(row)
    finally:
        await registry.aclose()
        await transport.aclose()
        await store.aclose()

    ans = [r for r in rows if r["answerable_expected"]]
    unans = [r for r in rows if not r["answerable_expected"]]

    def share(items: list, pred) -> float:
        return round(sum(1 for r in items if pred(r)) / len(items), 3) if items else 0.0

    return {
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "provider": provider or settings.default_llm_provider,
        "embedding_model": embedder.model_name,
        "min_score": settings.resolved_retrieval_min_score,
        "model": settings.ollama_model if (provider or settings.default_llm_provider) == "ollama"
        else settings.openai_model,
        "ollama_options": ollama_options(settings),
        "timeout_s": settings.llm_timeout_seconds,
        "metrics": {
            "answered_and_grounded": share(ans, lambda r: r.get("grounded")),
            "citation_correct": share(ans, lambda r: r.get("citation_correct")),
            "citation_precision": share(ans, lambda r: r.get("citation_precise")),
            "cited_best_supported": share(ans, lambda r: r.get("cited_best_supported")),
            "mean_reference_overlap": round(
                sum(r.get("reference_overlap") or 0 for r in ans) / len(ans), 3),
            "refusal_accuracy": share(unans, lambda r: r.get("answerable") is False),
            "llm_skipped_on_unanswerable": share(unans, lambda r: r.get("llm_called") is False),
            "errors": sum(1 for r in rows if "error" in r),
        },
        "per_question": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true",
                        help="required: confirms real LLM calls (paid with OpenAI)")
    parser.add_argument("--provider", choices=["ollama", "openai"], default=None)
    args = parser.parse_args()
    if not args.live:
        parser.error("this script calls a real LLM; pass --live to confirm")
    report = asyncio.run(run(args.provider))
    path = write_report(f"answers_{report['provider']}", report)
    for name, value in report["metrics"].items():
        print(f"  {name:30} {value}")
    print(f"Report: {path}")


if __name__ == "__main__":
    sys.exit(main())
