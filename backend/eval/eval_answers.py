"""Answer evaluation against a LIVE LLM (opt-in; may cost money with OpenAI).

    cd backend
    python -m eval.eval_answers --live [--provider ollama|openai]

Measures, per question:
* answerable questions: answered and grounded, citation correctness (a cited
  source is on an expected page of the expected document), word overlap
  with the reference answer (a rough signal only, not a quality score);
* unanswerable questions: refusal accuracy (answerable=false);
* errors (e.g. invalid citations rejected with ProviderResponseError).

Nothing is claimed without a recorded run: results go to eval/reports/.
"""

import argparse
import asyncio
import re
import sys
from datetime import UTC, datetime

from qdrant_client import AsyncQdrantClient

from app.core.config import Settings
from app.core.errors import ProviderError
from app.services.documents.chunker import TextChunker
from app.services.documents.ingestion import IngestionService
from app.services.documents.pdf_extractor import PdfExtractor
from app.services.embeddings import create_embedding_provider
from app.services.llm import ProviderRegistry
from app.services.rag.answer import AnswerService
from app.services.rag.retrieval import Retriever
from app.services.vectorstore import QdrantStore
from eval.common import load_corpus, load_questions, render_pdf, write_report

_WORD = re.compile(r"\w+")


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

    registry = ProviderRegistry(settings)
    service = AnswerService(
        retriever=Retriever.from_settings(settings, embedder=embedder, store=store),
        registry=registry,
    )
    rows = []
    try:
        for q in load_questions():
            row: dict = {"id": q.id, "answerable_expected": q.answerable}
            try:
                result = await service.ask(q.question, top_k=settings.retrieval_top_k,
                                           provider=provider)
            except ProviderError as exc:
                row |= {"error": type(exc).__name__}
                rows.append(row)
                continue
            cited = [(names[c.chunk.document_id], c.chunk.page_number) for c in result.citations]
            row |= {
                "answerable": result.answerable,
                "grounded": result.grounded,
                "llm_called": result.generation_ms is not None,
                "citations": cited,
                "citation_correct": any(
                    d == q.expected_document and p in q.expected_pages for d, p in cited
                ) if q.answerable else None,
                "reference_overlap": overlap(result.answer, q.reference_answer)
                if q.answerable and q.reference_answer else None,
                "model": result.model,
            }
            rows.append(row)
    finally:
        await registry.aclose()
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
        "metrics": {
            "answered_and_grounded": share(ans, lambda r: r.get("grounded")),
            "citation_correct": share(ans, lambda r: r.get("citation_correct")),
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
