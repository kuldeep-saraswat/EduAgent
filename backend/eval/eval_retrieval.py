"""Retrieval evaluation: hit@k, MRR and a RETRIEVAL_MIN_SCORE sweep.

Runs the real pipeline (PDF extraction, cleaning, chunking, the configured
embedding provider, Qdrant in memory). With the default fastembed model it is
free and deterministic; the first run downloads the model.

    cd backend
    python -m eval.eval_retrieval            # uses EMBEDDING_PROVIDER from settings/.env

A retrieved chunk is a HIT when its document and page match the question's
expected document and one of its expected pages. Unanswerable questions are
used to see how well a score threshold rejects irrelevant queries.
"""

import asyncio
import sys
from datetime import UTC, datetime

from qdrant_client import AsyncQdrantClient

from app.core.config import Settings
from app.services.documents.chunker import TextChunker
from app.services.documents.ingestion import IngestionService
from app.services.documents.pdf_extractor import PdfExtractor
from app.services.embeddings import create_embedding_provider
from app.services.rag.retrieval import Retriever
from app.services.vectorstore import QdrantStore
from eval.common import load_corpus, load_questions, render_pdf, write_report

K_VALUES = (1, 3, 5)
SEARCH_K = 10
THRESHOLDS = [round(0.30 + 0.05 * i, 2) for i in range(11)]  # 0.30 .. 0.80


async def run() -> dict:
    settings = Settings(qdrant_path=":memory:")
    embedder = create_embedding_provider(settings)
    store = QdrantStore(
        AsyncQdrantClient(location=":memory:"),
        collection="eval",
        dimension=embedder.dimension,
        server_mode=False,
    )
    ingestion = IngestionService(
        extractor=PdfExtractor.from_settings(settings),
        chunker=TextChunker.from_settings(settings),
        embedder=embedder,
        store=store,
    )
    doc_ids: dict[str, str] = {}
    chunk_total = 0
    for doc in load_corpus():
        record = await ingestion.ingest(
            filename=f"{doc.name}.pdf", content_type="application/pdf", data=render_pdf(doc)
        )
        doc_ids[record.document_id] = doc.name
        chunk_total += record.chunk_count

    # No threshold here: the sweep below applies thresholds afterwards.
    retriever = Retriever(embedder=embedder, store=store, min_score=-1.0)
    questions = load_questions()
    rows = []
    for q in questions:
        results = await retriever.search(q.question, top_k=SEARCH_K)
        ranked = [(doc_ids[r.document_id], r.page_number, round(r.score, 4)) for r in results]
        rank = next(
            (
                i + 1
                for i, (doc, page, _) in enumerate(ranked)
                if doc == q.expected_document and page in q.expected_pages
            ),
            None,
        )
        rows.append({
            "id": q.id,
            "answerable": q.answerable,
            "rank": rank,
            "top_score": ranked[0][2] if ranked else None,
            "hit_score": ranked[rank - 1][2] if rank else None,
            "top3": ranked[:3],
        })
    await store.aclose()
    await embedder.aclose()

    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    metrics = {
        f"hit@{k}": round(sum(1 for r in answerable if r["rank"] and r["rank"] <= k)
                          / len(answerable), 3)
        for k in K_VALUES
    }
    metrics["mrr@10"] = round(
        sum(1 / r["rank"] for r in answerable if r["rank"]) / len(answerable), 3
    )

    # For each threshold: share of answerable questions whose correct chunk
    # still passes (and is within top 5), and share of unanswerable questions
    # whose best match is rejected (so the LLM would not be called).
    sweep = []
    for t in THRESHOLDS:
        kept = sum(1 for r in answerable
                   if r["rank"] and r["rank"] <= 5 and r["hit_score"] >= t)
        rejected = sum(1 for r in unanswerable if r["top_score"] is None or r["top_score"] < t)
        sweep.append({
            "min_score": t,
            "answerable_hit@5_kept": round(kept / len(answerable), 3),
            "unanswerable_rejected": round(rejected / len(unanswerable), 3),
        })

    return {
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "embedding_provider": embedder.name,
        "embedding_model": embedder.model_name,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "documents": len(doc_ids),
        "chunks": chunk_total,
        "questions": {"answerable": len(answerable), "unanswerable": len(unanswerable)},
        "metrics": metrics,
        "unanswerable_top_scores": [r["top_score"] for r in unanswerable],
        "answerable_hit_scores": sorted(r["hit_score"] for r in answerable if r["hit_score"]),
        "threshold_sweep": sweep,
        "per_question": rows,
    }


def main() -> None:
    report = asyncio.run(run())
    slug = report["embedding_model"].replace("/", "_")
    path = write_report(f"retrieval_{slug}", report)
    print(f"Embedding model: {report['embedding_model']}  "
          f"({report['documents']} documents, {report['chunks']} chunks)")
    for name, value in report["metrics"].items():
        print(f"  {name:8} {value}")
    print("  min_score  hit@5 kept  unanswerable rejected")
    for row in report["threshold_sweep"]:
        print(f"  {row['min_score']:<9}  {row['answerable_hit@5_kept']:<10}  "
              f"{row['unanswerable_rejected']}")
    print(f"Report: {path}")


if __name__ == "__main__":
    sys.exit(main())
