import time
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.api.deps import SettingsDep, require_feature_access
from app.core.config import Settings
from app.schemas.rag import (
    AskRequest,
    AskResponse,
    Citation,
    SearchRequest,
    SearchResponse,
    SearchResult,
    SourceInfo,
)
from app.schemas.system import ErrorResponse
from app.services.rag.answer import SNIPPET_CHARS, AnswerService
from app.services.rag.retrieval import RetrievedChunk, Retriever

router = APIRouter(
    prefix="/rag",
    tags=["rag"],
    dependencies=[Depends(require_feature_access("rag"))],
)

_ERRORS: dict[int | str, dict[str, object]] = {
    code: {"model": ErrorResponse} for code in (502, 503, 504)
}


def get_retriever(request: Request) -> Retriever:
    return request.app.state.retriever


RetrieverDep = Annotated[Retriever, Depends(get_retriever)]


def get_answer_service(request: Request) -> AnswerService:
    return request.app.state.answer_service


AnswerDep = Annotated[AnswerService, Depends(get_answer_service)]


def resolve_top_k(settings: Settings, requested: int | None) -> int:
    top_k = requested or settings.retrieval_top_k
    if top_k > settings.retrieval_max_top_k:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=[
                {
                    "loc": ["body", "top_k"],
                    "msg": f"top_k must not exceed {settings.retrieval_max_top_k}",
                    "type": "less_than_equal",
                }
            ],
        )
    return top_k


def source_info(chunk: RetrievedChunk) -> SourceInfo:
    return SourceInfo(
        document_id=chunk.document_id,
        filename=chunk.filename,
        title=chunk.title,
        subject=chunk.subject,
        page_number=chunk.page_number,
        chunk_index=chunk.chunk_index,
    )


@router.post("/search", response_model=SearchResponse, responses=_ERRORS)
async def search(
    body: SearchRequest, settings: SettingsDep, retriever: RetrieverDep
) -> SearchResponse:
    """Semantic search over indexed chunks. No LLM call (no generation cost)."""
    top_k = resolve_top_k(settings, body.top_k)
    started = time.perf_counter()
    chunks = await retriever.search(
        body.query, top_k=top_k, subject=body.subject, document_ids=body.document_ids
    )
    return SearchResponse(
        results=[
            SearchResult(text=c.text, score=round(c.score, 6), source=source_info(c))
            for c in chunks
        ],
        min_score=retriever.min_score,
        retrieval_ms=round((time.perf_counter() - started) * 1000, 2),
    )


@router.post("/ask", response_model=AskResponse, responses=_ERRORS)
async def ask(body: AskRequest, settings: SettingsDep, service: AnswerDep) -> AskResponse:
    """Answer from indexed documents with validated citations.

    If no chunk passes RETRIEVAL_MIN_SCORE, the LLM is not called.
    """
    result = await service.ask(
        body.question,
        top_k=resolve_top_k(settings, body.top_k),
        subject=body.subject,
        document_ids=body.document_ids,
        provider=body.provider,
    )
    return AskResponse(
        answer=result.answer,
        answerable=result.answerable,
        grounded=result.grounded,
        citations=[
            Citation(n=c.n, source=source_info(c.chunk), snippet=c.chunk.text[:SNIPPET_CHARS])
            for c in result.citations
        ],
        provider=result.provider,
        model=result.model,
        retrieval_ms=result.retrieval_ms,
        generation_ms=result.generation_ms,
    )
