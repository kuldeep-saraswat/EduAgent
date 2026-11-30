"""Grounded question answering with validated citations.

Flow: retrieve -> (nothing relevant: answer "not covered" WITHOUT calling the
LLM) -> prompt with numbered sources -> structured output -> validate.

Citation validation
-------------------
* Inline markers ``[n]`` / ``[n, m]`` in the answer text and the
  ``cited_sources`` list are both checked against the retrieved sources 1..N.
* An inline marker that does not map to a retrieved source makes the whole
  answer invalid (``ProviderResponseError``, HTTP 502): the text claims support
  from a source that does not exist and cannot be repaired safely.
* Out-of-range numbers in ``cited_sources`` are dropped (and counted in logs);
  a listed number without an inline marker is still returned as a citation.
* An answer the model marks answerable must contain at least one valid inline
  marker; otherwise it is rejected (502). An uncited answer is never returned
  as grounded.
* An answer that copies one of the request's source labels
  ("[1] (Title, page 4):") into its text is rejected (502): it leaks prompt metadata and the marker does not
  follow a statement.
* Exactly one retry: when an otherwise valid, answerable, non-empty answer
  has NO inline markers at all, or copies a source label (with only valid
  numbers), the model is asked once (same sources, same question) to fix it.
  The second reply goes through the same validation and fails with the usual
  502 if it is still invalid. Nothing else is retried (schema errors, invalid
  source numbers, timeouts, provider errors).
* ``grounded`` means only that the answer cites retrieved sources and every
  citation maps to one. It does NOT mean every claim is supported; that is
  not verified here.
"""

import logging
import re
import time
from dataclasses import dataclass

from pydantic import BaseModel, Field

from app.services.llm import ChatMessage, ProviderRegistry, ProviderResponseError
from app.services.rag.prompts import build_messages, citation_retry_message, source_label
from app.services.rag.retrieval import RetrievedChunk, Retriever

logger = logging.getLogger(__name__)

NOT_COVERED_MESSAGE = (
    "The uploaded documents do not appear to contain information relevant to this question."
)
SNIPPET_CHARS = 300
_MARKER = re.compile(r"\[(\s*\d+(?:\s*,\s*\d+)*\s*)\]")
# A copied source label such as "[1] (Mechanics notes, page 4):" (see prompts.source_label).
_SPACE = re.compile(r"\s+")


def _squash(text: str) -> str:
    return _SPACE.sub("", text).casefold()


def copies_source_label(text: str, chunks: list[RetrievedChunk]) -> bool:
    """True if the answer reproduces one of THIS request's source labels.

    Compared against the exact labels built for the prompt (see
    ``prompts.source_label``), ignoring whitespace and case, so any title
    works (including ones with parentheses) and ordinary text such as
    "[1] (Halliday, page 12):" that is not one of the labels is not flagged.
    """
    squashed = _squash(text)
    return any(_squash(source_label(n, c)) in squashed for n, c in enumerate(chunks, start=1))


class GroundedAnswer(BaseModel):
    """Structured output requested from the LLM."""

    # Field order matters for constrained decoding: the model decides whether
    # the sources cover the question BEFORE it writes the answer.
    answerable: bool = Field(description="False if the sources do not contain the answer.")
    answer: str = Field(description="Answer text with inline [n] citations.")
    cited_sources: list[int] = Field(description="Source numbers cited in the answer.")


@dataclass(frozen=True)
class CitedSource:
    n: int
    chunk: RetrievedChunk


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    answerable: bool
    grounded: bool
    citations: list[CitedSource]
    provider: str | None
    model: str | None
    retrieval_ms: float
    generation_ms: float | None
    citation_retry: bool = False


def inline_citations(text: str) -> list[int]:
    """Numbers in ``[n]`` / ``[n, m]`` markers.

    Groups containing 0 are ignored: sources are numbered from 1, and such
    groups are almost always intervals or indices (``x in [0, 1]``). An
    interval made only of positive integers (``[1, 2]``) is still read as a
    citation; that ambiguity is a known limitation.
    """
    numbers: list[int] = []
    for match in _MARKER.finditer(text):
        group = [int(part) for part in match.group(1).split(",")]
        if 0 not in group:
            numbers.extend(group)
    return numbers


class AnswerService:
    def __init__(self, *, retriever: Retriever, registry: ProviderRegistry) -> None:
        self._retriever = retriever
        self._registry = registry

    async def ask(
        self,
        question: str,
        *,
        top_k: int,
        subject: str | None = None,
        document_ids: list[str] | None = None,
        provider: str | None = None,
    ) -> AnswerResult:
        started = time.perf_counter()
        chunks = await self._retriever.search(
            question, top_k=top_k, subject=subject, document_ids=document_ids
        )
        retrieval_ms = round((time.perf_counter() - started) * 1000, 2)
        if not chunks:
            logger.info("rag_answer_skipped", extra={"reason": "no_relevant_sources"})
            return AnswerResult(
                answer=NOT_COVERED_MESSAGE,
                answerable=False,
                grounded=False,
                citations=[],
                provider=None,
                model=None,
                retrieval_ms=retrieval_ms,
                generation_ms=None,
            )

        llm = self._registry.get(provider)
        gen_start = time.perf_counter()
        messages = build_messages(question, chunks)
        response = await llm.generate(messages, schema=GroundedAnswer)
        parsed = self._structured(response)
        reason = self._retry_reason(parsed, chunks)
        retried = reason is not None
        if retried:
            logger.info("rag_citation_retry", extra={"sources": len(chunks), "reason": reason})
            messages = [
                *messages,
                ChatMessage(role="assistant", content=response.content),
                ChatMessage(role="user", content=citation_retry_message(len(chunks), reason)),
            ]
            response = await llm.generate(messages, schema=GroundedAnswer)
            parsed = self._structured(response)
        generation_ms = round((time.perf_counter() - gen_start) * 1000, 2)
        result = self._validate(parsed, chunks, response.provider)
        logger.info(
            "rag_answer_completed",
            extra={
                "question_chars": len(question),
                "sources": len(chunks),
                "answerable": result[0],
                "citations": len(result[1]),
                "provider": response.provider,
                "model": response.model,
                "retrieval_ms": retrieval_ms,
                "generation_ms": generation_ms,
                "citation_retry": retried,
            },
        )
        answerable, cited = result
        return AnswerResult(
            answer=parsed.answer.strip(),
            answerable=answerable,
            grounded=answerable and bool(cited),
            citations=[CitedSource(n=n, chunk=chunks[n - 1]) for n in cited] if answerable else [],
            provider=response.provider,
            model=response.model,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            citation_retry=retried,
        )

    @staticmethod
    def _structured(response) -> GroundedAnswer:
        if not isinstance(response.parsed, GroundedAnswer):
            raise ProviderResponseError(
                "The LLM did not return a structured answer.", provider=response.provider
            )
        return response.parsed

    @staticmethod
    def _retry_reason(parsed: GroundedAnswer, chunks: list[RetrievedChunk]) -> str | None:
        """The retryable cases, for an answerable, non-empty answer only.

        ``missing_inline``: no inline marker at all. ``label_copy``: every
        inline number is valid, but the answer copies a source label
        ("[1] (Title, page 4):"). Nothing else is retried.
        """
        if not parsed.answerable or not parsed.answer.strip():
            return None
        inline = inline_citations(parsed.answer)
        if not inline:
            return "missing_inline"
        if copies_source_label(parsed.answer, chunks) and all(
            1 <= n <= len(chunks) for n in inline
        ):
            return "label_copy"
        return None

    @staticmethod
    def _validate(
        parsed: GroundedAnswer, chunks: list[RetrievedChunk], provider: str
    ) -> tuple[bool, list[int]]:
        valid = range(1, len(chunks) + 1)
        inline = inline_citations(parsed.answer)
        bad_inline = [n for n in inline if n not in valid]
        if bad_inline:
            raise ProviderResponseError(
                "The answer cited a source that was not provided.",
                provider=provider,
                debug_detail=f"invalid inline citations={sorted(set(bad_inline))} sources={len(chunks)}",
            )
        listed = [n for n in parsed.cited_sources if n in valid]
        dropped = len(parsed.cited_sources) - len(listed)
        if dropped:
            logger.warning("rag_citations_dropped", extra={"dropped": dropped})
        if not parsed.answerable:
            return False, []
        if not parsed.answer.strip():
            raise ProviderResponseError("The LLM returned an empty answer.", provider=provider)
        if not inline:
            raise ProviderResponseError(
                "The answer did not cite any of the provided sources.",
                provider=provider,
                debug_detail=f"listed={len(listed)} inline=0",
            )
        if copies_source_label(parsed.answer, chunks):
            raise ProviderResponseError(
                "The answer copied source metadata instead of citing it.",
                provider=provider,
                debug_detail="label_copy",
            )
        return True, sorted(set(inline) | set(listed))
