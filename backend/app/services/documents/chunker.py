"""Deterministic, page-aware chunking of cleaned page text.

Offset semantics
----------------
``char_start``/``char_end`` are a half-open range ``[char_start, char_end)``
into the CLEANED text of that one page (the ``PageText.text`` passed in),
measured in Python ``str`` indices (Unicode code points). For every chunk::

    page_text[chunk.char_start:chunk.char_end] == chunk.text

Chunks never start or end with whitespace and never span two pages.

Algorithm (per page)
--------------------
From ``start``, if the rest fits in ``chunk_size`` it becomes the last chunk.
Otherwise the end is the LAST boundary inside the window
``[start + min_len, start + chunk_size]``, trying in order: paragraph break,
sentence end, line break, any whitespace; if none exists the text is cut at
exactly ``chunk_size`` (only possible for a run of characters with no
whitespace, so only then is a word split). ``min_len = max(chunk_size // 2, chunk_overlap + 1)`` keeps
chunks from being tiny and guarantees progress.

The next chunk starts ``chunk_overlap`` characters before the previous end,
moved forward to the start of a word (never past the previous end) and past
whitespace. Each chunk therefore ends strictly after the previous one, so
the loop always terminates and no chunk duplicates or contains another.
Overlap is therefore *at most* ``chunk_overlap`` characters (less when it
is snapped to a word start). After a hard cut (a word longer than the
window) the overlap is exactly ``chunk_overlap`` characters, since that word
is already split.
"""

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from app.services.documents.pdf_extractor import PageText

if TYPE_CHECKING:
    from app.core.config import Settings

_PARAGRAPH = re.compile(r"\n\s*\n")
# Sentence end: terminal punctuation (incl. Devanagari danda), optional closing
# quotes/brackets, then whitespace. The boundary is placed after the closers.
_SENTENCE = re.compile(r"[.!?।॥][\"'”’)\]]*(?=\s)")
_LINE = re.compile(r"\n")
_SPACE = re.compile(r"\s")


@dataclass(frozen=True)
class Chunk:
    text: str
    page_number: int  # 1-based PDF page, from Stage 1's PageText
    chunk_index: int  # 0-based, document-wide, in page then position order
    char_start: int  # inclusive offset into the cleaned page text
    char_end: int  # exclusive offset into the cleaned page text


class TextChunker:
    def __init__(self, *, chunk_size: int, chunk_overlap: int) -> None:
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._min_len = max(chunk_size // 2, chunk_overlap + 1)

    @classmethod
    def from_settings(cls, settings: "Settings") -> "TextChunker":
        return cls(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)

    def chunk_pages(self, pages: list[PageText]) -> list[Chunk]:
        """Chunk each page independently; indices are global and deterministic."""
        chunks: list[Chunk] = []
        for page in pages:
            for start, end in self.spans(page.text):
                chunks.append(
                    Chunk(
                        text=page.text[start:end],
                        page_number=page.page_number,
                        chunk_index=len(chunks),
                        char_start=start,
                        char_end=end,
                    )
                )
        return chunks

    def spans(self, text: str) -> list[tuple[int, int]]:
        """Return ``(start, end)`` spans for one page's text."""
        n = len(text)
        spans: list[tuple[int, int]] = []
        start = self._skip_space(text, 0, n)
        while start < n:
            if n - start <= self.chunk_size:
                spans.append((start, self._trim_end(text, start, n)))
                break
            end = self._find_end(text, start)
            spans.append((start, end))
            start = self._next_start(text, start, end)
        return spans

    def _find_end(self, text: str, start: int) -> int:
        """Exclusive end of the chunk beginning at ``start`` (never ends in space).

        A boundary is used only if it ends > ``start + chunk_overlap``, which
        makes each chunk end strictly after the previous one. The hard cut is
        trimmed too; if that leaves it <= the overlap floor, everything up to
        the cut is whitespace and ``_next_start`` resumes after it.
        """
        lo, hi = start + self._min_len, start + self.chunk_size
        floor = start + self.chunk_overlap
        window = text[lo:hi + 1]  # +1: a boundary right at the window edge counts
        for pattern, use_end in (
            (_PARAGRAPH, False), (_SENTENCE, True), (_LINE, False), (_SPACE, False)
        ):
            for m in reversed(list(pattern.finditer(window))):
                pos = lo + (m.end() if use_end else m.start())
                if pos > hi:
                    continue
                pos = self._trim_end(text, start, pos)
                if pos > floor:
                    return pos
        # No usable boundary: hard cut at chunk_size (trailing space trimmed).
        return self._trim_end(text, start, hi)

    def _next_start(self, text: str, start: int, end: int) -> int:
        nxt = end - self.chunk_overlap
        hard_cut = end < len(text) and not text[end].isspace()
        # Do not begin mid-word: move forward to the next word start (<= end).
        # After a hard cut the word is already split, so the overlap is kept as is.
        if not hard_cut and not text[nxt - 1].isspace():
            while nxt < end and not text[nxt].isspace():
                nxt += 1
        nxt = self._skip_space(text, nxt, len(text))
        if nxt > start:
            return nxt
        return self._skip_space(text, end, len(text))

    @staticmethod
    def _trim_end(text: str, start: int, end: int) -> int:
        while end > start and text[end - 1].isspace():
            end -= 1
        return end

    @staticmethod
    def _skip_space(text: str, i: int, n: int) -> int:
        while i < n and text[i].isspace():
            i += 1
        return i
