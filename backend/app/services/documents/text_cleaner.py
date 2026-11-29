"""Conservative text cleaning for extracted PDF pages.

The goal is to remove extraction noise while preserving meaning, especially
for Physics/Chemistry content. Steps, in order:

1. Soft hyphen + line break is rejoined ("conserva\\u00ad\\ntion").
2. Unicode NFKC normalisation, EXCEPT superscript/subscript characters,
   which NFKC would flatten ("x²" -> "x2", "H₂O" -> "H2O") and so change
   meaning. Everything else is NFKC (ligatures, fullwidth forms, compatibility
   spaces, mathematical alphanumerics such as "𝑥" -> "x").
3. Line endings are unified to "\\n"; form feed / vertical tab and Unicode
   line/paragraph separators become "\\n".
4. Control (Cc) and format (Cf) characters are removed, except "\\n", "\\t",
   ZWNJ and ZWJ (needed for correct Devanagari and other Indic rendering).
5. A hyphen at a line end is rejoined only when both neighbours are lowercase
   letters ("conserva-\\ntion" -> "conservation"). Digits, symbols and
   capitals are left alone, so "x -\\n2" or "pH-\\nDependent" are kept.
6. Runs of horizontal whitespace become one space; lines are stripped;
   three or more line breaks collapse to one blank line.
7. Page-number lines are removed: decorated forms ("Page 3", "Page 3 of 10",
   "3 of 10", "- 3 -") on any line; a bare number only when it is the first
   or last line of the page (a bare number mid-page may be real content,
   e.g. a table cell or an answer).
8. Optional, across pages: a first or last line repeated on most pages is
   treated as a running header/footer and removed (see ``clean_pages``).

Mathematical symbols, Greek letters, arrows, operators, punctuation and
non-Latin scripts are never removed.
"""

import re
import unicodedata
from collections import Counter

from app.services.documents.pdf_extractor import PageText

# Superscripts/subscripts (and modifier letters) that NFKC would flatten.
_PROTECTED = re.compile("([²³¹⁰-₟ᴬ-ᵪ]+)")
_KEEP_FORMAT = {"‌", "‍"}  # ZWNJ, ZWJ
_SOFT_HYPHEN_BREAK = re.compile(r"­[^\S\n]*\n[^\S\n]*")
_LINE_END_HYPHEN = re.compile(r"(\w)-[^\S\n]*\n[^\S\n]*(\w)")
_HSPACE = re.compile(r"[^\S\n]+")
_MANY_BREAKS = re.compile(r"\n{3,}")
_BARE_NUMBER = re.compile(r"\d{1,4}")
_DECORATED_PAGE_NUMBER = re.compile(
    r"(?:page\s*\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?|\d{1,4}\s+of\s+\d{1,4}|[-–—]\s*\d{1,4}\s*[-–—])",
    re.IGNORECASE,
)

# Repeated header/footer detection thresholds.
EDGE_MIN_PAGES = 3  # need at least this many non-empty pages to decide
EDGE_MIN_FRACTION = 0.6  # line must appear on >= 60% of non-empty pages
EDGE_MAX_LINE_CHARS = 120  # running headers are short
EDGE_MIN_LINE_CHARS = 4  # too-short lines are too ambiguous to remove


def _nfkc_preserving_scripts(text: str) -> str:
    parts = _PROTECTED.split(text)
    # Odd indices are protected runs (captured by the split).
    return "".join(p if i % 2 else unicodedata.normalize("NFKC", p) for i, p in enumerate(parts))


def _drop_control(text: str) -> str:
    out = []
    for ch in text:
        if ch in "\n\t":
            out.append(ch)
            continue
        cat = unicodedata.category(ch)
        if cat == "Cc" or (cat == "Cf" and ch not in _KEEP_FORMAT):
            continue
        out.append(ch)
    return "".join(out)


def _join_hyphen(match: re.Match[str]) -> str:
    left, right = match.group(1), match.group(2)
    if left.islower() and right.islower():
        return left + right
    return match.group(0)


def _is_page_number_line(line: str, *, at_edge: bool) -> bool:
    if _DECORATED_PAGE_NUMBER.fullmatch(line):
        return True
    return at_edge and _BARE_NUMBER.fullmatch(line) is not None


def _strip_page_numbers(lines: list[str]) -> list[str]:
    content = [i for i, line in enumerate(lines) if line]
    edges = {content[0], content[-1]} if content else set()
    return [
        line
        for i, line in enumerate(lines)
        if not (line and _is_page_number_line(line, at_edge=i in edges))
    ]


def _normalize(text: str) -> str:
    """Steps 1-6: character and whitespace normalisation (no line removal)."""
    text = _SOFT_HYPHEN_BREAK.sub("", text)
    text = _nfkc_preserving_scripts(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub("[\x0b\x0c  \x85]", "\n", text)
    text = _drop_control(text)
    text = _LINE_END_HYPHEN.sub(_join_hyphen, text)
    lines = [_HSPACE.sub(" ", line).strip() for line in text.split("\n")]
    return "\n".join(lines)


def _finish(lines: list[str]) -> str:
    return _MANY_BREAKS.sub("\n\n", "\n".join(lines)).strip()


def clean_text(text: str) -> str:
    """Clean one page of text (steps 1-7). Safe for empty/whitespace input."""
    if not text or not text.strip():
        return ""
    return _finish(_strip_page_numbers(_normalize(text).split("\n")))


def _edge_key(line: str) -> str:
    # Digits masked so "Chapter 3 | Page 12" and "Chapter 3 | Page 13" match.
    return re.sub(r"\d+", "#", line.casefold())


def _edge_lines(lines: list[str]) -> tuple[int | None, int | None]:
    content = [i for i, line in enumerate(lines) if line]
    if not content:
        return None, None
    return content[0], (content[-1] if len(content) > 1 else None)


def _repeated_keys(pages_lines: list[list[str]], which: int) -> set[str]:
    counts: Counter[str] = Counter()
    non_empty = 0
    for lines in pages_lines:
        idx = _edge_lines(lines)[which]
        if _edge_lines(lines)[0] is not None:
            non_empty += 1
        if idx is None:
            continue
        line = lines[idx]
        if EDGE_MIN_LINE_CHARS <= len(line) <= EDGE_MAX_LINE_CHARS:
            counts[_edge_key(line)] += 1
    if non_empty < EDGE_MIN_PAGES:
        return set()
    needed = max(2, EDGE_MIN_FRACTION * non_empty)
    return {key for key, n in counts.items() if n >= needed}


def clean_pages(pages: list[PageText], *, remove_repeated_edges: bool = True) -> list[PageText]:
    """Clean every page, keeping one entry per page with its original number.

    With ``remove_repeated_edges``, a page's first (or last) line is removed
    when the same line, digits ignored, is the first (or last) line of at
    least 60% of the non-empty pages and there are at least 3 such pages.
    Only one line per edge is considered, and only lines of 4-120 characters,
    to avoid deleting genuine content.
    """
    pages_lines = [
        _strip_page_numbers(_normalize(p.text).split("\n")) if p.text.strip() else []
        for p in pages
    ]
    if remove_repeated_edges:
        headers = _repeated_keys(pages_lines, 0)
        footers = _repeated_keys(pages_lines, 1)
        for lines in pages_lines:
            top, bottom = _edge_lines(lines)
            if bottom is not None and _edge_key(lines[bottom]) in footers:
                lines[bottom] = ""
            if top is not None and _edge_key(lines[top]) in headers:
                lines[top] = ""
    return [PageText(page_number=p.page_number, text=_finish(lines)) for p, lines in zip(pages, pages_lines, strict=True)]
