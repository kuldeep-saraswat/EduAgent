"""Stage 1: page-aware PDF extraction and resource protection."""

import asyncio
import builtins
import logging
import os
import threading
import time
from pathlib import Path

import pytest

from app.services.documents.errors import (
    DocumentError,
    EncryptedPdfError,
    ExtractionBusyError,
    ExtractionLimitError,
    ExtractionTimeoutError,
    MalformedPdfError,
    NoExtractableTextError,
    TooManyPagesError,
)
from app.services.documents.pdf_extractor import ExtractedPdf, PageText, PdfExtractor
from app.services.documents.validation import validate_pdf
from tests.conftest import make_settings
from tests.pdf_factory import encrypted_pdf, image_only_pdf, text_pdf, unicode_font

PAGES = [
    "Page one: Newton's first law describes inertia.",
    "Page two: the first law of thermodynamics conserves energy.",
    "Page three: Snell's law relates angles of refraction.",
]
GOOD = text_pdf(PAGES, title="Physics Notes")
MARK = "CONFIDENTIALMARK"


def extractor(**overrides) -> PdfExtractor:
    params = {"max_pages": 300, "max_chars": 2_000_000, "timeout_seconds": 30.0}
    return PdfExtractor(**(params | overrides))


# --------------------------------------------------------------------------- #
# Valid extraction
# --------------------------------------------------------------------------- #


def test_multi_page_extraction_is_page_aware() -> None:
    result = extractor().extract(GOOD)

    assert isinstance(result, ExtractedPdf)
    assert result.page_count == 3
    assert [p.page_number for p in result.pages] == [1, 2, 3]
    assert [p.text for p in result.pages] == PAGES
    assert result.total_chars == sum(len(t) for t in PAGES)
    assert result.failed_pages == []
    assert result.title == "Physics Notes"


def test_blank_page_keeps_numbering() -> None:
    result = extractor().extract(text_pdf([PAGES[0], "", PAGES[2]]))

    assert [(p.page_number, p.text) for p in result.pages] == [
        (1, PAGES[0]),
        (2, ""),
        (3, PAGES[2]),
    ]


def test_page_text_is_immutable() -> None:
    page = PageText(page_number=1, text="x")
    with pytest.raises(AttributeError):
        page.text = "y"  # type: ignore[misc]


def test_missing_title_is_none() -> None:
    assert extractor().extract(text_pdf(PAGES)).title is None


def test_title_is_sanitised() -> None:
    result = extractor().extract(text_pdf(PAGES, title="  Bad\x00\x07  Title\n" + "t" * 500))

    assert result.title is not None
    assert result.title.startswith("Bad Title")
    assert len(result.title) == 200


@pytest.mark.skipif(unicode_font() is None, reason="no Unicode TrueType font available")
def test_unicode_text_round_trips() -> None:
    text = "Greek: Δx·Δp ≥ ħ/2. Accents: é ü ñ ç. Symbols: → ∑ √ π ∞. Quote: “ok”"

    result = extractor().extract(text_pdf([text], font_path=unicode_font()))

    assert result.pages[0].text == text


def test_owner_password_only_pdf_is_readable() -> None:
    result = extractor().extract(encrypted_pdf(GOOD, user_password=""))

    assert [p.text for p in result.pages] == PAGES


async def test_async_extraction_matches_sync() -> None:
    assert await extractor().extract_async(GOOD) == extractor().extract(GOOD)


def test_from_settings_uses_configured_limits() -> None:
    ex = PdfExtractor.from_settings(
        make_settings(max_pdf_pages=7, max_extracted_chars=5000,
                      pdf_processing_timeout_seconds=3, max_concurrent_pdf_extractions=4)
    )

    assert (ex.max_pages, ex.max_chars, ex.timeout_seconds) == (7, 5000, 3)


@pytest.mark.parametrize(
    "kwargs",
    [{"max_pages": 0}, {"max_chars": 0}, {"timeout_seconds": 0}, {"max_concurrency": 0}],
)
def test_invalid_limits_are_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        extractor(**kwargs)


# --------------------------------------------------------------------------- #
# Rejections
# --------------------------------------------------------------------------- #


def test_encrypted_pdf_is_rejected() -> None:
    with pytest.raises(EncryptedPdfError, match="encrypted"):
        extractor().extract(encrypted_pdf(GOOD, user_password="s3cret-user-pw"))


@pytest.mark.parametrize(
    "data",
    [
        GOOD[: len(GOOD) // 3],
        GOOD[: 2 * len(GOOD) // 3],
        b"%PDF-1.7\n" + b"\x00garbage" * 200,
        b"%PDF-1.4",
    ],
    ids=["truncated-third", "truncated-two-thirds", "header-then-garbage", "header-only"],
)
def test_corrupted_pdf_is_rejected(data: bytes) -> None:
    with pytest.raises(MalformedPdfError, match="corrupted"):
        extractor().extract(data)


def test_page_count_limit_checked_before_text_extraction(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(PdfExtractor, "_page_text", staticmethod(lambda r, i: calls.append(i)))

    with pytest.raises(TooManyPagesError, match="4 pages; the maximum is 3"):
        extractor(max_pages=3).extract(text_pdf(PAGES + ["extra page"]))

    assert calls == []  # rejected without extracting any page


def test_page_count_at_limit_is_allowed() -> None:
    assert extractor(max_pages=3).extract(GOOD).page_count == 3


def test_extracted_text_limit_stops_early(monkeypatch) -> None:
    seen = []
    real = PdfExtractor._page_text

    def counting(reader, index):
        seen.append(index)
        return real(reader, index)

    monkeypatch.setattr(PdfExtractor, "_page_text", staticmethod(counting))
    pages = [f"Page {i}: " + "lorem ipsum " * 40 for i in range(10)]  # ~490 chars each

    with pytest.raises(ExtractionLimitError, match="more than 1,000 characters"):
        extractor(max_chars=1000).extract(text_pdf(pages))

    assert len(seen) == 3  # stopped at the page crossing the limit, not after all 10


def test_text_exactly_at_limit_is_allowed() -> None:
    total = sum(len(t) for t in PAGES)

    assert extractor(max_chars=total).extract(GOOD).total_chars == total


def test_pypdf_decompression_limit_is_reported_as_limit(monkeypatch) -> None:
    from pypdf.errors import LimitReachedError

    def boom(reader, index):
        raise LimitReachedError("decompressed stream too large")

    monkeypatch.setattr(PdfExtractor, "_page_text", staticmethod(boom))

    with pytest.raises(ExtractionLimitError, match="exceeds processing limits"):
        extractor().extract(GOOD)


@pytest.mark.parametrize(
    "data", [image_only_pdf(), text_pdf(["", ""]), text_pdf([" . ", "-"])],
    ids=["image-only", "blank-pages", "punctuation-only"],
)
def test_no_extractable_text_is_rejected(data: bytes) -> None:
    with pytest.raises(NoExtractableTextError, match="Scanned or image-only"):
        extractor().extract(data)


def test_one_failing_page_is_tolerated_and_reported(monkeypatch) -> None:
    real = PdfExtractor._page_text

    def flaky(reader, index):
        if index == 1:
            raise KeyError("broken content stream")
        return real(reader, index)

    monkeypatch.setattr(PdfExtractor, "_page_text", staticmethod(flaky))

    result = extractor().extract(GOOD)

    assert result.failed_pages == [2]
    assert [p.text for p in result.pages] == [PAGES[0], "", PAGES[2]]


def test_all_pages_failing_is_malformed(monkeypatch) -> None:
    monkeypatch.setattr(
        PdfExtractor, "_page_text", staticmethod(lambda r, i: (_ for _ in ()).throw(ValueError()))
    )

    with pytest.raises(MalformedPdfError, match="any page"):
        extractor().extract(GOOD)


# --------------------------------------------------------------------------- #
# Time and concurrency bounds
# --------------------------------------------------------------------------- #


def _slow_pages(monkeypatch, seconds: float, processed: list[int]) -> None:
    def slow(reader, index):
        time.sleep(seconds)
        processed.append(index)
        return f"Page {index + 1} has enough text to count as real content."

    monkeypatch.setattr(PdfExtractor, "_page_text", staticmethod(slow))


def test_deadline_stops_work_between_pages(monkeypatch) -> None:
    processed: list[int] = []
    _slow_pages(monkeypatch, 0.05, processed)
    many = text_pdf([f"p{i}" for i in range(40)])

    with pytest.raises(ExtractionTimeoutError):
        extractor(timeout_seconds=0.3).extract(many)

    assert 0 < len(processed) < 40  # the thread itself stopped early


async def test_async_cooperative_timeout(monkeypatch) -> None:
    processed: list[int] = []
    _slow_pages(monkeypatch, 0.05, processed)
    many = text_pdf([f"p{i}" for i in range(40)])

    with pytest.raises(ExtractionTimeoutError):
        await extractor(timeout_seconds=0.3).extract_async(many)

    assert len(processed) < 40


async def test_async_wait_is_abandoned_but_thread_is_not_killed(monkeypatch) -> None:
    """A single slow page overruns the deadline: the caller stops waiting, the thread
    finishes its page (it cannot be killed) and then stops at the next check."""
    finished = threading.Event()

    def stuck(reader, index):
        time.sleep(0.6)
        finished.set()
        return "Enough text here to count as content for this page."

    monkeypatch.setattr(PdfExtractor, "_page_text", staticmethod(stuck))
    ex = extractor(timeout_seconds=0.1, timeout_grace_seconds=0.1)

    start = time.monotonic()
    with pytest.raises(ExtractionTimeoutError):
        await ex.extract_async(GOOD)
    waited = time.monotonic() - start

    assert waited < 0.5  # caller released after deadline + grace
    assert not finished.is_set()  # ...while the page was still running
    assert await asyncio.to_thread(finished.wait, 2.0)  # thread ran to completion


async def test_abandoned_thread_keeps_its_slot_until_it_finishes(monkeypatch) -> None:
    release = threading.Event()

    def blocked(reader, index):
        release.wait(5)
        return "Enough text here to count as content for this page."

    monkeypatch.setattr(PdfExtractor, "_page_text", staticmethod(blocked))
    ex = extractor(timeout_seconds=0.1, timeout_grace_seconds=0.05, max_concurrency=1)

    with pytest.raises(ExtractionTimeoutError):
        await ex.extract_async(GOOD)  # thread still running and holding the only slot

    with pytest.raises(ExtractionBusyError, match="busy"):
        await ex.extract_async(GOOD)  # no new thread can start

    release.set()
    await asyncio.sleep(0.2)
    monkeypatch.undo()
    assert (await ex.extract_async(GOOD)).page_count == 3  # slot freed after finishing


async def test_concurrency_is_bounded(monkeypatch) -> None:
    active = 0
    peak = 0
    lock = threading.Lock()

    def tracked(reader, index):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.05)
        with lock:
            active -= 1
        return "Enough text here to count as content for this page."

    monkeypatch.setattr(PdfExtractor, "_page_text", staticmethod(tracked))
    ex = extractor(max_concurrency=2, timeout_seconds=10)

    results = await asyncio.gather(*(ex.extract_async(GOOD) for _ in range(6)))

    assert len(results) == 6
    assert peak <= 2


# --------------------------------------------------------------------------- #
# No persistence, no content leakage
# --------------------------------------------------------------------------- #


async def test_no_files_are_written(monkeypatch, tmp_path: Path) -> None:
    writes: list[str] = []
    real_open, real_os_open = builtins.open, os.open

    def guarded_open(file, mode="r", *args, **kwargs):
        if any(flag in mode for flag in "wax+"):
            writes.append(str(file))
        return real_open(file, mode, *args, **kwargs)

    def guarded_os_open(path, flags, *args, **kwargs):
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
            writes.append(str(path))
        return real_os_open(path, flags, *args, **kwargs)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(os, "open", guarded_os_open)

    validated = validate_pdf("notes.pdf", "application/pdf", GOOD)
    await extractor().extract_async(validated.data)
    extractor().extract(GOOD)

    assert writes == []
    assert list(tmp_path.iterdir()) == []


def test_modules_never_open_files() -> None:
    import app.services.documents.pdf_extractor as ex_mod
    import app.services.documents.validation as val_mod

    import re

    for module in (ex_mod, val_mod):
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert not re.search(r"(?<![\w.])open\(", source), module.__name__
        for forbidden in ("tempfile", "write_bytes", "write_text", ".save(", "os.open"):
            assert forbidden not in source, (module.__name__, forbidden)


FAILING_INPUTS = {
    "encrypted": encrypted_pdf(text_pdf([MARK * 3]), user_password="pw"),
    "image-only": image_only_pdf(),
    "corrupted": text_pdf([MARK * 3])[:300],
    "too-many-pages": text_pdf([MARK] * 5),
    "too-much-text": text_pdf([MARK * 40] * 3),
}


@pytest.mark.parametrize("kind", list(FAILING_INPUTS))
def test_errors_and_logs_contain_no_document_content(kind: str, caplog) -> None:
    caplog.set_level(logging.DEBUG)

    with pytest.raises(DocumentError) as exc:
        extractor(max_pages=3, max_chars=200).extract(FAILING_INPUTS[kind])

    err = exc.value
    text = f"{err.message} {err} {err.debug_detail} {err.__cause__!r}"
    assert MARK not in text
    assert MARK not in caplog.text


def test_successful_extraction_logs_no_content(caplog) -> None:
    caplog.set_level(logging.DEBUG)

    extractor().extract(text_pdf([MARK + " appears in the body text of this page."]))

    assert MARK not in caplog.text
