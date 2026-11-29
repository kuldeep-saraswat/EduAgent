"""Page-aware PDF text extraction with bounded resource use.

Resource protection (what is and is not guaranteed)
---------------------------------------------------
* Input size: bounded before this module by ``read_limited`` (MAX_UPLOAD_MB).
* Page count: checked from the page tree BEFORE any text is extracted.
* Extracted text: the running total is checked after every page, so
  extraction stops at the first page that crosses MAX_EXTRACTED_CHARS instead
  of extracting the whole document first. A single page's text is produced in
  full before it can be counted; its size is bounded by pypdf's own
  per-stream decompression caps (75 MB per stream in pypdf 6.x, raising
  ``LimitReachedError``), which are relied on and not modified.
* Time: ``PDF_PROCESSING_TIMEOUT_SECONDS`` is a *deadline*. The worker thread
  checks it before parsing the page tree and between pages, and stops
  itself when it has passed. ``extract_async`` additionally stops *waiting*
  a short grace period after the deadline. Python cannot forcibly terminate a
  thread: ``asyncio.to_thread`` + ``wait_for`` only abandons the wait. If a
  single page (or the initial parse) runs long inside pypdf, that thread keeps
  running until pypdf returns, and only then notices the deadline.
* Concurrency: at most ``max_concurrency`` extractions run at once. A slot is
  held by the worker thread itself and released only when that thread really
  finishes, so abandoned (timed-out) threads still count and cannot pile up.
  If no slot frees up before the deadline, ``ExtractionBusyError`` is raised.
* Memory: the PDF bytes are wrapped in a ``BytesIO`` view (no extra copy by
  this module); extracted text is held once, page by page.

A hard CPU-time guarantee would need a separate process that can be killed;
that is deliberately not used here.

Nothing in this module logs or returns document content; error messages are
generic and only ``debug_detail`` (server-side) names exception types.
"""

import asyncio
import io
import threading
import time
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pypdf import PasswordType, PdfReader
from pypdf.errors import LimitReachedError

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

if TYPE_CHECKING:
    from app.core.config import Settings

# Fewer non-whitespace characters than this across the whole document is
# treated as "no extractable text" (e.g. scanned or image-only PDFs).
MIN_TEXT_CHARS = 20
MAX_TITLE_CHARS = 200
DEFAULT_TIMEOUT_GRACE_SECONDS = 1.0


@dataclass(frozen=True)
class PageText:
    page_number: int  # 1-based, matches the page as shown in PDF viewers
    text: str


@dataclass(frozen=True)
class ExtractedPdf:
    page_count: int
    pages: list[PageText]  # one entry per page, in order (empty text if none)
    total_chars: int
    failed_pages: list[int]  # pages whose text could not be extracted
    title: str | None  # from PDF metadata, sanitised; may be None


class PdfExtractor:
    """Extracts per-page text within configured limits. Create once and reuse."""

    def __init__(
        self,
        *,
        max_pages: int,
        max_chars: int,
        timeout_seconds: float,
        max_concurrency: int = 2,
        timeout_grace_seconds: float = DEFAULT_TIMEOUT_GRACE_SECONDS,
    ) -> None:
        if min(max_pages, max_chars, max_concurrency) < 1 or timeout_seconds <= 0:
            raise ValueError("PdfExtractor limits must be positive.")
        self.max_pages = max_pages
        self.max_chars = max_chars
        self.timeout_seconds = timeout_seconds
        self._grace = timeout_grace_seconds
        self._slots = threading.BoundedSemaphore(max_concurrency)

    @classmethod
    def from_settings(cls, settings: "Settings") -> "PdfExtractor":
        return cls(
            max_pages=settings.max_pdf_pages,
            max_chars=settings.max_extracted_chars,
            timeout_seconds=settings.pdf_processing_timeout_seconds,
            max_concurrency=settings.max_concurrent_pdf_extractions,
        )

    # ------------------------------------------------------------------ async

    async def extract_async(self, data: bytes) -> ExtractedPdf:
        """Extract in a worker thread, bounded by the deadline and concurrency limit."""
        deadline = time.monotonic() + self.timeout_seconds
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self._extract_with_slot, data, deadline),
                timeout=self.timeout_seconds + self._grace,
            )
        except TimeoutError as exc:
            # Only the wait is abandoned; the thread stops at its next deadline check.
            raise ExtractionTimeoutError(
                "PDF processing took too long.", debug_detail="wait abandoned"
            ) from exc

    def _extract_with_slot(self, data: bytes, deadline: float) -> ExtractedPdf:
        if not self._slots.acquire(timeout=max(0.0, deadline - time.monotonic())):
            raise ExtractionBusyError(
                "The server is busy processing other documents. Please retry shortly."
            )
        try:
            return self.extract(data, deadline=deadline)
        finally:
            self._slots.release()

    # ------------------------------------------------------------------- sync

    def extract(self, data: bytes, *, deadline: float | None = None) -> ExtractedPdf:
        """Synchronous extraction. ``deadline`` is a ``time.monotonic()`` value."""
        if deadline is None:
            deadline = time.monotonic() + self.timeout_seconds

        reader = self._load_reader(data)
        self._check_deadline(deadline)
        page_count = self._page_count(reader)

        pages: list[PageText] = []
        failed: list[int] = []
        total = 0
        for index in range(page_count):
            self._check_deadline(deadline)
            number = index + 1
            try:
                text = self._page_text(reader, index)
            except LimitReachedError as exc:
                raise ExtractionLimitError(
                    "The PDF contains content that exceeds processing limits.",
                    debug_detail=f"LimitReachedError on page {number}",
                ) from exc
            except DocumentError:
                raise
            except Exception:  # noqa: BLE001 - untrusted parser; one bad page is not fatal
                failed.append(number)
                text = ""
            total += len(text)
            if total > self.max_chars:
                raise ExtractionLimitError(
                    f"The PDF contains more than {self.max_chars:,} characters of text.",
                    debug_detail=f"limit reached at page {number}",
                )
            pages.append(PageText(page_number=number, text=text))

        if failed and len(failed) == page_count:
            raise MalformedPdfError(
                "Text could not be read from any page of the PDF.",
                debug_detail=f"all {page_count} pages failed",
            )
        if sum(len("".join(p.text.split())) for p in pages) < MIN_TEXT_CHARS:
            raise NoExtractableTextError(
                "No extractable text was found. Scanned or image-only PDFs are not "
                "supported (OCR is not available)."
            )
        return ExtractedPdf(
            page_count=page_count,
            pages=pages,
            total_chars=total,
            failed_pages=failed,
            title=self._title(reader),
        )

    # --------------------------------------------------------------- helpers

    @staticmethod
    def _page_text(reader: PdfReader, index: int) -> str:
        return reader.pages[index].extract_text() or ""

    @staticmethod
    def _check_deadline(deadline: float) -> None:
        if time.monotonic() > deadline:
            raise ExtractionTimeoutError(
                "PDF processing took too long.", debug_detail="deadline passed"
            )

    @staticmethod
    def _load_reader(data: bytes) -> PdfReader:
        try:
            reader = PdfReader(io.BytesIO(data), strict=False)
        except LimitReachedError as exc:
            raise ExtractionLimitError(
                "The PDF contains content that exceeds processing limits.",
                debug_detail="LimitReachedError while opening",
            ) from exc
        except Exception as exc:  # noqa: BLE001 - untrusted parser
            raise MalformedPdfError(
                "The PDF is corrupted or could not be read.",
                debug_detail=type(exc).__name__,
            ) from exc

        if reader.is_encrypted:
            # Owner-password-only PDFs (empty user password) are readable. Anything
            # else, or ciphers needing an absent crypto library, is rejected.
            try:
                result = reader.decrypt("")
            except Exception as exc:  # noqa: BLE001
                raise EncryptedPdfError(
                    "Password-protected or encrypted PDFs are not supported.",
                    debug_detail=type(exc).__name__,
                ) from exc
            if result == PasswordType.NOT_DECRYPTED:
                raise EncryptedPdfError("Password-protected or encrypted PDFs are not supported.")
        return reader

    def _page_count(self, reader: PdfReader) -> int:
        try:
            count = len(reader.pages)
        except LimitReachedError as exc:
            raise ExtractionLimitError(
                "The PDF contains content that exceeds processing limits.",
                debug_detail="LimitReachedError reading page tree",
            ) from exc
        except Exception as exc:  # noqa: BLE001 - untrusted parser
            raise MalformedPdfError(
                "The PDF is corrupted or could not be read.",
                debug_detail=f"page tree: {type(exc).__name__}",
            ) from exc
        if count == 0:
            raise MalformedPdfError("The PDF has no pages.")
        if count > self.max_pages:
            raise TooManyPagesError(
                f"The PDF has {count} pages; the maximum is {self.max_pages}."
            )
        return count

    @staticmethod
    def _title(reader: PdfReader) -> str | None:
        try:
            raw = reader.metadata.title if reader.metadata else None
        except Exception:  # noqa: BLE001 - metadata is optional and untrusted
            return None
        if not raw:
            return None
        title = "".join(ch for ch in str(raw) if unicodedata.category(ch)[0] != "C")
        title = " ".join(title.split())[:MAX_TITLE_CHARS]
        return title or None
