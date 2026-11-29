"""Upload validation: bounded reading, filename sanitising, PDF type checks, identity."""

import hashlib
import unicodedata
from dataclasses import dataclass
from typing import Protocol

from app.services.documents.errors import (
    EmptyFileError,
    FileTooLargeError,
    UnsupportedFileTypeError,
)

READ_CHUNK_BYTES = 64 * 1024
# The PDF spec allows the header to appear within the first 1024 bytes.
PDF_MAGIC = b"%PDF-"
PDF_HEADER_SEARCH_BYTES = 1024
MAX_FILENAME_CHARS = 200
DEFAULT_FILENAME = "document.pdf"
# Declared types are advisory (clients often send octet-stream); clearly
# different types are rejected. The magic-byte check is authoritative.
ACCEPTED_CONTENT_TYPES = frozenset(
    {"application/pdf", "application/x-pdf", "application/octet-stream", "binary/octet-stream"}
)


class AsyncReadable(Protocol):
    """Anything with ``async read(size)``, e.g. FastAPI's ``UploadFile``."""

    async def read(self, size: int = -1) -> bytes: ...


@dataclass(frozen=True)
class ValidatedPdf:
    filename: str
    size_bytes: int
    document_id: str  # SHA-256 hex of the exact bytes: the document's identity
    data: bytes


async def read_limited(
    stream: AsyncReadable, max_bytes: int, chunk_size: int = READ_CHUNK_BYTES
) -> bytes:
    """Read ``stream`` in chunks, aborting as soon as more than ``max_bytes`` arrive.

    The declared Content-Length is never trusted; at most ``max_bytes + chunk_size``
    bytes are read before rejecting.
    """
    buffer = bytearray()
    while True:
        chunk = await stream.read(chunk_size)
        if not chunk:
            return bytes(buffer)
        buffer.extend(chunk)
        if len(buffer) > max_bytes:
            raise FileTooLargeError(
                f"File exceeds the maximum upload size of {max_bytes // (1024 * 1024)} MB.",
                debug_detail=f"read>{max_bytes} bytes",
            )


def sanitize_filename(raw: str | None) -> str:
    """Return a display-safe base filename. It is metadata only, never a filesystem path."""
    if not raw:
        return DEFAULT_FILENAME
    name = raw.replace("\\", "/").rsplit("/", 1)[-1]
    name = unicodedata.normalize("NFKC", name)
    name = "".join(ch for ch in name if unicodedata.category(ch)[0] != "C")
    name = " ".join(name.split()).strip(" .")
    if not name:
        return DEFAULT_FILENAME
    if len(name) > MAX_FILENAME_CHARS:
        stem, dot, ext = name.rpartition(".")
        if dot and 0 < len(ext) <= 10:
            name = stem[: MAX_FILENAME_CHARS - len(ext) - 1].rstrip() + "." + ext
        else:
            name = name[:MAX_FILENAME_CHARS]
    return name


def _normalized_content_type(content_type: str | None) -> str | None:
    if not content_type:
        return None
    return content_type.split(";", 1)[0].strip().lower() or None


def validate_pdf(filename: str | None, content_type: str | None, data: bytes) -> ValidatedPdf:
    """Cheap checks before any parsing: extension, declared type, emptiness, magic bytes."""
    safe_name = sanitize_filename(filename)
    if not safe_name.lower().endswith(".pdf"):
        raise UnsupportedFileTypeError("Only PDF files (.pdf) are supported.")

    declared = _normalized_content_type(content_type)
    if declared is not None and declared not in ACCEPTED_CONTENT_TYPES:
        raise UnsupportedFileTypeError(
            "Only PDF files are supported.", debug_detail=f"content_type={declared[:100]}"
        )

    if not data:
        raise EmptyFileError("The uploaded file is empty.")
    if PDF_MAGIC not in data[:PDF_HEADER_SEARCH_BYTES]:
        raise UnsupportedFileTypeError(
            "The file is not a valid PDF (missing PDF header).", debug_detail="no %PDF- header"
        )

    return ValidatedPdf(
        filename=safe_name,
        size_bytes=len(data),
        document_id=hashlib.sha256(data).hexdigest(),
        data=data,
    )
