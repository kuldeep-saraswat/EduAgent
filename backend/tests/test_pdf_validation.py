"""Stage 1: upload validation (size, type, magic bytes, filename, identity)."""

import hashlib

import pytest

from app.services.documents.errors import (
    DocumentError,
    EmptyFileError,
    FileTooLargeError,
    UnsupportedFileTypeError,
)
from app.services.documents.validation import (
    DEFAULT_FILENAME,
    MAX_FILENAME_CHARS,
    read_limited,
    sanitize_filename,
    validate_pdf,
)
from tests.pdf_factory import text_pdf

PDF = text_pdf(["Validation fixture page."])


class ChunkStream:
    """Async stream that serves data in fixed chunks and records how much was read."""

    def __init__(self, data: bytes, chunk: int = 1000) -> None:
        self._data = data
        self._chunk = chunk
        self.bytes_served = 0

    async def read(self, size: int = -1) -> bytes:
        n = self._chunk if size < 0 else min(size, self._chunk)
        out = self._data[self.bytes_served : self.bytes_served + n]
        self.bytes_served += len(out)
        return out


# --------------------------------------------------------------------------- #
# Bounded reading
# --------------------------------------------------------------------------- #


async def test_read_limited_returns_everything_within_limit() -> None:
    stream = ChunkStream(PDF, chunk=500)

    assert await read_limited(stream, max_bytes=len(PDF), chunk_size=500) == PDF


async def test_read_limited_rejects_oversize_and_stops_early() -> None:
    data = b"%PDF-" + b"x" * 10_000_000  # ~10 MB available
    stream = ChunkStream(data, chunk=64 * 1024)

    with pytest.raises(FileTooLargeError) as exc:
        await read_limited(stream, max_bytes=1024 * 1024, chunk_size=64 * 1024)

    # Stopped right after crossing 1 MB, not after reading all ~10 MB.
    assert stream.bytes_served <= 1024 * 1024 + 64 * 1024
    assert "maximum upload size of 1 MB" in exc.value.message


async def test_read_limited_exact_limit_is_allowed() -> None:
    data = b"a" * 4096
    assert await read_limited(ChunkStream(data), max_bytes=4096) == data


async def test_read_limited_ignores_declared_length() -> None:
    """There is no Content-Length parameter at all: only bytes actually read count."""

    class LyingStream(ChunkStream):
        headers = {"content-length": "10"}

    with pytest.raises(FileTooLargeError):
        await read_limited(LyingStream(b"x" * 5000), max_bytes=100)


# --------------------------------------------------------------------------- #
# Type checks
# --------------------------------------------------------------------------- #


def test_valid_pdf_passes_and_computes_sha256() -> None:
    result = validate_pdf("notes.pdf", "application/pdf", PDF)

    assert result.filename == "notes.pdf"
    assert result.size_bytes == len(PDF)
    assert result.document_id == hashlib.sha256(PDF).hexdigest()
    assert len(result.document_id) == 64
    assert result.data is PDF  # no copy made


def test_sha256_is_content_identity_not_filename() -> None:
    a = validate_pdf("a.pdf", None, PDF)
    b = validate_pdf("completely-different.pdf", None, PDF)
    c = validate_pdf("a.pdf", None, PDF + b"\n")

    assert a.document_id == b.document_id
    assert a.document_id != c.document_id


@pytest.mark.parametrize("name", ["notes.txt", "notes.pdf.exe", "notes", "notes.docx", "pdf"])
def test_wrong_extension_is_rejected(name: str) -> None:
    with pytest.raises(UnsupportedFileTypeError, match=r"\.pdf"):
        validate_pdf(name, "application/pdf", PDF)


@pytest.mark.parametrize("name", ["NOTES.PDF", "Notes.Pdf"])
def test_extension_check_is_case_insensitive(name: str) -> None:
    assert validate_pdf(name, None, PDF).filename == name


@pytest.mark.parametrize(
    "content_type", ["image/png", "text/plain", "application/msword", "text/html; charset=utf-8"]
)
def test_clearly_wrong_mime_type_is_rejected(content_type: str) -> None:
    with pytest.raises(UnsupportedFileTypeError):
        validate_pdf("notes.pdf", content_type, PDF)


@pytest.mark.parametrize(
    "content_type",
    [None, "", "application/pdf", "APPLICATION/PDF", "application/x-pdf",
     "application/octet-stream", "application/pdf; name=notes.pdf"],
)
def test_advisory_mime_types_are_accepted(content_type: str | None) -> None:
    assert validate_pdf("notes.pdf", content_type, PDF).size_bytes == len(PDF)


def test_correct_mime_type_does_not_prove_pdf() -> None:
    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100

    with pytest.raises(UnsupportedFileTypeError, match="missing PDF header"):
        validate_pdf("photo.pdf", "application/pdf", png)


@pytest.mark.parametrize(
    "data",
    [b"PDF-1.4 no percent", b"%PDX-1.4", b"hello world", b"\x00" * 2000 + b"%PDF-1.4"],
)
def test_invalid_magic_bytes_are_rejected(data: bytes) -> None:
    with pytest.raises(UnsupportedFileTypeError):
        validate_pdf("x.pdf", "application/pdf", data)


def test_magic_bytes_within_first_1024_bytes_are_accepted() -> None:
    assert validate_pdf("x.pdf", None, b"\n\n  junk  \n" + PDF).size_bytes > len(PDF)


def test_empty_upload_is_rejected() -> None:
    with pytest.raises(EmptyFileError):
        validate_pdf("x.pdf", "application/pdf", b"")


# --------------------------------------------------------------------------- #
# Filename sanitising
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("notes.pdf", "notes.pdf"),
        ("../../etc/passwd.pdf", "passwd.pdf"),
        ("..\\..\\Windows\\System32\\evil.pdf", "evil.pdf"),
        ("/abs/path/file.pdf", "file.pdf"),
        ("C:\\Users\\me\\file.pdf", "file.pdf"),
        ("bad\x00name\x07.pdf", "badname.pdf"),
        ("line\nbreak\r\t.pdf", "linebreak.pdf"),
        ("  spaced   out  .pdf  ", "spaced out .pdf"),
        ("ｆｕｌｌｗｉｄｔｈ.pdf", "fullwidth.pdf"),
        ("नोट्स.pdf", "नोट्स.pdf"),
        ("\u202egnp.pdf", "gnp.pdf"),  # right-to-left override (format char) removed
        ("", DEFAULT_FILENAME),
        (None, DEFAULT_FILENAME),
        ("../", DEFAULT_FILENAME),
        ("...", DEFAULT_FILENAME),
    ],
)
def test_sanitize_filename(raw: str | None, expected: str) -> None:
    assert sanitize_filename(raw) == expected


def test_long_filename_is_truncated_keeping_extension() -> None:
    name = sanitize_filename("a" * 500 + ".pdf")

    assert len(name) == MAX_FILENAME_CHARS
    assert name.endswith(".pdf")


def test_path_traversal_name_is_never_a_path() -> None:
    result = validate_pdf("../../secrets/../x.pdf", None, PDF)

    assert "/" not in result.filename and "\\" not in result.filename
    assert result.filename == "x.pdf"


# --------------------------------------------------------------------------- #
# Error hygiene
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("name", "ctype", "data"),
    [
        ("SECRET-NAME.txt", None, PDF),
        ("SECRET-NAME.pdf", "image/png", PDF),
        ("SECRET-NAME.pdf", None, b"SECRET-CONTENT not a pdf"),
        ("SECRET-NAME.pdf", None, b""),
    ],
)
def test_errors_do_not_echo_filename_or_content(name: str, ctype: str | None, data: bytes) -> None:
    with pytest.raises(DocumentError) as exc:
        validate_pdf(name, ctype, data)

    text = exc.value.message + str(exc.value)
    assert "SECRET" not in text
    assert exc.value.code in {"unsupported_file_type", "empty_file"}


def test_document_errors_are_not_provider_errors() -> None:
    from app.core.errors import ProviderError

    assert not issubclass(DocumentError, ProviderError)
