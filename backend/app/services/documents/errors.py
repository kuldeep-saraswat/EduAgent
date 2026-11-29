"""Errors raised while validating and processing uploaded documents.

These describe problems with client input (or local processing capacity), not
external providers, so they are separate from ``ProviderError``. Messages are
safe to return to clients: they never include document content or filenames.
``debug_detail`` is for server-side logs only. ``code`` is a stable,
machine-readable reason. HTTP status mapping lives in app/main.py.
"""


class DocumentError(Exception):
    code = "document_error"

    def __init__(self, message: str, *, debug_detail: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.debug_detail = debug_detail


class FileTooLargeError(DocumentError):
    code = "file_too_large"


class UnsupportedFileTypeError(DocumentError):
    code = "unsupported_file_type"


class EmptyFileError(DocumentError):
    code = "empty_file"


class MalformedPdfError(DocumentError):
    code = "malformed_pdf"


class EncryptedPdfError(DocumentError):
    code = "encrypted_pdf"


class TooManyPagesError(DocumentError):
    code = "too_many_pages"


class NoExtractableTextError(DocumentError):
    code = "no_extractable_text"


class ExtractionLimitError(DocumentError):
    """Extracted text or a decompressed stream exceeded a configured limit."""

    code = "extraction_limit_exceeded"


class ExtractionTimeoutError(DocumentError):
    code = "extraction_timeout"


class ExtractionBusyError(DocumentError):
    """All extraction slots are in use (server capacity, not a client error)."""

    code = "extraction_busy"


class DuplicateDocumentError(DocumentError):
    """The same bytes (same SHA-256) are already indexed or being indexed."""

    code = "duplicate_document"

    def __init__(self, document_id: str) -> None:
        super().__init__("This document has already been uploaded.")
        self.document_id = document_id


class DocumentNotFoundError(DocumentError):
    code = "document_not_found"
