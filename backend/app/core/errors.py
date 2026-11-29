"""Base exception shared by all external-provider error families.

LLM, embedding and vector-store errors all derive from ``ProviderError`` so a
single FastAPI handler can map them to HTTP responses consistently.
"""


class ProviderError(Exception):
    """An error raised by (or about) an external provider.

    ``message`` is written for API clients and never contains secrets.
    ``debug_detail`` carries the underlying cause (status codes, request IDs,
    upstream error text) for server-side logs only; it is never returned to clients.
    """

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        debug_detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.provider = provider
        self.debug_detail = debug_detail
