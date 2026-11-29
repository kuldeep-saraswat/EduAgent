"""ASGI middleware bounding request bodies on upload routes.

Starlette parses (and spools) the whole multipart body before a route runs,
so the route's own bounded read cannot stop a huge upload from being
received. This middleware counts body bytes as they arrive and aborts with
413 once a limit is passed, whether or not Content-Length was sent. A
declared Content-Length above the limit is rejected immediately (it is only
used to reject early, never trusted to accept).
"""

from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

from fastapi import HTTPException, status

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
ASGIApp = Callable[[Scope, Callable[[], Awaitable[Message]], Callable[[Message], Awaitable[None]]], Awaitable[None]]

# Multipart framing and form fields on top of the file itself.
MULTIPART_OVERHEAD_BYTES = 64 * 1024


class BodyTooLargeError(HTTPException):
    def __init__(self, limit_mb: int) -> None:
        super().__init__(
            status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File exceeds the maximum upload size of {limit_mb} MB.",
        )


class UploadSizeLimitMiddleware:
    """``limit_mb`` is read per request (settings are resolved in the lifespan)."""

    def __init__(self, app: ASGIApp, *, path: str, limit_mb: Callable[[], int | None]) -> None:
        self.app = app
        self.path = path
        self._limit_mb = limit_mb

    async def __call__(self, scope: Scope, receive, send) -> None:  # type: ignore[no-untyped-def]
        limit_mb = self._limit_mb()
        if (
            limit_mb is None
            or scope["type"] != "http"
            or scope.get("method") != "POST"
            or scope.get("path", "").rstrip("/") != self.path
        ):
            await self.app(scope, receive, send)
            return
        max_body_bytes = limit_mb * 1024 * 1024 + MULTIPART_OVERHEAD_BYTES

        for name, value in scope.get("headers", []):
            if name == b"content-length":
                try:
                    declared = int(value)
                except ValueError:
                    declared = 0
                if declared > max_body_bytes:
                    await _send_413(send, limit_mb)
                    return

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > max_body_bytes:
                    # Raised inside body parsing; FastAPI re-raises HTTPException as is.
                    raise BodyTooLargeError(limit_mb)
            return message

        await self.app(scope, limited_receive, send)


async def _send_413(send, limit_mb: int) -> None:  # type: ignore[no-untyped-def]
    body = (
        b'{"error":"file_too_large","detail":"File exceeds the maximum upload size of '
        + str(limit_mb).encode()
        + b' MB."}'
    )
    await send(
        {
            "type": "http.response.start",
            "status": 413,
            "headers": [(b"content-type", b"application/json"), (b"connection", b"close")],
        }
    )
    await send({"type": "http.response.body", "body": body})
