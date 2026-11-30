"""Ollama provider talking to the local Ollama REST API via httpx."""

import json
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from app.services.llm.base import (
    ChatMessage,
    LLMProvider,
    LLMResponse,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)

_MAX_DEBUG_CHARS = 300


def _error_text(response: httpx.Response) -> str:
    """Extract Ollama's ``{"error": "..."}`` message, falling back to raw text."""
    try:
        body = response.json()
    except ValueError:
        return response.text[:_MAX_DEBUG_CHARS]
    if isinstance(body, dict) and isinstance(body.get("error"), str):
        return body["error"][:_MAX_DEBUG_CHARS]
    return response.text[:_MAX_DEBUG_CHARS]


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
        options: dict[str, Any] | None = None,
    ) -> None:
        self._model = model
        self._options = dict(options or {})
        self._base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self._base_url, timeout=timeout_seconds, transport=transport
        )

    def get_model_name(self) -> str:
        return self._model

    async def generate(
        self,
        messages: list[ChatMessage],
        schema: type[BaseModel] | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [m.model_dump() for m in messages],
            "stream": False,
        }
        if self._options:
            payload["options"] = dict(self._options)
        if schema is not None:
            # Ollama (>= 0.5) constrains output to a JSON schema via ``format``.
            payload["format"] = schema.model_json_schema()

        try:
            http_response = await self._client.post("/api/chat", json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                "Ollama request timed out.", provider=self.name, debug_detail=type(exc).__name__
            ) from exc
        except httpx.TransportError as exc:
            raise ProviderUnavailableError(
                f"Could not connect to Ollama at {self._base_url}. Is `ollama serve` running?",
                provider=self.name,
                debug_detail=f"{type(exc).__name__}: {exc}"[:_MAX_DEBUG_CHARS],
            ) from exc

        if http_response.is_error:
            raise self._http_error(http_response)

        try:
            body = http_response.json()
            content = body["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ProviderResponseError(
                "Ollama returned a malformed response.", provider=self.name
            ) from exc
        if not isinstance(content, str) or not content:
            raise ProviderResponseError("Ollama returned an empty response.", provider=self.name)
        if body.get("done_reason") == "length":
            raise ProviderResponseError(
                "Ollama response was truncated (reason: length).",
                provider=self.name,
                debug_detail="done_reason=length",
            )

        parsed: BaseModel | None = None
        if schema is not None:
            try:
                parsed = schema.model_validate(json.loads(content))
            except (json.JSONDecodeError, ValidationError) as exc:
                raise ProviderResponseError(
                    "Ollama output did not match the requested schema "
                    f"(model '{self._model}' may not support structured output).",
                    provider=self.name,
                ) from exc

        return LLMResponse(
            content=content,
            parsed=parsed,
            provider=self.name,
            model=body.get("model") or self._model,
        )

    def _http_error(self, response: httpx.Response) -> ProviderUnavailableError | ProviderResponseError:
        upstream = _error_text(response)
        debug = f"status={response.status_code} error={upstream}"
        if response.status_code == 404:
            if "not found" in upstream.lower() and "model" in upstream.lower():
                return ProviderUnavailableError(
                    f"Ollama model '{self._model}' is not available. "
                    f"Run `ollama pull {self._model}`.",
                    provider=self.name,
                    debug_detail=debug,
                )
            return ProviderUnavailableError(
                f"Ollama API endpoint not found at {self._base_url}. Check OLLAMA_BASE_URL.",
                provider=self.name,
                debug_detail=debug,
            )
        return ProviderResponseError(
            f"Ollama returned an error (HTTP {response.status_code}).",
            provider=self.name,
            debug_detail=debug,
        )

    async def aclose(self) -> None:
        await self._client.aclose()
