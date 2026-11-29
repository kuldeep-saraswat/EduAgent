"""OpenAI provider built on the official SDK's Responses API."""

import openai
from pydantic import BaseModel, SecretStr, ValidationError

from app.services.llm.base import (
    ChatMessage,
    LLMProvider,
    LLMResponse,
    ProviderConfigurationError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)


def _status_detail(exc: openai.APIStatusError) -> str:
    # Only status code and request id: SDK messages can echo a (masked) API key.
    return f"status={exc.status_code} request_id={exc.request_id}"


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(
        self,
        api_key: SecretStr | None,
        model: str,
        timeout_seconds: float = 60.0,
        client: openai.AsyncOpenAI | None = None,
    ) -> None:
        if client is None and api_key is None:
            raise ProviderConfigurationError(
                "OpenAI provider is not configured: OPENAI_API_KEY is not set.",
                provider=self.name,
            )
        self._model = model
        # A single retry for transient failures; avoids silently multiplying paid calls.
        self._client = client or openai.AsyncOpenAI(
            api_key=api_key.get_secret_value() if api_key else None,
            timeout=timeout_seconds,
            max_retries=1,
        )

    def get_model_name(self) -> str:
        return self._model

    async def generate(
        self,
        messages: list[ChatMessage],
        schema: type[BaseModel] | None = None,
    ) -> LLMResponse:
        input_items = [m.model_dump() for m in messages]
        parsed: BaseModel | None = None
        try:
            if schema is None:
                response = await self._client.responses.create(
                    model=self._model, input=input_items
                )
            else:
                response = await self._client.responses.parse(
                    model=self._model, input=input_items, text_format=schema
                )
                parsed = response.output_parsed
        except openai.APITimeoutError as exc:
            raise ProviderTimeoutError("OpenAI request timed out.", provider=self.name) from exc
        except openai.APIConnectionError as exc:
            raise ProviderUnavailableError(
                "Could not connect to the OpenAI API.",
                provider=self.name,
                debug_detail=type(exc.__cause__ or exc).__name__,
            ) from exc
        except openai.AuthenticationError as exc:
            raise ProviderConfigurationError(
                "OpenAI rejected the API key. Check OPENAI_API_KEY.",
                provider=self.name,
                debug_detail=_status_detail(exc),
            ) from exc
        except openai.NotFoundError as exc:
            raise ProviderUnavailableError(
                f"OpenAI model '{self._model}' was not found or is not accessible.",
                provider=self.name,
                debug_detail=_status_detail(exc),
            ) from exc
        except openai.RateLimitError as exc:
            raise ProviderUnavailableError(
                "OpenAI rate limit or quota exceeded.",
                provider=self.name,
                debug_detail=_status_detail(exc),
            ) from exc
        except openai.APIStatusError as exc:
            raise ProviderResponseError(
                f"OpenAI API returned an error (HTTP {exc.status_code}).",
                provider=self.name,
                debug_detail=_status_detail(exc),
            ) from exc
        except ValidationError as exc:
            # responses.parse() validates output with Pydantic; this is not an OpenAIError.
            raise ProviderResponseError(
                "OpenAI output did not match the requested schema.",
                provider=self.name,
                debug_detail=f"{exc.error_count()} validation error(s)",
            ) from exc
        except openai.OpenAIError as exc:
            # e.g. LengthFinishReasonError, ContentFilterFinishReasonError.
            raise ProviderResponseError(
                "OpenAI response could not be processed.",
                provider=self.name,
                debug_detail=type(exc).__name__,
            ) from exc

        if getattr(response, "status", None) == "incomplete":
            details = getattr(response, "incomplete_details", None)
            reason = getattr(details, "reason", None) or "unknown"
            raise ProviderResponseError(
                f"OpenAI response was incomplete (reason: {reason}).",
                provider=self.name,
                debug_detail=f"incomplete_reason={reason}",
            )
        if schema is not None and parsed is None:
            raise ProviderResponseError(
                "OpenAI returned no structured output (the model may have refused).",
                provider=self.name,
            )
        content = response.output_text
        if not content:
            raise ProviderResponseError("OpenAI returned an empty response.", provider=self.name)
        return LLMResponse(
            content=content,
            parsed=parsed,
            provider=self.name,
            model=getattr(response, "model", None) or self._model,
        )

    async def aclose(self) -> None:
        await self._client.close()
