"""Provider, factory and registry tests. No network access or paid calls."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import openai
import pytest
from pydantic import BaseModel

from app.services.llm import (
    ChatMessage,
    LLMResponse,
    ProviderConfigurationError,
    ProviderRegistry,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    UnsupportedProviderError,
    create_provider,
)
from app.services.llm.ollama_provider import OllamaProvider
from app.services.llm.openai_provider import OpenAIProvider
from tests.conftest import make_settings

MESSAGES = [ChatMessage(role="user", content="What is 2 + 2?")]
_REQ = httpx.Request("POST", "https://api.openai.com/v1/responses")


class Answer(BaseModel):
    value: int


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #


async def test_factory_uses_default_provider() -> None:
    provider = create_provider(make_settings(default_llm_provider="ollama", ollama_model="m1"))

    assert isinstance(provider, OllamaProvider)
    assert provider.get_model_name() == "m1"
    await provider.aclose()


async def test_factory_explicit_selection_overrides_default() -> None:
    settings = make_settings(default_llm_provider="ollama", openai_api_key="sk-x")

    provider = create_provider(settings, "OpenAI")

    assert isinstance(provider, OpenAIProvider)
    assert provider.get_model_name() == settings.openai_model
    await provider.aclose()


def test_factory_rejects_unsupported_provider() -> None:
    with pytest.raises(UnsupportedProviderError, match="Unsupported LLM provider 'gemini'"):
        create_provider(make_settings(), "gemini")


def test_factory_openai_without_key_raises_and_does_not_fall_back() -> None:
    with pytest.raises(ProviderConfigurationError, match="OPENAI_API_KEY is not set") as exc:
        create_provider(make_settings(), "openai")

    assert exc.value.provider == "openai"


def test_factory_error_messages_do_not_leak_secrets() -> None:
    settings = make_settings(openai_api_key="sk-leak-check")

    with pytest.raises(UnsupportedProviderError) as exc:
        create_provider(settings, "nope")

    assert "sk-leak-check" not in str(exc.value)


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #


class _Closable:
    def __init__(self, name: str, fail_close: bool = False) -> None:
        self.name = name
        self.closed = False
        self._fail_close = fail_close

    async def aclose(self) -> None:
        self.closed = True
        if self._fail_close:
            raise RuntimeError("close failed")


async def test_registry_reuses_providers_and_closes_them() -> None:
    created: list[_Closable] = []

    def factory(_settings, name):
        created.append(_Closable(name))
        return created[-1]

    registry = ProviderRegistry(make_settings(), factory)  # type: ignore[arg-type]

    assert registry.get() is registry.get("ollama") is registry.get(" OLLAMA ")
    assert registry.get("openai") is registry.get("openai")
    assert [p.name for p in created] == ["ollama", "openai"]

    await registry.aclose()
    assert all(p.closed for p in created)


async def test_registry_close_failure_does_not_stop_other_closes() -> None:
    providers = {"ollama": _Closable("ollama", fail_close=True), "openai": _Closable("openai")}
    registry = ProviderRegistry(make_settings(), lambda _s, n: providers[n])  # type: ignore[arg-type,return-value]
    registry.get("ollama")
    registry.get("openai")

    await registry.aclose()

    assert providers["openai"].closed is True


def test_registry_does_not_cache_failures() -> None:
    registry = ProviderRegistry(make_settings())

    for _ in range(2):
        with pytest.raises(ProviderConfigurationError):
            registry.get("openai")


# --------------------------------------------------------------------------- #
# OpenAI provider (mocked SDK client)
# --------------------------------------------------------------------------- #


def _openai_with(**responses_methods: AsyncMock) -> tuple[OpenAIProvider, SimpleNamespace]:
    client = SimpleNamespace(responses=SimpleNamespace(**responses_methods), close=AsyncMock())
    return OpenAIProvider(api_key=None, model="gpt-test", client=client), client  # type: ignore[arg-type]


def _resp(**fields: object) -> SimpleNamespace:
    base = {"output_text": "4", "model": "gpt-test", "status": "completed"}
    return SimpleNamespace(**(base | fields))


async def test_openai_text_generation() -> None:
    create = AsyncMock(return_value=_resp(model="gpt-test-2025"))
    provider, _ = _openai_with(create=create)

    result = await provider.generate(MESSAGES)

    assert result == LLMResponse(content="4", provider="openai", model="gpt-test-2025")
    create.assert_awaited_once_with(
        model="gpt-test", input=[{"role": "user", "content": "What is 2 + 2?"}]
    )


async def test_openai_structured_output() -> None:
    parse = AsyncMock(return_value=_resp(output_text='{"value": 4}', output_parsed=Answer(value=4)))
    provider, _ = _openai_with(parse=parse)

    result = await provider.generate(MESSAGES, schema=Answer)

    assert result.parsed == Answer(value=4)
    assert parse.await_args.kwargs["text_format"] is Answer


async def test_openai_structured_output_validation_error_is_translated() -> None:
    # The real SDK raises pydantic.ValidationError (not an OpenAIError) from parse().
    try:
        Answer.model_validate_json("four")
    except Exception as validation_error:  # noqa: BLE001 - capturing the real error type
        error = validation_error
    provider, _ = _openai_with(parse=AsyncMock(side_effect=error))

    with pytest.raises(ProviderResponseError, match="did not match the requested schema"):
        await provider.generate(MESSAGES, schema=Answer)


async def test_openai_structured_output_refusal() -> None:
    provider, _ = _openai_with(parse=AsyncMock(return_value=_resp(output_text="", output_parsed=None)))

    with pytest.raises(ProviderResponseError, match="no structured output"):
        await provider.generate(MESSAGES, schema=Answer)


async def test_openai_incomplete_response_is_an_error() -> None:
    incomplete = _resp(
        output_text="Partial answ",
        status="incomplete",
        incomplete_details=SimpleNamespace(reason="max_output_tokens"),
    )
    provider, _ = _openai_with(create=AsyncMock(return_value=incomplete))

    with pytest.raises(ProviderResponseError, match="incomplete") as exc:
        await provider.generate(MESSAGES)

    assert exc.value.debug_detail == "incomplete_reason=max_output_tokens"


async def test_openai_empty_response() -> None:
    provider, _ = _openai_with(create=AsyncMock(return_value=_resp(output_text="")))

    with pytest.raises(ProviderResponseError, match="empty"):
        await provider.generate(MESSAGES)


def _status_error(cls: type[openai.APIStatusError], code: int) -> openai.APIStatusError:
    response = httpx.Response(code, request=_REQ, headers={"x-request-id": "req_abc"})
    return cls("Incorrect API key provided: sk-abc***xyz", response=response, body=None)


@pytest.mark.parametrize(
    ("sdk_error", "expected"),
    [
        (openai.APITimeoutError(request=_REQ), ProviderTimeoutError),
        (openai.APIConnectionError(request=_REQ), ProviderUnavailableError),
        (_status_error(openai.AuthenticationError, 401), ProviderConfigurationError),
        (_status_error(openai.NotFoundError, 404), ProviderUnavailableError),
        (_status_error(openai.RateLimitError, 429), ProviderUnavailableError),
        (_status_error(openai.InternalServerError, 500), ProviderResponseError),
    ],
)
async def test_openai_errors_are_translated(sdk_error: Exception, expected: type) -> None:
    provider, _ = _openai_with(create=AsyncMock(side_effect=sdk_error))

    with pytest.raises(expected) as exc:
        await provider.generate(MESSAGES)

    assert exc.value.provider == "openai"
    assert exc.value.__cause__ is sdk_error
    # Upstream messages may echo a masked key; neither message nor debug detail repeat it.
    assert "sk-abc" not in exc.value.message
    assert "sk-abc" not in (exc.value.debug_detail or "")


async def test_openai_status_errors_keep_request_id_for_logs() -> None:
    provider, _ = _openai_with(
        create=AsyncMock(side_effect=_status_error(openai.InternalServerError, 500))
    )

    with pytest.raises(ProviderResponseError) as exc:
        await provider.generate(MESSAGES)

    assert exc.value.debug_detail == "status=500 request_id=req_abc"


async def test_openai_aclose_closes_client() -> None:
    provider, client = _openai_with()

    await provider.aclose()

    client.close.assert_awaited_once()


# --------------------------------------------------------------------------- #
# Ollama provider (httpx.MockTransport)
# --------------------------------------------------------------------------- #


def _ollama(handler) -> OllamaProvider:
    return OllamaProvider(
        base_url="http://ollama.test:11434",
        model="llama-test",
        transport=httpx.MockTransport(handler),
    )


async def test_ollama_text_generation() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "llama-test",
                "message": {"role": "assistant", "content": "4"},
                "done_reason": "stop",
            },
        )

    provider = _ollama(handler)
    result = await provider.generate(MESSAGES)
    await provider.aclose()

    assert result == LLMResponse(content="4", provider="ollama", model="llama-test")
    assert seen["path"] == "/api/chat"
    assert seen["body"] == {
        "model": "llama-test",
        "messages": [{"role": "user", "content": "What is 2 + 2?"}],
        "stream": False,
    }


async def test_ollama_structured_output() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["format"] == Answer.model_json_schema()
        return httpx.Response(200, json={"message": {"content": '{"value": 4}'}})

    result = await _ollama(handler).generate(MESSAGES, schema=Answer)

    assert result.parsed == Answer(value=4)
    assert result.model == "llama-test"


async def test_ollama_structured_output_mismatch() -> None:
    provider = _ollama(lambda _: httpx.Response(200, json={"message": {"content": "four"}}))

    with pytest.raises(ProviderResponseError, match="did not match the requested schema"):
        await provider.generate(MESSAGES, schema=Answer)


async def test_ollama_truncated_response_is_an_error() -> None:
    provider = _ollama(
        lambda _: httpx.Response(
            200, json={"message": {"content": "Partial"}, "done_reason": "length"}
        )
    )

    with pytest.raises(ProviderResponseError, match="truncated"):
        await provider.generate(MESSAGES)


async def test_ollama_connection_failure() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(ProviderUnavailableError, match="Could not connect to Ollama") as exc:
        await _ollama(handler).generate(MESSAGES)

    assert exc.value.debug_detail == "ConnectError: connection refused"


async def test_ollama_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(ProviderTimeoutError):
        await _ollama(handler).generate(MESSAGES)


async def test_ollama_model_not_found() -> None:
    provider = _ollama(
        lambda _: httpx.Response(404, json={"error": "model 'llama-test' not found"})
    )

    with pytest.raises(ProviderUnavailableError, match="ollama pull llama-test") as exc:
        await provider.generate(MESSAGES)

    assert exc.value.debug_detail == "status=404 error=model 'llama-test' not found"


async def test_ollama_404_without_model_error_points_at_base_url() -> None:
    provider = _ollama(lambda _: httpx.Response(404, text="404 page not found"))

    with pytest.raises(ProviderUnavailableError, match="Check OLLAMA_BASE_URL"):
        await provider.generate(MESSAGES)


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, json={"error": "boom"}),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"unexpected": True}),
        httpx.Response(200, json={"message": {"content": ""}}),
    ],
)
async def test_ollama_bad_responses(response: httpx.Response) -> None:
    with pytest.raises(ProviderResponseError):
        await _ollama(lambda _: response).generate(MESSAGES)


async def test_ollama_sends_generation_options() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "ok"}, "done_reason": "stop"})

    provider = OllamaProvider(base_url="http://ollama.test:11434", model="m",
                              transport=httpx.MockTransport(handler),
                              options={"num_predict": 512, "temperature": 0.0})
    await provider.generate(MESSAGES)
    await provider.aclose()

    assert seen["options"] == {"num_predict": 512, "temperature": 0.0}


def test_factory_passes_ollama_options_from_settings() -> None:
    from app.core.config import Settings
    from app.services.llm.factory import ollama_options

    assert ollama_options(Settings()) == {"num_predict": 512, "temperature": 0.0}
    assert ollama_options(Settings(ollama_num_predict=64, ollama_temperature=0.2,
                                   ollama_num_ctx=4096)) == {
        "num_predict": 64, "temperature": 0.2, "num_ctx": 4096}
