"""API tests against real app instances (lifespan included). No network access."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.services.llm import (
    LLMProvider,
    LLMResponse,
    ProviderConfigurationError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    UnsupportedProviderError,
)
from app.services.llm.ollama_provider import OllamaProvider
from tests.conftest import STRONG_KEY, factory_returning, make_settings


class FakeProvider(LLMProvider):
    name = "fake"

    def __init__(self, result: LLMResponse | Exception) -> None:
        self._result = result
        self.calls = 0
        self.closed = False

    def get_model_name(self) -> str:
        return "fake-model"

    async def generate(self, messages, schema=None) -> LLMResponse:
        self.calls += 1
        if isinstance(self._result, Exception):
            raise self._result
        return self._result

    async def aclose(self) -> None:
        self.closed = True


OK = LLMResponse(content="4", provider="ollama", model="llama-test")


# --------------------------------------------------------------------------- #
# Lifespan
# --------------------------------------------------------------------------- #


def test_lifespan_initialises_state_and_closes_providers() -> None:
    fake = FakeProvider(OK)
    settings = make_settings()
    app = create_app(settings, factory_returning(fake))

    with TestClient(app) as client:
        assert app.state.settings is settings
        client.post("/api/v1/chat/test", json={"message": "hi"})
        client.post("/api/v1/chat/test", json={"message": "hi again"})
        assert fake.closed is False

    assert fake.calls == 2
    assert fake.closed is True


def test_startup_fails_fast_on_invalid_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEFAULT_LLM_PROVIDER", "openai")  # no OPENAI_API_KEY

    with pytest.raises(Exception, match="OPENAI_API_KEY is required"):
        with TestClient(create_app()):
            pass


# --------------------------------------------------------------------------- #
# /api/v1/models
# --------------------------------------------------------------------------- #


def test_models_endpoint_reports_status_without_secrets(client_factory) -> None:
    settings = make_settings(openai_api_key="sk-hidden", openai_model="gpt-x")

    response = client_factory(settings).get("/api/v1/models")

    assert response.status_code == 200
    assert response.json() == {
        "default_provider": "ollama",
        "providers": [
            {"name": "openai", "model": "gpt-x", "requires_api_key": True, "status": "configured"},
            {
                "name": "ollama",
                "model": "llama3.2",
                "requires_api_key": False,
                "status": "not_checked",
            },
        ],
    }
    assert "sk-hidden" not in response.text


def test_models_endpoint_reports_missing_openai_key(client_factory) -> None:
    providers = client_factory().get("/api/v1/models").json()["providers"]

    assert providers[0]["status"] == "missing_api_key"


# --------------------------------------------------------------------------- #
# /api/v1/chat/test
# --------------------------------------------------------------------------- #


def test_chat_test_success(client_factory) -> None:
    response = client_factory(provider_factory=factory_returning(FakeProvider(OK))).post(
        "/api/v1/chat/test", json={"message": "What is 2 + 2?"}
    )

    assert response.status_code == 200
    data = response.json()
    assert data["response"] == "4"
    assert data["provider"] == "ollama"
    assert data["model"] == "llama-test"
    assert data["latency_ms"] >= 0


def test_chat_test_end_to_end_through_real_factory_and_ollama_provider(client_factory) -> None:
    """Route -> service -> registry -> OllamaProvider -> (mocked) HTTP."""
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"model": "llama-e2e", "message": {"content": "Hello!"}})

    def factory(settings, name):
        assert name == "ollama"
        return OllamaProvider(
            base_url=str(settings.ollama_base_url),
            model=settings.ollama_model,
            transport=httpx.MockTransport(handler),
        )

    client = client_factory(make_settings(ollama_model="llama-e2e"), factory)
    response = client.post("/api/v1/chat/test", json={"message": "  Say hello  "})

    assert response.status_code == 200
    assert response.json()["response"] == "Hello!"
    assert response.json()["model"] == "llama-e2e"
    assert seen["url"] == "http://localhost:11434/api/chat"
    assert seen["body"]["messages"] == [{"role": "user", "content": "Say hello"}]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"message": ""},
        {"message": "   "},
        {"message": "x" * 4001},
        {"message": "hi", "provider": "gemini"},
        {"message": "hi", "unknown_field": 1},
    ],
)
def test_chat_test_invalid_request(client_factory, payload: dict) -> None:
    fake = FakeProvider(OK)

    response = client_factory(provider_factory=factory_returning(fake)).post(
        "/api/v1/chat/test", json=payload
    )

    assert response.status_code == 422
    assert fake.calls == 0


def test_chat_test_accepts_max_length_unicode_message(client_factory) -> None:
    response = client_factory(provider_factory=factory_returning(FakeProvider(OK))).post(
        "/api/v1/chat/test", json={"message": "न" * 4000}
    )

    assert response.status_code == 200


_ERRORS = [
    (ProviderConfigurationError("OpenAI not configured", provider="openai"), 503),
    (ProviderUnavailableError("Ollama at http://internal:11434 down", provider="ollama"), 503),
    (ProviderTimeoutError("timed out", provider="ollama"), 504),
    (ProviderResponseError("bad output", provider="ollama"), 502),
    (UnsupportedProviderError("unsupported"), 400),
]


@pytest.mark.parametrize(("error", "status_code"), _ERRORS)
def test_chat_test_maps_provider_errors(client_factory, error, status_code: int) -> None:
    response = client_factory(provider_factory=factory_returning(FakeProvider(error))).post(
        "/api/v1/chat/test", json={"message": "hi"}
    )

    assert response.status_code == status_code
    assert response.json() == {
        "error": type(error).__name__,
        "detail": error.message,
        "provider": error.provider,
    }


@pytest.mark.parametrize("app_env", ["staging", "production"])
def test_error_details_are_generic_outside_development(client_factory, app_env: str) -> None:
    error = ProviderUnavailableError("Ollama at http://internal:11434 down", provider="ollama")
    settings = make_settings(app_env=app_env, chat_test_endpoint_enabled=True, api_access_key=STRONG_KEY)

    response = client_factory(settings, factory_returning(FakeProvider(error))).post(
        "/api/v1/chat/test", json={"message": "hi"}, headers={"X-API-Key": STRONG_KEY}
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "The LLM provider is currently unavailable."
    assert "internal" not in response.text


def test_chat_test_missing_openai_key_returns_503_without_fallback(client_factory) -> None:
    # Real factory: requesting OpenAI without a key must not fall back to Ollama.
    response = client_factory().post(
        "/api/v1/chat/test", json={"message": "hi", "provider": "openai"}
    )

    assert response.status_code == 503
    assert response.json()["error"] == "ProviderConfigurationError"
    assert response.json()["provider"] == "openai"


# --------------------------------------------------------------------------- #
# Access control
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("app_env", ["staging", "production"])
def test_chat_test_disabled_by_default_outside_local_env(client_factory, app_env: str) -> None:
    fake = FakeProvider(OK)
    # Even with a key configured, the endpoint stays off unless explicitly enabled.
    client = client_factory(
        make_settings(app_env=app_env, api_access_key="k"), factory_returning(fake)
    )

    response = client.post("/api/v1/chat/test", json={"message": "hi"}, headers={"X-API-Key": "k"})
    unknown = client.post("/api/v1/does-not-exist", json={"message": "hi"})

    assert response.status_code == 404
    # Indistinguishable from a route that does not exist: no configuration revealed.
    assert response.json() == unknown.json() == {"detail": "Not Found"}
    assert fake.calls == 0


def test_development_allows_unauthenticated_access(client_factory) -> None:
    client = client_factory(make_settings(app_env="development"), factory_returning(FakeProvider(OK)))

    assert client.post("/api/v1/chat/test", json={"message": "hi"}).status_code == 200


@pytest.mark.parametrize(
    ("headers", "status_code"),
    [({}, 401), ({"X-API-Key": ""}, 401), ({"X-API-Key": "wrong"}, 401), ({"X-API-Key": STRONG_KEY}, 200)],
)
def test_production_enabled_endpoint_requires_api_key(
    client_factory, headers: dict, status_code: int
) -> None:
    fake = FakeProvider(OK)
    settings = make_settings(
        app_env="production", chat_test_endpoint_enabled=True, api_access_key=STRONG_KEY
    )
    client = client_factory(settings, factory_returning(fake))

    response = client.post("/api/v1/chat/test", json={"message": "hi"}, headers=headers)

    assert response.status_code == status_code
    assert fake.calls == (1 if status_code == 200 else 0)
    assert STRONG_KEY not in response.text


def test_production_startup_refuses_enabled_endpoint_without_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("CHAT_TEST_ENDPOINT_ENABLED", "true")

    with pytest.raises(Exception, match="API_ACCESS_KEY is required"):
        with TestClient(create_app()):
            pass


def test_guard_denies_unauthenticated_production_even_if_validation_bypassed(
    client_factory,
) -> None:
    # Defence in depth: settings built without validation must still not open the endpoint.
    unsafe = Settings.model_construct(
        **(make_settings().model_dump() | {"app_env": "production", "chat_test_endpoint_enabled": True})
    )
    fake = FakeProvider(OK)
    client = client_factory(unsafe, factory_returning(fake))

    response = client.post("/api/v1/chat/test", json={"message": "hi"})

    assert response.status_code == 404
    assert fake.calls == 0


@pytest.mark.parametrize(
    ("headers", "status_code"),
    [({}, 401), ({"X-API-Key": "wrong"}, 401), ({"X-API-Key": "s3cret"}, 200)],
)
def test_chat_test_requires_api_key_when_configured(
    client_factory, headers: dict, status_code: int
) -> None:
    fake = FakeProvider(OK)
    client = client_factory(make_settings(api_access_key="s3cret"), factory_returning(fake))

    response = client.post("/api/v1/chat/test", json={"message": "hi"}, headers=headers)

    assert response.status_code == status_code
    assert fake.calls == (1 if status_code == 200 else 0)
    assert "s3cret" not in response.text


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #


def test_logs_are_json_and_never_contain_secrets(client_factory, capsys) -> None:
    settings = make_settings(openai_api_key="sk-log-leak", api_access_key="access-leak")
    error = ProviderResponseError("bad", provider="ollama", debug_detail="status=500 req=1")
    client = client_factory(settings, factory_returning(FakeProvider(error)))

    client.post("/api/v1/chat/test", json={"message": "hi"}, headers={"X-API-Key": "access-leak"})
    client.post("/api/v1/chat/test", json={"message": "hi", "provider": "openai"},
                headers={"X-API-Key": "access-leak"})

    out = capsys.readouterr().out
    records = [json.loads(line) for line in out.splitlines() if line.strip()]
    assert any(r["message"] == "app_started" for r in records)
    error_logs = [r for r in records if r["message"] == "llm_error"]
    assert error_logs and error_logs[0]["debug_detail"] == "status=500 req=1"
    assert "sk-log-leak" not in out
    assert "access-leak" not in out
