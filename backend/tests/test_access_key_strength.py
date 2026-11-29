"""API_ACCESS_KEY strength rules for staging/production when guarded endpoints are enabled."""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.config import MIN_ACCESS_KEY_LENGTH, Settings, access_key_weakness
from app.main import create_app
from tests.conftest import STRONG_KEY, make_settings

PROD_ENVS = ["staging", "production"]
_HINT = 'python -c "import secrets; print(secrets.token_urlsafe(32))"'
ENABLED = {"chat_test_endpoint_enabled": True}


def _prod(app_env: str = "production", **overrides: object) -> Settings:
    return make_settings(app_env=app_env, **ENABLED, **overrides)


# --------------------------------------------------------------------------- #
# Startup validation
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("app_env", PROD_ENVS)
def test_missing_key_is_rejected(app_env: str) -> None:
    with pytest.raises(ValidationError, match="API_ACCESS_KEY is required"):
        _prod(app_env)


@pytest.mark.parametrize("app_env", PROD_ENVS)
@pytest.mark.parametrize("empty", ["", "   ", "\t\n"])
def test_empty_key_is_rejected(app_env: str, empty: str) -> None:
    with pytest.raises(ValidationError, match="API_ACCESS_KEY is required"):
        _prod(app_env, api_access_key=empty)


@pytest.mark.parametrize("app_env", PROD_ENVS)
@pytest.mark.parametrize("length", [1, 8, 16, MIN_ACCESS_KEY_LENGTH - 1])
def test_too_short_key_is_rejected(app_env: str, length: int) -> None:
    short = STRONG_KEY[:length]

    with pytest.raises(ValidationError, match="at least 32 characters") as exc:
        _prod(app_env, api_access_key=short)

    assert short not in str(exc.value)


def test_key_is_measured_without_surrounding_whitespace() -> None:
    padded = "  " + STRONG_KEY[: MIN_ACCESS_KEY_LENGTH - 1] + "  "

    with pytest.raises(ValidationError, match="at least 32 characters"):
        _prod(api_access_key=padded)


@pytest.mark.parametrize(
    "placeholder",
    [
        # The values named in the requirement (rejected by length and by content).
        "change-me",
        "your-api-key",
        "test",
        "password",
        "secret",
        # Padded past the length limit: still rejected as placeholders.
        "change-me-change-me-change-me-change-me",
        "your-api-key-goes-here-1234567890abcdef",
        "CHANGE_ME_0123456789_abcdefghijklmnop",
        "test-key-0123456789-abcdefghijklmnopqrs",
        "Password1234567890ABCDEFGHIJKLMNOPQR",
        "my-super-secret-api-key-for-production",
        "replace-me-with-a-real-random-api-key!",
        "example-0123456789-abcdefghijklmnopqrstu",
    ],
)
def test_placeholder_key_is_rejected(placeholder: str) -> None:
    with pytest.raises(ValidationError, match="API_ACCESS_KEY is not acceptable") as exc:
        _prod(api_access_key=placeholder)

    # The fixed generator hint mentions "secrets.token_urlsafe"; exclude it before
    # checking that the supplied value is not echoed.
    message = str(exc.value).replace(_HINT, "")
    assert placeholder not in message


def test_long_placeholders_report_placeholder_reason() -> None:
    assert access_key_weakness("change-me-change-me-change-me-change-me") == (
        "it looks like a placeholder value"
    )


def test_repetitive_key_is_rejected() -> None:
    with pytest.raises(ValidationError, match="too repetitive"):
        _prod(api_access_key="ab" * 20)


@pytest.mark.parametrize("app_env", PROD_ENVS)
def test_valid_key_of_at_least_32_characters_is_accepted(app_env: str) -> None:
    exact = STRONG_KEY[:MIN_ACCESS_KEY_LENGTH]
    assert len(exact) == 32

    for key in (exact, STRONG_KEY, "aZ3$kP9!mQ7@xR2#vT5%nW8^bY4&cU6*dE1(fG0)"):
        settings = _prod(app_env, api_access_key=key)
        assert settings.api_access_key is not None
        assert settings.chat_test_enabled is True


def test_documented_generator_output_passes_rules() -> None:
    # secrets.token_urlsafe(32) gives 43 chars. A random token can (very rarely,
    # ~1 in 40,000) contain "test"; the startup message then says to regenerate.
    import secrets

    results = [access_key_weakness(secrets.token_urlsafe(32)) for _ in range(500)]
    assert results.count(None) >= 495


@pytest.mark.parametrize("app_env", PROD_ENVS)
def test_strength_rules_only_apply_when_a_guarded_feature_is_enabled(app_env: str) -> None:
    # Nothing exposed -> no key required, and a short key is not an error.
    assert make_settings(app_env=app_env).api_access_key is None
    assert make_settings(app_env=app_env, api_access_key="short").api_access_key is not None


@pytest.mark.parametrize("flag", ["documents_api_enabled", "rag_api_enabled"])
def test_strength_rules_apply_to_every_guarded_feature(flag: str) -> None:
    with pytest.raises(ValidationError, match="at least 32 characters"):
        make_settings(app_env="production", api_access_key="short-key", **{flag: True})


# --------------------------------------------------------------------------- #
# Development/test behaviour is unchanged
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("app_env", ["development", "test"])
@pytest.mark.parametrize("key", [None, "", "k", "change-me", "test"])
def test_local_envs_accept_any_or_no_key(app_env: str, key: str | None) -> None:
    settings = make_settings(app_env=app_env, api_access_key=key, **ENABLED)

    assert settings.chat_test_enabled is True


# --------------------------------------------------------------------------- #
# No secret exposure
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "overrides",
    [
        {"app_env": "production", "chat_test_endpoint_enabled": True,
         "api_access_key": "LEAKME-change-me-0123456789-abcdef"},
        {"app_env": "production", "chat_test_endpoint_enabled": True,
         "api_access_key": "LEAKME-short"},
        # Any model-level error must not echo other secrets in the input either.
        {"default_llm_provider": "openai", "api_access_key": "LEAKME-access",
         "qdrant_api_key": "LEAKME-qdrant"},
        {"chunk_size": 500, "chunk_overlap": 600, "openai_api_key": "sk-LEAKME"},
    ],
)
def test_validation_errors_never_contain_secret_values(overrides: dict) -> None:
    with pytest.raises(ValidationError) as exc:
        make_settings(**overrides)

    # str/repr are what tracebacks and logs show. errors() always carries raw
    # input in pydantic unless include_input=False, so code must never log it.
    text = str(exc.value) + repr(exc.value) + str(exc.value.errors(include_input=False))
    assert "LEAKME" not in text


def test_startup_failure_does_not_log_or_raise_the_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("CHAT_TEST_ENDPOINT_ENABLED", "true")
    monkeypatch.setenv("API_ACCESS_KEY", "LEAKME-your-api-key-0123456789abcdef")

    with pytest.raises(ValidationError) as exc:
        with TestClient(create_app()):
            pass

    captured = capsys.readouterr()
    assert "looks like a placeholder" in str(exc.value)
    assert "LEAKME" not in str(exc.value) + captured.out + captured.err


# --------------------------------------------------------------------------- #
# Requests with correct and incorrect X-API-Key
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("app_env", PROD_ENVS)
@pytest.mark.parametrize(
    ("headers", "status_code"),
    [
        ({}, 401),
        ({"X-API-Key": ""}, 401),
        ({"X-API-Key": "wrong"}, 401),
        ({"X-API-Key": STRONG_KEY[:-1]}, 401),  # prefix of the real key
        ({"X-API-Key": STRONG_KEY + "x"}, 401),  # real key plus extra
        ({"X-API-Key": STRONG_KEY.lower()}, 401),  # case matters
        ({"X-API-Key": STRONG_KEY}, 200),
    ],
)
def test_x_api_key_requests(app_env: str, headers: dict, status_code: int) -> None:
    from app.services.llm import LLMResponse
    from tests.test_api import FakeProvider
    from tests.conftest import factory_returning

    fake = FakeProvider(LLMResponse(content="4", provider="ollama", model="m"))
    app = create_app(_prod(app_env, api_access_key=STRONG_KEY), factory_returning(fake))
    with TestClient(app) as client:
        response = client.post("/api/v1/chat/test", json={"message": "hi"}, headers=headers)

    assert response.status_code == status_code
    assert fake.calls == (1 if status_code == 200 else 0)
    assert STRONG_KEY not in response.text


def test_guard_rejects_weak_key_even_if_validation_bypassed() -> None:
    weak = "change-me"
    unsafe = Settings.model_construct(
        **(make_settings().model_dump() | {"app_env": "production",
                                            "chat_test_endpoint_enabled": True})
    )
    unsafe.api_access_key = __import__("pydantic").SecretStr(weak)

    with TestClient(create_app(unsafe)) as client:
        response = client.post(
            "/api/v1/chat/test", json={"message": "hi"}, headers={"X-API-Key": weak}
        )

    assert response.status_code == 404
