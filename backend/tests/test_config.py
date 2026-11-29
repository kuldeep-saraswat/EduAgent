from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import ENV_FILE, Settings, get_settings
from tests.conftest import STRONG_KEY, make_settings


def test_defaults_are_sensible() -> None:
    settings = make_settings()

    assert settings.default_llm_provider == "ollama"
    assert settings.app_env == "development"
    assert settings.log_level == "INFO"
    assert str(settings.ollama_base_url) == "http://localhost:11434/"
    assert settings.openai_api_key is None
    assert settings.openai_configured is False
    assert settings.api_access_key is None


def test_reads_environment_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEFAULT_LLM_PROVIDER", "OpenAI")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-123")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-test")
    monkeypatch.setenv("LOG_LEVEL", "debug")

    settings = get_settings()

    assert settings.default_llm_provider == "openai"
    assert settings.openai_model == "gpt-test"
    assert settings.log_level == "DEBUG"
    assert settings.openai_api_key is not None
    assert settings.openai_api_key.get_secret_value() == "sk-test-123"


def test_env_file_path_is_independent_of_working_directory() -> None:
    assert ENV_FILE.is_absolute()
    assert ENV_FILE == Path(__file__).resolve().parents[1] / ".env"


def test_env_file_is_loaded(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("OLLAMA_MODEL=from-dotenv\nAPP_ENV=staging\n", encoding="utf-8")

    settings = Settings(_env_file=env)  # type: ignore[call-arg]

    assert settings.ollama_model == "from-dotenv"
    assert settings.app_env == "staging"


def test_env_example_loads_unchanged() -> None:
    example = Path(__file__).resolve().parents[1] / ".env.example"

    settings = Settings(_env_file=example)  # type: ignore[call-arg]

    assert settings.openai_api_key is None  # placeholder must not count as configured
    assert settings.api_access_key is None
    assert settings.chat_test_endpoint_enabled is None
    assert settings.chat_test_enabled is True


def test_openai_default_without_key_fails_with_clear_message() -> None:
    with pytest.raises(ValidationError, match="OPENAI_API_KEY is required"):
        make_settings(default_llm_provider="openai")


def test_blank_api_key_is_treated_as_missing() -> None:
    with pytest.raises(ValidationError, match="OPENAI_API_KEY is required"):
        make_settings(default_llm_provider="openai", openai_api_key="   ")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("default_llm_provider", "anthropic"),
        ("log_level", "VERBOSE"),
        ("app_env", "qa"),
        ("ollama_base_url", "not a url"),
        ("llm_timeout_seconds", 0),
    ],
)
def test_invalid_values_are_rejected(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        make_settings(**{field: value})


def test_secrets_are_masked() -> None:
    settings = make_settings(openai_api_key="sk-super-secret", api_access_key="access-secret")

    for text in (repr(settings), settings.model_dump_json()):
        assert "sk-super-secret" not in text
        assert "access-secret" not in text


@pytest.mark.parametrize(
    ("app_env", "override", "key", "enabled"),
    [
        ("development", None, None, True),
        ("test", None, None, True),
        ("development", False, None, False),
        ("staging", None, None, False),
        ("production", None, None, False),
        ("production", False, "k", False),
        ("production", True, STRONG_KEY, True),
        ("staging", True, STRONG_KEY, True),
    ],
)
def test_chat_test_enabled(app_env: str, override: bool | None, key: str | None, enabled: bool) -> None:
    settings = make_settings(
        app_env=app_env, chat_test_endpoint_enabled=override, api_access_key=key
    )

    assert settings.chat_test_enabled is enabled


@pytest.mark.parametrize("app_env", ["staging", "production"])
def test_enabling_chat_test_outside_local_env_requires_api_key(app_env: str) -> None:
    with pytest.raises(ValidationError, match="API_ACCESS_KEY is required"):
        make_settings(app_env=app_env, chat_test_endpoint_enabled=True)


@pytest.mark.parametrize("blank", ["", "   "])
def test_blank_api_access_key_does_not_satisfy_production_requirement(blank: str) -> None:
    with pytest.raises(ValidationError, match="API_ACCESS_KEY is required"):
        make_settings(app_env="production", chat_test_endpoint_enabled=True, api_access_key=blank)


@pytest.mark.parametrize(
    ("app_env", "requires_auth"),
    [("development", False), ("test", False), ("staging", True), ("production", True)],
)
def test_requires_api_auth(app_env: str, requires_auth: bool) -> None:
    assert make_settings(app_env=app_env).requires_api_auth is requires_auth


@pytest.mark.parametrize(
    ("app_env", "exposed"),
    [("development", True), ("test", True), ("staging", False), ("production", False)],
)
def test_expose_error_details(app_env: str, exposed: bool) -> None:
    assert make_settings(app_env=app_env).expose_error_details is exposed


def test_settings_are_cached() -> None:
    assert get_settings() is get_settings()
