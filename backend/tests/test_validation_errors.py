"""422 responses never reflect submitted values, but keep location/message/type."""

import json

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ValidationError

from app.main import create_app, safe_validation_errors
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.llm import (
    ChatMessage,
    LLMResponse,
    ProviderTimeoutError,
)
from tests.conftest import STRONG_KEY, factory_returning, make_settings
from tests.test_api import OK, FakeProvider

MARK = "SUBMITTED-VALUE-7f3a"  # appears in every submitted value we check for


@pytest.fixture
def dev_client(client_factory) -> TestClient:
    return client_factory(provider_factory=factory_returning(FakeProvider(OK)))


@pytest.fixture
def prod_client(client_factory) -> TestClient:
    settings = make_settings(
        app_env="production", chat_test_endpoint_enabled=True, api_access_key=STRONG_KEY
    )
    return client_factory(settings, factory_returning(FakeProvider(OK)))


def _details(response) -> list[dict]:
    assert response.status_code == 422
    body = response.json()
    assert set(body) == {"detail"}
    return body["detail"]


# --------------------------------------------------------------------------- #
# Submitted values are not reflected
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "payload",
    [
        {"message": MARK * 300},                                   # too long
        {"message": "hi", "extra": MARK},                          # extra field value
        {"message": "hi", "provider": MARK},                       # bad literal
        {"message": ["not", "a", MARK]},                           # wrong type
        {"message": {"nested": MARK}},                             # wrong type (object)
        {"message": "hi", "provider": "openai", "api_key": MARK},  # credential-looking field
    ],
)
@pytest.mark.parametrize("which", ["dev", "prod"])
def test_invalid_fields_are_not_reflected(request, payload: dict, which: str) -> None:
    client = request.getfixturevalue(f"{which}_client")
    headers = {"X-API-Key": STRONG_KEY} if which == "prod" else {}

    response = client.post("/api/v1/chat/test", json=payload, headers=headers)

    details = _details(response)
    assert MARK not in response.text
    assert STRONG_KEY not in response.text
    for item in details:
        assert set(item) <= {"loc", "msg", "type"}
        assert "input" not in item and "ctx" not in item and "url" not in item


def test_malformed_json_body_is_not_reflected(dev_client: TestClient) -> None:
    response = dev_client.post(
        "/api/v1/chat/test",
        content='{"message": "' + MARK + '" ,,, }',
        headers={"Content-Type": "application/json"},
    )

    details = _details(response)
    assert MARK not in response.text
    assert details[0]["type"] == "json_invalid"
    assert details[0]["loc"][0] == "body"


def test_nothing_is_logged_for_validation_errors(dev_client: TestClient, capsys) -> None:
    capsys.readouterr()  # drop startup logs

    dev_client.post("/api/v1/chat/test", json={"message": MARK * 300, "extra": MARK})

    captured = capsys.readouterr()
    assert MARK not in captured.out + captured.err


# --------------------------------------------------------------------------- #
# Useful information remains
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("payload", "loc", "type_", "msg_fragment"),
    [
        ({}, ["body", "message"], "missing", "Field required"),
        ({"message": "x" * 4001}, ["body", "message"], "string_too_long", "at most 4000"),
        ({"message": ""}, ["body", "message"], "string_too_short", "at least 1"),
        ({"message": "   "}, ["body", "message"], "value_error", "must not be blank"),
        ({"message": "hi", "provider": "gemini"}, ["body", "provider"], "literal_error",
         "'openai' or 'ollama'"),
        ({"message": "hi", "unknown_field": 1}, ["body", "unknown_field"], "extra_forbidden",
         "Extra inputs are not permitted"),
        ({"message": 123}, ["body", "message"], "string_type", "valid string"),
    ],
)
def test_location_message_and_type_are_kept(
    dev_client: TestClient, payload: dict, loc: list, type_: str, msg_fragment: str
) -> None:
    details = _details(dev_client.post("/api/v1/chat/test", json=payload))

    assert {"loc": loc, "type": type_} in [{"loc": d["loc"], "type": d["type"]} for d in details]
    match = next(d for d in details if d["loc"] == loc)
    assert msg_fragment in match["msg"]


def test_multiple_errors_are_all_reported(dev_client: TestClient) -> None:
    details = _details(
        dev_client.post(
            "/api/v1/chat/test", json={"message": "", "provider": "x", "extra": 1}
        )
    )

    assert sorted(d["loc"][-1] for d in details) == ["extra", "message", "provider"]


def test_safe_validation_errors_allowlist() -> None:
    raw = [
        {"type": "t", "loc": ("body", "a"), "msg": "m", "input": MARK,
         "ctx": {"error": MARK}, "url": "https://errors.pydantic.dev/x", "future": MARK},
        "not-a-mapping",
    ]

    assert safe_validation_errors(raw) == [{"loc": ("body", "a"), "msg": "m", "type": "t"}]


# --------------------------------------------------------------------------- #
# Authentication and provider error behaviour unchanged
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"X-API-Key": ""}])
def test_auth_still_checked_before_body_validation(prod_client: TestClient, headers: dict) -> None:
    response = prod_client.post(
        "/api/v1/chat/test", json={"message": MARK * 300, "extra": MARK}, headers=headers
    )

    assert response.status_code == 401
    assert response.json() == {"detail": "Missing or invalid API key."}
    assert response.headers["WWW-Authenticate"] == "ApiKey"
    assert MARK not in response.text


def test_valid_authorized_request_still_succeeds(prod_client: TestClient) -> None:
    response = prod_client.post(
        "/api/v1/chat/test", json={"message": "hi"}, headers={"X-API-Key": STRONG_KEY}
    )

    assert response.status_code == 200
    assert response.json()["response"] == "4"


def test_provider_errors_unaffected(client_factory) -> None:
    error = ProviderTimeoutError("timed out", provider="ollama")
    client = client_factory(provider_factory=factory_returning(FakeProvider(error)))

    response = client.post("/api/v1/chat/test", json={"message": "hi"})

    assert response.status_code == 504
    assert response.json() == {"error": "ProviderTimeoutError", "detail": "timed out",
                                "provider": "ollama"}


def test_unknown_route_still_plain_404(dev_client: TestClient) -> None:
    assert dev_client.get("/nope").json() == {"detail": "Not Found"}


# --------------------------------------------------------------------------- #
# Schemas hide input in ValidationError text
# --------------------------------------------------------------------------- #


class _Schema(BaseModel):
    value: int


@pytest.mark.parametrize(
    ("model", "data"),
    [
        (ChatRequest, {"message": MARK * 300}),
        (ChatRequest, {"message": "hi", "extra": MARK}),
        (ChatResponse, {"response": MARK, "provider": "p", "model": "m", "latency_ms": -1}),
        (ChatMessage, {"role": MARK, "content": MARK}),
        (LLMResponse, {"content": MARK, "provider": "p", "model": ["bad", MARK]}),
    ],
)
def test_schema_validation_errors_hide_input(model: type[BaseModel], data: dict) -> None:
    with pytest.raises(ValidationError) as exc:
        model.model_validate(data)

    assert MARK not in str(exc.value)
    assert MARK not in repr(exc.value)


def test_schemas_still_validate_normally() -> None:
    assert ChatRequest(message="  hi  ").message == "hi"
    assert ChatMessage(role="user", content="x").content == "x"
    assert LLMResponse(content="c", provider="p", model="m", parsed=_Schema(value=1)).parsed == (
        _Schema(value=1)
    )
    assert json.loads(ChatResponse(response="r", provider="p", model="m",
                                   latency_ms=1.5).model_dump_json())["latency_ms"] == 1.5
