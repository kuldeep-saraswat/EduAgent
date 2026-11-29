# EduAgent Architecture (Phase 1)

## Layers

```
HTTP (FastAPI routes)          app/api/routes/*.py      thin: validate, inject, delegate
  └── app/api/deps.py          settings, provider registry, access guard (from app.state)
        │
Application services           app/services/chat_service.py   use-case logic, timing, logging
        │
LLM abstraction                app/services/llm/
  ├── base.py                  LLMProvider ABC, ChatMessage, LLMResponse, exceptions
  ├── factory.py               create_provider(settings, name), ProviderRegistry
  ├── openai_provider.py       OpenAI Responses API (official SDK)
  └── ollama_provider.py       Ollama REST API (/api/chat) via httpx
        │
Core                           app/core/config.py (pydantic-settings), app/core/logging.py (JSON logs)
```

Dependencies point downward only. Routes never import provider classes, and
providers never import FastAPI.

## Application lifecycle

`create_app(settings=None, provider_factory=create_provider)` builds the app.
Its lifespan:

1. Loads and validates settings. Invalid configuration fails startup.
2. Configures JSON logging. Uvicorn's loggers are routed through the same
   handler.
3. Stores `settings` and a `ProviderRegistry` on `app.state`.
4. On shutdown, closes every provider's HTTP client.

Tests pass their own settings and provider factory to `create_app`. No global
patching is needed.

## Key decisions

- **Async providers.** Calls to an LLM are I/O-bound and long-running. Async
  keeps the server responsive and matches what LangGraph will need later.
- **Providers are reused.** `ProviderRegistry` creates each provider the first
  time it is needed and keeps it for the app's lifetime, so HTTP connection
  pools are shared. Errors from creation are not cached. A missing key fails
  every time, with a clear error.
- **Uniform `LLMResponse`.** Every provider returns the same type:
  `content`, an optional `parsed` schema instance, `provider` and `model`.
- **Typed exception hierarchy.** `app/core/errors.py` defines `ProviderError`,
  which carries `message`, `provider` and `debug_detail`. `LLMError` derives
  from it, and the Phase 2 embedding and vector-store errors will too.
  - **One handler:** the exception handler is registered for `ProviderError`.
    Unmapped subclasses return a safe 500 with the generic message in
    production.
  - **LLM providers** translate every failure into an `LLMError` subclass,
    including the pydantic `ValidationError` raised by the OpenAI SDK's
    `responses.parse`.
  - **Status codes:**

  | Error | HTTP |
  |---|---|
  | `UnsupportedProviderError` | 400 (the API normally rejects unknown providers earlier, with 422) |
  | `ProviderConfigurationError` | 503 |
  | `ProviderUnavailableError` | 503 |
  | `ProviderTimeoutError` | 504 |
  | `ProviderResponseError` | 502 |

- **Two-level error detail.**
  - `LLMError.message` is meant for clients. In `staging` and `production` it
    is replaced by a generic message, so internal URLs and model names don't
    leak.
  - `LLMError.debug_detail` is logged server-side only. It holds the upstream
    status, the OpenAI request ID, or Ollama's `error` text.
  - OpenAI exception messages are never copied, because they can echo a
    masked API key.
- **Truncation is an error.** An OpenAI response with `status="incomplete"`,
  or an Ollama response with `done_reason="length"`, raises
  `ProviderResponseError`. Truncated text is never returned as an answer.
- **No silent fallback.** If the selected provider fails, the request fails
  with an explicit error.
- **Structured output.** OpenAI uses `responses.parse(text_format=Schema)`.
  Ollama passes the schema's JSON Schema as `format` and validates the reply
  with Pydantic. Both put the result in `LLMResponse.parsed`.
- **Ollama via httpx, not an SDK.** The REST API is small, and httpx lets
  tests inject `httpx.MockTransport`.
- **Access control for paid calls.** An unauthenticated LLM-calling endpoint
  is never allowed outside `development`/`test`.
  - **One guard factory:** `require_feature_access(feature)` in
    `app/api/deps.py` guards each feature (`chat_test`, `documents`, `rag`)
    with identical rules. Each feature has its own enable flag
    (`CHAT_TEST_ENDPOINT_ENABLED`, `DOCUMENTS_API_ENABLED`,
    `RAG_API_ENABLED`). One `API_ACCESS_KEY` covers all of them.
  - **Default:** `POST /api/v1/chat/test` is enabled in `development`/`test`
    and disabled in `staging`/`production`.
  - **When disabled:** it returns the same `404 {"detail":"Not Found"}` as an
    unknown route, so nothing about the configuration is revealed.
  - **Enabling it in staging/production** requires both
    `CHAT_TEST_ENDPOINT_ENABLED=true` and `API_ACCESS_KEY`. The settings
    validator refuses to start without the key.
  - **Request guard:** it checks the same rule again on every request, as a
    second layer. The key is compared in constant time.
  - **No rate limiting:** there is no rate limiting of any kind, distributed
    or per process, and no spending cap. Those must be added at a gateway or
    in middleware backed by a shared store before any public deployment.
- **Configuration.** `backend/.env` is resolved from the location of
  `config.py`, so it is found regardless of the working directory. Secrets
  are `SecretStr`, and blank values count as unset.
- **Provider status in `/models`** comes from configuration only.
  `configured` means a key is set, not that it is valid. `not_checked` means
  Ollama reachability is not probed.
- **Retries.** The OpenAI client is limited to 1 retry so failures don't
  multiply paid calls.
