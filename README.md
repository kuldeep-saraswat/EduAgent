# EduAgent

EduAgent is an agentic AI study assistant for students preparing for
competitive examinations. It will eventually include multi-agent
orchestration (LangGraph), RAG over study material (Qdrant), learning memory,
quiz generation and evaluation, automated evaluation, safety guardrails and a
React frontend.

**Current status: Phase 1.** This phase delivers the backend foundation: the
FastAPI app, configuration, structured logging and a provider-agnostic LLM
layer supporting OpenAI and Ollama.

## Architecture

```
backend/app/
├── api/routes/      health.py, models.py, chat.py   (thin HTTP layer)
├── api/deps.py      dependencies (settings, provider registry, access guard)
├── core/            config.py (pydantic-settings), logging.py (JSON logs)
├── schemas/         chat.py, system.py (Pydantic request/response models)
├── services/
│   ├── chat_service.py   use-case logic (provider selection, latency)
│   └── llm/              base.py, factory.py (+ ProviderRegistry), openai_provider.py, ollama_provider.py
└── main.py          create_app(), lifespan, error-to-HTTP mapping
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design decisions.

## Prerequisites

- Python 3.12
- At least one LLM backend:
  - **Ollama** (free, local): install from https://ollama.com, then
    `ollama pull llama3.2` and make sure `ollama serve` is running, and/or
  - **OpenAI**: an API key.

## Setup

```bash
cd backend
python -m venv .venv          # on Windows: py -3.12 -m venv .venv

# Activate
.venv\Scripts\activate        # Windows (PowerShell / cmd)
source .venv/bin/activate     # macOS / Linux

pip install -r requirements-dev.txt -c requirements.lock   # exact tested versions
# runtime only (e.g. a server image): pip install -r requirements.txt -c requirements.lock
cp .env.example .env          # Windows: copy .env.example .env
```

Edit `backend/.env`. The file is always read from `backend/.env`, whichever
directory you start the app from. Real environment variables take precedence.

| Variable | Default | Notes |
|---|---|---|
| `DEFAULT_LLM_PROVIDER` | `ollama` | `ollama` or `openai` |
| `OPENAI_API_KEY` | – | Required if OpenAI is used (and at startup if it is the default) |
| `OPENAI_MODEL` | `gpt-4o-mini` | Confirm the model is available to your account |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | |
| `OLLAMA_MODEL` | `llama3.2` | Must be pulled locally |
| `LLM_TIMEOUT_SECONDS` | `60` | |
| `APP_ENV` | `development` | development / test / staging / production |
| `LOG_LEVEL` | `INFO` | |
| `CHAT_TEST_ENDPOINT_ENABLED` | *(empty)* | Empty = enabled in `development`/`test` only; `true`/`false` overrides |
| `DOCUMENTS_API_ENABLED`, `RAG_API_ENABLED` | *(empty)* | Same rules, for the Phase 2 endpoints (in progress) |
| `API_ACCESS_KEY` | *(empty)* | Required `X-API-Key` value. Optional locally, **mandatory** when any guarded endpoint is enabled in `staging`/`production` |

Phase 2 (RAG knowledge base, in progress) adds settings for embeddings
(`EMBEDDING_*`), Qdrant (`QDRANT_*`), upload limits (`MAX_UPLOAD_MB`,
`MAX_PDF_PAGES`, `MAX_EXTRACTED_CHARS`, `PDF_PROCESSING_TIMEOUT_SECONDS`),
chunking (`CHUNK_SIZE`, `CHUNK_OVERLAP`) and retrieval (`RETRIEVAL_*`). See
`backend/.env.example` for defaults and notes. Runtime data (the local Qdrant
store and the model cache) goes in `backend/data/`, which is gitignored.

In `staging` and `production`, error responses use generic messages. Full
details, including the upstream status and request ID, go to the server logs
only.

## Run the API

From `backend/` with the virtual environment active:

```bash
uvicorn app.main:app --reload
```

Interactive docs: http://localhost:8000/docs

## Run the tests

```bash
cd backend
pytest
```

Tests mock all LLM traffic. They do not need an API key or a running Ollama
server.

## API examples

```bash
curl http://localhost:8000/health
# {"status":"ok","version":"0.1.0"}

curl http://localhost:8000/api/v1/models
# {"default_provider":"ollama","providers":[
#   {"name":"openai","model":"gpt-4o-mini","requires_api_key":true,"status":"missing_api_key"},
#   {"name":"ollama","model":"llama3.2","requires_api_key":false,"status":"not_checked"}]}
# status is static: "configured" means a key is set (not that it is valid);
# "not_checked" means Ollama reachability and model availability are not probed.

curl -X POST http://localhost:8000/api/v1/chat/test \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_ACCESS_KEY" \
  -d '{"message": "Explain Newton'"'"'s second law in one sentence.", "provider": "ollama"}'
# {"response":"...","provider":"ollama","model":"llama3.2","latency_ms":812.4}
```

Error responses share one shape:

```json
{"error": "ProviderUnavailableError",
 "detail": "Could not connect to Ollama at http://localhost:11434. Is `ollama serve` running?",
 "provider": "ollama"}
```

Status codes:
- `422`: invalid request, including an unknown `provider`
- `401`: missing or invalid `X-API-Key`, when `API_ACCESS_KEY` is set
- `404`: chat test endpoint disabled
- `503`: provider not configured or unreachable
- `504`: timeout
- `502`: provider returned an error, a truncated response, or unusable output

`latency_ms` measures only the provider call (network plus model time).

## Security notes

`POST /api/v1/chat/test` makes real LLM calls, which can cost money. The
Phase 2 document and RAG endpoints follow the same rules, each with its own
enable flag.

| `APP_ENV` | Default | Authentication |
|---|---|---|
| `development`, `test` | enabled | none, or `X-API-Key` if `API_ACCESS_KEY` is set |
| `staging`, `production` | **disabled** (plain `404 Not Found`) | `X-API-Key` **mandatory**. The app won't start if the endpoint is enabled without `API_ACCESS_KEY` |

In `staging`/`production`, `API_ACCESS_KEY` must be at least 32 characters,
must not contain common placeholders (`change-me`, `your-api-key`, `test`,
`password`, `secret`, …), and must not be repetitive. Otherwise the app
refuses to start, and the error never includes the key. Generate one with
`python -c "import secrets; print(secrets.token_urlsafe(32))"`.

**Rate limiting is not implemented.** There is no per-client, per-key or
distributed (multi-instance) rate limiting and no spending cap. Anyone with a
valid key can make unlimited requests. Before exposing this endpoint beyond a
trusted network, add rate limiting at an API gateway or reverse proxy, or in
middleware backed by a shared store. Also set a usage limit in your OpenAI
account.
