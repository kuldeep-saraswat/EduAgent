# EduAgent

EduAgent is an agentic AI study assistant for students preparing for
competitive examinations. It will eventually include multi-agent
orchestration (LangGraph), RAG over study material (Qdrant), learning memory,
quiz generation and evaluation, automated evaluation, safety guardrails and a
React frontend.

**Current status: Phase 2.**
- **Phase 1** delivered the backend foundation: the FastAPI app,
  configuration, structured logging and a provider-agnostic LLM layer
  supporting OpenAI and Ollama.
- **Phase 2** adds a RAG knowledge base:
  - PDF upload with validation and bounded, page-aware text extraction
  - cleaning and chunking
  - local (fastembed) or OpenAI embeddings
  - Qdrant vector storage
  - semantic search
  - grounded answers with validated citations
  - a small evaluation set

## Architecture

```
backend/app/
├── api/routes/      health.py, models.py, chat.py, documents.py, rag.py   (thin HTTP layer)
├── api/deps.py      dependencies (settings, provider registry, access guard)
├── api/upload_limit.py   streaming request-size limit for uploads
├── core/            config.py (pydantic-settings), errors.py, logging.py (JSON logs)
├── schemas/         chat.py, system.py, documents.py, rag.py
├── services/
│   ├── chat_service.py   use-case logic (provider selection, latency)
│   ├── llm/              base.py, factory.py (+ ProviderRegistry), openai_provider.py, ollama_provider.py
│   ├── documents/        validation, pdf_extractor, text_cleaner, chunker, ingestion
│   ├── embeddings/       base.py, fastembed_provider.py, openai_provider.py, factory.py
│   ├── vectorstore/      qdrant_store.py
│   └── rag/              retrieval.py, prompts.py, answer.py
└── main.py          create_app(), lifespan, error-to-HTTP mapping
backend/eval/        evaluation corpus (own study notes), questions, scripts, reports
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
| `OLLAMA_NUM_PREDICT` | `512` | Maximum reply tokens; a longer reply is rejected as truncated |
| `OLLAMA_TEMPERATURE` | `0` | `0` keeps answers repeatable |
| `OLLAMA_NUM_CTX` | *(empty)* | Context window; empty = Ollama server default |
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

Tests mock all LLM traffic and use a deterministic fake embedder and an
in-memory Qdrant. They need no API key, no running Ollama server and no model
download. One real-model test is opt-in:

```bash
EDUAGENT_RUN_INTEGRATION=1 pytest tests/test_embeddings.py -k integration   # downloads ~70 MB once
```

## Knowledge base (Phase 2)

- **Local mode:** by default, documents are embedded locally with fastembed
  (`BAAI/bge-small-en-v1.5`). They are stored in an embedded Qdrant folder,
  `backend/data/qdrant`, which needs no Docker. The first upload or search
  downloads the embedding model (about 70 MB) into `backend/data/models`.
- **Single process:** local Qdrant mode supports one process only. For
  several workers, run a Qdrant server and set `QDRANT_URL`.
- **No OCR:** only text-based PDFs are supported. Scanned or image-only PDFs
  are rejected.
- **Raw PDFs are not stored.**

```bash
# Upload (201). The same file again gives 409 with the existing document_id.
curl -X POST http://localhost:8000/api/v1/documents \
  -F "file=@notes.pdf;type=application/pdf" -F "subject=physics"
# {"document_id":"<sha256>","filename":"notes.pdf","title":"...","subject":"physics",
#  "page_count":12,"chunk_count":31,"embedding_model":"BAAI/bge-small-en-v1.5",...}

curl http://localhost:8000/api/v1/documents
curl -X DELETE http://localhost:8000/api/v1/documents/<document_id>        # 204

# Semantic search (no LLM call)
curl -X POST http://localhost:8000/api/v1/rag/search -H "Content-Type: application/json" \
  -d '{"query": "What is Ohm'"'"'s law?", "top_k": 3}'

# Grounded answer with citations (calls the LLM unless nothing relevant is found)
curl -X POST http://localhost:8000/api/v1/rag/ask -H "Content-Type: application/json" \
  -d '{"question": "State Ohm'"'"'s law.", "provider": "ollama"}'
# {"answer":"... V = IR [1].","answerable":true,"grounded":true,
#  "citations":[{"n":1,"source":{"filename":"notes.pdf","page_number":4,...},"snippet":"..."}],...}

curl http://localhost:8000/health/ready   # 200 when Qdrant answers, otherwise 503
```

`grounded: true` means the answer cites retrieved sources and every citation
maps to one. It does **not** guarantee that every statement is supported.

`/rag/ask` returns **502** (`ProviderResponseError`) when the model's answer
fails citation validation:
- it cites a source number that was not provided
- it is marked answerable but has no inline `[n]` citation
- it copies a source label such as `[1] (Notes, page 4):` into the text

The last two get one automatic retry first.

**Document errors** have the shape `{"error": "<code>", "detail": "...",
"document_id"?}`:

| Situation | HTTP |
|---|---|
| Upload too large | 413 |
| Not a PDF | 415 |
| Duplicate | 409 |
| Unknown document | 404 |
| Extraction slots busy | 503 + `Retry-After` |
| Empty, malformed, encrypted, too many pages, no extractable text, processing limit | 422 |

## Evaluation

```bash
cd backend
python -m eval.eval_retrieval                    # free with local embeddings
python -m eval.eval_answers --live --provider ollama   # real LLM calls (paid with OpenAI)
```

Results and their limits are in [docs/EVALUATION.md](docs/EVALUATION.md).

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

Status codes for provider errors (LLM, embedding and vector store):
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
