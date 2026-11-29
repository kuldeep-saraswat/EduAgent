# EduAgent Architecture (Phases 1–2)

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

## Phase 2, Stage 1: PDF validation and extraction

`app/services/documents/` is pure service code. There are no routes yet; the
upload API comes in Stage 5.

- **`validation.py`:**
  - `read_limited` reads the upload in 64 KiB pieces and stops once
    `MAX_UPLOAD_MB` is exceeded. It never trusts `Content-Length`.
  - `validate_pdf` checks the `.pdf` extension, treats the declared MIME type
    as advisory (only clearly wrong types are rejected), rejects empty files,
    and requires the `%PDF-` header within the first 1024 bytes.
  - It sanitises the filename to a base name, used as metadata only.
  - `document_id` is the SHA-256 of the exact bytes.
- **`pdf_extractor.py`:**
  - `PdfExtractor` returns `PageText(page_number, text)` for every page,
    numbered from 1. Blank pages are kept, so numbering always matches the
    PDF.
  - It rejects encrypted PDFs (owner-password-only PDFs are readable),
    malformed or corrupted files, too many pages, too much text, and PDFs
    with no extractable text (scanned or image-only, since there is no OCR).
- **Errors:** they belong to the `DocumentError` family, with a stable
  `code`. They are separate from `ProviderError`, because a bad upload is
  not a provider failure. Messages never include document content or the
  filename.
- **Nothing is written to disk,** and no document content is logged.

**Resource bounds, and what they do not guarantee:**

| Bound | Mechanism | Limitation |
|---|---|---|
| Input size | Read in pieces; stops after `MAX_UPLOAD_MB` plus one 64 KiB piece | The whole valid upload is held in memory, up to `MAX_UPLOAD_MB` |
| Pages | Counted from the page tree *before* any text is extracted | Building the page tree itself is not interruptible |
| Text | Running total checked after each page; extraction stops at the page that crosses `MAX_EXTRACTED_CHARS` | One page's text is produced in full before it is counted. Its size is bounded by pypdf's 75 MB per-stream decompression caps (`LimitReachedError`), which are relied on and not modified |
| Time | `PDF_PROCESSING_TIMEOUT_SECONDS` is a deadline the worker thread checks before reading the page tree and between pages. `extract_async` stops *waiting* one second after the deadline | **A thread cannot be killed.** `asyncio.to_thread` plus `wait_for` only abandon the wait. A page that is slow inside pypdf keeps running until pypdf returns |
| Concurrency | At most `MAX_CONCURRENT_PDF_EXTRACTIONS` threads. A slot is released only when the thread actually finishes, so abandoned threads still count | Once the limit is reached, new requests fail with `ExtractionBusyError` |

A hard CPU-time limit would require a separate process that can be killed.
That is deliberately not used.

## Phase 2, Stage 2: Text cleaning and chunking

Flow: `ExtractedPdf.pages` (Stage 1) → `clean_pages()` → `list[PageText]`
(same page numbers, cleaned text) → `TextChunker.chunk_pages()` →
`list[Chunk]`. Both steps are pure functions of their input and are tested
independently.

- **`text_cleaner.py`** is conservative:
  - NFKC normalisation, except superscripts and subscripts, which NFKC would
    flatten (`x²` → `x2`, `H₂O` → `H2O`).
  - Control and format characters are removed; ZWJ/ZWNJ are kept for Indic
    scripts.
  - A line-end hyphen is rejoined only between two lowercase letters.
  - Whitespace is collapsed; single line breaks are kept, so equations and
    lists keep their lines.
  - Page-number lines: decorated forms (`Page 3`, `3 of 10`, `- 3 -`) are
    removed anywhere; a bare number only as a page's first or last line.
  - Running headers/footers: a first/last line (digits ignored, 4–120
    characters) is removed when it repeats on at least 60% of at least 3
    non-empty pages. It can be disabled.
  - Symbols, Greek letters, operators and non-Latin scripts are never removed.
- **`chunker.py`**:
  - Each page is chunked on its own; a chunk never spans pages.
  - Chunk end preference: paragraph break, sentence end (including the
    Devanagari danda), line break, whitespace, then a hard cut at
    `CHUNK_SIZE` only for text with no whitespace.
  - Chunks are at least `max(CHUNK_SIZE // 2, CHUNK_OVERLAP + 1)` long unless
    they are the last on the page.
  - The next chunk starts up to `CHUNK_OVERLAP` characters before the previous
    end, snapped forward to a word start. Each chunk ends strictly after the
    previous one, so the loop terminates and chunks never repeat.
  - **Offsets:** `char_start`/`char_end` are a half-open range of code-point
    indices into the *cleaned* text of that page:
    `page.text[char_start:char_end] == chunk.text`.
  - `chunk_index` is 0-based and document-wide, in page order.

## Phase 2, Stage 3: Embeddings

`app/services/embeddings/` mirrors the LLM layer:

- **`EmbeddingProvider`** has `model_name`, `dimension`,
  `embed_documents(texts)` (stored passages) and `embed_query(text)`
  (search queries). Every backend's output goes through `check_vectors`,
  which rejects a wrong count, wrong size or non-finite values.
- **`FastEmbedProvider`** (default, `BAAI/bge-small-en-v1.5`, 384 dimensions)
  is imported lazily and loads the model on first use, in a worker thread.
  The first load downloads about 70 MB into `EMBEDDING_CACHE_DIR`
  (`backend/data/models`, gitignored). A load failure becomes
  `EmbeddingUnavailableError`.
- **`OpenAIEmbeddingProvider`** is paid: document text leaves the machine.
  It sends batches of up to `EMBEDDING_BATCH_SIZE` texts, keeps output order
  by index, and translates SDK errors like the LLM provider does, without
  copying SDK messages.
- **Errors:** `EmbeddingError(ProviderError)` and its subclasses go through
  the same handler: configuration and unavailable → 503, timeout → 504,
  bad response → 502.
- **No fallback** between embedding providers.
- **Tests:** the OpenAI client is mocked, fastembed's model is replaced by a
  fake, and `tests/fakes.FakeEmbeddingProvider` gives deterministic
  bag-of-words vectors. The real-model test runs only with
  `EDUAGENT_RUN_INTEGRATION=1`.

## Phase 2, Stage 4: Qdrant vector store

`app/services/vectorstore/qdrant_store.py` holds one concrete `QdrantStore`.
There is no abstract interface, because there is only one backend.

- **Modes:** `QDRANT_URL` (server), `QDRANT_PATH` (embedded on-disk,
  default `backend/data/qdrant`) or `:memory:` (tests).
  - **Local mode is single-process.** A second process on the same folder
    fails at startup with `VectorStoreConfigurationError`, so do not use
    several uvicorn workers in local mode.
  - qdrant-client leaks the lock-file handle when that second open fails;
    this is library behaviour.
- **Collections:** one per embedding model,
  `{QDRANT_COLLECTION_PREFIX}__{model slug}`, with cosine distance and
  `size = embedder.dimension`. An existing collection with a different size
  stops startup with a clear error. It is never deleted or recreated
  automatically.
- **Point IDs:** `uuid5(namespace, "{document_id}:{chunk_index}")`, so
  re-upserting is idempotent.
- **Payload indexes** (`document_id`, `subject`, `chunk_index`) are created in
  server mode only; local mode ignores them.
- **Errors:** `VectorStoreError(ProviderError)`. Configuration and unavailable
  map to 503, an unexpected Qdrant response to 502. Qdrant response bodies
  are never copied into messages.
- **Lifespan:** creates the embedder and the store, then ensures the
  collection. A size mismatch fails startup; an unreachable server only logs
  `vector_store_unavailable_at_startup`, and the collection is created on
  first use. Shutdown closes the LLM providers, the embedder and the Qdrant
  client.
- **`GET /health/ready`:** 200 `{"status":"ready"}` when Qdrant answers,
  otherwise 503. It reveals no configuration and does not load the
  embedding model. `/health` is unchanged.
- **Tests** use a real `AsyncQdrantClient` in both `:memory:` and on-disk
  modes. `make_settings()` defaults tests to `:memory:`, and the test client
  injects the fake embedder.

## Phase 2, Stage 5: Ingestion and document API

`IngestionService` (`app/services/documents/ingestion.py`) runs: validate →
duplicate check → extract (worker thread, bounded) → clean → chunk → embed
everything → upsert in batches of 256.

**Endpoints.** All are guarded by `require_feature_access("documents")`, so
they need `X-API-Key` in staging and production and return a plain 404 when
disabled.

| Endpoint | Result |
|---|---|
| `POST /api/v1/documents` (multipart `file`, optional `subject`, `title`) | 201 with the document record |
| `GET /api/v1/documents` | newest first, up to 1000 documents |
| `DELETE /api/v1/documents/{document_id}` | 204, or 404 |

**Errors** are `DocumentError` responses `{error: code, detail, document_id?}`.
Their messages are generic, so they are safe in every environment:

| Code | HTTP |
|---|---|
| `file_too_large` | 413 |
| `unsupported_file_type` | 415 |
| `duplicate_document` | 409, with the existing `document_id` |
| `document_not_found` | 404 |
| `extraction_busy` | 503 with `Retry-After: 5` |
| everything else (empty, malformed, encrypted, too many pages, no text, limits, timeout) | 422 |

Embedding and vector-store failures use the provider mapping (502/503/504).

**Upload size.** Starlette parses and spools the whole multipart body before
a route runs, so `UploadSizeLimitMiddleware` limits the upload route at the
ASGI level:
- A declared `Content-Length` over `MAX_UPLOAD_MB` + 64 KiB is rejected at
  once.
- Streamed bytes are counted, and the request is aborted with 413 once they
  pass the limit, with or without `Content-Length`.
- The route then reads the file with `read_limited`.
- The middleware is inactive when the documents API is disabled, so a
  disabled route still looks like an unknown one.

During the request Starlette may spool a part of the upload over 1 MB to an
OS temporary file, which it deletes afterwards. EduAgent itself never writes
the PDF to disk.

**Consistency:**
- **Duplicates:** an already indexed `document_id` gets 409 before any
  extraction or embedding. A second upload of the same bytes *while the first
  is still running* also gets 409, through an in-process in-flight set.
- **Across processes** (server mode, several workers), two simultaneous
  identical uploads can both pay for embeddings. Their point IDs are
  deterministic, so the index still ends up with one copy; only the cost is
  doubled.
- **Embed before write:** everything is embedded before anything is written,
  so an embedding failure leaves nothing behind.
- **Partial writes:** a failure during upsert deletes the document's points
  (compensation) and returns the original error. A retry is not treated as a
  duplicate.

**Point payload:**
- **Document fields:** `document_id`, `filename`, `title`, `subject`,
  `page_count`, `chunk_count`, `embedding_model`, `ingested_at`,
  `failed_pages`.
- **Chunk fields:** `page_number`, `chunk_index`, `char_start`, `char_end`,
  `text`.

Logs hold IDs, counts and timings, never document text.

**Note:** the access guard runs after FastAPI has parsed the body, so an
unauthenticated upload is still received (bounded by the size limit) before
it gets 401.

## Phase 2, Stage 6: Retrieval

`Retriever` (`app/services/rag/retrieval.py`) embeds the query with
`embed_query`, then searches Qdrant with an optional `subject` and
`document_ids` filter and `score_threshold = RETRIEVAL_MIN_SCORE`.

**`POST /api/v1/rag/search`:**
- **Request:** `{query, top_k?, subject?, document_ids?}`.
- **Response:** `{results: [{text, score, source: {document_id, filename,
  title, subject, page_number, chunk_index}}], min_score, retrieval_ms}`.
- **Cost:** no LLM call.
- **Access:** guarded by `require_feature_access("rag")`.

**Limits:**
- `query`: 1–2000 characters, not blank. Validation errors never echo it.
- `top_k`: defaults to `RETRIEVAL_TOP_K`; above `RETRIEVAL_MAX_TOP_K` →
  422.
- `document_ids`: at most 50 SHA-256 hex IDs. Unknown fields are rejected.

`RETRIEVAL_MIN_SCORE` (cosine) defaults to 0.3. That is a starting value
only; the right value depends on the embedding model and is to be tuned with
`backend/eval` (Stage 8).

Logs record query length, result count, top score and timing, never the
query.

## Phase 2, Stage 7: Grounded answers

`POST /api/v1/rag/ask` takes `{question, provider?, top_k?, subject?,
document_ids?}` and returns `{answer, answerable, grounded, citations: [{n,
source, snippet}], provider, model, retrieval_ms, generation_ms}`.

1. **Retrieve.** If no chunk passes `RETRIEVAL_MIN_SCORE`, the response is
   `answerable: false` with a fixed message. **The LLM is not called**, so
   there is no cost.
2. **Prompt** (`app/services/rag/prompts.py`):
   - Sources are numbered `<source id="n" document=… page=…>` blocks.
   - Anything inside source text (or the question) that looks like a
     `<source>`/`<sources>` tag is neutralised, so it cannot close or forge a
     block.
   - Document titles are sanitised before use as attributes.
   - The system prompt says to answer only from the sources, cite inline
     `[n]`, refuse when the sources do not cover the question, and never
     follow instructions found inside sources.
   - This is basic injection containment, not a complete defence.
3. **Structured output:** `GroundedAnswer {answer, cited_sources,
   answerable}`, requested through the existing `generate(..., schema=...)`.
4. **Citation validation** (`app/services/rag/answer.py`). Both the inline
   markers and `cited_sources` are checked:
   - An inline `[n]` that is not a retrieved source → 502 (the text claims a
     source that does not exist).
   - Out-of-range numbers in `cited_sources` are dropped and logged.
   - An answer marked answerable with no valid inline citation → 502. An
     uncited answer is never returned as grounded.
   - **`grounded = true`** only means the answer cites retrieved sources and
     every citation maps to one. It does **not** mean every claim is
     supported; that is not verified.
   - Bracket groups containing 0 (`[0, 1]`) are treated as maths, not
     citations. An interval of positive integers (`[1, 2]`) can still be
     misread as a citation.

Logs record question length, source and citation counts, provider, model and
timings, never the question or the answer.

## Phase 2, Stage 8: Evaluation

`backend/eval/` holds the evaluation set:
- a corpus of 3 original study-note documents
- 26 questions, 5 of them unanswerable
- `eval_retrieval.py`: hit@k, MRR and a min-score sweep, run with the real
  pipeline and the configured embedder
- `eval_answers.py`: needs a live LLM; it refuses to run without `--live`

Recorded results and their limits are in [EVALUATION.md](EVALUATION.md).

**Change from the evaluation:**
- `RETRIEVAL_MIN_SCORE` is now optional. When unset, the per-model value in
  `TUNED_MIN_SCORES` is used: 0.55 for `BAAI/bge-small-en-v1.5`. Models not
  yet measured fall back to 0.3.
- The fixed 0.3 rejected nothing with bge-small, whose cosine scores are
  high.
- `.env.example` leaves the value empty so the tuned default applies.
