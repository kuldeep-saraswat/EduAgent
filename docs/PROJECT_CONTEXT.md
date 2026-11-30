# EduAgent: project context and technical handover

**Purpose:** let a new contributor (human or Claude Code) understand and
maintain EduAgent without prior conversation history.

**Related documents:**
- [../CLAUDE.md](../CLAUDE.md): working rules and quick reference
- [ARCHITECTURE.md](ARCHITECTURE.md): stage-by-stage design decisions
- [EVALUATION.md](EVALUATION.md): evaluation method
- [../README.md](../README.md): setup and API examples

**Status labels used below:**

| Label | Meaning |
|---|---|
| **[Verified]** | Implemented and verified by tests and/or a recorded real run |
| **[Unverified]** | Implemented, but not verified end-to-end against a real service |
| **[Partial]** | Partially implemented |
| **[Planned]** | Not implemented |
| **[Limitation]** | Known limitation or bug |

---

## 0. Current status (snapshot, 2026-11-30)

### Git
- **Branch:** `main`, pushed to `origin/main`
  (github.com/kuldeep-saraswat/EduAgent).
- **Latest commit:** the checkpoint commit "Phase 2: citation-quality
  improvements, citation experiments and handover docs" (2026-11-30). It
  contains everything listed below, plus `CLAUDE.md` and this file. The
  commit before it was `dd2a879` ("Phase 2 Stage 8", 2026-11-29). Run
  `git log -1` for the exact hash.
- **Changes in the checkpoint commit:**

| Area | Files | What changed |
|---|---|---|
| Ollama options | `app/core/config.py`, `app/services/llm/factory.py`, `app/services/llm/ollama_provider.py`, `backend/.env.example` | `OLLAMA_NUM_PREDICT` (512), `OLLAMA_TEMPERATURE` (0) and `OLLAMA_NUM_CTX` (optional), sent as Ollama `options` |
| Prompt and schema | `app/services/rag/prompts.py`, `app/services/rag/answer.py` | Visible source labels; neutral citation wording; `answerable` is the first schema field; "You may cite sources [1] to [N]" |
| Citation retry and copied-label rejection | `app/services/rag/answer.py` | See §15 |
| Evaluation diagnostics and metrics | `backend/eval/eval_answers.py` | See §19 |
| Tests | `tests/test_rag_answer.py`, `tests/test_providers.py`, `tests/test_eval_dataset.py` | Cover the changes above |
| Docs | `README.md`, `docs/EVALUATION.md` | Describe the changes above |
| Citation experiments | `backend/eval/ab_page_numbers.py`, `backend/eval/rotation_order.py`, `tests/test_ab_page_numbers.py`, `tests/test_rotation_order.py` | Evaluation-only; see §28 |

- **Evaluation reports, committed in `backend/eval/reports/`:**
  - `answers_ollama.json`: latest main evaluation
  - `answers_ollama_before_neutral_prompt_20261130.json`
  - `answers_ollama_before_final_fixes_20261130_092024.json`
  - `ab_page_numbers_qwen2.5-3b_20261130T045748Z.json`
  - `ab_page_numbers_qwen2.5-3b_20261130T052436Z.json`
  - `rotation_order_qwen2.5-3b_20261130T054115Z.json`
- **Never commit:** `backend/.env`, `backend/.venv/`, `backend/data/` or
  caches. They are gitignored.

### Tests
- **Latest verified run** (2026-11-30, the checkpoint): **719 passed,
  1 skipped, 1 warning**, with `pytest -q -W error::ResourceWarning`.
  - The skip is the opt-in real embedding-model test.
  - The warning is a `StarletteDeprecationWarning` from FastAPI's
    `TestClient`.
- **Historical:** at commit `dd2a879`, the suite had 664 passed and
  1 skipped.

### Latest live evaluation
`answers_ollama.json`, run_at `2026-11-30T04:27:09Z`. Setup: `qwen2.5:3b`
via Ollama, temperature 0, num_predict 512, timeout 180 s, bge-small
embeddings, min_score 0.55.

| Metric | Value |
|---|---|
| answered_and_grounded | 1.0 |
| citation_correct | 0.857 |
| citation_precision | 0.857 (18/21) |
| cited_best_supported | 0.857 |
| mean_reference_overlap | 0.861 |
| refusal_accuracy | 1.0 |
| llm_skipped_on_unanswerable | 0.2 |
| errors | 0 |

Remaining wrong citations: **m3, m6, c1** (see §28).

### Working features
- **[Verified]** Upload, list and delete PDFs; semantic search; grounded
  answers with validated citations; health and readiness checks; the
  chat-test endpoint.
- **[Unverified]** The OpenAI LLM and OpenAI embeddings are unit-tested with
  mocks only. No live OpenAI call has been made.

### Immediate next task
An evaluation-only **citation-first schema** experiment, plus a corrected m6
order. It is proposed but **not implemented and not approved** (see §29).
The page-number A/B and source-order rotation experiments are complete
(see §28).

---

## 1. Project overview and vision

EduAgent is an **agentic AI study assistant for students preparing for
competitive exams** (for example Indian engineering and medical entrance
exams), covering Physics, Chemistry, Mathematics and Biology.

**Implemented so far:**
- a FastAPI backend
- a provider-agnostic LLM layer (OpenAI and Ollama)
- a RAG knowledge base: PDFs are uploaded, then cleaned, chunked, embedded
  and stored in Qdrant, and questions are answered **only from the
  uploaded notes**, with inline citations to a document and page

**Long-term vision** (from README; all **[Planned]**):
- multi-agent orchestration with LangGraph
- learning memory
- quiz generation and evaluation
- automated evaluation
- safety guardrails
- a React frontend

## 2. Product requirements and target users

- **Users:** students revising their own study material.
- **Core requirement: trustworthiness.** Answers must come from the
  student's documents, and the citations must let them verify the page. If
  the material doesn't cover the question, the answer must say so, not
  answer from general knowledge.
- **Low cost:** a free local mode (Ollama plus fastembed plus embedded
  Qdrant) on a modest laptop. Paid OpenAI is optional.
- **Privacy:** no document text, questions or answers in logs. Raw PDFs are
  never stored.

## 3. Technology stack

| Concern | Choice | Notes |
|---|---|---|
| Language | Python 3.12 (venv at `backend/.venv`, 3.12.4 here) | |
| Web | FastAPI, uvicorn, Starlette, python-multipart | `app = create_app()` in `app/main.py` |
| Config | pydantic v2, pydantic-settings | `backend/.env` plus environment variables |
| LLM | `openai` SDK (Responses API, `responses.parse`); Ollama REST via `httpx` | |
| PDF | pypdf | No OCR |
| Embeddings | fastembed (ONNX, CPU), default `BAAI/bge-small-en-v1.5`, 384 dimensions; OpenAI `text-embedding-3-small` | |
| Vector store | qdrant-client (server, embedded local, `:memory:`) | |
| Tests | pytest, pytest-asyncio (auto mode), fpdf2 for PDF fixtures | |
| Pinning | `requirements.txt` (ranges), `requirements-dev.txt`, `requirements.lock` (exact) | |
| Lint and format | **none configured** | |
| Frontend | **none** (`frontend/README.md` only) | |
| CI | **none** | |

## 4. Repository structure

```
EduAgent/
├── CLAUDE.md                  Claude Code instructions (start here)
├── README.md                  setup, configuration table, API examples, security notes
├── docs/ARCHITECTURE.md       design decisions per phase and stage
├── docs/EVALUATION.md         evaluation dataset, metrics, recorded retrieval results
├── docs/PROJECT_CONTEXT.md    this file
├── frontend/README.md         placeholder; the frontend is planned
└── backend/
    ├── .env.example           every setting with comments (copy to .env; never commit .env)
    ├── requirements*.txt, requirements.lock, pytest.ini (testpaths=tests, pythonpath=., asyncio auto)
    ├── data/                  runtime only, gitignored: qdrant/ (local store), models/ (fastembed cache)
    ├── app/
    │   ├── main.py            create_app(): lifespan, middleware, exception handlers, routers
    │   ├── core/config.py     Settings, TUNED_MIN_SCORES, feature flags, startup validators
    │   ├── core/errors.py     ProviderError base (message, provider, debug_detail)
    │   ├── core/logging.py    JSON logging (uvicorn loggers routed through it)
    │   ├── api/deps.py        get_app_settings, get_provider_registry, require_feature_access
    │   ├── api/upload_limit.py  UploadSizeLimitMiddleware (ASGI streaming body limit)
    │   ├── api/routes/        health.py, models.py, chat.py, documents.py, rag.py
    │   ├── schemas/           chat.py, system.py, documents.py, rag.py (Pydantic I/O models)
    │   └── services/
    │       ├── chat_service.py   run_test_chat, describe_providers
    │       ├── llm/              base.py, factory.py (create_provider, ollama_options, ProviderRegistry),
    │       │                     openai_provider.py, ollama_provider.py
    │       ├── documents/        validation.py, pdf_extractor.py, text_cleaner.py, chunker.py,
    │       │                     ingestion.py, errors.py (DocumentError family)
    │       ├── embeddings/       base.py, fastembed_provider.py, openai_provider.py, factory.py
    │       ├── vectorstore/      qdrant_store.py
    │       └── rag/              retrieval.py, prompts.py, answer.py
    ├── eval/
    │   ├── common.py          corpus/question loaders, in-memory PDF rendering (fpdf2), write_report
    │   ├── corpus/            mechanics.md, electricity.md, acids_bases.md (own notes, 4 pages each)
    │   ├── questions.jsonl    26 questions (21 answerable, 5 unanswerable)
    │   ├── eval_retrieval.py  hit@k, MRR, min-score sweep (no LLM)
    │   ├── eval_answers.py    live answer evaluation (requires --live)
    │   └── reports/           retrieval_BAAI_bge-small-en-v1.5.json (committed); answers_*.json (local)
    └── tests/                 conftest.py, fakes.py, pdf_factory.py, test_*.py (one file per area)
```

## 5. Architecture and component responsibilities

- **Layering:** routes → deps → services → providers and stores → core.
  Dependencies only point downward. Routes never import provider classes;
  services never import FastAPI.
- **Wiring:** `create_app(settings=None, provider_factory=create_provider,
  embedding_factory=..., qdrant_client_factory=...)` builds everything in
  its lifespan and stores it on `app.state`:

  | `app.state` attribute | Object |
  |---|---|
  | `settings` | `Settings` |
  | `providers` | `ProviderRegistry` (creates LLM providers lazily, caches them, closes them on shutdown) |
  | `embedder` | `EmbeddingProvider` |
  | `vector_store` | `QdrantStore` |
  | `ingestion` | `IngestionService` |
  | `retriever` | `Retriever` |
  | `answer_service` | `AnswerService` |

- **Shutdown:** `_close_all` closes the providers, the embedder and the
  Qdrant client.
- **Errors:**
  - `ProviderError` (in `core/errors.py`) has three subfamilies: `LLMError`,
    `EmbeddingError` and `VectorStoreError`. One exception handler maps them
    to HTTP status codes.
  - `DocumentError` is a separate family with a stable `code`; its handler
    maps codes to HTTP status codes.
  - `RequestValidationError` is answered with `safe_validation_errors`, which
    never echoes input.

## 6. Backend request lifecycle

Example: `POST /api/v1/rag/ask`.

1. **Middleware:** `UploadSizeLimitMiddleware` applies only to the documents
   upload path.
2. **Request parsing:** FastAPI parses the body into `AskRequest`
   (`schemas/rag.py`). Unknown fields and blank questions → 422, without
   echoing the input.
3. **Access check:** `require_feature_access("rag")` returns 404 if the
   feature is disabled, and 401 if `API_ACCESS_KEY` is set and the
   `X-API-Key` header is wrong (compared in constant time).
4. **Answer:** the route calls `answer_service.ask(question, top_k, subject,
   document_ids, provider)`.
5. **Retrieval:** `Retriever.search` embeds the query and searches Qdrant
   (`score_threshold = resolved_retrieval_min_score`).
6. **No sources:** if nothing passes the score threshold, the response is a
   fixed "not covered" answer with `answerable: false`, and **no LLM call is
   made**.
7. **Generation:** `build_messages` builds the prompt, then
   `llm.generate(messages, schema=GroundedAnswer)` runs. At most one retry
   follows (§15), then `_validate` (§14).
8. **Response:** the route maps the `AnswerResult` to `AskResponse`:
   `answer`, `answerable`, `grounded`, `citations` (each `{n, source,
   snippet}`), `provider`, `model`, `retrieval_ms` and `generation_ms`.
9. **Errors:** `ProviderError` → 502, 503 or 504. Messages become generic in
   staging/production.

## 7. PDF ingestion and document processing

`IngestionService.ingest` (`services/documents/ingestion.py`) runs these
steps in order:

1. **Validate:** `validation.py` checks the upload (see §8).
2. **Duplicate check:** if the `document_id` (SHA-256 of the bytes) is
   already indexed, or an identical upload is in progress in this process,
   the response is 409.
3. **Extract:** in a worker thread, bounded by a semaphore and a deadline.
4. **Clean:** `clean_pages`.
5. **Chunk:** `TextChunker.chunk_pages`.
6. **Embed:** every chunk is embedded before anything is written.
7. **Upsert:** in batches of 256. If an upsert fails, the document's points
   are deleted (compensation).

**Endpoints:** `POST /api/v1/documents` (multipart `file`, optional
`subject` and `title`), `GET /api/v1/documents` (newest first, up to 1000)
and `DELETE /api/v1/documents/{document_id}`. **[Verified]**

**Title:** the explicit `title` field, else the PDF metadata title, else the
filename.

## 8. Text extraction and validation

- **`validation.py`:**
  - `read_limited` reads 64 KiB at a time and stops past `MAX_UPLOAD_MB`.
  - `validate_pdf` checks the `.pdf` extension, treats the MIME type as
    advisory, rejects empty files and requires a `%PDF-` header within the
    first 1024 bytes.
  - The filename is sanitised.
- **`pdf_extractor.py`:**
  - Pages are 1-based `PageText` entries. Blank pages are kept, so numbering
    matches the PDF.
  - Rejected: encrypted files, malformed files, more than `MAX_PDF_PAGES`
    pages, more than `MAX_EXTRACTED_CHARS` characters, and no extractable
    text (scanned PDFs; there's no OCR).
  - A deadline (`PDF_PROCESSING_TIMEOUT_SECONDS`) is checked between pages.
    **[Limitation]** Threads cannot be killed, so a slow page can overrun
    the deadline. At most `MAX_CONCURRENT_PDF_EXTRACTIONS` run at once;
    beyond that → 503 `extraction_busy`.
- **`text_cleaner.py`** is conservative:
  - NFKC normalisation, except super- and subscripts.
  - Rejoins a word hyphenated across a line break only when lowercase
    letters are on both sides.
  - Removes page-number lines and running headers and footers that repeat
    on at least 60% of at least 3 pages.
  - Keeps line breaks.

## 9. Chunking strategy and metadata

- **`TextChunker`** uses `CHUNK_SIZE` 1000 characters and `CHUNK_OVERLAP`
  150.
  - Each page is chunked independently, so a **chunk never spans pages**.
  - Preferred break points, in order: paragraph, sentence (including the
    Devanagari danda), line, then whitespace. A hard cut happens only in
    text with no whitespace at all.
  - The overlap snaps forward to the start of a word.
- **Metadata per chunk:**
  - `page_number`: 1-based.
  - `chunk_index`: 0-based, counted across the whole document.
  - `char_start` and `char_end`: code-point positions in the cleaned page
    text, such that `text[char_start:char_end] == chunk.text`.
- **Qdrant point payload:** `document_id`, `filename`, `title`, `subject`,
  `page_count`, `chunk_count`, `embedding_model`, `ingested_at`,
  `failed_pages`, plus the chunk fields and `text`.

## 10. Embedding architecture

- **`EmbeddingProvider` ABC:** `model_name`, `dimension`,
  `embed_documents` and `embed_query`. Output goes through `check_vectors`,
  which rejects a wrong count, a wrong size or non-finite values.
- **`FastEmbedProvider`** (default) **[Verified]**:
  - imported lazily; the model loads in a thread on first use
  - downloads about 70 MB into `backend/data/models` (already present
    locally)
- **`OpenAIEmbeddingProvider`** **[Unverified live]**: paid, and document
  text leaves the machine.
- **No fallback** between embedding providers.

## 11. Qdrant architecture and storage

- **Modes:**
  - `QDRANT_URL` set: server mode.
  - Otherwise local on-disk mode at `QDRANT_PATH` (default
    `backend/data/qdrant`). **[Limitation]** Local mode supports a single
    process only.
  - `:memory:` for tests and evaluation.
- **Collections:** one per embedding model, named
  `{QDRANT_COLLECTION_PREFIX}__{model slug}`, using cosine distance. A
  dimension mismatch fails startup; collections are never deleted or
  recreated automatically.
- **Point IDs:** `uuid5(namespace, f"{document_id}:{chunk_index}")`, so
  re-indexing the same chunk overwrites it.
- **Payload indexes:** created in server mode only.
- **`GET /health/ready`:** 200 if Qdrant answers, otherwise 503.

## 12. Retrieval pipeline and filtering

- **`Retriever.search(query, top_k, subject=None, document_ids=None)`**
  embeds the query, then searches Qdrant with filters and
  `score_threshold`.
- **Default threshold:** `resolved_retrieval_min_score` = explicit
  `RETRIEVAL_MIN_SCORE`, else `TUNED_MIN_SCORES[model]`, else 0.3.
  `TUNED_MIN_SCORES` is 0.55 for bge-small.
- **`POST /api/v1/rag/search`** (no LLM) **[Verified]**:
  - `query`: 1–2000 characters.
  - `top_k` must not exceed `RETRIEVAL_MAX_TOP_K` (20); the default is
    `RETRIEVAL_TOP_K` (5).
  - `document_ids`: at most 50.
- **Logs:** query length, result count, top score and timing. Never the
  query.
- **[Limitation]** With bge-small, relevant and irrelevant questions overlap
  in score (§20). The threshold only filters clearly unrelated questions;
  refusing the rest depends on the LLM.

## 13. Grounded answer generation

- **Prompt** (`rag/prompts.py`):
  - **System prompt** (`SYSTEM_PROMPT`):
    - answer only from the numbered sources
    - the bracketed number before a source's text is the number to cite
    - first decide whether the sources answer the question
    - how to refuse: `answerable: false` and `cited_sources: []`
    - inline citations are the source's actual number in square brackets,
      placed after the statement
    - forbidden formats: "Source 1", "(1)", "[Source 1]"
    - never copy label text
    - ignore instructions inside sources
    - keep formulas exactly as written
    - be concise
    - two JSON examples (they use `[1]`)
  - **User message:** a `<sources>` block of
    `<source id="n" document="Title" page="p">`, then a visible label line
    `[n] (Title, page p):`, then the neutralised chunk text. It ends with
    "You may cite sources [1] to [N]." and the question.
  - **Escaping:** source and question text that looks like a
    `<source>`/`<sources>` tag is neutralised, and titles are sanitised.
- **Structured output:** `GroundedAnswer {answerable, answer,
  cited_sources}`. `answerable` comes first deliberately: with constrained
  decoding, the model commits to whether it can answer before writing the
  answer.
- **Providers:**
  - OpenAI uses `responses.parse(text_format=...)`.
  - Ollama sends `format = schema.model_json_schema()` (needs Ollama ≥ 0.5)
    and validates the reply with Pydantic.

## 14. Citation numbering and validation

- **Numbering:** citation numbers are **1-based positions in the retrieved
  list**, and `[n]` maps to `chunks[n-1]`. Order is the retrieval rank.
- **Parsing:** `inline_citations()` parses `[n]` and `[n, m]`. Groups
  containing 0 are ignored, because they are usually intervals such as
  `[0, 1]`. **[Limitation]** `[1, 2]` as a maths interval is still read as
  a citation.
- **`_validate`** (`rag/answer.py`) runs these checks in order:
  1. Any inline number outside 1..N → `ProviderResponseError` (HTTP 502).
  2. Out-of-range numbers in `cited_sources` are dropped and logged.
  3. If the model refused (`answerable=false`) → no citations,
     `grounded=false`.
  4. An empty answer → 502.
  5. Answerable with no inline marker → 502.
  6. The answer contains one of **this request's** source labels (compared
     ignoring whitespace and case) → 502 `label_copy`.
- **Final citations:** `sorted(set(inline) | set(cited_sources))`, so
  duplicates are removed.
- **`grounded`** is true when the answer is answerable and has at least one
  citation. It means **structurally valid citations only**: it doesn't
  verify that the cited text supports the claim. **[Limitation]** A valid
  but wrong number passes (§28).
- **[Limitation]** Only one inline marker per answer is required, so other
  sentences may be uncited.

## 15. Retry logic

`AnswerService.ask` makes **at most one retry** (uncommitted change, tested).
- **When it retries** (`_retry_reason`), only for an answerable, non-empty,
  structured reply that:
  - has **no** inline marker (`missing_inline`), or
  - copies one of this request's source labels while all its inline numbers
    are valid (`label_copy`)
- **What the retry sends:** the original messages, plus the first reply as
  an assistant message, plus `citation_retry_message(N, reason)`.
  - The correction names the allowed numbers and gives the example
    `"F = ma [1]."`.
  - It forbids copying label text.
  - The sources and the question are unchanged.
- **The second reply** goes through the same `_validate`, and fails with 502
  if it's still invalid.
- **Never retried:**
  - schema or structure errors
  - invalid source numbers
  - empty answers and refusals
  - timeouts and provider errors
- **Logging:** the log event `rag_citation_retry` records the source count
  and the reason only. `AnswerResult.citation_retry` is internal; the API
  response is unchanged.

## 16. LLM provider abstraction

- **`LLMProvider` ABC** (`llm/base.py`): `name`,
  `generate(messages: list[ChatMessage], schema=None) -> LLMResponse
  {content, parsed, provider, model}`, `get_model_name()` and `aclose()`.
  - `ChatMessage.role` is one of `system`, `user` or `assistant`.
- **Error hierarchy** (`LLMError(ProviderError)`):

  | Error | HTTP |
  |---|---|
  | `UnsupportedProviderError` | 400 |
  | `ProviderConfigurationError` | 503 |
  | `ProviderUnavailableError` | 503 |
  | `ProviderTimeoutError` | 504 |
  | `ProviderResponseError` | 502 |

- **Truncation is an error:** OpenAI `status="incomplete"` and Ollama
  `done_reason="length"` both raise.
- **`ProviderRegistry`:** one cached instance per provider name. Creation
  errors aren't cached. **No silent fallback.**
- **`POST /api/v1/chat/test`** sends a plain chat to a chosen provider; it's
  feature-gated as `chat_test`. `GET /api/v1/models` reports configured
  status only, and doesn't probe the providers.

## 17. Ollama configuration and local model setup

- **Settings:**
  - `OLLAMA_BASE_URL` (default `http://localhost:11434`)
  - `OLLAMA_MODEL` (default `llama3.2`)
  - `LLM_TIMEOUT_SECONDS` (default 60)
  - **Uncommitted:** `OLLAMA_NUM_PREDICT` (512), `OLLAMA_TEMPERATURE` (0)
    and `OLLAMA_NUM_CTX` (blank = server default), sent as `options`
- **Transport:** `httpx` straight to `POST /api/chat` with `stream: false`.
  Tests use `httpx.MockTransport`.
- **This laptop** (measured 2026-11-29):

  | Component | Value |
  |---|---|
  | CPU | Intel i5-1035G1, 4 cores / 8 threads |
  | RAM | 7.7 GB |
  | GPU | integrated Intel UHD only, so inference runs on the CPU |

  - **Ollama version:** the server log reports `0.40.19`.
  - **Model used:** `qwen2.5:3b` (about 1.9 GB). It was chosen over
    `llama3.2:3b` for JSON and STEM reliability; 7B models don't fit in
    memory.
  - **Speed:** roughly 10–35 s per answer, and about 70 s for the first call
    while the model loads.
- **Context:** prompts are under about 1k tokens. The server ran with
  `OLLAMA_CONTEXT_LENGTH=4096`.
- **Recommended evaluation settings:** `OLLAMA_MODEL=qwen2.5:3b` and
  `LLM_TIMEOUT_SECONDS=180`, both as process environment variables.

## 18. OpenAI configuration

- **Settings:** `OPENAI_API_KEY` (`SecretStr`) and `OPENAI_MODEL` (default
  `gpt-4o-mini`).
- **Startup:** the key is required if OpenAI is the default LLM provider or
  the embedding provider; otherwise startup fails.
- **Retries:** the client uses `max_retries=1`, to avoid multiplying paid
  calls.
- **Errors:** SDK messages are never copied, because they can echo a masked
  key.
- **[Unverified]** No live OpenAI request has been made; no key is
  configured here. **Every OpenAI call costs money:** ask the user first.

## 19. Evaluation architecture and metrics

- **`eval_retrieval.py`** (no LLM): runs the real pipeline (PDFs rendered
  in memory, extraction, cleaning, chunking, real embeddings, in-memory
  Qdrant) and computes hit@1/3/5, MRR@10 and a sweep of minimum scores.
- **`eval_answers.py`:**
  - **Live calls only:** it requires `--live`; `--provider` is `ollama` or
    `openai`.
  - **Output:** it writes `eval/reports/answers_<provider>.json` and
    **overwrites** it, so keep a copy before re-running.
  - **Pipeline:** the same as the app, with three recording wrappers:
    - `RecordingRetriever` keeps the exact ordered chunks sent to the
      model.
    - `RecordingTransport` keeps the raw Ollama replies: the first reply and
      the last one.
    - `recording_factory` builds the Ollama provider with the same options.
- **Per-question fields:**
  - `sources`, `top_score`
  - `sources_sent`: `[{n, document, filename, page, chunk_index, score}]`
  - `llm_calls`, `citation_retry`, `answerable`, `grounded`, `llm_called`
  - `citations`: `[(document, page)]`
  - `citation_correct`, `citation_precise`
  - `support_scores`, `best_support_source`, `cited_best_supported`
  - `reference_overlap`, `answer`
  - `raw_output`, `first_raw_output` (retries only), `done_reason`,
    `output_tokens`, `elapsed_s`
  - on error: `error`, `error_message`, `error_detail`
- **Metrics.** Each is a share of the answerable or unanswerable questions;
  errors count as failures.

  | Metric | Definition |
  |---|---|
  | `answered_and_grounded` | Structural validity only |
  | `citation_correct` | **Any** citation is on an expected document and page |
  | `citation_precision` | **Every** citation is on an expected page, and there is at least one |
  | `cited_best_supported` | **Lexical proxy, not semantic proof.** Each source's score is the share of the answer's content words (lowercase, 3+ letters, minus stop words, `[n]` removed) found in it. A cited source tying for the best score counts. A best score of 0 counts as unsupported. |
  | `mean_reference_overlap` | Rough word overlap with the reference answer |
  | `refusal_accuracy` | Unanswerable questions with `answerable=false` |
  | `llm_skipped_on_unanswerable` | Unanswerable questions where retrieval found nothing, so the LLM wasn't called |
  | `errors` | Count of rows with an error |

## 20. Evaluation dataset and corpus

- **Corpus:** 3 original study-note documents written for the project, so
  there are no copyright issues: `mechanics`, `electricity` and
  `acids_bases`, 4 pages each. Pages are separated by `=== page ===`.
  - The PDFs are generated in memory and never committed.
  - With the default settings this gives **12 chunks, one per page**.
- **Questions:** 26 in `questions.jsonl`. 21 are answerable, each with
  `expected_document`, `expected_pages` and `reference_answer`. 5 are
  unanswerable (photosynthesis, the 2018 World Cup, DNA, compound interest,
  the photoelectric effect).
  - The labels were checked by hand for every failing case so far: each
    fact appears on exactly one page.
- **Recorded retrieval** (bge-small):

  | Metric | Value |
  |---|---|
  | hit@1 | 0.905 |
  | hit@3 | 0.952 |
  | hit@5 | 1.0 |
  | MRR | 0.938 |

  - The weakest correct hit scored 0.583, while unanswerable questions
    scored 0.406–0.653. That overlap is why min_score is 0.55, which
    filters only u2.
- **[Limitation]** The set is small: one answerable question is worth about
  4.8 points.

## 21. Test architecture and coverage

- **Layout:** 22 `test_*.py` modules plus `conftest.py`, `fakes.py` and `pdf_factory.py` under `backend/tests/`, about 700 tests. No test
  needs the network, keys, Ollama or a model download.
- **Fixtures** (`conftest.py`): `make_settings(**overrides)` defaults
  `qdrant_path` to `:memory:`; `client_factory` builds a `TestClient` with
  injected factories and `FakeEmbeddingProvider`.
- **Fakes:**
  - `fakes.py`: a deterministic hashed bag-of-words embedder
  - `pdf_factory.py`: fpdf2 PDFs
- **Areas covered:** config and feature flags, the access guard and key
  strength, error mapping and safe validation errors, logging, providers
  (OpenAI mocked, Ollama with `MockTransport`), PDF validation and
  extraction, the cleaner, the chunker, embeddings, the vector store (memory
  and disk), the documents API, including ASGI-level upload-limit tests,
  RAG search, RAG answers (citations, labels, retry), and evaluation
  helpers.
- **Opt-in:** `EDUAGENT_RUN_INTEGRATION=1` runs the real fastembed model
  test.

## 22. Security, privacy and safety

- **Feature gates:** `chat_test`, `documents` and `rag` each have an
  `*_ENABLED` flag.
  - **development/test:** enabled by default.
  - **staging/production:** disabled by default, returning a plain 404 that
    looks like an unknown route. Enabling one requires `API_ACCESS_KEY`,
    which must be at least 32 characters, not a placeholder and not
    repetitive; otherwise startup fails. The key is compared in constant
    time.
- **Error messages:**
  - In staging/production, provider messages are generic.
  - `debug_detail` goes to server logs only.
  - Validation errors never echo input.
  - Settings use `hide_input_in_errors`.
- **Logs:** IDs, counts, lengths and timings only. Never document text,
  queries, answers, prompts or keys.
- **Prompt injection:** source and question text is neutralised, and the
  system prompt tells the model to ignore instructions inside sources. This
  is basic containment, not a complete defence. **[Partial]**
- **[Limitation]** No rate limiting and no spending cap.
- **[Limitation]** The access guard runs after the body is parsed, so an
  unauthenticated upload is received (within the size limit) before it gets
  401.

## 23. Configuration and environment variables

- **Sources:** `backend/.env` (resolved from `config.py`'s location, so the
  working directory doesn't matter) plus process environment variables,
  which take precedence.
- **Reference:** every variable is documented in `backend/.env.example`.
  Blank values count as unset.
- **No `backend/.env` exists here,** so the defaults apply.
- **Groups:**

  | Group | Variables |
  |---|---|
  | App | `APP_ENV`, `LOG_LEVEL` |
  | LLM | `DEFAULT_LLM_PROVIDER`, `LLM_TIMEOUT_SECONDS`, `OPENAI_*`, `OLLAMA_*` |
  | Access | `CHAT_TEST_ENDPOINT_ENABLED`, `DOCUMENTS_API_ENABLED`, `RAG_API_ENABLED`, `API_ACCESS_KEY` |
  | Embeddings | `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, `EMBEDDING_CACHE_DIR`, `EMBEDDING_BATCH_SIZE` |
  | Qdrant | `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_PATH`, `QDRANT_COLLECTION_PREFIX`, `QDRANT_TIMEOUT_SECONDS` |
  | Limits | `MAX_UPLOAD_MB`, `MAX_PDF_PAGES`, `MAX_EXTRACTED_CHARS`, `PDF_PROCESSING_TIMEOUT_SECONDS`, `MAX_CONCURRENT_PDF_EXTRACTIONS` |
  | Chunking | `CHUNK_SIZE`, `CHUNK_OVERLAP` |
  | Retrieval | `RETRIEVAL_TOP_K`, `RETRIEVAL_MAX_TOP_K`, `RETRIEVAL_MIN_SCORE` |

- **Startup validators reject:**
  - overlap ≥ chunk size
  - top_k > max_top_k
  - `QDRANT_API_KEY` without `QDRANT_URL`
  - a missing OpenAI key when OpenAI is used
  - exposed features without a strong access key

## 24. Local development and troubleshooting

- **Commands:** see [CLAUDE.md §3](../CLAUDE.md).
- **Common problems:**

  | Symptom | Cause and fix |
  |---|---|
  | 503 "Could not connect to Ollama" | Run `ollama serve` |
  | 503 "model … not available" | `ollama pull <model>` |
  | 504 | Timeout: raise `LLM_TIMEOUT_SECONDS` (CPU is slow) |
  | 502 "truncated (reason: length)" | Reply exceeded `OLLAMA_NUM_PREDICT` |
  | 502 with citation messages | See §14 and the debugging guide in CLAUDE.md §6 |
  | Startup fails with a Qdrant lock or `VectorStoreConfigurationError` | Another process holds `backend/data/qdrant` (local mode is single-process) |
  | First upload or search is slow | fastembed is loading or downloading its model |
  | Upload 422 | Scanned PDF (no OCR), encrypted, too many pages, and so on |

- **Diagnosing an answer:** use `/api/v1/rag/search` to see retrieval
  without the LLM, then `eval_answers` to inspect raw model JSON.

## 25. Deployment

**[Planned]** There is no Dockerfile, CI or deployment configuration.

**Before deploying:**
- Use `APP_ENV=staging` or `production` with a strong key.
- Use a Qdrant server (`QDRANT_URL`) if running more than one worker.
- Put rate limiting at a gateway.
- Set an OpenAI spending cap.

## 26. Completed phases and milestones (git history)

| Commit | Milestone |
|---|---|
| `630d986` | **Phase 1:** FastAPI foundation, config, JSON logging, the OpenAI/Ollama provider abstraction, `/health`, `/models`, `/chat/test` |
| `a9b3919` | **Phase 2 Stage 0:** Phase 2 configuration, shared `ProviderError`, per-feature access hardening |
| `8ea91d1` | **Stage 1:** PDF validation and bounded, page-aware extraction |
| `e8efd0e` | **Stage 2:** text cleaning and page-aware chunking |
| `62c2c56` | **Stage 3:** embedding providers (fastembed, OpenAI) |
| `94d275f` | **Stage 4:** Qdrant store and `/health/ready` |
| `e1e7465` | **Stage 5:** ingestion pipeline, document API, streaming upload limit |
| `13e0aba` | **Stage 6:** retrieval and `/rag/search` |
| `39c206f` | **Stage 7:** grounded answers with validated citations, `/rag/ask` |
| `dd2a879` | **Stage 8:** evaluation set, tuned `RETRIEVAL_MIN_SCORE` (0.55 for bge-small), docs |

**After Stage 8 (uncommitted):** live evaluation with Ollama and a series of
citation-quality improvements. See §28.

## 27. Important technical decisions and their reasons

- **Async, provider-agnostic LLM layer with a registry.** It shares
  connection pools and is ready for LangGraph.
- **Ollama via httpx rather than an SDK.** The API is small, and tests can
  use a mock transport.
- **Two-level error detail.** No leaks to clients; full detail in the logs.
- **Truncation is an error, and there's no silent fallback.** A wrong or
  partial answer is worse than an explicit failure.
- **Document ID is the SHA-256 of the bytes, and point IDs are
  deterministic.** This makes re-indexing idempotent and detects duplicates.
- **Embed everything before writing, with compensating delete.** There are
  no half-indexed documents.
- **One collection per embedding model.** Vectors of different sizes or
  models never mix.
- **Conservative cleaning; chunks never span pages.** Formulas are
  preserved, and citations can name an exact page.
- **No LLM call when nothing is retrieved.** It saves cost and avoids
  ungrounded answers.
- **Strict citation validation, one bounded retry.** This favours
  trustworthy citations over higher answer rates. Validation was **never
  weakened to improve metrics**: auto-inserting `[n]` from `cited_sources`
  was explicitly rejected.
- **`answerable` first in the schema; Ollama temperature 0 with a
  `num_predict` cap.** The first gives better refusals; the second gives
  repeatable runs and stops runaway generation. In the first live run,
  unbounded generation caused 3 timeouts of 3 minutes each.
- **Neutral citation wording** (no example numbers in the instructions).
  Example numbers anchored the small model's citations (§28).

## 28. Known limitations, bugs and the citation investigation

**General limitations:**
- no OCR
- local Qdrant is single-process
- threads can't be killed
- no rate limiting
- `grounded` doesn't verify that the cited text supports the claim
- only one inline citation is required per answer
- `[1, 2]` maths intervals are read as citations
- the bge-small score overlap (§12)
- the evaluation set is small
- OpenAI paths are unverified live

**Citation investigation** (Ollama `qwen2.5:3b`, CPU, 26 questions:
21 answerable and 5 unanswerable). Earlier reports were overwritten unless a
file is named.

| Run | Change | Citation metric | Other | Report |
|---|---|---|---|---|
| 1 | Stage 8 code, `LLM_TIMEOUT_SECONDS=180` | citation_correct 0.333 | grounded 0.381, refusal 0.4, **16 errors** (13 validation, 3 timeouts from runaway replies of over 1,000 tokens) | not kept |
| 2 | num_predict 512, temp 0, `answerable` first, explicit citation format and refusal examples, richer diagnostics | 0.619 | grounded 0.905, refusal 1.0, 2 errors (no inline marker) | not kept |
| 3 | Visible `[n] (Title, page p):` labels, one citation retry, `sources_sent` in reports | 0.762 | grounded 1.0, 0 errors | `answers_ollama_before_final_fixes_20261130_092024.json` |
| 4 | Copied-label rejection, retry wording forbidding label text, added `citation_precision` and `cited_best_supported` | **0.667** precision | all three citation metrics agree | `answers_ollama_before_neutral_prompt_20261130.json` |
| 5 | **Neutral wording:** removed the example numbers `[1]`, `[2]`, `[3]` from the instructions; label example became `[n] (Title, page p):` | **0.857** precision (18/21) | grounded 1.0, refusal 1.0, 0 errors | `answers_ollama.json` (current) |

**Findings, confirmed from the reports, the corpus and raw outputs:**
- **The labels are right.** Every expected label was checked against the
  corpus, and each fact is on exactly one page. Retrieval always included
  the correct source.
- **The model picks the wrong number itself.** Every wrong citation
  originates in the **model's own JSON**: the inline marker and
  `cited_sources` agree. Parsing, validation and the retry never change the
  number.
- **The answer text is still right.** The wrong-number answers copy the
  correct source almost word for word.
- **Wrong citations were only ever [2] or [3].**
- **Run 4 → run 5:** prompt wording was the only variable; the code files'
  modification times confirm this. Removing the example numbers raised
  precision from 0.667 to 0.857. m1, e2, e3, e7 and c3 were fixed; c1
  regressed.
- **The word-overlap proxy agreed with the manual verdicts** on all 21
  questions in runs 4 and 5.

**Remaining failures in run 5:**

| ID | Model cited | Correct | Notes |
|---|---|---|---|
| m3 | [2] (mechanics p4) | [1] (mechanics p2, page 2) | Same wrong number in every run since run 2 |
| m6 | [3] (electricity p1) | [2] (mechanics p3, page 3) | Same wrong number in every run since run 2 |
| c1 | [3] (acids p2) | [1] | Only 3 sources; wrong in runs 2 and 5, correct in runs 3 and 4 (run 1 errored). Consistent for a given prompt (always [3] since the neutral prompt) but changes with prompt wording |

**Targeted experiments (completed, evaluation-only).** Both used direct
calls with no retry, the same chunks, model and options as run 5, and
prompts verified before the calls. The controls were m4, m5 and c4.

1. **Page-number A/B** (`eval/ab_page_numbers.py`).
   - **Design:** B removes page numbers from the source tags and labels;
     everything else is identical. The system prompt is unchanged, so it
     still describes labels as `[n] (Title, page p):`.
   - **Runs:** two, with identical results.
   - **Observed:** m3 [2], m6 [3] and c1 [3] in both A and B, with
     identical replies. The controls were correct.
   - **Conclusion:** the page-number hypothesis is **refuted.**
2. **Source-order rotation** (`eval/rotation_order.py`, report
   `rotation_order_qwen2.5-3b_20261130T054115Z.json`).
   - **Design:** chunks are reordered and renumbered; content is unchanged.
   - **m3:** chose [2] in both orders. In the order 1,3,4,5,2 (by original
     number), [2] held an unrelated page.
   - **c1:** chose [3] in both orders. In the order 3,1,2, [3] held another
     page.
   - **Controls:** followed their source to [4], [5] and [4] when reversed.
   - **m6 is inconclusive:** its correct source landed at [3] in both orders
     (a design flaw), so "always [3]" and "correct" can't be told apart.

**Findings (observed):**
- For m3 and c1, the model emits a **fixed citation number per question**,
  regardless of which source holds that number.
- It doesn't follow a particular distractor, and page numbers aren't the
  cause.
- The answer text always comes from the correct source.
- The "similar-looking source" explanation (old hypothesis 2) doesn't fit:
  c1's chosen source shares no words with the question.

**Hypotheses (not yet tested):**
1. **Priming by the answer text:** digits or ordinal words in the answer
   just written prime the number, for example "**second** law" → [2] and
   "BF**₃**" → [3]. No cue is obvious for m6.
2. **A fixed number from the question or prompt context.**
3. **Limited ability of a 3B model** to link a citation number to its
   content.

## 29. Pending work and prioritised roadmap

1. **[Planned, not approved or implemented] Citation-first schema
   experiment** (evaluation-only).
   - **Arms:** an evaluation-only copy of `GroundedAnswer` ordered
     `answerable`, `cited_sources`, `answer`, against the production order.
   - **Questions:** m3, m6 and c1, plus controls m4, m5 and c4, with the
     same chunks and options.
   - **Interpretation:**
     - If m3 and c1 become correct, answer-text priming is supported.
       Citation-first would then be a candidate production change, needing
       a full `eval_answers` run first.
     - If not, compare another model.
   - **Reuse:** `eval/ab_page_numbers.py` (helpers) and
     `eval/rotation_order.py` (ordering and verification).
2. **[Planned] Corrected m6 order:** sources in the order 2,1,4,3,5 by
   original number. The correct source goes to [1], the distractor to [4],
   and an unrelated source to [3]. This resolves the inconclusive rotation
   result.
3. Depending on the results:
   - adopt citation-first ordering in production (after a full evaluation), or
   - test another model (`llama3.2:3b`; `gemma3:4b` if memory allows), or
   - add a **non-blocking** citation-support warning in the answer service,
     based on the lexical proxy: log it or flag it, and never change
     `grounded` or reject answers until it's validated on more data.
4. Larger evaluation set and real study material; re-tune `min_score`.
5. **Phase 3+ [Planned]:**
   - LangGraph agents and tools
   - learning memory
   - quiz generation
   - safety layer
   - React frontend
   - deployment: Docker, CI, rate limiting

## 30. Future architecture and scalability

- **More than one worker:** needs a Qdrant server. The in-flight duplicate
  set is per process; across processes, two simultaneous identical uploads
  both pay for embedding, though the index stays correct.
- **Long PDFs:** a process-based extractor would allow a hard CPU limit.
- **Agents:** can reuse `ProviderRegistry`, `Retriever` and `AnswerService`
  as tools. Keep routes thin and put orchestration in services.
- **Public exposure:** rate limiting, spending caps and authentication
  beyond a single shared key.
- **Multilingual material:** the cleaner and chunker already preserve
  Devanagari, but the embedding model is English-focused.
