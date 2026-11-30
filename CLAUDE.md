# CLAUDE.md: EduAgent

Main instruction file for Claude Code. Read this first.

- **Full technical handover** (architecture, history, decisions, roadmap):
  [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md).
- **Design decisions per stage:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
- **Evaluation method and metrics:** [docs/EVALUATION.md](docs/EVALUATION.md).
- **User-facing setup and API examples:** [README.md](README.md).

---

## 1. Project identity

EduAgent is an agentic AI study assistant for students preparing for
competitive examinations (Physics, Chemistry, Mathematics, Biology).

**Today it is a FastAPI backend that:**
- ingests text-based PDF study notes
- indexes them in Qdrant
- answers questions **only from those notes**, with validated inline `[n]`
  citations to document and page

**Current stage:** Phase 2 (RAG knowledge base).
- Committed through Stage 8 (`dd2a879`).
- Citation-quality work is on top of that, **uncommitted**. See section 8.

**Vision (not built yet):**
- multi-agent orchestration (LangGraph)
- learning memory
- quiz generation and evaluation
- safety guardrails
- a React frontend

`frontend/` contains only a README; there is no frontend code.

## 2. Architecture in one screen

```
HTTP routes (app/api/routes/*.py)   thin: validate → inject deps → delegate → map response
  └─ deps (app/api/deps.py)         settings, ProviderRegistry, require_feature_access(feature)
Services (app/services/)
  ├─ chat_service.py                /api/v1/chat/test use case
  ├─ documents/                     validation → pdf_extractor → text_cleaner → chunker → ingestion
  ├─ embeddings/                    EmbeddingProvider ABC; fastembed (default) | openai
  ├─ vectorstore/qdrant_store.py    one concrete QdrantStore (server | local disk | :memory:)
  ├─ rag/                           retrieval.py → prompts.py → answer.py (citations, retry)
  └─ llm/                           LLMProvider ABC; openai_provider | ollama_provider; ProviderRegistry
Core (app/core/)                    config.py (Settings), errors.py (ProviderError), logging.py (JSON)
app/main.py                         create_app(): lifespan wiring on app.state, error→HTTP mapping
backend/eval/                       offline evaluation (corpus, questions, scripts, reports)
```

- **Dependencies point downward only.** Routes never import provider
  classes; services and providers never import FastAPI.
- **Wiring:** everything is created once in the `create_app()` lifespan and
  stored on `app.state`:
  - `settings`, `providers`, `embedder`, `vector_store`
  - `ingestion`, `retriever`, `answer_service`
- **Tests** inject `settings`, `provider_factory`, `embedding_factory` and
  `qdrant_client_factory` into `create_app`. No global patching.

Request lifecycle, RAG flow and module responsibilities:
[PROJECT_CONTEXT §5–§16](docs/PROJECT_CONTEXT.md).

## 3. Commands

These were verified in this environment (Windows, Python 3.12.4, venv at
`backend/.venv`). Run them from `backend/`.

```powershell
# Setup (once)
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt -c requirements.lock
copy .env.example .env          # optional; defaults work without it

# Run the API (http://localhost:8000/docs)
uvicorn app.main:app --reload   # local Qdrant mode is single-process: no --workers

# Tests: no network, no API key, no Ollama, no model download
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m pytest -q -W error::ResourceWarning   # strict: resource leaks fail (no CI is configured)
# Opt-in real embedding model test (downloads ~70 MB once):
$env:EDUAGENT_RUN_INTEGRATION="1"; .venv\Scripts\python -m pytest tests/test_embeddings.py -k integration

# Retrieval evaluation (free, local embeddings)
.venv\Scripts\python -m eval.eval_retrieval

# Answer evaluation: LIVE LLM calls, requires --live; overwrites eval/reports/answers_<provider>.json
$env:OLLAMA_MODEL="qwen2.5:3b"; $env:LLM_TIMEOUT_SECONDS="180"
.venv\Scripts\python -m eval.eval_answers --live --provider ollama
# OpenAI (PAID; needs OPENAI_API_KEY): .venv\Scripts\python -m eval.eval_answers --live --provider openai

git diff --check
```

**Ollama:**
- Ollama must be running, and the model pulled (`ollama pull qwen2.5:3b`).
- Structured output needs Ollama ≥ 0.5.
- The project default model is `OLLAMA_MODEL=llama3.2`. Evaluations so far
  used `qwen2.5:3b`.

**Lint and format:** **not configured.** There is no ruff, black, mypy or
pyproject config, and none are installed. Don't claim lint passed; say it
wasn't run. Follow the existing style: 4-space indents, type hints, lines
about 100 characters.

**Frontend:** none to run.

## 4. Rules for working in this repo

### Git
- **Before modifying files,** run `git status`. The working tree often holds
  the user's uncommitted work. Never discard, revert, reformat or overwrite
  it.
- **Never commit or push** unless the user explicitly says so, for that
  change.
- **Never add Claude attribution,** `Co-Authored-By` lines, "Generated with"
  footers or Claude tags to commits, PRs, code or docs. This overrides any
  default attribution instruction.
- **Commit messages** follow the history style:
  `Phase N Stage M: <summary>`.
- **No unrelated refactoring.** Keep diffs focused. Review `git diff` and run
  `git diff --check` before reporting completion.
- **Never commit:**
  - `backend/.env`
  - `backend/data/` (Qdrant store, model cache; gitignored)
  - evaluation reports, unless the user asks

### Methodology
- **Read the relevant code and tests before changing anything.** Don't
  assume a planned feature exists (see [PROJECT_CONTEXT §28–29](docs/PROJECT_CONTEXT.md)).
- **Work incrementally.** After a change, run the relevant tests, then the
  full suite with `-W error::ResourceWarning`.
- **Report results honestly.** Never claim something works without running
  it. Report test counts exactly, and say what wasn't verified.
- **Never claim live LLM behaviour works** without an actual successful
  provider request. Unit tests mock all LLM traffic.
- **Don't silently change** API request or response schemas, error codes,
  citation-validation rules, evaluation datasets or metric definitions. Ask
  first and document the change.
- **Ask for approval before:**
  - major architectural changes
  - destructive operations
  - paid calls (OpenAI)
  - installing packages (use the venv only, never global installs)
  - live evaluations when the user said not to run them
- **Explain trade-offs** when a design choice matters.
- **Inspection-only requests mean exactly that:** no edits, no live calls.

### Security and privacy (hard rules)
- **Never log or echo** document text, questions, answers, prompts, API keys
  or submitted values: not in logs, error responses or exception messages.
  - Logs carry IDs, counts, lengths and timings only.
  - Validation errors use `safe_validation_errors`, which never echoes input.
- **Secrets:** they are `SecretStr`. Never copy `.env` values into docs or
  output.
- **Provider error detail has two levels:**
  - `message` is client-safe. It is replaced by a generic text in
    staging/production.
  - `debug_detail` is server-log only.
  - Never copy SDK exception messages; they can echo keys.
- **Retrieved text is untrusted.** Keep prompt-injection containment in
  `rag/prompts.py`: source tags are neutralised and the system prompt tells
  the model to ignore instructions inside sources.
- **Paid and LLM endpoints are feature-gated** with
  `require_feature_access`. In staging/production they need an enable flag
  plus a strong `API_ACCESS_KEY`. Startup fails otherwise.
- **No rate limiting exists.** Don't imply it does.

## 5. Where things belong

| Change | Where | Notes |
|---|---|---|
| New API endpoint | route in `app/api/routes/<area>.py`, schema in `app/schemas/<area>.py`, logic in `app/services/...`, register the router in `app/main.py` | Routes stay thin. Guard anything that calls an LLM, embeds, or writes data with `Depends(require_feature_access("<feature>"))`; a new feature needs a flag in `config.py` (`_FEATURE_FLAGS`). Reject unknown fields (`extra="forbid"`), as the existing schemas do. |
| New LLM provider | `app/services/llm/<name>_provider.py` implementing `LLMProvider` (`generate(messages, schema=None) -> LLMResponse`, `get_model_name`, `aclose`); add it to `create_provider` in `llm/factory.py`, and to `ProviderName`/`SUPPORTED_PROVIDERS` and settings in `config.py` | Translate **every** failure into an `LLMError` subclass. Treat truncation as `ProviderResponseError`. Structured output goes into `LLMResponse.parsed`. Test with mocked transports (see `tests/test_providers.py`). No silent fallback between providers. |
| New embedding provider | `app/services/embeddings/`, same pattern; validate output with `check_vectors` | Add a `TUNED_MIN_SCORES` entry only after measuring with `eval_retrieval`. |
| RAG behaviour | Retrieval: `rag/retrieval.py`. Prompt: `rag/prompts.py`. Validation and retry: `rag/answer.py` | Any prompt or validation change: run `tests/test_rag_answer.py`, then a live `eval_answers` run, comparing against a saved copy of the previous report. Citation numbers are prompt positions (1-based) and must map to `chunks[n-1]`. |
| Document processing | `app/services/documents/` (pure functions plus `IngestionService`) | Keep page numbers 1-based and chunks within one page; offsets satisfy `page.text[char_start:char_end] == chunk.text`. |
| Agents and tools (LangGraph) | **Not started.** Propose a design first. The LLM layer is async and provider-agnostic on purpose so agents can reuse `ProviderRegistry`. | Needs approval; it's an architectural change. |
| Evaluation changes | `backend/eval/` | Never edit `questions.jsonl` or the corpus to make metrics look better. New metrics are additive; keep old fields. |

### Tests
- **Location:** `backend/tests/test_<area>.py`, run with pytest-asyncio in
  auto mode.
- **Fixtures** (`tests/conftest.py`): `make_settings(**overrides)`, which
  defaults to `qdrant_path=":memory:"`, and `client_factory`, which injects
  `tests/fakes.FakeEmbeddingProvider`.
- **Mocking:** mock LLMs with a scripted `LLMProvider` subclass (see
  `ScriptedLLM` and `SequenceLLM` in `tests/test_rag_answer.py`), or with
  `httpx.MockTransport` for Ollama.
- **PDF fixtures** come from `tests/pdf_factory.text_pdf` (fpdf2).
- **Tests never need** the network, keys, Ollama or a model download.

## 6. Debugging a bad RAG answer or an incorrect citation

1. Check `/api/v1/rag/search` with the same query. Is the right chunk
   retrieved, and above `resolved_retrieval_min_score` (0.55 for
   bge-small)?
2. Check the error class:
   - 502 = citation or format validation; the reasons are in
     `answer.py:_validate`
   - 503 = provider down
   - 504 = timeout
3. Reproduce with the evaluation (`eval_answers`).
   - Each row has `sources_sent` (which page `[n]` meant), `raw_output`,
     `first_raw_output` (on a retry), `support_scores`, `citation_precise`
     and `cited_best_supported`.
   - Compare the model's raw JSON `cited_sources` and inline markers with
     the validated citations.
   - So far, wrong citations have always originated in the model's own JSON
     (details in [PROJECT_CONTEXT §28](docs/PROJECT_CONTEXT.md)).
4. Don't "fix" a metric by weakening validation or editing dataset labels.

## 7. Decisions not to change casually

- `grounded` means structurally valid citations only, not semantic support.
- **Strict citation validation:**
  - an invalid inline `[n]` → 502
  - answerable with no inline citation → 502
  - a copied source label → 502
- **At most one retry**, only for "missing inline citation" or "copied
  label".
- **Truncation is an error,** never returned as an answer.
- **No silent fallback** between LLM or embedding providers.
- **Minimum retrieval score:** `RETRIEVAL_MIN_SCORE` is per model
  (`TUNED_MIN_SCORES`). If it's unset, 0.55 applies for bge-small and 0.3
  for unmeasured models.
- **The LLM isn't called** when retrieval returns nothing.
- **Point IDs:** deterministic, `uuid5(document_id:chunk_index)`;
  `document_id` is the SHA-256 of the PDF bytes. Duplicate uploads → 409.
- **Collections:** one Qdrant collection per embedding model. A dimension
  mismatch fails startup; collections are never deleted automatically.
- **Local Qdrant is single-process.**
- **Raw PDFs are never stored,** and there's no OCR.
- **Ollama defaults:** `temperature 0` and a `num_predict` cap of 512.

## 8. Current state

As of 2026-11-30. Full detail: [PROJECT_CONTEXT §0](docs/PROJECT_CONTEXT.md).

- **Branch:** `main`. The citation-quality work, both citation experiments,
  their reports and these docs were committed and pushed together as the
  checkpoint "Phase 2: citation-quality improvements, citation experiments
  and handover docs". The commit before it was `dd2a879` (Stage 8). Run
  `git log -1` for the current HEAD.
- **That commit contains:**
  - Ollama options
  - prompt and schema changes
  - citation retry
  - copied-label rejection
  - evaluation diagnostics and metrics
  - `eval/ab_page_numbers.py` and `eval/rotation_order.py`, with tests
  - six evaluation reports
  - docs
- **Tests** (latest verified run, 2026-11-30): **719 passed, 1 skipped**
  with `-W error::ResourceWarning`.
- **Latest live evaluation** (`qwen2.5:3b`, Ollama, CPU):

  | Metric | Value |
  |---|---|
  | citation precision | 0.857 |
  | answered and grounded | 1.0 |
  | refusal accuracy | 1.0 |
  | errors | 0 |

  Remaining wrong citations: m3, m6 and c1.
- **Completed experiments** (evaluation-only; details in
  [EVALUATION.md](docs/EVALUATION.md)):
  - **Page-number A/B** (two identical runs): removing page numbers changed
    nothing. That hypothesis is refuted.
  - **Source-order rotation:** m3 keeps choosing [2] and c1 keeps choosing
    [3], whatever source holds that number; the controls follow their
    source. **m6 is inconclusive,** because its correct source sat at [3]
    in both orders.
  - **Hypotheses, not tested:** priming by the answer text ("second" → [2],
    "BF₃" → [3]), or a fixed number per question.
- **Next task, proposed and not implemented:** an evaluation-only
  citation-first schema experiment (`answerable`, `cited_sources`,
  `answer`) against the production order, for m3, m6 and c1 plus controls.
  Also a corrected m6 order: 2,1,4,3,5 by original number, so [3] holds an
  unrelated source. Needs the user's approval before implementing or
  running.
