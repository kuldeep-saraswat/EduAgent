# Evaluation (Phase 2)

`backend/eval/` contains a small evaluation set and two scripts. It is not
part of the default `pytest` run.

## Dataset

- **Corpus:** 3 short study-note documents written for this project, so there
  are no copyright issues: `corpus/mechanics.md`, `electricity.md` and
  `acids_bases.md`. Each has 4 pages, separated by `=== page ===`.
- **PDFs:** the scripts generate them in memory at run time with fpdf2 and
  push them through the **real** pipeline: validation, pypdf extraction,
  cleaning, chunking, embedding and Qdrant (in memory). No PDF is committed.
- **Questions:** 26 in `questions.jsonl`.
  - 21 answerable, each with `expected_document`, `expected_pages` and a
    reference answer.
  - 5 unanswerable: off-corpus topics such as photosynthesis, DNA and the
    photoelectric effect.
- **Hit:** a retrieved chunk whose document and page match the expectation.

## Retrieval results (recorded run)

```bash
cd backend && python -m eval.eval_retrieval
```

**Setup:** embedding model `BAAI/bge-small-en-v1.5` (fastembed, local),
`CHUNK_SIZE=1000` and `CHUNK_OVERLAP=150`, giving 3 documents and 12 chunks.
The full report, including per-question ranks and scores, is in
`backend/eval/reports/retrieval_BAAI_bge-small-en-v1.5.json`.

| Metric | Value |
|---|---|
| hit@1 | 0.905 (19/21) |
| hit@3 | 0.952 (20/21) |
| hit@5 | 1.000 (21/21) |
| MRR@10 | 0.938 |

**Misses at rank 1:**
- **m6** ("SI unit of power"): rank 2. The electricity page on electrical
  power ranked first.
- **c5** (Henderson–Hasselbalch equation): rank 5. The question is mostly a
  proper name, and the equation text is symbol-heavy.

### `RETRIEVAL_MIN_SCORE` sweep

| min_score | answerable hits kept (in top 5) | unanswerable rejected (LLM not called) |
|---|---|---|
| 0.30 (old default) | 1.000 | 0.0 |
| 0.45–0.55 | 1.000 | 0.2 |
| 0.60 | 0.952 | 0.6 |
| 0.65 | 0.952 | 0.8 |
| 0.70 | 0.810 | 1.0 |

**Findings:**
- **Scores overlap.** bge-small cosine scores are compressed and high. The
  weakest correct hit scored 0.583, while unanswerable questions scored
  0.406–0.653, so **no threshold separates relevant from irrelevant
  questions cleanly** on this set.
- **0.3 was useless for this model:** it rejected nothing.
- **Decision:** the default for `BAAI/bge-small-en-v1.5` is **0.55**, the
  highest value that kept every correct hit here.
  - It only filters clearly unrelated questions (1 of 5 here). Refusing the
    rest depends on the LLM following the "answer only from sources"
    instruction, and the citation validation backs that up.
  - Models without a measured value (for example OpenAI
    `text-embedding-3-small`) keep the untuned 0.3.
  - An explicit `RETRIEVAL_MIN_SCORE` always wins.
- **Small sample.** 26 questions over 12 chunks is far too small to
  generalise from. Re-run the sweep on real study material before relying on
  the value, and re-tune whenever the embedding model changes.

## Answer evaluation

```bash
cd backend && python -m eval.eval_answers --live --provider ollama   # or openai (paid)
```

**What it measures:**
- answered-and-grounded rate and citation correctness: a cited source is on
  an expected page
- word overlap with the reference answer (a rough signal only)
- refusal accuracy on unanswerable questions
- how often the LLM was skipped
- validation errors

It refuses to run without `--live`.

**Diagnostics per question:**
- the number of sources sent and their top score
- the elapsed time
- for errors: the error class, message and debug detail
- for Ollama: the raw reply (first 2,000 characters), its `done_reason` and
  output token count

The report also records the model, the Ollama options and the timeout.

**Citation metrics:**
- `answered_and_grounded`: structural only. The answer cites valid source
  numbers.
- `citation_correct`: at least one citation is on an expected page.
- `citation_precision`: every citation is on an expected page (stricter).
- `cited_best_supported`: a lexical proxy. The cited source is the one
  sharing the most content words with the answer. It is a rough signal, not
  proof of support. A cited source that ties for the best score counts as
  supported; an answer sharing no content words with any source does not.

Retried rows record both raw replies (`first_raw_output`, `raw_output`),
plus `llm_calls` and `citation_retry`.

**Metric meanings** (each is a share of the 21 answerable questions,
unless noted; a question that ended in an error counts as a failure):

| Metric | Measures |
|---|---|
| `answered_and_grounded` | The answer passed citation validation, citing valid source numbers. Structural only: it does **not** check that the cited source supports the answer. |
| `citation_correct` | At least one citation is on an expected document and page. |
| `citation_precision` | There is at least one citation, and **every** citation is on an expected page. |
| `cited_best_supported` | Word-overlap proxy (defined above). Not semantic verification. |
| `mean_reference_overlap` | Average share of the reference answer's words found in the answer. A rough signal only. |
| `refusal_accuracy` | Share of the **5 unanswerable** questions answered with `answerable=false`. |
| `llm_skipped_on_unanswerable` | Share of the 5 unanswerable questions where retrieval found no source above `min_score`, so the LLM was not called. |
| `errors` | Number of questions (out of 26) that ended in a provider or validation error. |

### Latest recorded run (measured)

**Report:** `backend/eval/reports/answers_ollama.json`. It is a local file
and not committed.

**Conditions** (from the report header):

| Setting | Value |
|---|---|
| `run_at` | 2026-11-30T04:27:09+00:00 |
| Provider | `ollama` |
| Model | `qwen2.5:3b` |
| Ollama options | `num_predict` 512, `temperature` 0 |
| Timeout | 180 s |
| Embedding model | `BAAI/bge-small-en-v1.5` |
| `min_score` | 0.55 |
| Retrieval | `top_k` 5 (default), in-memory Qdrant |
| Dataset | 26 questions: 21 answerable, 5 unanswerable |

Inference ran on a CPU-only laptop. The Ollama server log reported version
0.40.19; the report itself doesn't record the version.

| Metric | Value |
|---|---|
| answered_and_grounded | 1.000 (21/21) |
| citation_correct | 0.857 (18/21) |
| citation_precision | 0.857 (18/21) |
| cited_best_supported | 0.857 (18/21) |
| mean_reference_overlap | 0.861 |
| refusal_accuracy | 1.000 (5/5) |
| llm_skipped_on_unanswerable | 0.2 (1/5, u2) |
| errors | 0 |

- **Unanswerable questions:** 4 of the 5 passed the 0.55 threshold, and the
  model refused them itself.
- **Retries:** e2 and c4 each needed the single citation retry
  (`llm_calls: 2`).
- **Agreement:** all three citation metrics agree on every question, because
  in this dataset each fact appears on exactly one page.

### Citation history (measured, same dataset and model)

All runs used `qwen2.5:3b` on Ollama. The runs before the 30 November ones
were overwritten, so their numbers come from the development analysis, not
from a saved report. `citation_precision` did not exist before run 4; for
runs 1–3 the figure shown is `citation_correct`.
- **Run 3:** every answer cited a single page, so its `citation_correct`
  equals what `citation_precision` would have been.
- **Run 1:** e2 and e3 each cited two pages, so precision there could have
  been lower. Run 2 cannot be checked, because its report was not kept.

| Run | Main change | Citation figure | Saved report |
|---|---|---|---|
| 1 | Stage 8 code, timeout 180 s | 0.333 (`citation_correct`), with 16 errors | not kept |
| 2 | `num_predict` 512, temperature 0, `answerable` first, explicit citation format | 0.619 | not kept |
| 3 | Visible `[n] (Title, page p):` source labels, one citation retry | 0.762 | `answers_ollama_before_final_fixes_20261130_092024.json` |
| 4 | Copied-label rejection, label-free retry wording, new metrics | 0.667 (`citation_precision`) | `answers_ollama_before_neutral_prompt_20261130.json` |
| 5 | Neutral wording: no example source numbers in the citation instructions | **0.857** (`citation_precision`) | `answers_ollama.json` |

- **Runs 4 → 5:** only `prompts.py` changed.
- **Runs 1–3** also included changes in code and validation, so their
  differences cannot be attributed to the prompt alone.

### Remaining citation errors (measured)

| ID | Question | Expected | Model cited | Correct source number |
|---|---|---|---|---|
| m3 | State Newton's second law of motion. | mechanics p2 | [2] → mechanics p4 | [1] |
| m6 | What is the SI unit of power? | mechanics p3 | [3] → electricity p1 | [2] |
| c1 | What is a Lewis acid? | acids_bases p1 | [3] → acids_bases p2 | [1] |

**These are model citation-selection errors, not parser or validation
errors:**
- The wrong number is already in the model's raw JSON. The inline marker and
  `cited_sources` agree.
- Validation and deduplication pass the number through unchanged.
- No retry ran for these three questions.
- The correct source was among those sent each time.
- The answer text matches the correct source.
- The expected labels were checked against the corpus.

**Validation limitation:** a valid but wrong source number passes
validation. `grounded` therefore does not guarantee that the cited source
supports the answer, and the system has **no semantic citation
verification**. The evaluation detects these cases only through the
dataset labels and the word-overlap proxy.

### Targeted experiments on m3, m6 and c1 (completed)

Both experiments are **evaluation-only**:
- Same retrieved chunks, model (`qwen2.5:3b`), schema and Ollama options as
  the latest run.
- Direct model calls with no retry; production code unchanged.
- Each prompt is verified programmatically before any call.
- The choice of source number is scored separately from validation.
- Controls: m4, m5 and c4.

**1. Page-number A/B** (`eval/ab_page_numbers.py`; 12 calls per run)
- **Variants:** A uses the production messages. B is identical except that
  page numbers are removed from the source tags and visible labels.
- **Reports:** `ab_page_numbers_qwen2.5-3b_20261130T045748Z.json` and
  `…T052436Z.json`. The two runs gave identical results.
- **Observed:**
  - m3 chose [2], m6 chose [3] and c1 chose [3] in **both** variants, with
    the same reply text in A and B.
  - The controls were correct in both variants. c4's choice ([1] in
    `cited_sources`) was correct, but both replies lacked an inline marker,
    so validation would reject them.
- **Conclusion:** page numbers are **not** the cause. The page-number
  hypothesis is refuted.

**2. Source-order rotation** (`eval/rotation_order.py`; 12 calls)
- **Report:** `rotation_order_qwen2.5-3b_20261130T054115Z.json`.
- **Design:** the same chunks are reordered and renumbered 1..N; content is
  unchanged.

| Question | Order (original source numbers) | Correct now at | Chose | Chosen number holds |
|---|---|---|---|---|
| m3 | 2,1,3,4,5 | [2] | [2] | the correct source |
| m3 | 1,3,4,5,2 (distractor moved last) | [1] | **[2]** | an unrelated page (mechanics p1) |
| m6 | 1,3,2,4,5 | [3] | [3] | the correct source |
| m6 | 3,1,2,4,5 | [3] | [3] | the correct source |
| c1 | 2,3,1 | [3] | [3] | the correct source |
| c1 | 3,1,2 (distractor moved first) | [2] | **[3]** | another page (acids p3) |
| m4 / m5 / c4 | original, then reversed | [1], then [4] / [5] / [4] | same | the correct source; the number moved with it |

- **Reading the table:**
  - The model chose the same number (m3 [2], c1 [3]) whatever source held
    it.
  - The controls followed their source to its new position.
  - All 12 replies parsed. Inline markers and `cited_sources` agreed in 11
    calls; the exception was c4 in the original order, where the inline
    marker was missing (the known formatting failure).
- **m6 is inconclusive:** in both m6 orders the correct source ended up at
  [3]. A fixed "[3]" and a correct choice therefore look the same. This is a
  design flaw of that run.

**Combined findings (observed):**
- For m3 and c1, the citation number is produced **independently of which
  source holds the content**. It is a fixed number per question.
- Not following a particular distractor, and not caused by page numbers.
- The answer text always comes from the correct source.

**Hypotheses (not yet tested):**
- **Priming by the answer text:** the number is primed by digits or ordinal
  words in the answer just generated, for example "**second** law" before
  [2] and "BF**₃**" before [3]. No such cue is obvious for m6.
- **A fixed number from the question or prompt context.**
- **c1:** earlier described here as unstable. It is consistent for a given
  prompt (always [3] since the neutral prompt) but changes with prompt
  wording.

### Next experiment (proposed, not implemented)

- **Citation-first schema:** an evaluation-only copy of the schema with
  fields ordered `answerable`, `cited_sources`, `answer`, compared with the
  production order. Questions: m3, m6 and c1, plus controls.
  - If m3 and c1 become correct, answer-text priming is supported.
    Citation-first would then be a candidate production change, needing a
    full evaluation first.
  - If not, compare another model (`llama3.2:3b`).
- **Corrected m6 order:** sources in the order 2,1,4,3,5 by original number.
  The correct source goes to [1], the distractor to [4], and [3] holds an
  unrelated source.

### Limitations

- **Sample size:** one answerable question is worth about 4.8 percentage
  points.
- **Scope:** results apply only to this model, prompt and corpus.
- **Provider coverage:** no OpenAI answer evaluation has been run.
- **The word-overlap proxy can mislead:** it can be wrong for paraphrased
  answers, or for sources that share many of the same words.
