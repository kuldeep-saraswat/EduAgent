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

## Answer evaluation (not yet run)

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

**Status: no recorded run.** No live LLM was available when Phase 2 was
built: Ollama was not running and no OpenAI key was configured. **No claim
is made about answer quality or about structured-output reliability of small
local models** (for example `llama3.2` 3B) until a run is recorded in
`backend/eval/reports/`.
