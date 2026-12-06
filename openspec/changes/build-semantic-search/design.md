## Context

A new, empty repository (see proposal.md, Why). All 18 planning decisions, with reasons, are in `docs/PROJECT_DECISIONS.md`. Requirements live in `specs/`. This document covers how the pieces fit together and how the Claude/Student split works in practice.

Constraints that shape the design:
- Runs on one laptop (Apple M4 Pro, 24 GB): models run locally, on MPS when available, otherwise on CPU.
- The core logic (metrics, tokenization, numpy search, RRF, thresholds, kNN) is written by the student, so it sits behind small pure functions that are easy to stub and test.
- Tests never download models or datasets.

## Goals / Non-Goals

**Goals:**
- One pipeline: prepare → build indexes → eval (which also picks the best settings) → serve, runnable in 5 commands.
- Student functions take plain Python/numpy inputs, so their tests need no models, network or database.
- Claude's plumbing is testable on its own, before the student's functions exist, by passing in fakes.

**Non-Goals:**
- Serving reranked results from the API (reranking is eval-only).
- Incremental index updates; the corpus is fixed.
- Optimizing beyond the 1-second latency requirement.

## Decisions

### D1. Repository layout follows the brief
```
app/      main.py (FastAPI), schemas.py, config.py, bm25.py, dense.py, hybrid.py, knn.py
data/     prepare.py (download + sampling), build_index.py (BM25 + embeddings + pgvector)
evals/    metrics.py, run_eval.py, thresholds.py, part_b.py, rerank.py, hard_queries.jsonl, results/
tests/    one test file per module
docs/     PROJECT_DECISIONS.md, tasks/ (student task cards)
```
Generated files live under `data/prepared/`, `data/index/` and `data/selection.json`, all gitignored. Committed evidence: `evals/results/*.json` and the histogram PNGs the README embeds.
*Alternative:* a `src/` package layout. Rejected: the brief recommends this layout and graders look for it.

### D2. Student work behind pure functions, plumbing around them
Each student task is one or a few functions with plain inputs and outputs, for example:
- metrics: `recall_at_k(first_relevant_ranks, k)`, `mrr_at_k(...)`, `ndcg_at_k(ranked_ids, relevant_ids, k)`
- sampling: `build_corpus(queries, qrels, corpus_ids, seed) -> Sample`, working on in-memory data
- tokenization: `tokenize(text, variant) -> list[str]`
- dense: `format_for_model(text, role, model)`, `search(matrix, query_vec, k) -> (ids, scores)`
- hybrid: `rrf(lists, k_const=60, depth=100)`
- thresholds: `choose_threshold(answerable, unanswerable) -> (threshold, tr, fr)`
- kNN: `vote(neighbor_intents, neighbor_scores) -> intent`, `choose_k(...)`

Claude's code (downloading, file I/O, model loading, batch encoding, the eval runner, the API, the database) calls these functions. The runner and the API take retrievers as parameters, so Claude's tests use fakes and pass while the student's stubs still raise `NotImplementedError`. Exact signatures are fixed in each slice's stub and may be adjusted when the stub is written; the specs don't depend on them.
*Alternative:* the student writes whole modules. Rejected: it mixes learning work with I/O plumbing and makes checking harder.

### D3. Student task workflow
For each [Student] task, Claude commits to the slice branch: the stub (signature + docstring + `raise NotImplementedError`), failing tests under `tests/`, and a task card `docs/tasks/<slice>.<n>-<name>.md` (goal, theory guide step, 1–2 hints, how to check, no solution). Student tests carry the `student` pytest marker, so `uv run pytest -m "not student"` checks Claude's plumbing on its own. The student implements until `uv run pytest` is green and says "task N done". Claude runs pytest, ruff and mypy, reads the code, adds edge-case tests, checks reference numbers, and reviews by explaining. The slice is committed and opened as a PR only when every task in it passes.

### D4. Deterministic ranking
Every ranking (BM25, dense, RRF, kNN neighbours) sorts by score descending, then by corpus position ascending (stable sort), so ties never depend on library internals. BM25 gets the full score vector from `bm25s` and ranks it the same way as dense, instead of relying on the library's top-k order.

### D5. Indexes for both models, chosen settings in one file
`data/build_index.py` builds everything that doesn't depend on the eval: the three BM25 indexes (with the tokenized corpus cached, so pymorphy3 runs once), corpus and MASSIVE train embeddings for both models as `.npy` (float32, unit-normalized), and one pgvector table per model.
`evals/run_eval.py` then measures everything and writes `data/selection.json`: best BM25 variant, winning dense model, thresholds per mode, hybrid "found" signal, and tuned kNN k. The service reads only this file and refuses to start, with a clear message, if it is missing.
*Alternative:* load only the winning model into pgvector after the eval. Rejected: it makes indexing depend on the eval and adds a step; two small tables (10k × 384 and 10k × 1024) cost nothing.

### D6. pgvector access
`docker-compose.yml` runs `pgvector/pgvector` (PostgreSQL 17) on port 5432, with credentials from `.env` (`.env.example` committed). Access goes through `psycopg` 3 with `pgvector`'s type adapter. Table per model: `paragraphs_<model>(pos int primary key, id text, embedding vector(d))`. Query: `ORDER BY embedding <=> %s LIMIT k`, with score = `1 - distance`. The column type, operator and index choice (none vs HNSW with a raised `hnsw.ef_search`) are part of the student's task, constrained by the parity requirement. The parity check is `evals/check_parity.py`, run for both models.

### D7. Models and encoding
Every method (BM25 and both dense models) indexes a paragraph as `title. text` (the MTEB convention), so they all see the same document text.
`sentence-transformers` with `max_seq_length = 512`, batch encoding on MPS when available, otherwise CPU, `normalize_embeddings` left off so the student does the normalization. Prefixes: e5 Part A `passage:`/`query:`, e5 Part B `query:` on both sides, bge-m3 none. The service loads only the winning model, warmed up with one query at startup.

### D8. Data sources pinned
`data/prepare.py` loads `mteb/RuBQRetrieval` (corpus, queries, qrels; `test` split) and `mteb/amazon_massive_intent` (`ru` json.gz files) through `datasets`, each pinned to a Hub commit hash, so a later upstream edit can't change the sample. Outputs: `corpus.jsonl`, `eval_queries.jsonl` (with relevant ids and an `answerable_50` flag), `unanswerable.jsonl`, `massive_{train,validation,test}.jsonl`, sorted and written with stable key order for byte-identical reruns.

### D9. Configuration and API
`pydantic-settings` reads `DATABASE_URL`, `DENSE_BACKEND` (`pgvector` | `numpy`, default `pgvector`), and data paths. Models, resources and the selection file load once in FastAPI's lifespan. Validation uses FastAPI query constraints plus a trimming validator, so all 422s come from the framework. `took_ms` uses `time.perf_counter` inside the handler. API tests use `TestClient` with `DENSE_BACKEND=numpy`, a tiny fixture corpus, and a fake encoder injected through dependency overrides.

### D10. The 5 commands
`docker compose up -d` → `uv run python -m data.prepare` → `uv run python -m data.build_index` → `uv run python -m evals.run_eval` (main table, thresholds, Part B, slices; writes `selection.json`) → `uv run uvicorn app.main:app`. `uv run` syncs the environment by itself, so no separate `uv sync` is needed. Reranking and hard queries run with flags of `run_eval` (`--rerank`, `--hard`) and aren't required to start the service.

## Risks / Trade-offs

- [MPS and CPU embeddings differ in the last decimals] → Embeddings are computed once and stored. numpy and pgvector both use the stored vectors, so parity doesn't depend on the device.
- [An HNSW index makes pgvector approximate and breaks parity] → The student chooses between no index and a raised `hnsw.ef_search`; the parity check catches it either way.
- [pymorphy3 is slow on about 1M tokens] → Cache lemmas per unique word and cache the tokenized corpus in `build_index`.
- [Large downloads: `torch` plus about 3 GB of models] → A one-time cost, documented in the README with expected times. Tests use fake encoders.
- [e5's cosine scores are squeezed (≈0.7–0.9)] → Thresholds are per mode and picked from data, so the absolute range doesn't matter.
- [The threshold is picked and reported on the same 100 questions] → Stated as a caveat in the README, as decided.
- [Our numbers can't be compared exactly with NanoRuMTEB (different sample)] → nDCG@10 is used only as a rough sanity check, and that's stated.
- [A student task takes longer than planned and blocks the slice] → Slices are independent where possible (Part B depends only on slices 1–2). Claude can teach the missing piece; the student keeps ownership.
- [Upstream datasets change or disappear] → Revisions are pinned (D8). If a repo vanishes, the README documents the source.

## Migration Plan

No existing system. Rollout: the first commit (decisions, OpenSpec, theory guide) goes to `main`. Each slice is then built on its own branch from `main` and merged through a PR after Claude's check. Rolling back means reverting that slice's merge.

## Open Questions

- GitHub repository name and visibility (private or public): decided when we first push; doesn't affect the code.
- The final values in `selection.json` (best BM25 variant, winning model, thresholds, k): produced by the eval by design.
