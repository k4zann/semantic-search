Owners: **[Claude]** builds plumbing and checks work. **[Student]** implements core logic from a stub, failing tests and a task card in `docs/tasks/` (design D3). A slice is committed and opened as a PR only after its final check task passes. Every check runs `uv run pytest`, `uv run ruff check .` and `uv run mypy .`.

## 1. Slice 1 — BM25 rows in the eval table

- [x] 1.1 [Claude] Commit the planning files (decisions, OpenSpec, theory guide) as the first commit on `main`, then branch `slice-1-bm25`; verify with `git log --oneline main` showing one commit
- [x] 1.2 [Claude] Scaffold the project: `pyproject.toml` (Python 3.12; fastapi, uvicorn, pydantic-settings, datasets, numpy, bm25s, snowballstemmer, pymorphy3; dev: pytest, httpx, ruff, mypy), `uv.lock`, ruff/mypy/pytest config with a `student` marker, `.gitignore` (data, indexes, caches, `.env`), `.env.example`, empty `app/`, `data/`, `evals/`, `tests/` packages; verify pytest, ruff and mypy all run clean
- [x] 1.3 [Claude] `data/prepare.py`: download RuBQ corpus/queries/qrels from a pinned revision, call the sampling function, write `corpus.jsonl`, `eval_queries.jsonl`, `unanswerable.jsonl` with stable ordering; verify with tests using a fake sampler and in-memory data
- [x] 1.4 [Claude] Stubs, failing tests and task cards for 1.5–1.7 (sampling, metrics, tokenization + BM25 ranking); verify `uv run pytest -m student` fails only with `NotImplementedError`
- [x] 1.5 [Student] Build the sample: 300 eval questions (seed 42), all their relevant paragraphs, 50 answerable flags, 50 non-overlapping unanswerable questions, noise excluding all 350 questions' relevant paragraphs, exactly 10,000 paragraphs; verify `tests/test_sampling.py` passes
- [x] 1.6 [Student] Metrics recall@k, MRR@10, nDCG@10, accuracy, with errors on empty input or k < 1; verify the hand-worked tests in `tests/test_metrics.py` (positions 1/3/15, 1/4/miss, the nDCG example) pass
- [x] 1.7 [Student] `tokenize(text, variant)` for raw / stem / lemma (lemma cache per word) and BM25 ranking from the full score vector with stable tie order; verify `tests/test_bm25.py` passes, including the "Багдад." and "реке/река" scenarios
- [x] 1.8 [Claude] `data/build_index.py` BM25 part (3 indexes, cached tokenized corpus) and `evals/run_eval.py` (markdown table, 5 warm-up queries, ms per query, indexing time, JSON run file that never overwrites); verify `uv run pytest -m "not student"` with fake retrievers
- [x] 1.9 [Claude] Check slice 1: run `data.prepare` twice and compare sha256 (identical), build BM25 indexes, run the eval and see 3 BM25 rows; review the student code with feedback; sanity-check BM25 nDCG@10 against NanoRuMTEB's ≈0.70; commit and open the PR

## 2. Slice 2 — Dense rows, two models

- [x] 2.1 [Claude] Branch `slice-2-dense`; add `sentence-transformers`; model loading (MPS or CPU, `max_seq_length` 512), batch encoding of the corpus for e5-small and bge-m3 into `.npy`, recording indexing time; dense rows in the runner; verify tests with a fake encoder
- [x] 2.2 [Claude] Stubs, failing tests and task cards for 2.3–2.4; verify they fail only with `NotImplementedError`
- [x] 2.3 [Student] `format_for_model(text, role, model)`: `passage:`/`query:` for e5 in Part A, `query:` on both sides for e5 in Part B, nothing for bge-m3; verify `tests/test_dense.py::test_prefix*` passes
- [x] 2.4 [Student] Normalize vectors to unit length and `search(matrix, query_vec, k)` by cosine with stable tie order; verify `tests/test_dense.py` passes
- [x] 2.5 [Claude] Check slice 2: encode both models, run the eval and see 5 rows with indexing times; review; commit and open the PR

## 3. Slice 3 — Hybrid row

- [x] 3.1 [Claude] Branch `slice-3-hybrid`; stub, failing tests and task card for RRF; runner picks the best BM25 and best dense rows by MRR@10 and feeds their top 100; verify the runner test with fake lists
- [x] 3.2 [Student] `rrf(lists, k_const=60, depth=100)` with deterministic ties; verify `tests/test_hybrid.py` passes, including the [A,B,C]/[C,A,D] and 2/61 scenarios
- [x] 3.3 [Claude] Check slice 3: the eval shows all 6 rows and saves the JSON run file with per-question ranks; review; commit and open the PR

## 4. Slice 4 — `/search` in all three modes

- [x] 4.1 [Claude] Branch `slice-4-api`; `app/config.py`, `app/schemas.py`, lifespan loading of the selection file and resources, `/health`, `/search` for bm25/dense/hybrid on the numpy backend, trimming and 422 validation, 200-character snippets, `took_ms`; `run_eval` writes `data/selection.json` (best BM25 variant, winning model); verify `tests/test_api.py` covers every search-api scenario except thresholds, the database and `/similar`
- [x] 4.2 [Student] Review the API against the contract: call every endpoint in Swagger or with curl, including all 422 cases and the default k and mode; verify by sending Claude a short list of anything that differs, or "matches"
- [x] 4.3 [Claude] Check slice 4: on real data every mode answers in under 1000 ms after startup; fix anything from 4.2; commit and open the PR

## 5. Slice 5 — pgvector returns the same results as numpy

- [x] 5.1 [Claude] Branch `slice-5-pgvector`; add `psycopg` and `pgvector`; `docker-compose.yml` (pgvector/pgvector, PostgreSQL 17), `DATABASE_URL` in `.env.example`, bulk load of both models in `build_index`, the pgvector backend for `/search`, startup failure that names the database when it's unreachable; verify `db`-marked tests (skipped without Docker) and the startup-failure test
- [x] 5.2 [Claude] Stubs, failing tests and task cards for 5.3–5.4; verify they fail only with `NotImplementedError`
- [x] 5.3 [Student] Table schema and search query: column type, distance operator, distance → cosine conversion, and the index choice (none vs HNSW with raised `ef_search`), with a 2–3 sentence reason for the README; verify the `db` tests pass with Docker running
- [x] 5.4 [Student] `evals/check_parity.py` comparison: top-20 ids and order identical (two neighbours tied within 1e-4 may swap) and scores within 1e-4 for every question, reporting the first mismatch; verify `tests/test_parity.py` passes with fake result sets
- [x] 5.5 [Claude] Check slice 5: `docker compose up -d`, build and load tables, `check_parity` passes for both models over the 300 questions, `/search?mode=dense` answers through pgvector; review; commit and open the PR

## 6. Slice 6 — `found: false` below the threshold

- [x] 6.1 [Claude] Branch `slice-6-threshold`; add `matplotlib`; `evals/thresholds.py` plumbing: top-1 signals for the 50 + 50 questions per mode (hybrid: RRF and dense cosine), one histogram PNG per signal, thresholds and hybrid signal written to `selection.json`; `found` logic in `/search`; verify tests with fake signals and an API test for `found: false`
- [x] 6.2 [Claude] Stubs, failing tests and task cards for 6.3–6.4; verify they fail only with `NotImplementedError`
- [x] 6.3 [Student] `choose_threshold(answerable, unanswerable)`: observed scores as candidates, maximum (true − false refusal) gap, lower threshold on a tie, returning both rates; verify `tests/test_thresholds.py` passes, including the toy scenario that must choose 0.83
- [x] 6.4 [Student] Pick the hybrid signal from the two results, and write 3–5 sentences (in Russian) interpreting the histograms for the README; verify by Claude's review of the reasoning
- [x] 6.5 [Claude] Check slice 6: the eval writes 4 histograms and the thresholds; `/search` returns `found: false` for an unanswerable question and `found: true` for an answerable one in every mode; commit and open the PR

## 7. Slice 7 — Part B: `/similar` and kNN accuracy

- [ ] 7.1 [Claude] Branch `slice-7-part-b`; MASSIVE ru download (pinned) in `prepare`, train-phrase embeddings for both models in `build_index`, `evals/part_b.py` (validation accuracy per k per model, test once at the chosen k, k into `selection.json`), the `/similar` endpoint; verify tests with fakes and an API test for `/similar`
- [ ] 7.2 [Claude] Stubs, failing tests and task cards for 7.3–7.4; verify they fail only with `NotImplementedError`
- [ ] 7.3 [Student] `vote(neighbor_intents, neighbor_scores)`: majority, tie by higher summed cosine, then alphabetical; verify `tests/test_knn.py::test_vote*` passes
- [ ] 7.4 [Student] `choose_k(val_accuracy_by_k)`: highest validation accuracy from the fixed grid, smaller k on a tie; verify `tests/test_knn.py` passes
- [ ] 7.5 [Claude] Check slice 7: split sizes 11,514 / 2,033 / 2,974; the eval prints the accuracy-vs-k table and one test accuracy per model; `/similar` returns an intent and exactly k neighbors; commit and open the PR

## 8. Slice 8 — README and from-scratch run

- [ ] 8.1 [Claude] Branch `slice-8-readme`; error-slice selection in `run_eval` (5 biggest reciprocal-rank wins each way, with question, both ranks and relevant title); verify a test with fake per-question ranks
- [ ] 8.2 [Claude] Russian README outline: the 5 commands, the comparison and Part B tables from the run file, models with dimensions and indexing times, histograms with thresholds and rates, deviations from the brief; verify every brief checklist item has a section
- [ ] 8.3 [Student] Write the error-slice explanations (5 + 5, what each group has in common) in Russian; verify by Claude's review
- [ ] 8.4 [Student] Write the kNN vs task-1 Gemini classifier comparison (accuracy, speed, cost, labelled data) and the RAG recommendation with reasons, in Russian; verify by Claude's review
- [ ] 8.5 [Claude] From-scratch check: clone into a temporary folder, run the 5 commands, confirm the table, `selection.json` and a working service appear and `git status` stays clean; commit and open the PR

## 9. Slice 9 (bonus) — Reranker

- [ ] 9.1 [Claude] Branch `slice-9-rerank`; load `BAAI/bge-reranker-v2-m3`, add `run_eval --rerank` with warm-up and added-ms timing; stub, failing tests and task card for 9.2; verify the timing plumbing with a fake cross-encoder
- [ ] 9.2 [Student] Rerank the top-20 of the best approach by cross-encoder score and compute recall@1/5 and MRR@10 before and after; verify `tests/test_rerank.py` passes
- [ ] 9.3 [Claude] Check slice 9: the report shows before/after metrics and added ms per query on the 300 questions; README section added; commit and open the PR

## 10. Slice 10 (bonus) — Own hard queries

- [ ] 10.1 [Claude] Branch `slice-10-hard`; `evals/hard_queries.jsonl` format, a validator (30 rows, 10 typos / 10 transliteration / 10 Kazakh, every relevant id exists in the corpus), `run_eval --hard` reporting best BM25 vs best dense next to the main-set values; task card; verify the validator tests
- [ ] 10.2 [Student] Write the 30 queries and label their relevant paragraph ids by searching the corpus; verify the validator passes
- [ ] 10.3 [Student] Write the README paragraph (in Russian): which method drops more on each kind of query and why; verify by Claude's review
- [ ] 10.4 [Claude] Check slice 10: the hard-query report runs and the main table is unchanged; commit and open the PR
