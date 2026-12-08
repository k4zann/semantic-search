# Project decisions

Decisions made while planning TZ‑2 (semantic search over a knowledge base). Each entry has a date, the decision, and why. Newest at the bottom.

---

### 2026-12-05 · Who does what: learning by doing
**Decision.** The work is split into vertical slices. In each slice Claude does the plumbing and the student does the core search and evaluation logic as hands-on tasks. Claude then checks each task.

| # | What works at the end | Claude (plumbing) | Student (practice; theory guide step) |
|---|---|---|---|
| 1 | BM25 rows in the eval table | project setup (uv, ruff, pytest), dataset download and JSONL files, the eval runner that prints the table | corpus sample with noise and seed=42 (8) · recall@k and MRR with hand-worked tests (7) · word cleanup, stemming, BM25 (1–2) |
| 2 | Dense rows, 2 models | loading the model, batch encoding, caching to `.npy` | `query:`/`passage:` prefixes, normalizing, `E @ q` search (3–4) |
| 3 | Hybrid row | — | RRF (6) |
| 4 | `/search` works in all 3 modes | FastAPI app, request/response models, 422 errors, loading everything at startup, `took_ms` | review |
| 5 | pgvector returns the same results as numpy | `docker-compose.yml`, connection, table creation, bulk load | column type, distance operator, index choice, the numpy‑vs‑pgvector check (5) |
| 6 | `found: false` below the threshold | histogram plotting | the 50 answerable + 50 unanswerable sets, one threshold per mode (9) |
| 7 | Part B: `/similar` and accuracy | loading MASSIVE, the `/similar` endpoint | kNN vote, choosing k on validation (10) |
| 8 | README conclusions | README outline, the 5 run commands, a from-scratch run check | error slices, the RAG recommendation, kNN vs the task‑1 Gemini classifier (11) |

**Why.** The student column is what the grade measures (comparison 25, own metrics 15, numpy = DB 15, slices and conclusions 15, Part B 10), and it covers the topics the theory quiz showed as shaky or uncovered. The plumbing teaches little and is only checked for being present.

### 2026-12-05 · Vector database: PostgreSQL + pgvector, not Qdrant
**Decision.** Use PostgreSQL with the pgvector extension, run in Docker (`pgvector/pgvector` image), accessed through `psycopg` + the `pgvector` Python package.
**Why.** The student's choice. Things to handle: `<=>` returns cosine *distance*, so score = 1 − distance; an HNSW index makes search approximate, so the numpy comparison needs either no index (10k rows scan in milliseconds) or a high `hnsw.ef_search`. `psycopg` and `pgvector` are new dependencies, to be listed in the proposal.

### 2026-12-05 · One "nothing found" threshold per search mode
**Decision.** `/search` uses a separate threshold for each mode (bm25, dense, hybrid), each picked from that mode's own histogram of best scores.
**Why.** The three modes produce scores on different scales (BM25 unbounded, cosine around 0.75–0.92, RRF at most ≈0.033). One shared number would never refuse in bm25 mode and always refuse in hybrid mode. Agreed during the theory quiz.

### 2026-12-05 · Project location and tooling
**Decision.** The project lives in `~/Desktop/semantic-search`, a git repository that will be pushed to GitHub (the brief requires a repository link). OpenSpec (`spec-driven` schema) drives the work: grill → `/opsx:propose` → review → `/opsx:apply` → `/opsx:archive`.
**Why.** Same layout and workflow as task 1 (`support-classifier`).

### 2026-12-05 · How a student task is handed over and checked
**Decision.** For each student task Claude prepares (1) a stub: the function signature and a docstring saying what it must do, (2) failing tests that call it through the public interface, (3) a short task card: the goal, the theory guide step, one or two hints, no solution. The student implements until `uv run pytest` passes and says "task N done". Claude then runs the tests, ruff and the type check, reads the code, adds a few edge-case tests, checks against reference numbers where they exist, and gives feedback as explanations. Claude changes the student's code only when asked. Exception: for recall@k and MRR the student also writes their own hand-worked tests (graded at 15 points); Claude's tests are a cross-check.
**Why.** A failing test is a clear finish line for the student and an objective check for Claude, and it follows the test-first rule in the global CLAUDE.md.

### 2026-12-05 · Part B dataset: MASSIVE ru-RU from `mteb/amazon_massive_intent`
**Decision.** Part B uses MASSIVE ru-RU, loaded from the `ru` files of `mteb/amazon_massive_intent` (train 11,514 / validation 2,033 / test 2,974; fields `text` and `label` = intent). k for kNN is chosen on validation and reported on test. The domain for the UMAP bonus is the intent prefix (`alarm_set` → `alarm`).
**Why.** The repo named in the brief, `AmazonScience/massive`, holds only a loading script (`massive.py`) and no data files; current `datasets` doesn't run scripts and HF has no auto-converted copy (checked 2026-12-05). The mteb copy has the same row counts as the brief, loads as plain `json.gz`, is Russian like Part A and task 1, and has a validation split. The README explains the different repo id.

### 2026-12-05 · Embedding models: multilingual-e5-small and bge-m3
**Decision.** Model 1 is `intfloat/multilingual-e5-small` (≈118M parameters, 384 dimensions, `query:`/`passage:` prefixes). Model 2 is `BAAI/bge-m3` (≈568M, 1024 dimensions, no prefixes). Both run locally through `sentence-transformers` (MPS on the M4 Pro, CPU fallback), with max sequence length capped at 512 tokens. Whichever wins the table goes into pgvector.
**Why.** Both are the examples the brief names, and they differ in family and size, so the comparison shows more than size alone. No API key, cost, rate limits or data leaving the machine. 24 GB of RAM covers bge-m3 (≈2.3 GB). The 512 cap keeps encoding fast without cutting Wikipedia paragraphs. New dependency: `sentence-transformers` (pulls in `torch`).

### 2026-12-05 · BM25: bm25s fed by the student's tokenizer, three variants
**Decision.** BM25 scoring uses `bm25s`. The student writes the token pipeline (lowercase → strip punctuation → optional stemmer or lemmatizer → list of tokens) and passes token lists to `bm25s`. The table gets three BM25 rows: raw, `snowballstemmer` (Russian), and `pymorphy3` lemmas (cached per unique word). No stop-word list.
**Why.** The library only does the BM25 arithmetic; the tokenization, which is where most BM25 bugs come from, stays a student task. The lemma row turns the stem-vs-lemma topic (shaky in the quiz) into real numbers for about 10 extra lines. IDF already gives frequent words near-zero weight. New dependencies: `bm25s`, `snowballstemmer`, `pymorphy3` (+ its Russian dictionaries).

### 2026-12-05 · Unanswerable questions come from outside the 300
**Decision.** The threshold uses 50 answerable questions (a seeded random 50 of the 300) and 50 unanswerable ones: extra RuBQ questions picked with seed 42 from outside the 300, only among questions whose relevant paragraphs overlap with none of the 300's. Noise paragraphs are drawn from the pool minus the relevant paragraphs of all 350 questions, so no unanswerable answer can enter the corpus. The main 10k corpus is the same for every table row and for the threshold.
**Why.** Removing answers from the corpus afterwards would change the corpus for the main table (breaking the "same queries, same corpus" rule) or require a second set of indexes. Excluding them at build time gives the same "answer not in corpus" condition. The README says so in one sentence.

### 2026-12-05 · Hybrid "found" check: measure both signals, use the winner
**Decision.** Hybrid results and their `score` come from RRF. For the "found" check, the threshold analysis records two signals on the same 50 + 50 questions: the top-1 RRF score and the top-1 dense cosine. Each gets a histogram, a best threshold, and true/false refusal rates. The service uses the signal that separates the groups better (higher true refusals minus false refusals), set in config. Expected winner: dense cosine. The two signals are never combined as a double gate. The README shows both histograms and explains the result, and notes that the brief's example hybrid score of 0.82 can't be an RRF score.
**Why.** An RRF score depends only on ranks (the top result gets ≈0.016–0.033 whatever the query), so it likely can't tell answerable from unanswerable. Measuring both turns that into evidence from data, at the cost of one extra line. A double gate would only add false refusals.

### 2026-12-05 · Threshold rule: maximize true refusals minus false refusals
**Decision.** For each signal, every candidate threshold is scored on the 50 + 50 questions as (true-refusal rate − false-refusal rate). The highest gap wins; on a tie, the lower threshold. The README reports both rates at the chosen threshold, says what a "≤10% false refusals" rule would pick instead, and notes that the rates are slightly optimistic because the threshold is picked and reported on the same 100 questions.
**Why.** One line, no magic number to justify, and a tie goes to the gentler threshold. With 50 per group, a separate check set isn't worth it.

### 2026-12-05 · Toolchain: task-1 stack plus mypy
**Decision.** Python 3.12, uv (`pyproject.toml` + `uv.lock`), FastAPI + uvicorn + pydantic-settings, ruff with `I` rules, pytest + httpx, and mypy (normal mode, `check_untyped_defs`, Pydantic plugin) over `app/`, `data/`, `evals/`; `bm25s`, `pymorphy3`, `snowballstemmer` get `ignore_missing_imports`. Every task check runs `uv run pytest`, `uv run ruff check .`, `uv run mypy .`.
**Why.** Same stack as task 1. The global CLAUDE.md requires a passing type check, and task 1 had none.

### 2026-12-05 · API contract
**Decision.**
- `GET /search`: `q` required, trimmed, whitespace-only = empty → 422; `k` 1–50, default 5, else 422; `mode` `bm25|dense|hybrid`, default `hybrid`, else 422. Response `{query, mode, found, results[{id, title, score, snippet}], took_ms}`: `score` is the raw BM25 score / cosine / RRF score by mode; `snippet` is the first 200 characters; `found: false` → `results: []`; `took_ms` is measured server-side from request to ready response.
- Behind the modes (config, set after the eval): `bm25` = best BM25 variant; `dense` = winning model, searched in pgvector by default, `DENSE_BACKEND=numpy` to run without Docker (the tests use it); `hybrid` = RRF over the top 100 of each list, with the "found" check from the hybrid decision above.
- `GET /similar`: `q` with the same rules. Response `{query, intent, neighbors[{text, intent, score}], took_ms}`; neighbors are the k phrases that voted, k = the tuned value from config. No `k` parameter, no threshold.
- `GET /health` → `{"status": "ok"}`.
**Why.** Follows the brief and fills its gaps: no default mode given (the example uses hybrid), whitespace-only `q`, the `/similar` response, and which dense backend the service uses.

### 2026-12-05 · Part B kNN setup
**Decision.** Plain majority vote among the k nearest train phrases by cosine; a tie goes to the tied intent with the higher total cosine. k ∈ {1, 3, 5, 7, 10, 15, 20, 30, 50} is chosen on validation, and the final accuracy is reported once on test. The Part B eval runs both models (an accuracy-vs-k curve each); the service uses Part A's winning model for both endpoints, and the README mentions any large Part B gap. For e5, both train and new phrases get the `query:` prefix (symmetric task, per the model card). The comparison with the task-1 Gemini classifier is reasoning only (accuracy, speed, cost, labelled data needed).
**Why.** The brief's definition of the vote; a deterministic tie rule; no tuning on test; one model in the service halves memory and startup time; phrase-to-phrase is symmetric, unlike Part A's query-to-passage.

### 2026-12-05 · Eval details
**Decision.** One run over the same 300 questions and corpus gives 6 rows: BM25 raw, BM25 + snowball, BM25 + pymorphy3, dense e5-small, dense bge-m3, hybrid. Hybrid fuses the best BM25 row and the best dense row by MRR@10, top 100 each; no second hybrid row. Columns: recall@1, recall@5, recall@20, MRR@10, nDCG@10 (student-written, with a hand-worked test; a rough check against NanoRuMTEB's 0.70 / 0.87), ms per query (mean over the 300, query encoding included, after 5 warm-up queries), and indexing time. Output: a markdown table in the terminal plus `evals/results/<date-time>.json` (seed, models, settings, metrics, per-query ranks). Error slices: best BM25 vs best dense by per-question reciprocal rank, the 5 biggest wins each way.
**Why.** A fair single run; the hybrid row combines the strongest of each; nDCG@10 is the only way to compare with the references; timing reflects the real cost of a search; fixed rules keep the examples from being hand-picked. Same output style as task 1.

### 2026-12-05 · Bonuses in this proposal: reranker and own hard queries
**Decision.** Two bonuses, each its own slice after the main part (slices 9 and 10):
- Reranker: re-sort the top-20 with `BAAI/bge-reranker-v2-m3` (cross-encoder) and report the recall@1 gain and the time cost. Student: the reranking step and the before/after numbers. Claude: model loading and timing.
- Own hard queries: 30 queries with typos, transliteration and Kazakh against the same corpus; which method drops more, BM25 or dense. Student: writing the queries and labelling their relevant paragraph ids. Claude: plugging them into the eval.
Quantization, UMAP and Bitext are out of scope.
**Why.** The reranker is the core technique of the next assignment (RAG) and reuses the eval's top-20 lists. The hard queries show where BM25 breaks and are easy for a Kazakh speaker to write. Bonuses count only once the main part is done, so they come last.

### 2026-12-05 · Languages
**Decision.** The README (results, conclusions, error slices) is in Russian. Code, docstrings, commit messages, OpenSpec artifacts, this file and the student task cards are in English.
**Why.** The brief and the graders are Russian-speaking, and the task-1 README is Russian; everything else follows the language used for planning and the usual code conventions.

### 2026-12-05 · OpenSpec structure: one change, 10 slice task groups
**Decision.** One OpenSpec change holds the full design and all specs. `tasks.md` has 10 task groups, one per slice (8 main + 2 bonus), with every task marked [Claude] or [Student]. It is applied one slice at a time: Claude's plumbing → the student's stubs, tests and task card → the student's code → Claude's check → a commit on the slice's own branch and a PR.
**Why.** The slices share one design, so reviewing it as a whole catches gaps; per-slice branches and PRs keep each review to a few minutes.

### 2026-12-05 · Amendment: no separate student-written metric tests
**Decision.** The student does not write `tests/test_metrics_own.py`. The hand-worked examples in `tests/test_metrics.py` (recall 1/3/15, MRR 1/4/miss, the nDCG example, error cases) are the metric tests the brief asks for. This replaces the exception in "How a student task is handed over and checked".
**Why.** The student's call. The graded criterion ("tests on a small hand-made example") is still met by the tests in the repository; what's dropped is only the practice of writing tests before the code.

### 2026-12-07 · Hybrid row: cost columns and RRF tie order
**Decision.** The hybrid row's ms per query is the best BM25 row's ms + the best dense row's ms + the measured RRF time per question, and its indexing time is the two rows' indexing times added up. Equal RRF scores keep first-seen order (the lists in the order given, each from rank 1 down), and the runner passes the dense list first, so on a tie the dense document wins. The API's hybrid mode will pass the lists in the same order.
**Why.** A hybrid search runs both searches one after the other and then fuses, and it needs both indexes. Reusing the lists the eval already computed gives the same mean without searching again. Ties are common (a document at rank r in only one list ties with one at rank r in only the other), so the order affects the metrics. Giving ties to the stronger method is the sensible default, and first-seen order falls out of a dict's insertion order plus a stable sort. The student's call, asked during task 3.1.

### 2026-12-07 · Slice 4: dense backend default and `found` before thresholds
**Decision.** Until slice 5, `DENSE_BACKEND` defaults to `numpy`, so `uv run uvicorn app.main:app` works without a `.env`; setting it to `pgvector` stops the service at startup with a message saying it isn't available yet. Task 5.1 adds the pgvector backend and makes it the default, as design D9 says. Until slice 6, `/search` always returns `found: true` with the k results in every mode; task 6.1 replaces this with the per-mode threshold check.
**Why.** D9's `pgvector` default can't work before the database exists, and the slice 4 review (task 4.2) should need no Docker or extra settings. Inventing a temporary "nothing found" rule (for example BM25 score 0) would only be replaced in slice 6. The student's call, asked during task 4.1.

### 2026-12-07 · Slice 5: database defaults, table reloads, pgvector behind both dense modes
**Decision.**
- The database user, password and name default to `search` / `search` / `semantic_search` in both `docker-compose.yml` and `app/config.py` (`DATABASE_URL=postgresql://search:search@localhost:5432/semantic_search`). A `.env` overrides them and isn't required. The container listens on 127.0.0.1 only.
- `data.build_index` drops and reloads both models' tables from the saved `.npy` on every run. `--pgvector-only` reloads just the tables without re-encoding the corpus. If the database is down, the BM25 indexes and `.npy` are saved anyway and the command stops with a message saying to run `docker compose up -d` and then `--pgvector-only`.
- With `DENSE_BACKEND=pgvector` (now the default), `mode=dense` and the dense top 100 of `mode=hybrid` both come from the selected model's table, and the service doesn't load the `.npy`.
**Why.** The 5 commands (D10) have no "copy .env" step, and a database that's only reachable from this machine has no secret to protect. Reloading from the `.npy` keeps the table identical to what the numpy search uses, which the parity check depends on. A table that's skipped because it "looks full" could quietly go stale after a re-encode, and the reload takes seconds. Using pgvector for both modes matches the spec ("the dense part of `/search`"). The student's call, asked during task 5.1.

### 2026-12-07 · Slice 5: tied neighbours may swap in the parity check
**Decision.** In `evals/check_parity.py`, two neighbouring results whose numpy scores differ by at most 1e-4 count as tied and may come back from pgvector in the other order. Ids must match at every other rank, and the scores at every rank must still agree within 1e-4. The dense-search spec and task 5.4 say the same.
**Why.** The first real run (task 5.5) failed only on bge-m3, question 280, ranks 11–12: two different paragraphs 3e-8 apart in numpy and 3e-9 apart in pgvector, in opposite orders. numpy and pgvector add up the float32 products in different orders, so the same paragraph's score differs by up to 4.4e-7 between them, and the order of anything closer is decided by rounding. Encoding the questions one at a time also passed, but only by luck. Allowing only a swap of two tied neighbours still catches wrong labels, a distance used as the score and an approximate index. A missing tie-breaker in the SQL is no longer caught here, but `test_equal_scores_keep_corpus_order` in the db tests still catches it. The student's call, asked during task 5.5.

### 2026-12-08 · Slice 6: hybrid's dense signal, the tie rule, and how the analysis runs
**Decision.**
- Hybrid mode's second "found" signal is the dense cosine of the paragraph RRF ranks first, the one the user sees first. It gets its own histogram, so the analysis draws 4: BM25, dense, hybrid RRF and hybrid dense cosine.
- Hybrid uses whichever of its two signals has the higher gap (true refusals − false refusals). On an equal gap it uses the dense cosine.
- `evals.run_eval` runs the threshold analysis at the end, as D10 says. `uv run python -m evals.thresholds` reruns only the analysis, from the variant and model already in `data/selection.json`.
- New dependency: `matplotlib` (3.11.2) for the histograms.
**Why.** "The top-1 dense cosine" could mean the best cosine in the whole corpus (the same number dense mode uses), or the cosine of hybrid's own #1 paragraph. The second one judges the paragraph hybrid actually shows first, and it costs no extra query: RRF's #1 is always in the dense top 100, because a paragraph only BM25 found scores at most 1/61, dense's #1 scores at least that, and dense wins RRF ties. A cosine means the same thing for every question, while the top RRF score depends only on ranks, so dense is the safer side of a tie, and it's the expected winner anyway. The separate command lets the threshold work be redone in under a minute instead of rerunning the whole eval. The student's call, asked during task 6.1.

### 2026-12-08 · Slice 7: `/similar`, how Part B runs, the stacked branch
**Decision.**
- `GET /similar?q=…` returns `{query, intent, neighbors[{text, intent, score}], took_ms}`: exactly k neighbours, best first, `score` = cosine. `q` follows `/search`'s rules (trimmed, empty → 422). There is no `k`, `mode` or threshold parameter.
- k comes from `knn_k` in `data/selection.json`: the k chosen on validation for Part A's winning model, the one the service loads. The service refuses to start without it and names `uv run python -m evals.part_b`.
- `/similar` searches the 11,514 train phrases in memory, from the `.npy` that `data.build_index` saves. No pgvector table.
- `evals.part_b` runs at the end of `evals.run_eval`, after the thresholds, and on its own: `uv run python -m evals.part_b`. Each run saves `evals/results/part_b/<date-time>.json`. Per model, the record has validation accuracy for every k, the chosen k, the test accuracy and every test phrase's prediction.
- `data.build_index --part-b-only` encodes only the MASSIVE train phrases, with both models. Without the flag, `build_index` does everything, Part B included.
- The `slice-7-part-b` branch is stacked on `slice-6-threshold`, because PR #6 wasn't merged yet. Its PR targets `slice-6-threshold` and is retargeted to `main` once #6 merges.

**Why.** The shape is the 2026-12-05 API contract. One model in the service means one k. 11,514 × 1024 floats is 47 MB, and searching them takes milliseconds, so a table would only add a migration. Running Part B alone skips the Part A table and the thresholds, as `evals.thresholds` does in slice 6. With `--part-b-only`, the slice check doesn't re-encode the corpus, so Part A's indexing times and tables don't change. Slice 7 edits the same files as slice 6 (`Selection`, the service's startup), so branching from `main` would mean conflicts. The student's call, asked during task 7.1.

### 2026-12-08 · Slice 8: the tokenizer drops the stress mark
**Decision.** `tokenize` (student task 1.7) removes U+0301 COMBINING ACUTE ACCENT before splitting text into words, for all three variants, with a test (`test_stress_mark_does_not_split_a_word`). Only the BM25 indexes are rebuilt (the dense embeddings don't use the tokenizer), and the eval, the thresholds and Part B are rerun from them. The README's BM25 and hybrid numbers, the thresholds and the error slices come from that rerun. Claude made the change to the student's function at the user's request.
**Why.** The first error slices (task 8.1) showed all 5 of dense's biggest wins had BM25 miss the paragraph completely, and every one had a stress mark in its key name: Wikipedia writes "Ри́хтер" as "Ри" + U+0301 + "хтер", U+0301 isn't a letter, so the word split into `ри` and `хтер` and never matched the question's "Рихтер". 553 of the 10,000 paragraphs (1,170 marks) have it, and no question does. BM25 + snowball nDCG@10 went from 0.606 to 0.687, against the brief's reference 0.70 and its hint that a much lower BM25 means a tokenization bug. The corpus's other combining marks (111 in 35 paragraphs) are mostly parts of letters in other scripts (Devanagari, Hebrew, Khmer, Sinhala…), where removing them would change the word, so only U+0301 is removed. The user's call, asked at the start of slice 8.

### 2026-12-08 · Slice 8: Claude writes the conclusions, and slice 8 merges itself
**Decision.** Claude writes tasks 8.3 (the error-slice explanations) and 8.4 (kNN vs the task-1 Gemini classifier, and the RAG recommendation), which the plan gave to the student, and says so in the README ("Как делалась работа"), the commits and the PR. Claude also commits, pushes, opens the slice-8 PR and merges it into `main` with a merge commit, keeping the branch, as for PRs #1–#7. The error slices are explained from the paragraphs themselves (shared stems, the neighbour paragraph dense ranked first, the full BM25 rank), not only from the run file's ranks.
**Why.** The user's instruction for slice 8: "start slice 8 and complete that yourself and push merge everything to main". Slice 6 did the same for the threshold README text (task 6.4). Reading the paragraphs showed one "BM25 win" is a gap in RuBQ's labels (dense's #1 for «Ромео и Джульетта» names Shakespeare but isn't marked relevant), which ranks alone would hide.
