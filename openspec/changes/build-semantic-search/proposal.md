## Why

TZ‑2 asks for a semantic search service over a knowledge base, built in a week, with numbers that prove which retrieval method (BM25, dense, hybrid) works best on real queries. It is the foundation for the next assignment (RAG), where poor retrieval can't be fixed by the LLM. The project is also a learning exercise: the student implements the core search and evaluation logic by hand, and Claude builds the plumbing around it and checks the student's work (see `docs/PROJECT_DECISIONS.md`).

## What Changes

- New Python 3.12 project (uv, FastAPI, ruff, pytest, mypy) laid out as the brief recommends: `app/`, `data/`, `evals/`, `docker-compose.yml`.
- Reproducible data preparation: a 10,000‑paragraph RuBQ subsample (300 eval questions + 50 unanswerable questions, seed 42) and MASSIVE ru‑RU for Part B, written to JSONL.
- Lexical search: BM25 (`bm25s`) over three tokenizations (raw, snowball stems, pymorphy3 lemmas).
- Dense search: two local embedding models (`multilingual-e5-small`, `bge-m3`), a hand-written numpy search, and the winning model in PostgreSQL + pgvector with results that match numpy.
- Hybrid search: hand-written Reciprocal Rank Fusion.
- Hand-written metrics (recall@1/5/20, MRR@10, nDCG@10, accuracy) with hand-worked tests, and one eval run producing a 6‑row comparison table, a JSON run file and error slices.
- "Nothing found" thresholds, one per mode, chosen from data with a fixed rule; hybrid's check uses whichever signal separates better.
- Part B: kNN intent prediction with k chosen on validation and accuracy reported on test.
- FastAPI service: `GET /search`, `GET /similar`, `GET /health`, per the contract in the decisions file.
- Bonus: a cross-encoder reranker over the top‑20, and 30 hand-written hard queries (typos, transliteration, Kazakh).
- A Russian README that runs everything from scratch in at most 5 commands and holds the results and conclusions.
- Every task in `tasks.md` is owned by [Claude] (plumbing) or [Student] (core logic, delivered as stub + failing tests + task card, then checked by Claude).

## Capabilities

### New Capabilities
- `corpus-data`: downloading RuBQ and MASSIVE, building the seeded Part A subsample with noise and the unanswerable set, and writing JSONL files reproducibly.
- `retrieval-metrics`: recall@k, MRR@10, nDCG@10 and accuracy, written by hand and tested on hand-worked examples.
- `lexical-search`: the tokenization pipeline (raw / stemmed / lemmatized) and BM25 retrieval.
- `dense-search`: embedding the corpus with two models, numpy cosine search, and the pgvector backend that must return the same results.
- `hybrid-search`: Reciprocal Rank Fusion of BM25 and dense result lists.
- `search-eval`: the single eval run over all approaches, its table and JSON output, error slices, and the hard-query set.
- `no-answer-threshold`: choosing one threshold per mode from answerable vs unanswerable best scores, and the hybrid signal choice.
- `intent-knn`: Part B kNN intent prediction, tie rule, and choosing k on validation.
- `search-api`: the FastAPI endpoints `/search`, `/similar`, `/health`, their validation and response shapes.
- `reranking`: re-sorting the top‑20 with a cross-encoder and measuring the gain and cost.
- `reproducible-run`: from-scratch setup in ≤5 commands, fixed seeds, generated data kept out of git, and the required README sections.

### Modified Capabilities
<!-- None: this is a new project. -->

## Impact

- **New repository content:** `app/`, `data/`, `evals/`, `tests/`, `docker-compose.yml`, `pyproject.toml`, `uv.lock`, `.env.example`, `README.md`.
- **New dependencies (need approval):** `fastapi`, `uvicorn`, `pydantic-settings`, `datasets`, `numpy`, `sentence-transformers` (pulls in `torch`, several hundred MB), `bm25s`, `snowballstemmer`, `pymorphy3` (+ Russian dictionaries), `psycopg`, `pgvector`, `matplotlib` (histograms). Dev: `pytest`, `httpx`, `ruff`, `mypy`.
- **External systems:** Hugging Face Hub (dataset and model downloads, about 3 GB of models cached locally); a local PostgreSQL + pgvector container via Docker.
- **Deviations from the brief, explained in the README:** MASSIVE is loaded from `mteb/amazon_massive_intent` because `AmazonScience/massive` no longer loads; unanswerable questions are excluded from the corpus at build time instead of removed afterwards; hybrid uses the dense cosine (or whichever signal wins) for its "found" check; the table has 6 rows instead of the minimum 5.
- **Out of scope:** answer generation with an LLM, vector quantization, UMAP visualization, the Bitext bonus, deployment.
