## Purpose

The HTTP interface other programs (and later the RAG pipeline) use to search the Part A corpus and to find similar Part B phrases.

## ADDED Requirements

### Requirement: Health check
`GET /health` SHALL return status 200 with `{"status": "ok"}`.

#### Scenario: Service is up
- **WHEN** a client calls `GET /health`
- **THEN** the response is 200 with body `{"status": "ok"}`

### Requirement: Search parameters and validation
`GET /search` SHALL accept `q` (required; leading and trailing whitespace trimmed), `k` (integer 1–50, default 5) and `mode` (`bm25`, `dense` or `hybrid`, default `hybrid`). An empty or whitespace-only `q`, a `k` outside 1–50, or an unknown `mode` SHALL return 422.

#### Scenario: Valid request with defaults
- **WHEN** a client calls `GET /search?q=Где припарковать авто`
- **THEN** the response is 200 with mode `hybrid` and at most 5 results

#### Scenario: Invalid input
- **WHEN** `q` is empty or only spaces, or `k` is 0 or 51, or `mode` is `fuzzy`
- **THEN** the response is 422

### Requirement: Search response
A successful search SHALL return `{query, mode, found, results, took_ms}`, where each result is `{id, title, score, snippet}`, `snippet` is the first 200 characters of the paragraph text, and `score` is the BM25 score, cosine similarity or RRF score for the mode. `took_ms` SHALL be the server-side time from receiving the request to the response being ready.

#### Scenario: Results ordered by score
- **WHEN** a search returns results
- **THEN** they are ordered by score descending and there are at most k of them

### Requirement: Nothing found
When the mode's "found" signal for the top result is below that mode's threshold, the search SHALL return `found: false` and an empty `results` list.

#### Scenario: Query with no answer in the corpus
- **WHEN** the top result's signal is below the threshold for the requested mode
- **THEN** the response has `found: false` and `results: []`

### Requirement: Latency
`/search` SHALL respond in under 1 second on a laptop for any mode, with the model and indexes loaded once at startup.

#### Scenario: Warm service
- **WHEN** the service has started and a client sends a search
- **THEN** `took_ms` is below 1000

### Requirement: Dense backend selection
The dense part of `/search` SHALL use the vector database by default, and SHALL use the in-memory search when configured to. If the vector database is configured but unreachable at startup, the service SHALL fail to start with an error naming the database.

#### Scenario: Database down
- **WHEN** the service starts with the vector database backend and the database is not reachable
- **THEN** startup fails with an error message that names the database connection

### Requirement: Similar phrases
`GET /similar` SHALL accept `q` with the same validation as `/search` and return `{query, intent, neighbors, took_ms}`, where `neighbors` are the k voting train phrases as `{text, intent, score}` ordered by score descending, k is the tuned value, and `intent` is the kNN prediction.

#### Scenario: Intent predicted
- **WHEN** a client calls `GET /similar?q=поставь будильник на семь`
- **THEN** the response is 200 with a predicted intent and exactly k neighbors
