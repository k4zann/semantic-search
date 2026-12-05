## Purpose

Measures whether re-sorting the first-stage top-20 with a cross-encoder improves the first result, and what it costs in time, as preparation for RAG.

## ADDED Requirements

### Requirement: Rerank the top-20
For each of the 300 eval questions, the reranking eval SHALL take the top-20 of the best approach from the main table, re-sort them by cross-encoder relevance score, and compute recall@1, recall@5 and MRR@10 before and after.

#### Scenario: Before and after
- **WHEN** the reranking eval runs
- **THEN** it reports the metrics before and after reranking for the same 300 questions, and the change in recall@1

### Requirement: Reranking cost
The reranking eval SHALL report the extra mean milliseconds per query that reranking adds, measured after warm-up.

#### Scenario: Cost reported
- **WHEN** the reranking eval completes
- **THEN** the report includes the added ms per query
