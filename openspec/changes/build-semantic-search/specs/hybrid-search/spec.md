## Purpose

Combines BM25 and dense rankings with Reciprocal Rank Fusion, so documents that both methods rank high come first regardless of their incomparable score scales.

## ADDED Requirements

### Requirement: Reciprocal Rank Fusion
Hybrid search SHALL take the top 100 results of the BM25 list and of the dense list and give each document the score Σ 1 / (60 + rank) over the lists it appears in, with ranks starting at 1 and a list it is missing from contributing 0. Results SHALL be ordered by this score descending, with equal scores ordered deterministically.

#### Scenario: Document found by both lists wins
- **WHEN** BM25 returns [A, B, C] and dense returns [C, A, D]
- **THEN** A scores 1/61 + 1/62, C scores 1/63 + 1/61, and the order starts A, C

#### Scenario: Maximum score
- **WHEN** a document is ranked first in both lists
- **THEN** its score is 2/61 ≈ 0.0328, the highest possible
