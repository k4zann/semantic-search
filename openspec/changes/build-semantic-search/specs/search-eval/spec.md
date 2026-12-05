## Purpose

Produces the honest comparison the assignment is graded on: one run of every retrieval approach over the same questions and corpus, with metrics, timings, a saved run record and error slices.

## ADDED Requirements

### Requirement: One run, same questions, same corpus
The eval SHALL run every approach over the same 300 eval questions and the same 10,000-paragraph corpus in one run, producing six rows: BM25 raw, BM25 stemmed, BM25 lemmatized, dense with model 1, dense with model 2, and hybrid. The hybrid row SHALL fuse the best BM25 row and the best dense row by MRR@10.

#### Scenario: Full table
- **WHEN** the eval completes
- **THEN** it prints a markdown table with the six rows and columns recall@1, recall@5, recall@20, MRR@10, nDCG@10, ms per query and indexing time

### Requirement: Timing
ms per query SHALL be the mean over the 300 questions of the full search time including query encoding, measured after 5 warm-up queries that are not counted. Indexing time SHALL be the one-time cost of building the index or encoding the corpus for that row.

#### Scenario: Warm-up excluded
- **WHEN** the eval measures an approach
- **THEN** it runs 5 warm-up queries first and averages only the 300 measured queries

### Requirement: Saved run record
Each eval run SHALL save a JSON file under `evals/results/` named by date and time, holding the seed, models, settings, metrics per row and the per-question rank of the first relevant document per row. An existing file SHALL NOT be overwritten.

#### Scenario: Two runs in the same second
- **WHEN** a second run starts in the same second as an existing result file
- **THEN** it is saved under a different name and the first file is unchanged

### Requirement: Error slices
The eval SHALL list the 5 questions where the best BM25 row beats the best dense row by the largest reciprocal-rank difference, and the 5 where dense beats BM25 the most, each with the question, both ranks and the relevant paragraph title.

#### Scenario: Slices from the run record
- **WHEN** the eval completes
- **THEN** it outputs exactly 5 BM25 wins and 5 dense wins, chosen by the fixed rule

### Requirement: Hard query set (bonus)
A set of 30 hand-written queries with typos, transliteration and Kazakh, each labelled with relevant paragraph ids from the corpus, SHALL be evaluated with the best BM25 and the best dense approach and reported separately from the main table.

#### Scenario: Separate report
- **WHEN** the hard query set is evaluated
- **THEN** recall@5 and MRR@10 for BM25 and dense on these 30 queries are shown next to their values on the main set, and the main table is unchanged
