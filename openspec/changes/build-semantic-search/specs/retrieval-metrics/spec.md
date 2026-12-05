## Purpose

Defines the quality metrics used to compare retrieval methods and Part B kNN, implemented by hand (no metric library) and checked against hand-worked examples.

## ADDED Requirements

### Requirement: recall@k as hit rate
For one query, recall@k SHALL be 1 if at least one relevant document is among the first k results and 0 otherwise. The reported value SHALL be the mean over all queries, counting queries with no hit as 0.

#### Scenario: Hand-worked recall
- **WHEN** three queries have their first relevant document at positions 1, 3 and 15
- **THEN** recall@1 = 1/3, recall@5 = 2/3 and recall@20 = 1

### Requirement: MRR@10
For one query, the reciprocal rank SHALL be 1 / (position of the first relevant document) if that position is at most 10, and 0 otherwise. MRR@10 SHALL be the mean over all queries.

#### Scenario: Hand-worked MRR with a miss
- **WHEN** three queries have their first relevant document at positions 1, 4 and not in the top 10
- **THEN** MRR@10 = (1 + 0.25 + 0) / 3 ≈ 0.4167

### Requirement: nDCG@10 with binary relevance
For one query, DCG@10 SHALL be the sum over positions i = 1..10 of rel_i / log2(i + 1), with rel_i = 1 for a relevant document and 0 otherwise. IDCG@10 SHALL be the DCG of an ideal ranking with min(number of relevant documents, 10) relevant documents first. nDCG@10 SHALL be DCG@10 / IDCG@10, averaged over all queries.

#### Scenario: Hand-worked nDCG
- **WHEN** a query has 2 relevant documents and they appear at positions 1 and 3
- **THEN** nDCG@10 = (1 + 1/2) / (1 + 1/log2(3)) ≈ 0.9197

### Requirement: Accuracy
Accuracy SHALL be the share of examples whose predicted label equals the true label.

#### Scenario: Hand-worked accuracy
- **WHEN** 3 of 4 predicted intents match the true intents
- **THEN** accuracy = 0.75

### Requirement: Invalid metric input is rejected
A metric SHALL raise an error when asked to average over zero queries or when k is less than 1.

#### Scenario: No queries
- **WHEN** a metric is computed over an empty list of queries
- **THEN** it raises an error instead of returning a number
