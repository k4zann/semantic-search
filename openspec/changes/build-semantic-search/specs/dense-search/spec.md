## Purpose

Meaning-based retrieval over the Part A corpus with two embedding models of different size, searched by hand-written cosine similarity and by a vector database that must return the same results.

## ADDED Requirements

### Requirement: Precomputed corpus embeddings
Corpus embeddings SHALL be computed once per model and saved to disk. A search SHALL compute only the query embedding and SHALL NOT re-encode the corpus.

#### Scenario: Index reused across runs
- **WHEN** the saved embeddings for a model already exist and the service or eval starts
- **THEN** it loads them from disk without encoding the corpus again

### Requirement: Role prefixes follow the model card
For models trained with role prefixes, Part A paragraphs SHALL be encoded with the passage prefix and queries with the query prefix. Models trained without prefixes SHALL get none.

#### Scenario: Prefixed model
- **WHEN** a paragraph and a query are encoded with a prefix-trained model
- **THEN** the paragraph text is prefixed with "passage: " and the query with "query: " before encoding

### Requirement: Cosine similarity ranking
Embeddings SHALL be normalized to unit length, and the score SHALL be their cosine similarity. Retrieval SHALL return the top-k paragraphs by score descending, each with id and score.

#### Scenario: Paraphrase found without shared words
- **WHEN** the query and a relevant paragraph express the same fact with different words
- **THEN** the relevant paragraph can rank in the top k even though BM25 scores it 0

### Requirement: Vector database matches the exact search
The winning model's embeddings SHALL be stored in a vector database. For every eval question, the database's top-20 SHALL contain the same ids in the same order as the exact in-memory search, with scores (as cosine similarity, not distance) equal within 1e-4. Two neighbouring results whose in-memory scores differ by at most 1e-4 count as tied and MAY appear in either order.

#### Scenario: Parity check over the eval set
- **WHEN** all 300 eval questions are searched in both backends
- **THEN** every question's top-20 ids and order match, except that tied neighbours may swap places, and the scores at every rank differ by at most 1e-4

#### Scenario: Near-tie ordered differently by float rounding
- **WHEN** two neighbouring results' in-memory scores differ by at most 1e-4 and the database returns them the other way round
- **THEN** the parity check still passes
