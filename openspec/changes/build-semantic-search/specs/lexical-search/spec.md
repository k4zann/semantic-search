## Purpose

Word-based retrieval over the Part A corpus: a text normalization pipeline in three variants and BM25 ranking, used as the baseline and as one input to hybrid search.

## ADDED Requirements

### Requirement: Text normalization variants
Text SHALL be lowercased and stripped of stress marks (U+0301) and punctuation, then split into tokens, in one of three variants: raw (no further change), stemmed (each token reduced to its stem) and lemmatized (each token reduced to its dictionary form). Queries and documents SHALL go through the same variant.

#### Scenario: Case and punctuation do not matter
- **WHEN** "Багдад." and "багдад" are normalized in any variant
- **THEN** both produce the same single token

#### Scenario: A stress mark does not split a word
- **WHEN** "Ри́хтер" (with U+0301 COMBINING ACUTE ACCENT, as Wikipedia writes it) and "Рихтер" are normalized in any variant
- **THEN** both produce the same single token

#### Scenario: Word forms merge after stemming or lemmatization
- **WHEN** "реке" and "река" are normalized in the stemmed or the lemmatized variant
- **THEN** both produce the same token, while the raw variant keeps them different

### Requirement: BM25 ranking
BM25 retrieval SHALL return the top-k corpus paragraphs for a query, ordered by BM25 score descending, each with its id and score. Equal scores SHALL be ordered deterministically.

#### Scenario: Exact rare word wins
- **WHEN** the query contains a word that appears in only one paragraph of the corpus
- **THEN** that paragraph is ranked above paragraphs that share only frequent words with the query

#### Scenario: No shared words
- **WHEN** no token of the query appears in the corpus
- **THEN** retrieval still returns k results, all with score 0, in a deterministic order
