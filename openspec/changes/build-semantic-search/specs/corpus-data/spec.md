## Purpose

Builds the fixed datasets every other capability uses: the Part A paragraph corpus with its eval and threshold question sets, and the Part B intent phrases, reproducibly from public sources.

## ADDED Requirements

### Requirement: Reproducible data preparation
Data preparation SHALL download the source datasets and write its outputs as JSONL files. Running it twice from the same sources SHALL produce byte-identical files. Every random choice SHALL use seed 42.

#### Scenario: Second run changes nothing
- **WHEN** data preparation runs twice in a row
- **THEN** every output file of the second run is byte-identical to the first

### Requirement: Eval question set
The Part A eval set SHALL contain 300 RuBQ questions drawn at random (seed 42) from questions that have at least one relevant paragraph (qrels score > 0). Each eval question SHALL keep its full list of relevant paragraph ids.

#### Scenario: Every eval question is answerable
- **WHEN** the eval set is built
- **THEN** it has exactly 300 distinct questions and every one has at least one relevant paragraph present in the corpus

### Requirement: Corpus of 10,000 paragraphs with noise
The corpus SHALL contain exactly 10,000 distinct paragraphs, each with id, title and text: all relevant paragraphs of the 300 eval questions, plus random noise paragraphs (seed 42). Noise SHALL be drawn only from paragraphs that are relevant to none of the 300 eval questions and none of the 50 unanswerable questions.

#### Scenario: Corpus size and contents
- **WHEN** the corpus is built
- **THEN** it holds exactly 10,000 unique paragraph ids, including every relevant paragraph of every eval question

### Requirement: Unanswerable question set
The threshold analysis SHALL get 50 unanswerable questions: RuBQ questions outside the 300 eval questions, drawn with seed 42 only from questions whose relevant paragraphs overlap with none of the eval questions' relevant paragraphs. None of their relevant paragraphs SHALL be in the corpus.

#### Scenario: Unanswerable answers are absent
- **WHEN** the unanswerable set is built
- **THEN** it has 50 questions, none of them in the eval set, and none of their relevant paragraph ids appear in the corpus

### Requirement: Answerable threshold set
The threshold analysis SHALL get 50 answerable questions drawn at random (seed 42) from the 300 eval questions.

#### Scenario: Answerable set is a subset of the eval set
- **WHEN** the answerable set is built
- **THEN** it has 50 distinct questions, all of them in the eval set

### Requirement: Part B intent phrases
Part B data SHALL contain the MASSIVE ru-RU train, validation and test splits, each row with the phrase text and its intent label.

#### Scenario: Split sizes match the source
- **WHEN** Part B data is prepared
- **THEN** train has 11,514 rows, validation 2,033 and test 2,974, and every row has a non-empty text and intent
