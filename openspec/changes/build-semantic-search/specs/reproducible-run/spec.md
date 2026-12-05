## Purpose

Makes the project runnable and checkable from a clean clone, as the assignment requires, and fixes what the README must contain.

## ADDED Requirements

### Requirement: Run from scratch in at most 5 commands
From a clean clone with uv and Docker installed, data preparation, indexing, the eval and the service SHALL be runnable with at most 5 documented commands.

#### Scenario: Fresh clone
- **WHEN** someone clones the repository and runs the README's commands in order
- **THEN** the data, indexes, eval table and running service are all produced without extra steps

### Requirement: Generated data stays out of git
Downloaded datasets, prepared JSONL, embeddings, model caches and `.env` SHALL NOT be committed; `.env.example` SHALL be committed.

#### Scenario: Clean status after a full run
- **WHEN** the full pipeline has run
- **THEN** `git status` shows no new untracked data, embedding or secret files

### Requirement: README contents
The README, in Russian, SHALL contain: the run commands; the Part A comparison table and the Part B kNN accuracy; the embedding models with their dimensions and indexing times; the threshold histograms and chosen values with refusal rates; the error slices with explanations; the kNN vs task-1 LLM classifier comparison; the recommended approach for RAG with reasons; and the deviations from the brief with reasons.

#### Scenario: Grader checklist
- **WHEN** a grader goes through the brief's checklist
- **THEN** every item is present in the README
