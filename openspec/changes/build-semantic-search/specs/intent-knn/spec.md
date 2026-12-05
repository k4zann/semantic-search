## Purpose

Predicts the intent of a new Part B phrase from its nearest labelled neighbours, with the number of neighbours chosen honestly on a validation split.

## ADDED Requirements

### Requirement: Majority vote of nearest neighbours
The predicted intent SHALL be the most frequent intent among the k train phrases with the highest cosine similarity to the query phrase. On a tie, the tied intent with the higher sum of cosine similarities SHALL win; if still tied, the alphabetically first intent wins.

#### Scenario: Majority
- **WHEN** k = 5 and the neighbours' intents are alarm_set ×3, alarm_query, calendar_set
- **THEN** the prediction is alarm_set

#### Scenario: Tie broken by total similarity
- **WHEN** k = 4 and two intents get 2 votes each
- **THEN** the intent whose two neighbours have the higher summed cosine wins

### Requirement: Symmetric encoding
For prefix-trained models, both train phrases and query phrases SHALL be encoded with the query prefix.

#### Scenario: Same prefix on both sides
- **WHEN** Part B phrases are encoded with a prefix-trained model
- **THEN** train and query phrases both start with "query: "

### Requirement: k chosen on validation
k SHALL be chosen from {1, 3, 5, 7, 10, 15, 20, 30, 50} by the highest validation accuracy (smaller k on a tie). Test accuracy SHALL be reported once, for the chosen k, for each of the two models.

#### Scenario: Test not used for tuning
- **WHEN** the Part B eval runs
- **THEN** it reports validation accuracy for every k, the chosen k, and a single test accuracy per model
