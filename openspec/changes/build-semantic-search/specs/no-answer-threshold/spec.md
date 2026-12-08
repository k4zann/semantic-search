## Purpose

Lets search answer "nothing found" instead of returning irrelevant paragraphs, with one threshold per mode chosen from data by a fixed rule.

## ADDED Requirements

### Requirement: Threshold chosen by a fixed rule
For each signal, the analysis SHALL record the top-1 score of the 50 answerable and 50 unanswerable questions, try every observed top-1 score as a candidate threshold, and pick the one with the highest (true-refusal rate − false-refusal rate), choosing the lower threshold on a tie. A query is refused when its top-1 score is below the threshold.

#### Scenario: Toy data with a tie
- **WHEN** answerable top-1 scores are 0.88, 0.91, 0.85, 0.83, 0.90 and unanswerable ones are 0.78, 0.80, 0.84, 0.76, 0.79
- **THEN** the chosen threshold is 0.83, which refuses 4 of 5 unanswerable and 0 of 5 answerable questions (gap 0.8); 0.85 reaches the same gap but is higher, and no candidate gives a larger gap

### Requirement: One threshold per mode
The analysis SHALL produce a separate threshold for bm25 (on the BM25 score) and dense (on the cosine). For hybrid it SHALL evaluate two signals, the top-1 RRF score and the dense cosine of that same top-1 paragraph, and select the signal with the higher gap, the dense cosine on a tie.

#### Scenario: Hybrid signal choice
- **WHEN** the hybrid analysis finishes
- **THEN** it reports the threshold and gap for both signals and names the selected one

### Requirement: Analysis outputs
The analysis SHALL save a histogram image per signal showing both groups, and report the chosen threshold with its true-refusal and false-refusal rates. The chosen thresholds and the hybrid signal SHALL be written where the service configuration reads them.

#### Scenario: Thresholds reach the service
- **WHEN** the analysis has run and the service starts
- **THEN** the service uses the analysis's thresholds and hybrid signal
