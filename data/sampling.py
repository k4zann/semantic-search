"""Part A sampling: which questions and paragraphs go into the experiment.

STUDENT TASK 1.5 — see docs/tasks/1.5-sampling.md.
"""

import random
from dataclasses import dataclass

SEED = 42


@dataclass(frozen=True)
class Sample:
    """The result of sampling. All lists hold ids (strings)."""

    eval_query_ids: list[str]
    """The questions the comparison table is computed on (300 by default)."""

    answerable_ids: list[str]
    """A random subset of eval_query_ids used for the threshold analysis (50 by default)."""

    unanswerable_ids: list[str]
    """Questions outside eval_query_ids whose answers are kept OUT of the corpus (50 by default)."""

    corpus_ids: list[str]
    """The paragraphs of the experiment corpus (10,000 by default)."""


def build_sample(
    query_ids: list[str],
    relevant: dict[str, set[str]],
    corpus_ids: list[str],
    *,
    seed: int = SEED,
    n_eval: int = 300,
    n_threshold: int = 50,
    corpus_size: int = 10_000,
) -> Sample:
    """Choose the eval questions, the threshold questions and the corpus.

    Args:
        query_ids: every question id in the dataset.
        relevant: question id -> ids of its relevant paragraphs. A question that is
            missing here (or maps to an empty set) has no relevant paragraph.
        corpus_ids: every paragraph id in the dataset.
        seed: seed for every random choice.
        n_eval: how many eval questions to draw.
        n_threshold: how many answerable and how many unanswerable questions to draw.
        corpus_size: exact number of paragraphs in the resulting corpus.

    Rules (from specs/corpus-data):
        1. eval: n_eval distinct questions drawn at random from questions that have at
           least one relevant paragraph.
        2. answerable: n_threshold distinct questions drawn at random from the eval questions.
        3. unanswerable: n_threshold distinct questions NOT in eval, drawn at random only
           from questions with at least one relevant paragraph and whose relevant
           paragraphs overlap with none of the eval questions' relevant paragraphs.
        4. corpus: every relevant paragraph of every eval question, plus random noise
           paragraphs up to exactly corpus_size. Noise never includes a paragraph that is
           relevant to any eval or unanswerable question.
        5. Same inputs (in any order) + same seed -> exactly the same Sample.

    Raises:
        ValueError: if there aren't enough questions or paragraphs to satisfy the rules.
    """
    rng = random.Random(seed)
    

    questions_with_an_answer = [q for q in query_ids if relevant.get(q)]

    eval_ids = rng.sample(sorted(questions_with_an_answer), n_eval)
    answerable = rng.sample(eval_ids, n_threshold)
    
    eval_paragraphs = set().union(*(relevant[q] for q in eval_ids))
    eval_ids_set = set(eval_ids)
    questions_outside_eval = [
        q
        for q in questions_with_an_answer
        if q not in eval_ids_set and relevant[q].isdisjoint(eval_paragraphs)
    ]
    unanswerable = rng.sample(sorted(questions_outside_eval), n_threshold)


    blocked = eval_paragraphs.union(*(relevant[q] for q in unanswerable))
    noise = [p for p in corpus_ids if p not in blocked]


    corpus = sorted(eval_paragraphs) + rng.sample(sorted(noise), corpus_size - len(eval_paragraphs))
    return Sample(eval_ids, answerable, unanswerable, corpus)
