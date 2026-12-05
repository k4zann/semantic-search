"""Checks for student task 1.5 (data/sampling.py). See docs/tasks/1.5-sampling.md."""

import random

import pytest

from data.sampling import Sample, build_sample

pytestmark = pytest.mark.student

N_QUESTIONS = 40
N_PARAGRAPHS = 200
SIZES = {"n_eval": 10, "n_threshold": 3, "corpus_size": 50}


def _dataset() -> tuple[list[str], dict[str, set[str]], list[str]]:
    """40 answerable questions in a ring: question i shares a paragraph with i-1 and i+1.

    Five more questions have no relevant paragraph at all.
    """
    query_ids = [f"q{i}" for i in range(N_QUESTIONS + 5)]
    relevant = {f"q{i}": {f"p{i}", f"p{(i + 1) % N_QUESTIONS}"} for i in range(N_QUESTIONS)}
    corpus_ids = [f"p{i}" for i in range(N_PARAGRAPHS)]
    return query_ids, relevant, corpus_ids


def _sample(seed: int = 42) -> Sample:
    query_ids, relevant, corpus_ids = _dataset()
    return build_sample(query_ids, relevant, corpus_ids, seed=seed, **SIZES)


def _relevant_of(ids: list[str]) -> set[str]:
    _, relevant, _ = _dataset()
    return set().union(*(relevant[q] for q in ids))


def test_eval_questions_are_distinct_and_answerable() -> None:
    _, relevant, _ = _dataset()
    s = _sample()
    assert len(s.eval_query_ids) == 10
    assert len(set(s.eval_query_ids)) == 10
    assert all(relevant.get(q) for q in s.eval_query_ids)


def test_answerable_is_a_subset_of_eval() -> None:
    s = _sample()
    assert len(s.answerable_ids) == 3
    assert len(set(s.answerable_ids)) == 3
    assert set(s.answerable_ids) <= set(s.eval_query_ids)


def test_unanswerable_questions_share_no_paragraph_with_eval() -> None:
    _, relevant, _ = _dataset()
    s = _sample()
    assert len(s.unanswerable_ids) == 3
    assert len(set(s.unanswerable_ids)) == 3
    assert not set(s.unanswerable_ids) & set(s.eval_query_ids)
    assert all(relevant.get(q) for q in s.unanswerable_ids)
    assert not _relevant_of(s.unanswerable_ids) & _relevant_of(s.eval_query_ids)


def test_corpus_has_exact_size_and_all_eval_answers() -> None:
    _, _, corpus_ids = _dataset()
    s = _sample()
    assert len(s.corpus_ids) == 50
    assert len(set(s.corpus_ids)) == 50
    assert set(s.corpus_ids) <= set(corpus_ids)
    assert _relevant_of(s.eval_query_ids) <= set(s.corpus_ids)


def test_unanswerable_answers_never_enter_the_corpus() -> None:
    s = _sample()
    assert not _relevant_of(s.unanswerable_ids) & set(s.corpus_ids)


def test_same_inputs_same_seed_same_sample() -> None:
    assert _sample() == _sample()


def test_input_order_does_not_matter() -> None:
    query_ids, relevant, corpus_ids = _dataset()
    rng = random.Random(0)
    shuffled_queries = query_ids[:]
    rng.shuffle(shuffled_queries)
    shuffled_corpus = corpus_ids[:]
    rng.shuffle(shuffled_corpus)
    reordered_relevant = {q: set(relevant[q]) for q in reversed(relevant)}
    other = build_sample(shuffled_queries, reordered_relevant, shuffled_corpus, seed=42, **SIZES)
    assert other == _sample()


def test_seed_changes_the_sample() -> None:
    assert _sample(seed=1).eval_query_ids != _sample(seed=2).eval_query_ids


def test_not_enough_answerable_questions_raises() -> None:
    query_ids, relevant, corpus_ids = _dataset()
    with pytest.raises(ValueError):
        build_sample(query_ids, relevant, corpus_ids, n_eval=41, n_threshold=3, corpus_size=50)


def test_corpus_too_small_for_eval_answers_raises() -> None:
    query_ids, relevant, corpus_ids = _dataset()
    with pytest.raises(ValueError):
        build_sample(query_ids, relevant, corpus_ids, n_eval=10, n_threshold=3, corpus_size=5)
