"""Claude's cross-check for student task 1.6 (evals/metrics.py).

Your own hand-worked tests go in tests/test_metrics_own.py. See docs/tasks/1.6-metrics.md.
"""

import math

import pytest

from evals.metrics import accuracy, first_relevant_rank, mrr_at_k, ndcg_at_k, recall_at_k

pytestmark = pytest.mark.student


def test_first_relevant_rank() -> None:
    assert first_relevant_rank(["a", "b", "c"], {"c", "b"}) == 2
    assert first_relevant_rank(["a", "b"], {"z"}) is None
    assert first_relevant_rank([], {"a"}) is None


def test_recall_spec_example() -> None:
    ranks = [1, 3, 15]
    assert recall_at_k(ranks, 1) == pytest.approx(1 / 3)
    assert recall_at_k(ranks, 5) == pytest.approx(2 / 3)
    assert recall_at_k(ranks, 20) == pytest.approx(1.0)


def test_recall_counts_misses_as_zero() -> None:
    assert recall_at_k([1, None, None, 2], 5) == pytest.approx(0.5)


def test_recall_boundary_rank_equal_to_k_counts() -> None:
    assert recall_at_k([5], 5) == 1.0
    assert recall_at_k([6], 5) == 0.0


def test_mrr_spec_example_with_miss() -> None:
    assert mrr_at_k([1, 4, None], 10) == pytest.approx((1 + 0.25 + 0) / 3)


def test_mrr_ignores_ranks_beyond_k() -> None:
    assert mrr_at_k([2, 11], 10) == pytest.approx(0.25)
    assert mrr_at_k([10], 10) == pytest.approx(0.1)


def test_ndcg_spec_example() -> None:
    value = ndcg_at_k([["r1", "x", "r2", "y"]], [{"r1", "r2"}], 10)
    assert value == pytest.approx((1 + 1 / 2) / (1 + 1 / math.log2(3)))


def test_ndcg_perfect_and_empty_rankings() -> None:
    assert ndcg_at_k([["a", "b"]], [{"a", "b"}], 10) == pytest.approx(1.0)
    assert ndcg_at_k([["x", "y"]], [{"a"}], 10) == 0.0


def test_ndcg_ideal_is_capped_at_k() -> None:
    # 3 relevant ids but k = 2: the ideal ranking has only 2 relevant positions.
    assert ndcg_at_k([["a", "b", "c"]], [{"a", "b", "c"}], 2) == pytest.approx(1.0)


def test_ndcg_averages_over_queries() -> None:
    value = ndcg_at_k([["a"], ["x"]], [{"a"}, {"b"}], 10)
    assert value == pytest.approx(0.5)


def test_accuracy_spec_example() -> None:
    assert accuracy(["a", "b", "c", "d"], ["a", "b", "c", "x"]) == pytest.approx(0.75)


@pytest.mark.parametrize(
    "call",
    [
        lambda: recall_at_k([], 5),
        lambda: recall_at_k([1], 0),
        lambda: mrr_at_k([], 10),
        lambda: mrr_at_k([1], 0),
        lambda: ndcg_at_k([], [], 10),
        lambda: ndcg_at_k([["a"]], [{"a"}, {"b"}], 10),
        lambda: ndcg_at_k([["a"]], [set()], 10),
        lambda: ndcg_at_k([["a"]], [{"a"}], 0),
        lambda: accuracy([], []),
        lambda: accuracy(["a"], ["a", "b"]),
    ],
)
def test_invalid_input_raises(call) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError):
        call()


def test_all_misses_score_zero() -> None:
    assert recall_at_k([None, None], 20) == 0.0
    assert mrr_at_k([None, 11], 10) == 0.0


def test_ndcg_relevant_only_beyond_k_scores_zero() -> None:
    assert ndcg_at_k([["x", "y", "a"]], [{"a"}], 2) == 0.0


def test_first_relevant_rank_with_empty_relevant_set() -> None:
    assert first_relevant_rank(["a", "b"], set()) is None
