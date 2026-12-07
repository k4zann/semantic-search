"""Checks for student task 3.2 (rrf) in app/hybrid.py.

See docs/tasks/3.2-rrf.md.
"""

import pytest

from app.hybrid import rrf

pytestmark = pytest.mark.student


def ids(fused: list[tuple[str, float]]) -> list[str]:
    return [doc_id for doc_id, _ in fused]


def test_rrf_document_found_by_both_lists_wins() -> None:
    fused = rrf([["A", "B", "C"], ["C", "A", "D"]])
    assert ids(fused)[:2] == ["A", "C"]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[1][1] == pytest.approx(1 / 63 + 1 / 61)


def test_rrf_maximum_score_is_first_in_both_lists() -> None:
    fused = rrf([["A", "B"], ["A", "C"]])
    assert fused[0] == ("A", pytest.approx(2 / 61))
    assert fused[0][1] == pytest.approx(0.0328, abs=1e-4)


def test_rrf_list_without_the_document_adds_nothing() -> None:
    # The theory guide's worked example (Step 6.3).
    fused = rrf([["D3", "D1", "D7"], ["D1", "D5", "D3"]])
    assert ids(fused) == ["D1", "D3", "D5", "D7"]
    assert [s for _, s in fused] == pytest.approx(
        [1 / 62 + 1 / 61, 1 / 61 + 1 / 63, 1 / 62, 1 / 63]
    )


def test_rrf_returns_every_document_once() -> None:
    fused = rrf([["A", "B", "C"], ["C", "A", "D"]])
    assert sorted(ids(fused)) == ["A", "B", "C", "D"]


def test_rrf_any_number_of_lists() -> None:
    fused = rrf([["A", "B"], ["B", "A"], ["B", "C"]])
    assert ids(fused) == ["B", "A", "C"]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61 + 1 / 61)


def test_rrf_uses_only_the_top_depth_of_each_list() -> None:
    fused = rrf([["A", "B", "C"], ["B"]], depth=2)
    assert ids(fused) == ["B", "A"]


def test_rrf_k_const_changes_the_scores() -> None:
    fused = rrf([["A", "B"]], k_const=0)
    assert fused == [("A", pytest.approx(1.0)), ("B", pytest.approx(0.5))]


def test_rrf_ties_go_to_the_document_seen_first() -> None:
    # A and C both score 1/61, B and D both 1/62: the first list's document comes first.
    assert ids(rrf([["A", "B"], ["C", "D"]])) == ["A", "C", "B", "D"]
    assert ids(rrf([["C", "D"], ["A", "B"]])) == ["C", "A", "D", "B"]


def test_rrf_swapped_ranks_tie_goes_to_the_document_seen_first() -> None:
    # X scores 1/61 + 1/62 and Y scores 1/62 + 1/61: exactly equal.
    assert ids(rrf([["X", "Y"], ["Y", "X"]])) == ["X", "Y"]
    assert ids(rrf([["Y", "X"], ["X", "Y"]])) == ["Y", "X"]


def test_rrf_empty_lists_give_nothing() -> None:
    assert rrf([]) == []
    assert rrf([[], []]) == []


def test_rrf_depth_below_one_raises() -> None:
    with pytest.raises(ValueError):
        rrf([["A"]], depth=0)
