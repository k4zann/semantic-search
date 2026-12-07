"""Checks for evals/check_parity.py.

The `student` tests check task 5.4 (`first_mismatch`) with made-up result sets, so they need
no database or model: see docs/tasks/5.4-parity.md. The last two check Claude's plumbing.
"""

import numpy as np
import pytest

from app.corpus import EvalQuery
from app.dense import MatrixIndex
from evals.check_parity import Mismatch, describe_mismatch, first_mismatch, top_hits

NUMPY = [
    [("p7", 0.91), ("p2", 0.87), ("p9", 0.80)],
    [("p4", 0.75), ("p1", 0.75), ("p3", 0.60)],
]
"""Two questions' top 3 from the in-memory search: (id, cosine), best first."""


def copy() -> list[list[tuple[str, float]]]:
    return [list(hits) for hits in NUMPY]


@pytest.mark.student
def test_identical_results_have_no_mismatch() -> None:
    assert first_mismatch(NUMPY, copy()) is None


@pytest.mark.student
def test_no_questions_have_no_mismatch() -> None:
    assert first_mismatch([], []) is None


@pytest.mark.student
def test_tiny_score_differences_are_allowed() -> None:
    pgvector = copy()
    pgvector[0][1] = ("p2", 0.87 + 5e-5)  # well within the default 1e-4
    pgvector[1][2] = ("p3", 0.60 - 9e-5)
    assert first_mismatch(NUMPY, pgvector) is None


@pytest.mark.student
def test_a_score_beyond_the_tolerance_is_a_mismatch() -> None:
    pgvector = copy()
    pgvector[1][2] = ("p3", 0.6002)
    assert first_mismatch(NUMPY, pgvector) == Mismatch(
        question=1, rank=3, expected=("p3", 0.60), actual=("p3", 0.6002)
    )


@pytest.mark.student
def test_tolerance_is_inclusive() -> None:
    # 0.5, 0.75 and 0.25 are exact in binary, so the difference is exactly the tolerance.
    assert first_mismatch([[("p1", 0.5)]], [[("p1", 0.75)]], tol=0.25) is None
    assert first_mismatch([[("p1", 0.5)]], [[("p1", 0.875)]], tol=0.25) is not None


@pytest.mark.student
def test_swapped_ids_are_a_mismatch_even_when_scores_tie() -> None:
    # p4 and p1 have the same score: the order still has to match (D4, ties by corpus order).
    pgvector = copy()
    pgvector[1][0], pgvector[1][1] = ("p1", 0.75), ("p4", 0.75)
    assert first_mismatch(NUMPY, pgvector) == Mismatch(
        question=1, rank=1, expected=("p4", 0.75), actual=("p1", 0.75)
    )


@pytest.mark.student
def test_only_the_first_mismatch_is_reported() -> None:
    pgvector = copy()
    pgvector[0][1] = ("p5", 0.87)  # question 0, rank 2: reported
    pgvector[0][2] = ("p6", 0.10)  # later rank, same question
    pgvector[1][0] = ("p8", 0.75)  # later question
    mismatch = first_mismatch(NUMPY, pgvector)
    assert mismatch is not None
    assert (mismatch.question, mismatch.rank) == (0, 2)


@pytest.mark.student
def test_a_shorter_pgvector_list_is_a_mismatch_at_its_first_missing_rank() -> None:
    pgvector = copy()
    pgvector[0] = pgvector[0][:2]
    assert first_mismatch(NUMPY, pgvector) == Mismatch(
        question=0, rank=3, expected=("p9", 0.80), actual=None
    )


@pytest.mark.student
def test_a_shorter_numpy_list_is_a_mismatch_too() -> None:
    numpy_hits = copy()
    numpy_hits[1] = numpy_hits[1][:1]
    assert first_mismatch(numpy_hits, NUMPY) == Mismatch(
        question=1, rank=2, expected=None, actual=("p1", 0.75)
    )


@pytest.mark.student
def test_different_numbers_of_questions_raise() -> None:
    with pytest.raises(ValueError):
        first_mismatch(NUMPY, NUMPY[:1])


# --- Claude's plumbing ----------------------------------------------------------------------


def test_top_hits_turns_positions_into_ids_best_first() -> None:
    matrix = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]], dtype=np.float32)
    queries = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    hits = top_hits(MatrixIndex(matrix), ["a", "b", "c"], queries, k=2)
    assert [[doc_id for doc_id, _ in q] for q in hits] == [["c", "b"], ["a", "b"]]
    assert [[score for _, score in q] for q in hits] == [
        pytest.approx([1.0, 0.8]),
        pytest.approx([1.0, 0.6]),
    ]
    assert all(type(score) is float for q in hits for _, score in q)


def test_mismatch_description_names_the_question_and_both_sides() -> None:
    queries = [EvalQuery("q0", "Где Волга?", frozenset()), EvalQuery("q1", "Кто?", frozenset())]
    text = describe_mismatch(Mismatch(1, 3, ("p3", 0.6), None), queries)
    assert "q1" in text and "'Кто?'" in text and "rank 3" in text
    assert "numpy ('p3', 0.6)" in text and "pgvector None" in text
