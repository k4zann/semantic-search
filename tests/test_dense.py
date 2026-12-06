"""Checks for student tasks 2.3 (format_for_model) and 2.4 (normalize, search) in app/dense.py.

See docs/tasks/2.3-prefixes.md and docs/tasks/2.4-cosine-search.md.
"""

import numpy as np
import pytest

from app.dense import format_for_model, normalize, search

pytestmark = pytest.mark.student


# --- 2.3: prefixes -------------------------------------------------------------------------


def test_prefix_e5_passage() -> None:
    assert format_for_model("Волга — река.", "passage", "e5-small") == "passage: Волга — река."


def test_prefix_e5_query() -> None:
    assert format_for_model("Где течёт Волга?", "query", "e5-small") == "query: Где течёт Волга?"


@pytest.mark.parametrize("role", ["query", "passage"])
def test_prefix_bge_m3_none(role) -> None:  # type: ignore[no-untyped-def]
    assert format_for_model("Где течёт Волга?", role, "bge-m3") == "Где течёт Волга?"


def test_prefix_e5_part_b_both_sides_are_queries() -> None:
    train_phrase = format_for_model("поставь будильник на семь", "query", "e5-small")
    new_phrase = format_for_model("разбуди меня утром", "query", "e5-small")
    assert train_phrase.startswith("query: ") and new_phrase.startswith("query: ")


# --- 2.4: normalize ------------------------------------------------------------------------


def test_normalize_gives_unit_rows_in_the_same_direction() -> None:
    result = normalize(np.array([[3.0, 4.0], [0.0, 2.0]]))
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, [[0.6, 0.8], [0.0, 1.0]], rtol=1e-6)


def test_normalize_does_not_change_its_input() -> None:
    matrix = np.array([[3.0, 4.0]])
    normalize(matrix)
    np.testing.assert_array_equal(matrix, [[3.0, 4.0]])


# --- 2.4: search ---------------------------------------------------------------------------

# Unit rows. With the query (0.8, 0.6) the cosines are 0.8, 0.96, 0.6, 0.96.
MATRIX = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0], [0.6, 0.8]], dtype=np.float32)
QUERY = np.array([0.8, 0.6], dtype=np.float32)


def test_search_ranks_by_cosine_best_first() -> None:
    positions, scores = search(MATRIX, QUERY, 4)
    assert positions.tolist() == [1, 3, 0, 2]
    np.testing.assert_allclose(scores, [0.96, 0.96, 0.8, 0.6], rtol=1e-6)


def test_search_ties_keep_corpus_order() -> None:
    positions, _ = search(MATRIX, QUERY, 2)
    assert positions.tolist() == [1, 3]


def test_search_k_larger_than_corpus_returns_every_row() -> None:
    positions, _ = search(MATRIX, QUERY, 50)
    assert sorted(positions.tolist()) == [0, 1, 2, 3]


def test_search_k_below_one_raises() -> None:
    with pytest.raises(ValueError):
        search(MATRIX, QUERY, 0)
