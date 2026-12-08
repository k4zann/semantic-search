"""Checks for Part B's kNN (app/knn.py).

The plumbing tests (Claude, task 7.1) use a fake vote, so they pass while the student's
functions still raise NotImplementedError. The `student` tests at the bottom are tasks 7.3
and 7.4.
"""

from collections.abc import Sequence
from itertools import permutations

import numpy as np
import pytest
from numpy.typing import NDArray

from app.knn import K_GRID, KnnClassifier, Phrase, choose_k, embed_phrases, nearest, vote

WORDS = ["будильник", "свет", "музыку"]


class FakeEncoder:
    """One axis per word: a phrase about an alarm points along the "будильник" axis."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def encode(self, texts: list[str]) -> NDArray[np.float32]:
        self.seen.extend(texts)
        return np.array([[t.count(w) + 0.1 for w in WORDS] for t in texts], dtype=np.float32)


class FakeVote:
    """Stands in for vote: records its input, answers the intent of the last neighbour."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], list[float]]] = []

    def __call__(self, intents: Sequence[str], scores: Sequence[float]) -> str:
        self.calls.append((list(intents), list(scores)))
        return intents[-1]


def cosine(a: list[float], b: list[float]) -> float:
    u, v = np.array(a), np.array(b)
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


PHRASES = [
    Phrase("включи свет", "iot_hue_lighton"),
    Phrase("поставь будильник", "alarm_set"),
    Phrase("будильник и свет", "alarm_query"),
    Phrase("будильник будильник и музыку", "alarm_set"),
    Phrase("включи музыку", "play_music"),
]
QUERY = "будильник на семь"
"""(1.1, 0.1, 0.1): the same direction as "поставь будильник" (cosine 1), then the double
alarm (about 0.92), then alarm and light (about 0.77)."""
QUERY_NEIGHBORS = [
    (PHRASES[1], 1.0),
    (PHRASES[3], cosine([1.1, 0.1, 0.1], [2.1, 0.1, 1.1])),
    (PHRASES[2], cosine([1.1, 0.1, 0.1], [1.1, 1.1, 0.1])),
]
"""The 3 nearest train phrases to QUERY, best first."""


def make_classifier(k: int = 3, vote_fn: FakeVote | None = None) -> KnnClassifier:
    matrix = embed_phrases([p.text for p in PHRASES], "bge-m3", FakeEncoder())
    if vote_fn is None:
        return KnnClassifier(PHRASES, matrix, k, "bge-m3", FakeEncoder())
    return KnnClassifier(PHRASES, matrix, k, "bge-m3", FakeEncoder(), vote_fn)


def test_k_grid_is_the_one_in_the_spec() -> None:
    assert K_GRID == (1, 3, 5, 7, 10, 15, 20, 30, 50)


def test_phrases_get_the_query_prefix_on_both_sides() -> None:
    # e5 is prefix-trained: train phrases and the new phrase both get "query: " (symmetric).
    build_encoder, query_encoder = FakeEncoder(), FakeEncoder()
    matrix = embed_phrases([p.text for p in PHRASES[:2]], "e5-small", build_encoder)
    assert build_encoder.seen == ["query: включи свет", "query: поставь будильник"]
    KnnClassifier(PHRASES[:2], matrix, 1, "e5-small", query_encoder).neighbors(QUERY)
    assert query_encoder.seen == [f"query: {QUERY}"]
    bge = FakeEncoder()
    embed_phrases(["тише"], "bge-m3", bge)
    assert bge.seen == ["тише"]  # bge-m3 was trained without prefixes


def test_phrase_embeddings_are_unit_length() -> None:
    matrix = embed_phrases([p.text for p in PHRASES], "bge-m3", FakeEncoder())
    assert matrix.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1.0, rtol=1e-6)


def test_nearest_ranks_by_cosine_and_keeps_train_order_on_ties() -> None:
    train = np.array([[0.0, 1.0], [1.0, 0.0], [0.6, 0.8], [1.0, 0.0]], dtype=np.float32)
    queries = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    positions, scores = nearest(train, queries, 3)
    # Rows 1 and 3 are equal: the lower position comes first.
    assert positions.tolist() == [[1, 3, 2], [0, 2, 1]]
    np.testing.assert_allclose(scores, [[1.0, 1.0, 0.6], [1.0, 0.8, 0.0]], atol=1e-6)


def test_nearest_returns_every_train_row_when_k_is_larger_and_rejects_k_below_1() -> None:
    train = np.eye(3, dtype=np.float32)
    positions, scores = nearest(train, train[:1], 50)
    assert positions.tolist() == [[0, 1, 2]]
    assert scores.shape == (1, 3)
    with pytest.raises(ValueError):
        nearest(train, train[:1], 0)


def test_nearest_gives_the_same_answer_in_any_chunk_size() -> None:
    rng = np.random.default_rng(42)
    train = rng.normal(size=(20, 4)).astype(np.float32)
    queries = rng.normal(size=(7, 4)).astype(np.float32)
    whole = nearest(train, queries, 5)
    chunked = nearest(train, queries, 5, chunk=2)
    assert whole[0].tolist() == chunked[0].tolist()
    np.testing.assert_allclose(whole[1], chunked[1], rtol=1e-6)


def test_neighbors_are_the_k_nearest_train_phrases_best_first() -> None:
    neighbors = make_classifier(k=3).neighbors(QUERY)
    assert [p for p, _ in neighbors] == [p for p, _ in QUERY_NEIGHBORS]
    assert [s for _, s in neighbors] == pytest.approx([s for _, s in QUERY_NEIGHBORS], abs=1e-6)


def test_classify_returns_the_vote_over_exactly_the_k_neighbours() -> None:
    fake = FakeVote()
    intent, neighbors = make_classifier(k=3, vote_fn=fake).classify(QUERY)
    assert neighbors == make_classifier(k=3).neighbors(QUERY)
    # The vote sees the neighbours' intents and cosines, best first, and decides alone.
    assert fake.calls == [([p.intent for p, _ in neighbors], [s for _, s in neighbors])]
    assert intent == "alarm_query"


# --- STUDENT TASK 7.3: vote ------------------------------------------------------------------


@pytest.mark.student
def test_vote_majority_wins() -> None:
    # The spec's example, k = 5. The two lone intents have the nearest neighbours and still lose.
    intents = ["alarm_query", "alarm_set", "calendar_set", "alarm_set", "alarm_set"]
    assert vote(intents, [0.95, 0.9, 0.88, 0.8, 0.7]) == "alarm_set"


@pytest.mark.student
def test_vote_counts_votes_before_cosines() -> None:
    # 3 weak votes beat 2 strong ones: play_music's cosines add up to 1.97, alarm_set's to 0.6.
    intents = ["play_music", "play_music", "alarm_set", "alarm_set", "alarm_set"]
    assert vote(intents, [0.99, 0.98, 0.3, 0.2, 0.1]) == "alarm_set"


@pytest.mark.student
def test_vote_tie_goes_to_the_higher_summed_cosine() -> None:
    # The spec's example, k = 4, 2 votes each: 0.75 + 0.75 beats 0.9 + 0.5. alarm_set has the
    # single nearest neighbour, is seen first and comes first alphabetically, and still loses.
    intents = ["alarm_set", "weather_query", "weather_query", "alarm_set"]
    assert vote(intents, [0.9, 0.75, 0.75, 0.5]) == "weather_query"


@pytest.mark.student
def test_vote_only_the_tied_intents_compare_cosines() -> None:
    # calendar_set's one neighbour has the highest cosine, but one vote can't join a 2-2 tie.
    intents = ["calendar_set", "alarm_set", "alarm_set", "weather_query", "weather_query"]
    assert vote(intents, [0.99, 0.5, 0.25, 0.5, 0.375]) == "weather_query"


@pytest.mark.student
def test_vote_equal_votes_and_sums_go_to_the_alphabetically_first() -> None:
    # Both sums are exactly 1.0: quarters add up without rounding.
    intents = ["weather_query", "alarm_set", "weather_query", "alarm_set"]
    assert vote(intents, [0.75, 0.5, 0.25, 0.5]) == "alarm_set"
    # Three intents, one vote each, equal cosines: neither the first nor the last seen wins.
    assert vote(["weather_query", "alarm_query", "alarm_set"], [0.5, 0.5, 0.5]) == "alarm_query"


@pytest.mark.student
def test_vote_with_one_neighbour() -> None:
    assert vote(["alarm_set"], [0.42]) == "alarm_set"


@pytest.mark.student
def test_vote_tie_with_negative_cosines() -> None:
    # A cosine can be below 0. In a 2-2 tie, a sum of 0.0 still beats 0.25 - 0.5 = -0.25.
    intents = ["alarm_set", "alarm_set", "weather_query", "weather_query"]
    assert vote(intents, [0.25, -0.5, 0.0, 0.0]) == "weather_query"


@pytest.mark.student
@pytest.mark.parametrize(
    ("intents", "scores", "expected"),
    [
        (
            ["alarm_set", "weather_query", "weather_query", "alarm_set"],
            [0.9, 0.75, 0.75, 0.5],
            "weather_query",
        ),
        (
            ["weather_query", "alarm_set", "weather_query", "alarm_set"],
            [0.75, 0.5, 0.25, 0.5],
            "alarm_set",
        ),
    ],
    ids=["tie by cosine", "tie by name"],
)
def test_vote_does_not_depend_on_the_order_of_the_neighbours(
    intents: list[str], scores: list[float], expected: str
) -> None:
    for order in permutations(range(len(intents))):
        assert vote([intents[i] for i in order], [scores[i] for i in order]) == expected


@pytest.mark.student
def test_vote_does_not_change_the_callers_lists() -> None:
    intents, scores = ["b", "a", "b", "a"], [0.5, 0.75, 0.25, 0.5]
    vote(intents, scores)
    assert intents == ["b", "a", "b", "a"]
    assert scores == [0.5, 0.75, 0.25, 0.5]


@pytest.mark.student
@pytest.mark.parametrize(
    ("intents", "scores"),
    [([], []), (["alarm_set"], []), (["alarm_set"], [0.5, 0.25])],
    ids=["no neighbours", "no scores", "one score too many"],
)
def test_vote_rejects_no_neighbours_or_lists_of_different_lengths(
    intents: list[str], scores: list[float]
) -> None:
    with pytest.raises(ValueError):
        vote(intents, scores)


# --- STUDENT TASK 7.4: choose_k --------------------------------------------------------------

ACCURACY = {1: 0.80, 3: 0.83, 5: 0.86, 7: 0.85, 10: 0.84, 15: 0.84, 20: 0.82, 30: 0.81, 50: 0.79}
TIED = {1: 0.80, 3: 0.83, 5: 0.85, 7: 0.86, 10: 0.86, 15: 0.85, 20: 0.84, 30: 0.82, 50: 0.79}
"""7 and 10 share the best validation accuracy."""


@pytest.mark.student
def test_choose_k_picks_the_highest_validation_accuracy() -> None:
    assert choose_k(ACCURACY) == 5


@pytest.mark.student
def test_choose_k_tie_goes_to_the_smaller_k() -> None:
    assert choose_k(TIED) == 7


@pytest.mark.student
def test_choose_k_tie_goes_to_the_smaller_k_in_any_key_order() -> None:
    backwards = dict(reversed(list(TIED.items())))  # 50, 30, 20, 15, 10, 7, ...
    assert choose_k(backwards) == 7
    shuffled = {k: TIED[k] for k in [10, 50, 1, 30, 7, 3, 20, 5, 15]}
    assert choose_k(shuffled) == 7


@pytest.mark.student
def test_choose_k_all_equal_gives_the_smallest_k() -> None:
    assert choose_k({k: 0.5 for k in reversed(K_GRID)}) == 1


@pytest.mark.student
def test_choose_k_can_pick_the_largest_k() -> None:
    assert choose_k({k: k / 100 for k in K_GRID}) == 50


@pytest.mark.student
def test_choose_k_rejects_an_empty_dict() -> None:
    with pytest.raises(ValueError):
        choose_k({})
