"""Part B: the intent of a new phrase from its nearest labelled train phrases (kNN).

`vote` is STUDENT TASK 7.3: see docs/tasks/7.3-vote.md.
`choose_k` is STUDENT TASK 7.4: see docs/tasks/7.4-choose-k.md.

Phrase to phrase is a symmetric task, so a prefix-trained model (e5) gets the "query: " prefix on
both sides: on the train phrases and on the new phrase (decision 2026-12-05, Part B kNN setup).
"""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from app.dense import Encoder, ModelName, format_for_model, normalize
from app.paths import INDEX_DIR, PREPARED_DIR

Split = Literal["train", "validation", "test"]
SPLITS: tuple[Split, ...] = ("train", "validation", "test")
K_GRID: tuple[int, ...] = (1, 3, 5, 7, 10, 15, 20, 30, 50)
"""The k values tried on the validation split (intent-knn spec)."""
CHUNK = 1024
"""Query rows compared with the train matrix at a time, to bound memory."""

Vote = Callable[[Sequence[str], Sequence[float]], str]


@dataclass(frozen=True)
class Phrase:
    text: str
    intent: str


# --- STUDENT TASK 7.3 -----------------------------------------------------------------------


def vote(neighbor_intents: Sequence[str], neighbor_scores: Sequence[float]) -> str:
    """The predicted intent: the most frequent one among the neighbours.

    neighbor_intents[i] is neighbour i's intent and neighbor_scores[i] its cosine similarity
    to the new phrase. On a tie in votes, the tied intent whose neighbours have the higher
    summed cosine wins; if that is tied too, the alphabetically first intent. The order of the
    neighbours doesn't matter. Raises ValueError if there are no neighbours or the two lists
    differ in length.
    """
    if not neighbor_intents or len(neighbor_intents) != len(neighbor_scores):
        raise ValueError(
            f"need at least one neighbour and one score per neighbour, got "
            f"{len(neighbor_intents)} intents and {len(neighbor_scores)} scores"
        )

    votes: dict[str, int] = {}
    cosine_sums: dict[str, float] = {}
    for intent, score in zip(neighbor_intents, neighbor_scores):
        votes[intent] = votes.get(intent, 0) + 1
        cosine_sums[intent] = cosine_sums.get(intent, 0.0) + score

    # Most votes, then the highest summed cosine, then the alphabetically first name.
    return min(votes, key=lambda intent: (-votes[intent], -cosine_sums[intent], intent))


# --- STUDENT TASK 7.4 -----------------------------------------------------------------------


def choose_k(val_accuracy_by_k: Mapping[int, float]) -> int:
    """The k with the highest validation accuracy; on a tie, the smaller k.

    val_accuracy_by_k maps every k tried (the eval passes K_GRID) to its accuracy on the
    validation split, from 0 to 1. Its keys may come in any order. Raises ValueError if it's
    empty.
    """
    if not val_accuracy_by_k:
        raise ValueError("val_accuracy_by_k is empty")

    return min(val_accuracy_by_k, key=lambda k: (-val_accuracy_by_k[k], k))


# --- Plumbing --------------------------------------------------------------------------------


def massive_path(split: Split, prepared_dir: Path = PREPARED_DIR) -> Path:
    """One MASSIVE ru-RU split as written by data.prepare."""
    return prepared_dir / f"massive_{split}.jsonl"


def phrase_index_dir(model: ModelName, index_dir: Path = INDEX_DIR) -> Path:
    """Where data.build_index saves one model's train-phrase embeddings."""
    return index_dir / f"massive_{model}"


def load_phrases(path: Path) -> list[Phrase]:
    with path.open(encoding="utf-8") as f:
        return [Phrase(str(row["text"]), str(row["intent"])) for row in map(json.loads, f)]


def embed_phrases(texts: Sequence[str], model: ModelName, encoder: Encoder) -> NDArray[np.float32]:
    """Unit-length embeddings of Part B phrases, one row per text, all with the query role."""
    return normalize(encoder.encode([format_for_model(t, "query", model) for t in texts]))


def nearest(
    train: NDArray[np.floating], queries: NDArray[np.floating], k: int, chunk: int = CHUNK
) -> tuple[NDArray[np.intp], NDArray[np.floating]]:
    """For every query row, the train positions and cosines of its k nearest train rows.

    Both shaped (number of queries, k), best first. Rows are unit length, so the cosine is the
    dot product. Equal scores keep train order, lower position first (design D4). If k is
    larger than the train set, every train row is returned. Raises ValueError if k < 1.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    k = min(k, len(train))
    positions, scores = [], []
    for start in range(0, len(queries), chunk):
        sims = queries[start : start + chunk] @ train.T
        order = np.argsort(-sims, axis=1, kind="stable")[:, :k]
        positions.append(order)
        scores.append(np.take_along_axis(sims, order, axis=1))
    return np.concatenate(positions), np.concatenate(scores)


ScoredPhrase = tuple[Phrase, float]


class KnnClassifier:
    """The train phrases and their embeddings, loaded once, and the tuned k: what /similar uses."""

    def __init__(
        self,
        phrases: Sequence[Phrase],
        matrix: NDArray[np.floating],
        k: int,
        model: ModelName,
        encoder: Encoder,
        vote_fn: Vote = vote,
    ) -> None:
        self._phrases = phrases
        self._matrix = matrix
        self._k = k
        self._model = model
        self._encoder = encoder
        self._vote = vote_fn

    def neighbors(self, text: str) -> list[ScoredPhrase]:
        """The k train phrases nearest to text, with their cosines, best first."""
        query = embed_phrases([text], self._model, self._encoder)
        positions, scores = nearest(self._matrix, query, self._k)
        return [(self._phrases[p], s) for p, s in zip(positions[0].tolist(), scores[0].tolist())]

    def classify(self, text: str) -> tuple[str, list[ScoredPhrase]]:
        """The predicted intent and the k neighbours that voted for it, best first."""
        neighbors = self.neighbors(text)
        intent = self._vote([p.intent for p, _ in neighbors], [s for _, s in neighbors])
        return intent, neighbors
