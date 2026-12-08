"""Checks for the Part B eval (evals/part_b.py) and the Part B index (data.build_index).

The plumbing tests (Claude, task 7.1) pass a fake vote and a fake choose, so they pass while the
student's functions still raise NotImplementedError. The `student` test at the bottom runs the
whole eval with the real ones.
"""

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from app.config import Selection, Settings, Thresholds
from app.dense import MODELS, ModelName, load_embeddings
from app.knn import K_GRID, Phrase, load_phrases, massive_path, phrase_index_dir
from data.build_index import build_part_b, read_indexing_seconds
from data.prepare import write_part_b
from evals.part_b import (
    ModelResult,
    accuracy,
    evaluate_model,
    format_table,
    run,
    save_knn_k,
)
from tests.test_knn import PHRASES, FakeEncoder, FakeVote

# 2-D phrases: "train 20" is the unit vector at 20 degrees. Nearest = smallest angle apart.
TRAIN = [Phrase("train 0", "A"), Phrase("train 10", "A"), Phrase("train 20", "B")]
TRAIN += [Phrase("train 30", "B")]
VALIDATION = [Phrase("val 0", "A"), Phrase("val 30", "B"), Phrase("val 8", "B")]
"""Their neighbours by angle: val 0 → 0 A, 10 A, 20 B; val 30 → 30 B, 20 B, 10 A;
val 8 → 10 A, 0 A, 20 B."""
TEST = [Phrase("test 22", "A"), Phrase("test 2", "A")]
"""test 22 → 20 B, 30 B, 10 A; test 2 → 0 A, 10 A, 20 B."""


def angle_vectors(texts: Sequence[str]) -> NDArray[np.float32]:
    radians = [math.radians(float(t.split()[-1])) for t in texts]
    return np.array([[math.cos(r), math.sin(r)] for r in radians], dtype=np.float32)


TRAIN_MATRIX = angle_vectors([p.text for p in TRAIN])


class Log:
    """One list of what the fake embed and the fake choose were called with, in call order."""

    def __init__(self, k: int) -> None:
        self.k = k
        self.events: list[tuple[str, object]] = []

    def embed(self, texts: list[str]) -> NDArray[np.float32]:
        self.events.append(("embed", texts))
        return angle_vectors(texts)

    def choose(self, val_accuracy_by_k: Mapping[int, float]) -> int:
        self.events.append(("choose", dict(val_accuracy_by_k)))
        return self.k


def test_evaluate_model_scores_every_k_on_validation_then_test_once_at_the_chosen_k() -> None:
    # The fake vote answers the intent of the k-th neighbour, so accuracy changes with k.
    log, fake_vote = Log(k=3), FakeVote()
    result = evaluate_model(
        "e5-small",
        TRAIN,
        TRAIN_MATRIX,
        VALIDATION,
        TEST,
        log.embed,
        grid=(1, 2, 3),
        vote_fn=fake_vote,
        choose=log.choose,
    )
    # k=1 and k=2 answer A, B, A (2 of 3 right); k=3 answers B, A, B (1 of 3).
    expected = {1: 2 / 3, 2: 2 / 3, 3: 1 / 3}
    assert log.events == [
        ("embed", ["val 0", "val 30", "val 8"]),
        ("choose", expected),
        ("embed", ["test 22", "test 2"]),  # encoded only after k is chosen, and only once
    ]
    assert result.val_accuracy == expected
    assert result.k == 3  # what choose said, not the best validation k
    assert [len(intents) for intents, _ in fake_vote.calls[-2:]] == [3, 3]
    assert result.test_predictions == ["A", "B"]
    assert result.test_accuracy == 0.5
    assert result.model == "e5-small"


def test_every_vote_gets_its_neighbours_cosines_best_first() -> None:
    fake_vote = FakeVote()
    evaluate_model(
        "bge-m3",
        TRAIN,
        TRAIN_MATRIX,
        VALIDATION[:1],
        TEST[:1],
        Log(1).embed,
        grid=(2,),
        vote_fn=fake_vote,
        choose=Log(2).choose,
    )
    intents, scores = fake_vote.calls[0]  # "val 0" with k=2: 0 degrees, then 10 degrees
    assert intents == ["A", "A"]
    assert scores == pytest.approx([1.0, math.cos(math.radians(10))], abs=1e-6)


def test_accuracy_is_the_share_of_correct_predictions() -> None:
    assert accuracy(["a", "b", "c", "d"], ["a", "x", "c", "d"]) == 0.75
    with pytest.raises(ValueError):
        accuracy(["a"], ["a", "b"])


def result(model: ModelName, k: int, test_accuracy: float) -> ModelResult:
    return ModelResult(model, {1: 0.5, 3: 0.75, 5: 0.75}, k, test_accuracy, [])


def test_table_has_every_k_both_models_and_one_test_accuracy_each() -> None:
    table = format_table([result("e5-small", 3, 0.7), result("bge-m3", 5, 0.8)])
    assert table.splitlines() == [
        "| k | e5-small | bge-m3 |",
        "| --- | --- | --- |",
        "| 1 | 0.500 | 0.500 |",
        "| 3 | **0.750** | 0.750 |",
        "| 5 | 0.750 | **0.750** |",
        "| test, at the chosen k | **0.700** (k=3) | **0.800** (k=5) |",
    ]


def test_save_knn_k_keeps_the_rest_of_the_selection(tmp_path: Path) -> None:
    path = tmp_path / "selection.json"
    thresholds = Thresholds(bm25=9.8, dense=0.62, hybrid=0.62, hybrid_signal="dense")
    Selection(bm25_variant="stem", dense_model="bge-m3", thresholds=thresholds).save(path)
    save_knn_k(7, path)
    assert Selection.load(path) == Selection(
        bm25_variant="stem", dense_model="bge-m3", thresholds=thresholds, knn_k=7
    )


def test_build_part_b_saves_unit_length_query_role_embeddings(tmp_path: Path) -> None:
    encoder = FakeEncoder()
    seconds = build_part_b(PHRASES[:2], "e5-small", encoder, tmp_path)
    assert encoder.seen == ["query: включи свет", "query: поставь будильник"]
    directory = phrase_index_dir("e5-small", tmp_path)
    assert directory == tmp_path / "massive_e5-small"
    matrix = load_embeddings(directory)
    assert matrix.shape == (2, 3)
    np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1.0, rtol=1e-6)
    assert read_indexing_seconds(directory) == pytest.approx(seconds, abs=1e-3)


# --- The whole eval, with the student's vote and choose_k (tasks 7.3 and 7.4) -------------


@pytest.mark.student
def test_run_saves_the_service_models_k_and_a_record(tmp_path: Path) -> None:
    prepared, index = tmp_path / "prepared", tmp_path / "index"
    # Every validation and test phrase's single nearest neighbour has its intent, so k = 1 is
    # right every time. k = 3 isn't: "музыку" gets one music and two alarm neighbours.
    write_part_b(
        {
            "train": [
                Phrase("поставь будильник", "alarm_set"),
                Phrase("будильник на завтра", "alarm_set"),
                Phrase("включи свет", "iot_hue_lighton"),
                Phrase("свет в комнате", "iot_hue_lighton"),
                Phrase("включи музыку", "play_music"),
            ],
            "validation": [
                Phrase("будильник", "alarm_set"),
                Phrase("свет", "iot_hue_lighton"),
                Phrase("музыку", "play_music"),
            ],
            "test": [Phrase("будильник утром", "alarm_set"), Phrase("музыку", "play_music")],
        },
        prepared,
    )
    train = load_phrases(massive_path("train", prepared))
    for model in MODELS:
        build_part_b(train, model, FakeEncoder(), index)
    selection = tmp_path / "selection.json"
    Selection(bm25_variant="stem", dense_model="bge-m3").save(selection)
    settings = Settings(selection_path=selection, prepared_dir=prepared, index_dir=index)

    results = run(settings, lambda _model: FakeEncoder(), tmp_path / "part_b")

    assert [r.model for r in results] == list(MODELS)
    for r in results:
        assert list(r.val_accuracy) == list(K_GRID)
        assert r.val_accuracy[1] == 1.0
        assert r.val_accuracy[3] == pytest.approx(2 / 3)
        assert r.k == 1
        assert r.test_accuracy == 1.0
    assert Selection.load(selection).knn_k == 1
    (record_path,) = (tmp_path / "part_b").iterdir()
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["sizes"] == {"train": 5, "validation": 3, "test": 2}
    assert record["service_model"] == "bge-m3"
    assert record["models"]["e5-small"]["test_predictions"] == ["alarm_set", "play_music"]
