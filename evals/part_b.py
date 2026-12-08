"""Part B: intent classification by kNN over MASSIVE ru-RU, with k chosen on validation.

Run: uv run python -m evals.part_b   (evals.run_eval also runs it at the end)
Needs massive_*.jsonl from data.prepare and the train-phrase embeddings from data.build_index
(`--part-b-only` builds just those). For each model: validation accuracy at every k of K_GRID,
k chosen by choose_k, then test accuracy once, at that k. The k of the model the service uses
(Part A's winner, from data/selection.json) goes into data/selection.json for /similar.
"""

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from app.config import Selection, Settings
from app.dense import MODELS, Encoder, ModelName, SentenceEncoder, load_embeddings
from app.knn import (
    K_GRID,
    SPLITS,
    Phrase,
    Vote,
    choose_k,
    embed_phrases,
    load_phrases,
    massive_path,
    nearest,
    phrase_index_dir,
    vote,
)
from app.paths import RESULTS_DIR, SELECTION_PATH
from evals.run_eval import save_run

OUT_DIR = RESULTS_DIR / "part_b"
"""A JSON record per run (never overwritten)."""

Embed = Callable[[list[str]], NDArray[np.float32]]
"""Unit-length embeddings of phrases, one row per text."""
Choose = Callable[[Mapping[int, float]], int]


@dataclass(frozen=True)
class ModelResult:
    model: ModelName
    val_accuracy: dict[int, float]
    """Validation accuracy for every k tried."""
    k: int
    """The k chosen on validation."""
    test_accuracy: float
    """Measured once, at k."""
    test_predictions: list[str]
    """The predicted intent of every test phrase, in test order."""


def accuracy(predicted: Sequence[str], gold: Sequence[str]) -> float:
    """The share of phrases whose predicted intent is the gold one."""
    return sum(p == g for p, g in zip(predicted, gold, strict=True)) / len(gold)


def predict_all(
    train: Sequence[Phrase],
    positions: NDArray[np.intp],
    scores: NDArray[np.floating],
    k: int,
    vote_fn: Vote,
) -> list[str]:
    """Every query's vote among its first k neighbours (rows as `nearest` returns them)."""
    return [
        vote_fn([train[p].intent for p in row[:k]], row_scores[:k])
        for row, row_scores in zip(positions.tolist(), scores.tolist())
    ]


def evaluate_model(
    model: ModelName,
    train: Sequence[Phrase],
    train_matrix: NDArray[np.floating],
    validation: Sequence[Phrase],
    test: Sequence[Phrase],
    embed: Embed,
    grid: Sequence[int] = K_GRID,
    vote_fn: Vote = vote,
    choose: Choose = choose_k,
) -> ModelResult:
    """Validation accuracy at every k of the grid, k chosen from it, then test accuracy at k.

    Each validation phrase's neighbours are searched once, as deep as the largest k, and every
    k votes among the first k of them. The test phrases are encoded and searched only after k
    is chosen, so nothing about test can influence it.
    """
    val_positions, val_scores = nearest(
        train_matrix, embed([p.text for p in validation]), max(grid)
    )
    gold = [p.intent for p in validation]
    val_accuracy = {
        k: accuracy(predict_all(train, val_positions, val_scores, k, vote_fn), gold) for k in grid
    }
    k = choose(val_accuracy)
    test_positions, test_scores = nearest(train_matrix, embed([p.text for p in test]), k)
    predictions = predict_all(train, test_positions, test_scores, k, vote_fn)
    return ModelResult(
        model, val_accuracy, k, accuracy(predictions, [p.intent for p in test]), predictions
    )


def format_table(results: Sequence[ModelResult]) -> str:
    """Validation accuracy by k, one column per model, the chosen k in bold; then test once."""
    lines = [
        "| k | " + " | ".join(r.model for r in results) + " |",
        "|" + " --- |" * (len(results) + 1),
    ]
    for k in results[0].val_accuracy:
        cells = [
            f"**{r.val_accuracy[k]:.3f}**" if k == r.k else f"{r.val_accuracy[k]:.3f}"
            for r in results
        ]
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    test = [f"**{r.test_accuracy:.3f}** (k={r.k})" for r in results]
    lines.append("| test, at the chosen k | " + " | ".join(test) + " |")
    return "\n".join(lines)


def save_knn_k(k: int, path: Path = SELECTION_PATH) -> None:
    """Add /similar's k to the selection file, keeping everything else in it."""
    Selection.load(path).model_copy(update={"knn_k": k}).save(path)


def record_of(
    results: Sequence[ModelResult], selection: Selection, sizes: Mapping[str, int]
) -> dict[str, Any]:
    """The run as JSON: per model, every k's validation accuracy and every test prediction."""
    return {
        "sizes": dict(sizes),
        "k_grid": list(results[0].val_accuracy),
        "service_model": selection.dense_model,
        "models": {
            r.model: {
                "val_accuracy": r.val_accuracy,
                "k": r.k,
                "test_accuracy": r.test_accuracy,
                "test_predictions": r.test_predictions,
            }
            for r in results
        },
    }


def run(
    settings: Settings,
    make_encoder: Callable[[ModelName], Encoder] = SentenceEncoder,
    out_dir: Path = OUT_DIR,
) -> list[ModelResult]:
    """Evaluate kNN with both models, save the service model's k and a record of the run."""
    selection = Selection.load(settings.selection_path)
    train, validation, test = (
        load_phrases(massive_path(split, settings.prepared_dir)) for split in SPLITS
    )
    sizes = {"train": len(train), "validation": len(validation), "test": len(test)}
    print("Part B: " + ", ".join(f"{n} {split}" for split, n in sizes.items()) + " phrases")
    results: list[ModelResult] = []
    for model in MODELS:
        start = time.perf_counter()
        embed = partial(embed_phrases, model=model, encoder=make_encoder(model))
        train_matrix = load_embeddings(phrase_index_dir(model, settings.index_dir))
        results.append(evaluate_model(model, train, train_matrix, validation, test, embed))
        print(f"done: Part B {model} ({time.perf_counter() - start:.1f} s)")

    print("\nPart B: validation accuracy by k (bold: the chosen k), then test accuracy once")
    print(format_table(results))
    chosen = next(r for r in results if r.model == selection.dense_model)
    save_knn_k(chosen.k, settings.selection_path)
    print(f"saved: {settings.selection_path} (knn_k = {chosen.k}, {chosen.model}'s k for /similar)")
    print(f"saved: {save_run(record_of(results, selection, sizes), out_dir)}")
    return results


def main() -> None:
    run(Settings())


if __name__ == "__main__":
    main()
