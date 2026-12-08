"""The "nothing found" thresholds: one per search mode, picked from the top-1 scores of the
50 answerable and 50 unanswerable questions, with a histogram per signal.

Run: uv run python -m evals.thresholds   (evals.run_eval also runs it at the end)
Needs data/selection.json from evals.run_eval and, with the default DENSE_BACKEND=pgvector, the
database: the scores come from the service's own search, so they're exactly what it will see.

`choose_threshold` is STUDENT TASK 6.3: see docs/tasks/6.3-choose-threshold.md.
`pick_hybrid_signal` is STUDENT TASK 6.4: see docs/tasks/6.4-hybrid-signal.md.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal

import numpy as np
from matplotlib.figure import Figure

from app.config import HybridSignal, Selection, Settings, Thresholds
from app.corpus import EvalQuery, load_queries
from app.main import Searcher, load_searcher
from app.paths import RESULTS_DIR, SELECTION_PATH
from evals.run_eval import save_run

OUT_DIR = RESULTS_DIR / "thresholds"
"""The histograms (overwritten by every run) and a JSON record per run (never overwritten)."""

SignalName = Literal["bm25", "dense", "hybrid_rrf", "hybrid_dense"]
SIGNALS: tuple[SignalName, ...] = ("bm25", "dense", "hybrid_rrf", "hybrid_dense")
Scores = dict[SignalName, float]
"""One question's top-1 score for every signal."""
HYBRID_SIGNALS: dict[HybridSignal, SignalName] = {"rrf": "hybrid_rrf", "dense": "hybrid_dense"}

TITLES: dict[SignalName, str] = {
    "bm25": "bm25: BM25-score абзаца №1",
    "dense": "dense: косинус абзаца №1",
    "hybrid_rrf": "hybrid: RRF-score абзаца №1",
    "hybrid_dense": "hybrid: косинус абзаца №1 по RRF",
}
"""Histogram titles. They go into the README, which is in Russian."""
ANSWERABLE_COLOR = "#257de0"
UNANSWERABLE_COLOR = "#f47230"
INK = "#191919"


@dataclass(frozen=True)
class Choice:
    """A threshold and how it does on the two groups of questions."""

    threshold: float
    """Questions whose top-1 score is below this are refused (found: false)."""
    true_refusal: float
    """The share of unanswerable questions it refuses, from 0 to 1. Good."""
    false_refusal: float
    """The share of answerable questions it refuses, from 0 to 1. Bad."""

    @property
    def gap(self) -> float:
        """true_refusal − false_refusal, rounded to 9 decimals so that gaps equal on paper
        compare equal: as floats, 39/50 − 4/50 is 0.7000000000000001 but 35/50 − 0 is 0.7."""
        return round(self.true_refusal - self.false_refusal, 9)


# --- STUDENT TASK 6.3 -----------------------------------------------------------------------


def choose_threshold(answerable: Sequence[float], unanswerable: Sequence[float]) -> Choice:
    """The threshold that best separates the two groups' top-1 scores, with its two rates.

    A question is refused when its top-1 score is below the threshold; a score equal to the
    threshold is not refused. Every observed score, from either group, is a candidate. A
    candidate's true-refusal rate is the share of `unanswerable` it refuses, and its
    false-refusal rate the share of `answerable` it refuses. The candidate with the highest
    gap (true − false) wins; on an equal gap, the lower threshold. Raises ValueError if either
    group is empty.
    """
    if len(answerable) == 0 or len(unanswerable) == 0:
        raise ValueError("the groups can't be empty")

    candidates = sorted(set(answerable) | set(unanswerable))

    best: Choice | None = None
    for t in candidates:
        choice = Choice(
            threshold=t,
            true_refusal=sum(1 for u in unanswerable if u < t) / len(unanswerable),
            false_refusal=sum(1 for a in answerable if a < t) / len(answerable),
        )
        if best is None or choice.gap > best.gap:
            best = choice

    assert best is not None  # both groups are non-empty, so there is at least one candidate
    return best


# --- STUDENT TASK 6.4 -----------------------------------------------------------------------


def pick_hybrid_signal(rrf: Choice, dense: Choice) -> HybridSignal:
    """Which signal hybrid mode's "found" check uses: "rrf" or "dense".

    `rrf` is the best threshold on the top-1 RRF score, `dense` the best one on the cosine of
    that same top-1 paragraph. The one with the higher gap wins; "dense" on an equal gap
    (decision 2026-12-08).
    """
    raise NotImplementedError("task 6.4: see docs/tasks/6.4-hybrid-signal.md")


# --- Plumbing --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Analysis:
    answerable: dict[SignalName, list[float]]
    """Each signal's top-1 scores of the answerable questions, in question order."""
    unanswerable: dict[SignalName, list[float]]
    choices: dict[SignalName, Choice]
    hybrid_signal: HybridSignal

    def thresholds(self) -> Thresholds:
        """What the service needs: one threshold per mode, and hybrid's signal."""
        hybrid = self.choices[HYBRID_SIGNALS[self.hybrid_signal]]
        return Thresholds(
            bm25=self.choices["bm25"].threshold,
            dense=self.choices["dense"].threshold,
            hybrid=hybrid.threshold,
            hybrid_signal=self.hybrid_signal,
        )


def top1_signals(searcher: Searcher, query: str) -> Scores:
    """One question's four top-1 signals, from the service's own search."""
    hybrid = searcher.search(query, 1, "hybrid")
    assert hybrid.top_cosine is not None  # always set in hybrid mode
    return {
        "bm25": searcher.search(query, 1, "bm25").hits[0][1],
        "dense": searcher.search(query, 1, "dense").hits[0][1],
        "hybrid_rrf": hybrid.hits[0][1],
        "hybrid_dense": hybrid.top_cosine,
    }


def collect(
    signals_of: Callable[[str], Scores], questions: Sequence[str]
) -> dict[SignalName, list[float]]:
    """Every signal's top-1 scores over the questions, in question order."""
    per_question = [signals_of(q) for q in questions]
    return {s: [scores[s] for scores in per_question] for s in SIGNALS}


def plot_histogram(
    signal: SignalName,
    answerable: Sequence[float],
    unanswerable: Sequence[float],
    choice: Choice,
    path: Path,
) -> None:
    """Both groups' top-1 scores side by side in shared bins, and the threshold as a line."""
    bins = np.histogram_bin_edges([*answerable, *unanswerable], bins=20)
    fig = Figure(figsize=(8, 5), layout="constrained")  # no pyplot: no window, no global state
    ax = fig.subplots()
    ax.hist(
        [answerable, unanswerable],
        bins=bins.tolist(),
        color=[ANSWERABLE_COLOR, UNANSWERABLE_COLOR],
        label=[f"ответ есть в корпусе ({len(answerable)})", f"ответа нет ({len(unanswerable)})"],
        rwidth=0.85,
        edgecolor="white",  # a thin gap between the two groups' bars
        linewidth=1,
    )
    ax.axvline(
        choice.threshold,
        color=INK,
        linestyle="--",
        linewidth=1.5,
        label=(
            f"порог {choice.threshold:.4g}: отказ {choice.true_refusal:.0%} без ответа, "
            f"{choice.false_refusal:.0%} с ответом"
        ),
    )
    ax.set_title(TITLES[signal], color=INK, loc="left")
    ax.set_xlabel("score лучшего результата (top-1)", color=INK)
    ax.set_ylabel("вопросов", color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(loc="outside lower center", frameon=False)  # below the axes: covers no bar
    fig.savefig(path, dpi=120)


def format_choices(choices: dict[SignalName, Choice]) -> str:
    lines = [
        "| Signal | threshold | true refusals | false refusals | gap |",
        "| --- | --- | --- | --- | --- |",
    ]
    for signal, c in choices.items():
        lines.append(
            f"| {signal} | {c.threshold:.4g} | {c.true_refusal:.0%} | {c.false_refusal:.0%} "
            f"| {c.gap:.2f} |"
        )
    return "\n".join(lines)


def analyse(
    signals_of: Callable[[str], Scores],
    answerable: Sequence[str],
    unanswerable: Sequence[str],
    out_dir: Path = OUT_DIR,
    choose: Callable[[Sequence[float], Sequence[float]], Choice] = choose_threshold,
    pick: Callable[[Choice, Choice], HybridSignal] = pick_hybrid_signal,
) -> Analysis:
    """Every signal's scores for both groups, its threshold and histogram, then hybrid's signal.

    The histograms and the table come before the hybrid pick, so they're there to look at
    even while pick_hybrid_signal is unfinished.
    """
    scores_a, scores_u = collect(signals_of, answerable), collect(signals_of, unanswerable)
    choices = {s: choose(scores_a[s], scores_u[s]) for s in SIGNALS}
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in SIGNALS:
        plot_histogram(s, scores_a[s], scores_u[s], choices[s], out_dir / f"{s}.png")
    print(format_choices(choices))
    print(f"histograms: {out_dir}/<signal>.png")
    hybrid_signal = pick(choices["hybrid_rrf"], choices["hybrid_dense"])
    return Analysis(scores_a, scores_u, choices, hybrid_signal)


def save_thresholds(thresholds: Thresholds, path: Path = SELECTION_PATH) -> None:
    """Add the thresholds to the selection file, keeping its BM25 variant and dense model."""
    Selection.load(path).model_copy(update={"thresholds": thresholds}).save(path)


def record_of(
    analysis: Analysis,
    selection: Selection,
    settings: Settings,
    answerable: Sequence[EvalQuery],
    unanswerable: Sequence[EvalQuery],
) -> dict[str, Any]:
    """The run as JSON: every question's scores, so the README can be rebuilt from it."""
    return {
        "bm25_variant": selection.bm25_variant,
        "dense_model": selection.dense_model,
        "dense_backend": settings.dense_backend,
        "answerable_ids": [q.id for q in answerable],
        "unanswerable_ids": [q.id for q in unanswerable],
        "signals": {
            s: {
                "threshold": c.threshold,
                "true_refusal": c.true_refusal,
                "false_refusal": c.false_refusal,
                "gap": c.gap,
                "answerable": analysis.answerable[s],
                "unanswerable": analysis.unanswerable[s],
            }
            for s, c in analysis.choices.items()
        },
        "hybrid_signal": analysis.hybrid_signal,
    }


def run(settings: Settings) -> Analysis:
    """Search the 50 + 50 questions as the service would, pick and save the thresholds."""
    selection = Selection.load(settings.selection_path)
    searcher = load_searcher(settings)
    answerable = [
        q for q in load_queries(settings.prepared_dir / "eval_queries.jsonl") if q.answerable_50
    ]
    unanswerable = load_queries(settings.prepared_dir / "unanswerable.jsonl")
    print(
        f"thresholds: {len(answerable)} answerable + {len(unanswerable)} unanswerable questions, "
        f"BM25 {selection.bm25_variant}, {selection.dense_model} ({settings.dense_backend})"
    )
    analysis = analyse(
        partial(top1_signals, searcher),
        [q.text for q in answerable],
        [q.text for q in unanswerable],
    )
    thresholds = analysis.thresholds()
    gaps = {h: analysis.choices[s].gap for h, s in HYBRID_SIGNALS.items()}
    print(f"hybrid uses: {analysis.hybrid_signal} (gaps: {gaps})")
    save_thresholds(thresholds, settings.selection_path)
    print(f"saved: {settings.selection_path} (thresholds the service uses)")
    record = record_of(analysis, selection, settings, answerable, unanswerable)
    print(f"saved: {save_run(record, OUT_DIR)}")
    return analysis


def main() -> None:
    run(Settings())


if __name__ == "__main__":
    main()
