"""Checks for the "nothing found" threshold analysis (evals/thresholds.py).

The plumbing tests (Claude, task 6.1) use fake signals, a fake `choose` and a fake `pick`, so
they pass while the student's functions still raise NotImplementedError. The `student` tests at
the bottom are tasks 6.3 and 6.4.
"""

from collections.abc import Sequence
from pathlib import Path

import pytest

from app.config import HybridSignal, Selection, Thresholds
from evals.thresholds import (
    SIGNALS,
    Analysis,
    Choice,
    Scores,
    SignalName,
    analyse,
    choose_threshold,
    pick_hybrid_signal,
    save_thresholds,
    top1_signals,
)
from tests.test_api import COSINE_Y, HYBRID_DOCS, make_searcher

ANSWERABLE = ["a1", "a2"]
UNANSWERABLE = ["u1", "u2", "u3"]


def fake_signals(text: str) -> Scores:
    """Distinct made-up scores: signal i of question "a2" is 10 * i + 2.5, of "u3" 10 * i + 3."""
    bonus = 0.5 if text.startswith("a") else 0.0
    return {s: 10 * i + int(text[1]) + bonus for i, s in enumerate(SIGNALS)}


class FakeChoose:
    """Stands in for choose_threshold: records its input, thresholds at the lowest answerable."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[float], list[float]]] = []

    def __call__(self, answerable: Sequence[float], unanswerable: Sequence[float]) -> Choice:
        self.calls.append((list(answerable), list(unanswerable)))
        return Choice(min(answerable), true_refusal=1.0, false_refusal=0.0)


class FakePick:
    """Stands in for pick_hybrid_signal: records its input, answers what it was told to."""

    def __init__(self, answer: HybridSignal) -> None:
        self.answer = answer
        self.calls: list[tuple[Choice, Choice]] = []

    def __call__(self, rrf: Choice, dense: Choice) -> HybridSignal:
        self.calls.append((rrf, dense))
        return self.answer


def test_analyse_chooses_a_threshold_per_signal_from_both_groups(tmp_path: Path) -> None:
    choose, pick = FakeChoose(), FakePick("rrf")
    analysis = analyse(fake_signals, ANSWERABLE, UNANSWERABLE, tmp_path, choose, pick)
    # One call per signal, in SIGNALS order, each with that signal's scores in question order.
    assert choose.calls == [
        ([10 * i + 1.5, 10 * i + 2.5], [10 * i + 1.0, 10 * i + 2.0, 10 * i + 3.0])
        for i in range(len(SIGNALS))
    ]
    assert analysis.answerable["dense"] == [11.5, 12.5]
    assert analysis.unanswerable["hybrid_dense"] == [31.0, 32.0, 33.0]
    assert analysis.choices["bm25"] == Choice(1.5, 1.0, 0.0)
    # The hybrid pick sees the RRF choice first, then the dense cosine one.
    assert pick.calls == [(analysis.choices["hybrid_rrf"], analysis.choices["hybrid_dense"])]
    assert analysis.hybrid_signal == "rrf"


def test_analyse_saves_one_histogram_per_signal(tmp_path: Path) -> None:
    analyse(fake_signals, ANSWERABLE, UNANSWERABLE, tmp_path, FakeChoose(), FakePick("dense"))
    for signal in SIGNALS:
        assert (tmp_path / f"{signal}.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_histograms_are_saved_even_when_the_pick_fails(tmp_path: Path) -> None:
    def unfinished_pick(rrf: Choice, dense: Choice) -> HybridSignal:
        raise NotImplementedError("task 6.4")

    with pytest.raises(NotImplementedError):
        analyse(fake_signals, ANSWERABLE, UNANSWERABLE, tmp_path, FakeChoose(), unfinished_pick)
    assert sorted(p.name for p in tmp_path.glob("*.png")) == sorted(f"{s}.png" for s in SIGNALS)


@pytest.mark.parametrize(("picked", "hybrid"), [("rrf", 0.03), ("dense", 0.6)])
def test_hybrid_threshold_is_the_picked_signals(picked: HybridSignal, hybrid: float) -> None:
    choices: dict[SignalName, Choice] = {
        "bm25": Choice(12.0, 0.8, 0.1),
        "dense": Choice(0.7, 0.9, 0.1),
        "hybrid_rrf": Choice(0.03, 0.5, 0.2),
        "hybrid_dense": Choice(0.6, 0.9, 0.0),
    }
    analysis = Analysis(answerable={}, unanswerable={}, choices=choices, hybrid_signal=picked)
    assert analysis.thresholds() == Thresholds(
        bm25=12.0, dense=0.7, hybrid=hybrid, hybrid_signal=picked
    )


def test_save_thresholds_keeps_the_variant_and_model(tmp_path: Path) -> None:
    path = tmp_path / "selection.json"
    Selection(bm25_variant="lemma", dense_model="e5-small").save(path)
    thresholds = Thresholds(bm25=12.0, dense=0.7, hybrid=0.6, hybrid_signal="dense")
    save_thresholds(thresholds, path)
    assert Selection.load(path) == Selection(
        bm25_variant="lemma", dense_model="e5-small", thresholds=thresholds
    )


def test_top1_signals_come_from_the_service_search() -> None:
    searcher = make_searcher(HYBRID_DOCS)
    signals = top1_signals(searcher, "кот")
    bm25_top = searcher.search("кот", 1, "bm25").hits[0][1]
    assert signals == {
        "bm25": bm25_top,
        "dense": pytest.approx(1.0, abs=1e-6),  # x, "котик"
        "hybrid_rrf": pytest.approx(1 / 62 + 1 / 61),  # y, hybrid's #1
        "hybrid_dense": pytest.approx(COSINE_Y, abs=1e-6),  # y's cosine, not x's
    }
    assert bm25_top > 0


def test_choice_gap_treats_equal_gaps_as_equal() -> None:
    # As floats, 35/50 - 0/50 is 0.7 but 39/50 - 4/50 is 0.7000000000000001.
    assert 39 / 50 - 4 / 50 != 35 / 50 - 0 / 50
    assert Choice(0.6, 39 / 50, 4 / 50).gap == Choice(0.5, 35 / 50, 0 / 50).gap == 0.7
    assert Choice(0.5, 0.9, 0.25).gap == pytest.approx(0.65)


# --- STUDENT TASK 6.3: choose_threshold (docs/tasks/6.3-choose-threshold.md) -----------------


@pytest.mark.student
def test_toy_scenario_chooses_0_83() -> None:
    # The spec's example. 0.83 refuses 4 of 5 unanswerable (0.78, 0.80, 0.76, 0.79) and none
    # of the answerable: gap 0.8. 0.85 also reaches 0.8 (5 of 5, but also 0.83), and is higher.
    answerable = [0.88, 0.91, 0.85, 0.83, 0.90]
    unanswerable = [0.78, 0.80, 0.84, 0.76, 0.79]
    choice = choose_threshold(answerable, unanswerable)
    assert choice.threshold == 0.83
    assert (choice.true_refusal, choice.false_refusal) == pytest.approx((0.8, 0.0))


@pytest.mark.student
def test_fully_separated_groups_refuse_every_unanswerable() -> None:
    choice = choose_threshold([0.9, 0.8], [0.3, 0.5])
    assert choice == Choice(0.8, true_refusal=1.0, false_refusal=0.0)


@pytest.mark.student
def test_a_score_equal_to_the_threshold_is_not_refused() -> None:
    # At 0.5 only 0.2 is below: the unanswerable 0.5 stays, and so does the answerable 0.5.
    choice = choose_threshold([0.5], [0.5, 0.2])
    assert choice == Choice(0.5, true_refusal=0.5, false_refusal=0.0)


@pytest.mark.student
def test_rates_are_shares_of_their_own_group() -> None:
    # 4 answerable, 2 unanswerable. At 0.7: both unanswerable are below (2/2) and one of
    # the answerable, 0.6 (1/4): gap 0.75, the best.
    choice = choose_threshold([0.9, 0.8, 0.7, 0.6], [0.5, 0.65])
    assert choice == Choice(0.7, true_refusal=1.0, false_refusal=0.25)


@pytest.mark.student
def test_when_nothing_separates_nothing_is_refused() -> None:
    # Every unanswerable scores higher than every answerable: any refusal hurts more than it
    # helps. The lowest observed score refuses nobody (gap 0), so it wins.
    choice = choose_threshold([0.1, 0.2], [0.8, 0.9])
    assert choice == Choice(0.1, true_refusal=0.0, false_refusal=0.0)


@pytest.mark.student
def test_equal_gaps_count_as_a_tie_despite_float_rounding() -> None:
    # 50 + 50 questions, like the real data. Two thresholds reach a gap of 0.7: 0.50 refuses
    # 35 unanswerable and no answerable; 0.60 refuses 39 and 4. As floats, 35/50 - 0/50 is 0.7
    # but 39/50 - 4/50 is 0.7000000000000001. It's a tie all the same: the lower one wins.
    unanswerable = [round(0.10 + 0.01 * i, 2) for i in range(35)]  # 0.10 ... 0.44
    unanswerable += [0.54, 0.55, 0.56, 0.57] + [round(0.90 + 0.005 * i, 3) for i in range(11)]
    answerable = [0.50, 0.51, 0.52, 0.53] + [round(0.60 + 0.005 * i, 3) for i in range(46)]
    choice = choose_threshold(answerable, unanswerable)
    assert choice.threshold == 0.5
    assert (choice.true_refusal, choice.false_refusal) == pytest.approx((0.7, 0.0))


@pytest.mark.student
def test_the_callers_lists_are_not_changed() -> None:
    answerable, unanswerable = [0.88, 0.91, 0.85], [0.78, 0.84, 0.76]
    choose_threshold(answerable, unanswerable)
    assert answerable == [0.88, 0.91, 0.85]
    assert unanswerable == [0.78, 0.84, 0.76]


@pytest.mark.student
@pytest.mark.parametrize(
    ("answerable", "unanswerable"), [([], [0.5]), ([0.5], []), ([], [])], ids=["a", "u", "both"]
)
def test_an_empty_group_is_an_error(answerable: list[float], unanswerable: list[float]) -> None:
    with pytest.raises(ValueError):
        choose_threshold(answerable, unanswerable)


# --- STUDENT TASK 6.4: pick_hybrid_signal (docs/tasks/6.4-hybrid-signal.md) ------------------


@pytest.mark.student
def test_pick_the_higher_gap() -> None:
    assert pick_hybrid_signal(Choice(0.03, 0.9, 0.1), Choice(0.6, 0.7, 0.1)) == "rrf"
    assert pick_hybrid_signal(Choice(0.03, 0.7, 0.1), Choice(0.6, 0.9, 0.1)) == "dense"


@pytest.mark.student
def test_pick_by_gap_not_by_true_refusals_alone() -> None:
    # dense refuses more unanswerable questions (0.9), but also half the answerable ones.
    assert pick_hybrid_signal(Choice(0.03, 0.5, 0.0), Choice(0.6, 0.9, 0.5)) == "rrf"


@pytest.mark.student
def test_pick_dense_on_an_equal_gap() -> None:
    assert pick_hybrid_signal(Choice(0.03, 0.6, 0.0), Choice(0.6, 0.6, 0.0)) == "dense"


@pytest.mark.student
def test_pick_dense_when_gaps_are_equal_on_paper() -> None:
    # Both gaps are 0.6, but as floats 0.8 - 0.2 is 0.6000000000000001 and 0.7 - 0.1 is 0.6.
    assert 0.8 - 0.2 > 0.7 - 0.1
    assert pick_hybrid_signal(Choice(0.03, 0.8, 0.2), Choice(0.6, 0.7, 0.1)) == "dense"
