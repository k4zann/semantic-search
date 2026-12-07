from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import pytest

from app.config import Selection
from app.corpus import EvalQuery
from evals.run_eval import (
    Run,
    best_by_mrr,
    format_table,
    fuse_runs,
    run_retriever,
    save_run,
    score,
    selection_for,
)


class FakeRetriever:
    name = "fake"
    indexing_seconds = 1.5

    def __init__(self) -> None:
        self.calls: list[str] = []

    def search(self, query: str, k: int) -> list[str]:
        self.calls.append(query)
        return ["d1", "d2", "d3"][:k]


QUERIES = [EvalQuery(f"q{i}", f"text {i}", frozenset({"d2"})) for i in range(8)]


def test_run_retriever_warms_up_then_measures_every_query() -> None:
    fake = FakeRetriever()
    run = run_retriever(fake, QUERIES, depth=3, warmup=5)
    assert fake.calls == [q.text for q in QUERIES[:5]] + [q.text for q in QUERIES]
    assert run.rankings == [["d1", "d2", "d3"]] * 8
    assert run.ms_per_query >= 0
    assert run.indexing_seconds == 1.5


def test_format_table_has_header_and_rounded_row() -> None:
    run = Run("BM25 raw", [], 12.345, 3.21)
    metrics = {"recall@1": 0.5, "recall@5": 0.75, "recall@20": 1.0, "mrr@10": 0.6, "ndcg@10": 0.7}
    table = format_table([(run, metrics)]).splitlines()
    assert table[0].startswith("| Approach | recall@1 |")
    assert table[2] == "| BM25 raw | 0.500 | 0.750 | 1.000 | 0.600 | 0.700 | 12.3 | 3.2 |"


def test_save_run_never_overwrites(tmp_path: Path) -> None:
    now = datetime(2026, 12, 5, 10, 0, 0)
    first = save_run({"a": 1}, tmp_path, now)
    second = save_run({"a": 2}, tmp_path, now)
    assert first.name == "2026-12-05_10-00-00.json"
    assert second.name == "2026-12-05_10-00-00_2.json"
    assert first.read_text() == '{\n  "a": 1\n}'


def test_best_by_mrr_picks_the_highest_mrr_and_the_first_on_a_tie() -> None:
    rows = [
        (Run(name, [], 0.0, 0.0), {"mrr@10": mrr})
        for name, mrr in [("BM25 raw", 0.5), ("BM25 + snowball", 0.7), ("BM25 + pymorphy3", 0.7)]
    ]
    assert best_by_mrr(rows).name == "BM25 + snowball"


class FakeFuse:
    """Stands in for the student's rrf: joins the lists, dropping repeats, and records its input."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[list[str]], int]] = []

    def __call__(self, lists: Sequence[Sequence[str]], *, depth: int) -> list[tuple[str, float]]:
        self.calls.append(([list(ranked) for ranked in lists], depth))
        joined = dict.fromkeys(doc_id for ranked in lists for doc_id in ranked)
        return [(doc_id, 0.0) for doc_id in joined]


def test_fuse_runs_fuses_each_question_in_order_and_adds_up_the_cost() -> None:
    dense = Run("dense bge-m3", [["d1", "d2", "d3"], ["d4", "d5", "d6"]], 20.0, 100.0)
    bm25 = Run("BM25 + snowball", [["d7", "d1", "d8"], ["d6", "d9", "d4"]], 5.0, 3.0)
    fuse = FakeFuse()
    run = fuse_runs([dense, bm25], fuse, depth=3)
    assert fuse.calls == [
        ([["d1", "d2", "d3"], ["d7", "d1", "d8"]], 3),
        ([["d4", "d5", "d6"], ["d6", "d9", "d4"]], 3),
    ]
    assert run.name == "hybrid"
    assert run.rankings == [["d1", "d2", "d3"], ["d4", "d5", "d6"]]  # cut to depth
    assert 25.0 <= run.ms_per_query < 30.0  # both searches + the (tiny) fusion time
    assert run.indexing_seconds == 103.0  # hybrid needs both indexes


def test_selection_names_the_variant_and_model_behind_the_best_runs(tmp_path: Path) -> None:
    best_bm25 = Run("BM25 + snowball", [], 5.0, 3.0)
    best_dense = Run("dense bge-m3", [], 20.0, 100.0)
    path = tmp_path / "selection.json"
    selection_for(best_bm25, best_dense).save(path)
    assert Selection.load(path) == Selection(bm25_variant="stem", dense_model="bge-m3")


@pytest.mark.student
def test_fuse_runs_with_the_real_rrf_gives_ties_to_the_first_run() -> None:
    dense = Run("dense bge-m3", [["d1", "d2"]], 20.0, 100.0)
    bm25 = Run("BM25 + snowball", [["d3", "d2"]], 5.0, 3.0)
    run = fuse_runs([dense, bm25])
    # d2 is in both lists (2/62); d1 and d3 tie at 1/61, and the dense run came first.
    assert run.rankings == [["d2", "d1", "d3"]]


@pytest.mark.student
def test_score_uses_first_relevant_ranks() -> None:
    run = run_retriever(FakeRetriever(), QUERIES[:2], depth=3, warmup=0)
    metrics = score(run, QUERIES[:2])
    assert metrics["recall@1"] == 0.0
    assert metrics["recall@5"] == 1.0
    assert metrics["mrr@10"] == pytest.approx(0.5)
