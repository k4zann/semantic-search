from datetime import datetime
from pathlib import Path

import pytest

from app.corpus import EvalQuery
from evals.run_eval import Run, format_table, run_retriever, save_run, score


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


@pytest.mark.student
def test_score_uses_first_relevant_ranks() -> None:
    run = run_retriever(FakeRetriever(), QUERIES[:2], depth=3, warmup=0)
    metrics = score(run, QUERIES[:2])
    assert metrics["recall@1"] == 0.0
    assert metrics["recall@5"] == 1.0
    assert metrics["mrr@10"] == pytest.approx(0.5)
