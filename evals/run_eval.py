"""Run every retrieval approach over the same questions and corpus, print and save the table
and the error slices (where the best BM25 row beats the best dense row, and the other way round).

Run: uv run python -m evals.run_eval   (also writes data/selection.json for the service, then
runs evals.thresholds, which needs the database with the default DENSE_BACKEND=pgvector, and
evals.part_b, the Part B kNN accuracy)
"""

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from app.bm25 import VARIANTS, BM25Index, Variant
from app.config import Selection, Settings
from app.corpus import Doc, EvalQuery, load_corpus, load_queries
from app.dense import (
    MAX_SEQ_LENGTH,
    MODELS,
    Encoder,
    ModelName,
    SentenceEncoder,
    embed_query,
    load_embeddings,
    search,
)
from app.hybrid import rrf
from app.paths import INDEX_DIR, RESULTS_DIR, SELECTION_PATH
from data.build_index import read_indexing_seconds
from data.sampling import SEED
from evals.metrics import first_relevant_rank, mrr_at_k, ndcg_at_k, recall_at_k

DEPTH = 100
"""How many results each approach returns per question (enough for recall@20 and RRF)."""
WARMUP = 5
"""Questions run once before timing starts; not counted."""

BM25_NAMES: dict[Variant, str] = {
    "raw": "BM25 raw",
    "stem": "BM25 + snowball",
    "lemma": "BM25 + pymorphy3",
}
METRICS = ["recall@1", "recall@5", "recall@20", "mrr@10", "ndcg@10"]
SLICE_SIZE = 5
"""Questions per side in the error slices."""
SLICE_TEXT_CHARS = 120
"""How much of the relevant paragraph an error slice shows. RuBQ paragraphs have no titles."""


class Retriever(Protocol):
    name: str
    indexing_seconds: float

    def search(self, query: str, k: int) -> list[str]:
        """Ids of the k best documents, best first."""
        ...


@dataclass
class Run:
    name: str
    rankings: list[list[str]]
    ms_per_query: float
    indexing_seconds: float


Row = tuple[Run, dict[str, float]]
"""A run and its metrics: one line of the table."""


class Fuse(Protocol):
    def __call__(self, lists: Sequence[Sequence[str]], *, depth: int) -> list[tuple[str, float]]:
        """Fused (id, score) pairs, best first, from the top `depth` of each list."""
        ...


class BM25Retriever:
    def __init__(self, variant: Variant, docs: Sequence[Doc], index_dir: Path = INDEX_DIR) -> None:
        directory = index_dir / f"bm25_{variant}"
        self.name = BM25_NAMES[variant]
        self.indexing_seconds = read_indexing_seconds(directory)
        self._index = BM25Index.load(directory)
        self._ids = [d.id for d in docs]

    def search(self, query: str, k: int) -> list[str]:
        positions, _ = self._index.search(query, k)
        return [self._ids[p] for p in positions]


class DenseRetriever:
    """Searches the saved corpus embeddings; only the question is encoded per search."""

    def __init__(
        self, model: ModelName, docs: Sequence[Doc], encoder: Encoder, index_dir: Path = INDEX_DIR
    ) -> None:
        directory = index_dir / f"dense_{model}"
        self.name = f"dense {model}"
        self.indexing_seconds = read_indexing_seconds(directory)
        self._model = model
        self._encoder = encoder
        self._matrix = load_embeddings(directory)
        self._ids = [d.id for d in docs]

    def search(self, query: str, k: int) -> list[str]:
        positions, _ = search(self._matrix, embed_query(query, self._model, self._encoder), k)
        return [self._ids[p] for p in positions]


def run_retriever(
    retriever: Retriever, queries: Sequence[EvalQuery], depth: int = DEPTH, warmup: int = WARMUP
) -> Run:
    """Search every question; time each search after `warmup` uncounted ones."""
    for q in queries[:warmup]:
        retriever.search(q.text, depth)
    rankings: list[list[str]] = []
    total = 0.0
    for q in queries:
        start = time.perf_counter()
        rankings.append(retriever.search(q.text, depth))
        total += time.perf_counter() - start
    return Run(retriever.name, rankings, 1000 * total / len(queries), retriever.indexing_seconds)


def first_ranks(run: Run, queries: Sequence[EvalQuery]) -> list[int | None]:
    return [first_relevant_rank(r, set(q.relevant_ids)) for r, q in zip(run.rankings, queries)]


def score(run: Run, queries: Sequence[EvalQuery]) -> dict[str, float]:
    ranks = first_ranks(run, queries)
    return {
        "recall@1": recall_at_k(ranks, 1),
        "recall@5": recall_at_k(ranks, 5),
        "recall@20": recall_at_k(ranks, 20),
        "mrr@10": mrr_at_k(ranks, 10),
        "ndcg@10": ndcg_at_k(run.rankings, [set(q.relevant_ids) for q in queries], 10),
    }


def best_by_mrr(rows: Sequence[Row]) -> Run:
    """The run with the highest MRR@10; on a tie, the first one."""
    return max(rows, key=lambda row: row[1]["mrr@10"])[0]


def fuse_runs(runs: Sequence[Run], fuse: Fuse = rrf, depth: int = DEPTH) -> Run:
    """The "hybrid" run: for every question, the runs' rankings fused in the order given.

    The order matters: on an RRF tie, the first run's document wins. A hybrid search runs
    every search one after the other and then fuses, so ms per query is the runs' ms added
    up plus the measured fusion time, and indexing time is the runs' indexing added up.
    """
    rankings: list[list[str]] = []
    total = 0.0
    for per_run in zip(*(run.rankings for run in runs)):
        start = time.perf_counter()
        fused = fuse(per_run, depth=depth)
        total += time.perf_counter() - start
        rankings.append([doc_id for doc_id, _ in fused[:depth]])
    return Run(
        "hybrid",
        rankings,
        sum(run.ms_per_query for run in runs) + 1000 * total / len(rankings),
        sum(run.indexing_seconds for run in runs),
    )


def selection_for(best_bm25: Run, best_dense: Run) -> Selection:
    """The BM25 variant and dense model behind the best runs: what the service will use."""
    variant = next(v for v, name in BM25_NAMES.items() if name == best_bm25.name)
    model = next(m for m in MODELS if f"dense {m}" == best_dense.name)
    return Selection(bm25_variant=variant, dense_model=model)


def reciprocal_rank(rank: int | None) -> float:
    """1 / rank, or 0 when no relevant document is in the top DEPTH."""
    return 0.0 if rank is None else 1 / rank


def biggest_wins(
    winner_ranks: Sequence[int | None], loser_ranks: Sequence[int | None], n: int = SLICE_SIZE
) -> list[int]:
    """Positions of the n questions where `winner` beats `loser` by the largest reciprocal-rank
    difference, largest first. Equal differences keep question order; a draw is no win."""
    diffs = [
        reciprocal_rank(w) - reciprocal_rank(lo)
        for w, lo in zip(winner_ranks, loser_ranks, strict=True)
    ]
    order = sorted(range(len(diffs)), key=lambda i: -diffs[i])  # stable: question order
    return [i for i in order if diffs[i] > 0][:n]


SliceRow = dict[str, Any]


def error_slices(
    bm25: Run, dense: Run, queries: Sequence[EvalQuery], docs: Sequence[Doc], n: int = SLICE_SIZE
) -> dict[str, list[SliceRow]]:
    """The n questions where BM25 beats dense the most by reciprocal rank, and the n where dense
    beats BM25 the most, each with both ranks and the relevant paragraph the winner ranked."""
    text_of = {d.id: d.text for d in docs}
    ranks = {"bm25": first_ranks(bm25, queries), "dense": first_ranks(dense, queries)}

    def row(i: int, winner: Run, winner_ranks: Sequence[int | None]) -> SliceRow:
        rank = winner_ranks[i]
        assert rank is not None  # a win needs a relevant document in the winner's list
        relevant = winner.rankings[i][rank - 1]
        return {
            "id": queries[i].id,
            "question": queries[i].text,
            "bm25_rank": ranks["bm25"][i],
            "dense_rank": ranks["dense"][i],
            "relevant_id": relevant,
            "relevant_start": text_of[relevant][:SLICE_TEXT_CHARS],
        }

    return {
        "bm25_wins": [
            row(i, bm25, ranks["bm25"]) for i in biggest_wins(ranks["bm25"], ranks["dense"], n)
        ],
        "dense_wins": [
            row(i, dense, ranks["dense"]) for i in biggest_wins(ranks["dense"], ranks["bm25"], n)
        ],
    }


def format_slices(slices: dict[str, list[SliceRow]]) -> str:
    titles = {
        "bm25_wins": "BM25 beats dense by the most (reciprocal rank):",
        "dense_wins": "Dense beats BM25 by the most (reciprocal rank):",
    }
    lines: list[str] = []
    for key, title in titles.items():
        lines += [
            title,
            "| Question | BM25 rank | dense rank | Relevant paragraph (start) |",
            "| --- | --- | --- | --- |",
        ]
        for r in slices[key]:
            cells = [
                r["question"],
                *("—" if r[k] is None else str(r[k]) for k in ("bm25_rank", "dense_rank")),
                f"{r['relevant_id']}: {r['relevant_start']}",
            ]
            lines.append(
                "| " + " | ".join(c.replace("|", "/").replace("\n", " ") for c in cells) + " |"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


def format_table(rows: Sequence[Row]) -> str:
    header = ["Approach", *METRICS, "ms/query", "indexing, s"]
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for run, metrics in rows:
        cells = [run.name, *(f"{metrics[m]:.3f}" for m in METRICS)]
        cells += [f"{run.ms_per_query:.1f}", f"{run.indexing_seconds:.1f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def save_run(
    record: dict[str, Any], directory: Path = RESULTS_DIR, now: datetime | None = None
) -> Path:
    """Save the run record as <date-time>.json without overwriting an existing file."""
    directory.mkdir(parents=True, exist_ok=True)
    stamp = (now or datetime.now()).strftime("%Y-%m-%d_%H-%M-%S")
    n = 1
    while True:
        path = directory / (f"{stamp}.json" if n == 1 else f"{stamp}_{n}.json")
        try:
            with path.open("x", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False, indent=2)
            return path
        except FileExistsError:
            n += 1


def main() -> None:
    docs = load_corpus()
    queries = load_queries()
    retrievers: list[Retriever] = [BM25Retriever(v, docs) for v in VARIANTS]
    retrievers += [DenseRetriever(m, docs, SentenceEncoder(m)) for m in MODELS]

    rows: list[Row] = []
    for retriever in retrievers:
        run = run_retriever(retriever, queries)
        rows.append((run, score(run, queries)))
        print(f"done: {run.name}")

    best_bm25, best_dense = best_by_mrr(rows[: len(VARIANTS)]), best_by_mrr(rows[len(VARIANTS) :])
    # Dense first: it is the stronger method, and the first list wins RRF ties.
    sources = [best_dense, best_bm25]
    hybrid = fuse_runs(sources)
    rows.append((hybrid, score(hybrid, queries)))
    print(f"done: hybrid = RRF of {' and '.join(run.name for run in sources)}")

    print()
    print(format_table(rows))
    slices = error_slices(best_bm25, best_dense, queries, docs)
    print(f"\nError slices, {best_bm25.name} vs {best_dense.name}:\n")
    print(format_slices(slices))
    record = {
        "seed": SEED,
        "n_queries": len(queries),
        "n_docs": len(docs),
        "depth": DEPTH,
        "warmup": WARMUP,
        "models": MODELS,
        "max_seq_length": MAX_SEQ_LENGTH,
        "hybrid_of": [run.name for run in sources],
        "error_slices": {"bm25": best_bm25.name, "dense": best_dense.name, **slices},
        "rows": [
            {
                "name": run.name,
                "metrics": metrics,
                "ms_per_query": run.ms_per_query,
                "indexing_seconds": run.indexing_seconds,
                "first_relevant_ranks": dict(
                    zip((q.id for q in queries), first_ranks(run, queries))
                ),
            }
            for run, metrics in rows
        ],
    }
    print(f"\nsaved: {save_run(record)}")
    selection_for(best_bm25, best_dense).save(SELECTION_PATH)
    print(f"saved: {SELECTION_PATH} (what the service uses)")

    # Imported here: evals.thresholds and evals.part_b import save_run from this module.
    from evals.part_b import run as run_part_b
    from evals.thresholds import run as run_thresholds

    print()
    run_thresholds(Settings(selection_path=SELECTION_PATH))
    print()
    run_part_b(Settings(selection_path=SELECTION_PATH))


if __name__ == "__main__":
    main()
