"""Check that pgvector returns the same top 20 as the in-memory numpy search, for both models.

Run: uv run python -m evals.check_parity
(needs `docker compose up -d` and the tables from `uv run python -m data.build_index`)

`first_mismatch` is STUDENT TASK 5.4: see docs/tasks/5.4-parity.md.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from app.config import Settings
from app.corpus import EvalQuery, load_corpus, load_queries
from app.dense import (
    MODELS,
    DenseIndex,
    MatrixIndex,
    ModelName,
    SentenceEncoder,
    format_for_model,
    load_embeddings,
    normalize,
)
from app.paths import INDEX_DIR
from app.vectordb import open_index, table_name

TOP = 20
TOLERANCE = 1e-4

Hit = tuple[str, float]
"""(paragraph id, cosine score)"""


@dataclass(frozen=True)
class Mismatch:
    """The first place where the two backends disagree."""

    question: int
    """The question's position in the list, from 0."""
    rank: int
    """The rank within that question's results, from 1."""
    expected: Hit | None
    """numpy's (id, score) at that rank, or None if numpy's list has no result there."""
    actual: Hit | None
    """pgvector's (id, score) at that rank, or None if pgvector's list has no result there."""


# --- STUDENT TASK 5.4 -----------------------------------------------------------------------


def first_mismatch(
    expected: Sequence[Sequence[Hit]],
    actual: Sequence[Sequence[Hit]],
    tol: float = TOLERANCE,
) -> Mismatch | None:
    """The first place where pgvector's results (actual) differ from numpy's (expected).

    expected[i] and actual[i] are question i's results, best first. Questions are checked in
    order, and within a question ranks from 1 down. At a rank the two agree when both lists
    have a result there, the scores differ by at most tol, and the ids are equal or the rank
    is half of a tied swap (see tied_swap). If one list is shorter, they disagree at its first
    missing rank (its side of the Mismatch is None). Returns None when every question agrees
    at every rank. Raises ValueError if the two don't have the same number of questions.
    """
    if len(expected) != len(actual):
        raise ValueError(f"expected has {len(expected)} questions, actual has {len(actual)}")

    for i, (numpy_hits, pg_hits) in enumerate(zip(expected, actual)):
        longest = max(len(numpy_hits), len(pg_hits))

        for j in range(longest):
            numpy_hit = numpy_hits[j] if j < len(numpy_hits) else None
            pg_hit = pg_hits[j] if j < len(pg_hits) else None

            if numpy_hit is None or pg_hit is None or abs(numpy_hit[1] - pg_hit[1]) > tol:
                return Mismatch(question=i, rank=j + 1, expected=numpy_hit, actual=pg_hit)
            if numpy_hit[0] != pg_hit[0] and not (
                tied_swap(numpy_hits, pg_hits, j - 1, tol) or tied_swap(numpy_hits, pg_hits, j, tol)
            ):
                return Mismatch(question=i, rank=j + 1, expected=numpy_hit, actual=pg_hit)

    return None


def tied_swap(numpy_hits: Sequence[Hit], pg_hits: Sequence[Hit], s: int, tol: float) -> bool:
    """Whether positions s and s+1 hold the same two ids the other way round, tied in numpy.

    Two paragraphs closer than the float32 rounding noise between the backends can come back
    in either order, so a swap of two neighbours whose numpy scores are within tol is allowed.
    """
    if s < 0 or s + 1 >= min(len(numpy_hits), len(pg_hits)):
        return False
    return (
        numpy_hits[s][0] == pg_hits[s + 1][0]
        and numpy_hits[s + 1][0] == pg_hits[s][0]
        and abs(numpy_hits[s][1] - numpy_hits[s + 1][1]) <= tol
    )


# --- Plumbing --------------------------------------------------------------------------------


def top_hits(
    index: DenseIndex, ids: Sequence[str], query_vecs: NDArray[np.floating], k: int = TOP
) -> list[list[Hit]]:
    """Every question's top k from one backend as (id, score), best first."""
    hits: list[list[Hit]] = []
    for query_vec in query_vecs:
        positions, scores = index.search(query_vec, k)
        hits.append([(ids[p], s) for p, s in zip(positions.tolist(), scores.tolist())])
    return hits


def describe_mismatch(mismatch: Mismatch, queries: Sequence[EvalQuery]) -> str:
    question = queries[mismatch.question]
    return (
        f"question {mismatch.question} ({question.id}: {question.text!r}), "
        f"rank {mismatch.rank}: numpy {mismatch.expected}, pgvector {mismatch.actual}"
    )


def check_model(
    model: ModelName,
    ids: Sequence[str],
    queries: Sequence[EvalQuery],
    database_url: str,
    index_dir: Path = INDEX_DIR,
) -> Mismatch | None:
    """Encode the questions once, search both backends with the same vectors, compare."""
    texts = [format_for_model(q.text, "query", model) for q in queries]
    query_vecs = normalize(SentenceEncoder(model).encode(texts))
    numpy_hits = top_hits(MatrixIndex(load_embeddings(index_dir / f"dense_{model}")), ids, query_vecs)
    pgvector_hits = top_hits(open_index(database_url, table_name(model)), ids, query_vecs)
    return first_mismatch(numpy_hits, pgvector_hits)


def main() -> None:
    ids = [d.id for d in load_corpus()]
    queries = load_queries()
    database_url = Settings().database_url
    failed = False
    for model in MODELS:
        mismatch = check_model(model, ids, queries, database_url)
        if mismatch is None:
            print(
                f"{model}: OK, the top {TOP} of all {len(queries)} questions match "
                f"(same ids, same order except tied neighbours, scores within {TOLERANCE})"
            )
        else:
            failed = True
            print(f"{model}: MISMATCH at {describe_mismatch(mismatch, queries)}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
