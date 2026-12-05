"""Retrieval and classification metrics, written by hand (no metric library).

STUDENT TASK 1.6 — see docs/tasks/1.6-metrics.md.

Ranks are 1-based: the first result has rank 1.
"""

from collections.abc import Sequence


def first_relevant_rank(ranked_ids: Sequence[str], relevant_ids: set[str]) -> int | None:
    """Rank (1-based) of the first relevant id in ranked_ids, or None if none is relevant."""
    raise NotImplementedError("Student task 1.6: see docs/tasks/1.6-metrics.md")


def recall_at_k(first_ranks: Sequence[int | None], k: int) -> float:
    """Share of queries with a relevant document in the top k (hit rate).

    first_ranks holds, per query, the rank of its first relevant document, or None if no
    relevant document was retrieved. Raises ValueError if first_ranks is empty or k < 1.
    """
    raise NotImplementedError("Student task 1.6: see docs/tasks/1.6-metrics.md")


def mrr_at_k(first_ranks: Sequence[int | None], k: int = 10) -> float:
    """Mean of 1/rank of the first relevant document, counting 0 when it isn't in the top k.

    Raises ValueError if first_ranks is empty or k < 1.
    """
    raise NotImplementedError("Student task 1.6: see docs/tasks/1.6-metrics.md")


def ndcg_at_k(
    rankings: Sequence[Sequence[str]], relevant: Sequence[set[str]], k: int = 10
) -> float:
    """Mean nDCG@k with binary relevance.

    rankings[i] is the ranked id list for query i, relevant[i] its relevant ids.
    DCG@k = sum over positions i=1..k of rel_i / log2(i + 1).
    IDCG@k = DCG of an ideal ranking with min(len(relevant[i]), k) relevant ids first.
    Raises ValueError if there are no queries, the two sequences differ in length,
    a query has no relevant ids, or k < 1.
    """
    raise NotImplementedError("Student task 1.6: see docs/tasks/1.6-metrics.md")


def accuracy(predicted: Sequence[str], true: Sequence[str]) -> float:
    """Share of positions where predicted equals true.

    Raises ValueError if the sequences are empty or differ in length.
    """
    raise NotImplementedError("Student task 1.6: see docs/tasks/1.6-metrics.md")
