"""Retrieval and classification metrics, written by hand (no metric library).

STUDENT TASK 1.6 — see docs/tasks/1.6-metrics.md.

Ranks are 1-based: the first result has rank 1.
"""

import math
from collections.abc import Sequence


def first_relevant_rank(ranked_ids: Sequence[str], relevant_ids: set[str]) -> int | None:
    """Rank (1-based) of the first relevant id in ranked_ids, or None if none is relevant."""
    for i, id in enumerate(ranked_ids):
        if id in relevant_ids:
            return i + 1
    return None


def recall_at_k(first_ranks: Sequence[int | None], k: int) -> float:
    """Share of queries with a relevant document in the top k (hit rate).

    first_ranks holds, per query, the rank of its first relevant document, or None if no
    relevant document was retrieved. Raises ValueError if first_ranks is empty or k < 1.
    """
    if len(first_ranks) == 0 or k < 1:
        raise ValueError("it can't be empty")

    hits = 0
    for rank in first_ranks:
        if rank is not None and rank <= k:
            hits += 1
    return hits / len(first_ranks)



def mrr_at_k(first_ranks: Sequence[int | None], k: int = 10) -> float:
    """Mean of 1/rank of the first relevant document, counting 0 when it isn't in the top k.

    Raises ValueError if first_ranks is empty or k < 1.
    """
    if len(first_ranks) == 0 or k < 1:
        raise ValueError("it can't be empty")
    
    total = 0.0
    for rank in first_ranks:
        if rank is not None and rank <= k:
            total += 1 / rank
    return total / len(first_ranks)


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
    if len(rankings) == 0 or len(rankings) != len(relevant) or k < 1:
        raise ValueError("rankings and relevant must be non-empty, equal length, and k >= 1")

    total = 0.0
    for ranked_ids, relevant_ids in zip(rankings, relevant, strict=True):
        if len(relevant_ids) == 0:
            raise ValueError("every query needs at least one relevant id")
        dcg = 0.0
        for position, doc_id in enumerate(ranked_ids[:k], start=1):
            if doc_id in relevant_ids:
                dcg += 1.0 / math.log2(position + 1)
        ideal_hits = min(len(relevant_ids), k)
        idcg = sum(1.0 / math.log2(position + 1) for position in range(1, ideal_hits + 1))
        total += dcg / idcg
    return total / len(rankings)


def accuracy(predicted: Sequence[str], true: Sequence[str]) -> float:
    """Share of positions where predicted equals true.

    Raises ValueError if the sequences are empty or differ in length.
    """
    length1, length2 = len(predicted), len(true)
    if length1 != length2 or length1 == 0 or length2 == 0:
        raise ValueError("sequences are empty or differ in length")
    
    matches = 0
    for pred, gold in zip(predicted, true):
        if pred == gold:
            matches += 1
    return matches / length1
