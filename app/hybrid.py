"""Hybrid search: fusing several ranked lists into one with Reciprocal Rank Fusion.

`rrf` is STUDENT TASK 3.2 — see docs/tasks/3.2-rrf.md.
"""

from collections.abc import Sequence


def rrf(
    lists: Sequence[Sequence[str]], k_const: int = 60, depth: int = 100
) -> list[tuple[str, float]]:
    """Every document from the top `depth` of each list, with its RRF score, best first.

    A document's score is the sum of 1 / (k_const + rank) over the lists it appears in,
    with ranks starting at 1. A list it is missing from (or has it below `depth`) adds 0.
    Equal scores keep first-seen order: going through the lists in the order given, each
    from rank 1 down, the document seen first comes first. Raises ValueError if depth < 1.
    """
    if depth < 1:
        raise ValueError("depth can't be lower than 1")

    scores: dict[str, float] = {}
    for ids in lists:
        
        m = enumerate(ids[:depth], start = 1)
        for (place, doc) in m:
            scores[doc] = scores.get(doc, 0) + (1 / (k_const + place))
    
    return sorted(scores.items(), key = lambda doc: doc[1], reverse = True)






    