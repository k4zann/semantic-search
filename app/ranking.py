"""Turning a score per document into a ranked top-k. Shared by BM25 and dense search.

STUDENT TASK 1.7 (part 2) — see docs/tasks/1.7-tokenize-bm25.md.
"""

import numpy as np
from numpy.typing import NDArray


def top_k(scores: NDArray[np.floating], k: int) -> tuple[NDArray[np.intp], NDArray[np.floating]]:
    """Positions and scores of the k highest scores, best first.

    Equal scores keep corpus order: the lower position comes first. If k is larger than
    the number of documents, every document is returned. Raises ValueError if k < 1.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    k = min(k, len(scores))
    order = np.argsort(-scores, kind="stable")[:k]
    return order, scores[order]
