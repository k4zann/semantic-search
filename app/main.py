"""The search service: GET /health and GET /search over the corpus in three modes.

Run: uv run uvicorn app.main:app   (needs data/selection.json with its thresholds, from
evals.run_eval, and, with the default DENSE_BACKEND=pgvector, the database from
`docker compose up -d`)
Docs: http://127.0.0.1:8000/docs
"""

import time
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import Depends, FastAPI, Query, Request
from numpy.typing import NDArray

from app.bm25 import BM25Index
from app.config import Selection, Settings, Thresholds
from app.corpus import Doc, load_corpus
from app.dense import (
    DenseIndex,
    Encoder,
    MatrixIndex,
    ModelName,
    SentenceEncoder,
    embed_query,
    load_embeddings,
)
from app.hybrid import rrf
from app.schemas import Health, Mode, QueryText, SearchResponse, SearchResult
from app.vectordb import open_index, table_name

HYBRID_DEPTH = 100
"""Hybrid mode fuses the top 100 of each list, as the eval does."""
SNIPPET_CHARS = 200

Hit = tuple[Doc, float]


@dataclass(frozen=True)
class Results:
    hits: list[Hit]
    """The k best documents and their scores (BM25, cosine or RRF), best first."""
    top_cosine: float | None = None
    """Hybrid mode only: the dense cosine of hits[0], hybrid's other possible "found" signal."""


class Searcher:
    """The corpus, the BM25 index and the dense index (in memory or pgvector), loaded once."""

    def __init__(
        self,
        docs: Sequence[Doc],
        bm25: BM25Index,
        dense: DenseIndex,
        model: ModelName,
        encoder: Encoder,
    ) -> None:
        self._docs = docs
        self._bm25 = bm25
        self._dense = dense
        self._model = model
        self._encoder = encoder

    def search(self, query: str, k: int, mode: Mode) -> Results:
        """The k best documents and their scores (BM25, cosine or RRF), best first."""
        if mode == "bm25":
            return Results(self._hits(*self._bm25.search(query, k)))
        query_vec = embed_query(query, self._model, self._encoder)
        if mode == "dense":
            return Results(self._hits(*self._dense.search(query_vec, k)))
        dense, cosines = self._dense.search(query_vec, HYBRID_DEPTH)
        lexical, _ = self._bm25.search(query, HYBRID_DEPTH)
        # Corpus positions serve as RRF's ids. Dense goes first, so it wins RRF ties
        # (decision 2026-12-07, the same order as the eval's hybrid row).
        fused = rrf([[str(p) for p in dense], [str(p) for p in lexical]], depth=HYBRID_DEPTH)
        # RRF's #1 is always in the dense top 100: a paragraph only BM25 found scores at most
        # 1/61, dense's #1 scores at least that, and dense wins ties (decision 2026-12-08).
        cosine_of = dict(zip(dense.tolist(), cosines.tolist()))
        hits = [(self._docs[int(p)], score) for p, score in fused[:k]]
        return Results(hits, top_cosine=cosine_of[int(fused[0][0])])

    def _hits(self, positions: NDArray[np.intp], scores: NDArray[np.floating]) -> list[Hit]:
        return [(self._docs[p], s) for p, s in zip(positions.tolist(), scores.tolist())]


def is_found(results: Results, mode: Mode, thresholds: Thresholds) -> bool:
    """Whether the mode's signal for the top result reaches the mode's threshold.

    Only a signal below the threshold is refused; one equal to it is found.
    """
    if mode == "hybrid" and thresholds.hybrid_signal == "dense":
        assert results.top_cosine is not None  # always set in hybrid mode
        signal = results.top_cosine
    else:
        signal = results.hits[0][1]
    return signal >= thresholds.for_mode(mode)


def load_thresholds(selection_path: Path) -> Thresholds:
    thresholds = Selection.load(selection_path).thresholds
    if thresholds is None:
        raise RuntimeError(
            f"{selection_path} has no thresholds. Run `uv run python -m evals.thresholds` "
            "first: it picks the 'nothing found' threshold of every search mode."
        )
    return thresholds


def load_searcher(
    settings: Settings, make_encoder: Callable[[ModelName], Encoder] = SentenceEncoder
) -> Searcher:
    """Load what the selection file names, only the chosen model, and warm it up."""
    selection = Selection.load(settings.selection_path)
    model = selection.dense_model
    dense: DenseIndex = (
        open_index(settings.database_url, table_name(model))
        if settings.dense_backend == "pgvector"
        else MatrixIndex(load_embeddings(settings.index_dir / f"dense_{model}"))
    )
    searcher = Searcher(
        load_corpus(settings.prepared_dir / "corpus.jsonl"),
        BM25Index.load(settings.index_dir / f"bm25_{selection.bm25_variant}"),
        dense,
        model,
        make_encoder(model),
    )
    searcher.search("разогрев", 1, "hybrid")  # a model's first query is slow; not a user's
    return searcher


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = Settings()
    app.state.thresholds = load_thresholds(settings.selection_path)  # before the slow loading
    app.state.searcher = load_searcher(settings)
    yield


app = FastAPI(title="Semantic search", lifespan=lifespan)


def get_searcher(request: Request) -> Searcher:
    searcher: Searcher = request.app.state.searcher
    return searcher


def get_thresholds(request: Request) -> Thresholds:
    thresholds: Thresholds = request.app.state.thresholds
    return thresholds


@app.get("/health")
def health() -> Health:
    return Health()


@app.get("/search")
def search_corpus(
    q: Annotated[QueryText, Query(description="The question; trimmed, must not be empty")],
    searcher: Annotated[Searcher, Depends(get_searcher)],
    thresholds: Annotated[Thresholds, Depends(get_thresholds)],
    k: Annotated[int, Query(ge=1, le=50, description="How many results")] = 5,
    mode: Annotated[Mode, Query(description="Search method")] = "hybrid",
) -> SearchResponse:
    start = time.perf_counter()
    outcome = searcher.search(q, k, mode)
    found = is_found(outcome, mode, thresholds)
    results = [
        SearchResult(id=doc.id, title=doc.title, score=score, snippet=doc.text[:SNIPPET_CHARS])
        for doc, score in outcome.hits
    ]
    return SearchResponse(
        query=q,
        mode=mode,
        found=found,
        results=results if found else [],
        took_ms=round(1000 * (time.perf_counter() - start), 2),
    )
