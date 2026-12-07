"""Request parameters and response bodies of the service (the API contract)."""

from typing import Annotated, Literal

from pydantic import BaseModel, StringConstraints

Mode = Literal["bm25", "dense", "hybrid"]

QueryText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
"""A search query: trimmed first, so an empty or whitespace-only query is rejected (422)."""


class Health(BaseModel):
    status: Literal["ok"] = "ok"


class SearchResult(BaseModel):
    id: str
    title: str
    score: float
    """Raw BM25 score, cosine similarity or RRF score, depending on the mode."""
    snippet: str
    """The first 200 characters of the paragraph text."""


class SearchResponse(BaseModel):
    query: str
    mode: Mode
    found: bool
    results: list[SearchResult]
    took_ms: float
