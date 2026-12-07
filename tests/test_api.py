"""Checks for the search service (Claude, task 4.1), through HTTP with FastAPI's TestClient.

The search tests swap the loaded resources for a tiny in-memory corpus, a real BM25 index and
a fake encoder (dependency override), so no model or data file is needed. The startup tests
build the same tiny indexes on disk.
"""

import json
import socket
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from numpy.typing import NDArray

from app.bm25 import BM25Index
from app.config import Selection, Settings
from app.corpus import Doc
from app.dense import MatrixIndex, ModelName, embed_passages, save_embeddings
from app.main import Searcher, app, get_searcher, load_searcher

KEYWORDS = ["кот", "река", "город"]


class FakeEncoder:
    """One axis per keyword: a text about a cat points along the "кот" axis."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def encode(self, texts: list[str]) -> NDArray[np.float32]:
        self.seen.extend(texts)
        return np.array([[t.count(w) + 0.1 for w in KEYWORDS] for t in texts], dtype=np.float32)


LONG_TEXT = "Нил — самая длинная река в Африке. " * 8

DOCS = [
    # "кот" once in a long paragraph: the same direction as the query "кот" (cosine 1), but a
    # low BM25 score. "b" is the opposite. So dense ranks a > b and BM25 ranks b > a.
    Doc("a", "Кошки", "кот живёт в доме вместе с людьми и любит спать на тёплом подоконнике"),
    Doc("b", "", "кот кот кот"),
    Doc("c", "Волга", "река течёт через город"),
    Doc("d", "Москва", "большой город на холмах"),
    Doc("e", "Нил", LONG_TEXT),
    Doc("f", "Погода", "сегодня солнечно и тепло"),
    Doc("g", "Сад", "яблоки и груши растут в саду"),
]
TEXTS = [d.full_text for d in DOCS]


def make_searcher() -> Searcher:
    matrix = embed_passages(TEXTS, "e5-small", FakeEncoder())
    bm25 = BM25Index.build(TEXTS, "stem")
    return Searcher(DOCS, bm25, MatrixIndex(matrix), "e5-small", FakeEncoder())


@pytest.fixture
def client() -> Iterator[TestClient]:
    searcher = make_searcher()
    app.dependency_overrides[get_searcher] = lambda: searcher
    yield TestClient(app)  # not entered as a context manager: startup loading is skipped
    app.dependency_overrides.clear()


def test_health_returns_ok(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_search_defaults_to_hybrid_and_five_results(client: TestClient) -> None:
    response = client.get("/search", params={"q": "Где припарковать авто"})
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "hybrid"
    assert len(body["results"]) == 5


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"q": ""},
        {"q": "   "},
        {"q": "кот", "k": 0},
        {"q": "кот", "k": 51},
        {"q": "кот", "k": "five"},
        {"q": "кот", "mode": "fuzzy"},
    ],
    ids=["no q", "empty q", "spaces q", "k=0", "k=51", "k not a number", "mode=fuzzy"],
)
def test_invalid_input_is_422(client: TestClient, params: dict[str, str | int]) -> None:
    assert client.get("/search", params=params).status_code == 422


def test_k_limits_are_inclusive(client: TestClient) -> None:
    assert len(client.get("/search", params={"q": "кот", "k": 1}).json()["results"]) == 1
    assert len(client.get("/search", params={"q": "кот", "k": 50}).json()["results"]) == len(DOCS)


def test_query_is_trimmed(client: TestClient) -> None:
    padded = client.get("/search", params={"q": "  кот \t"}).json()
    plain = client.get("/search", params={"q": "кот"}).json()
    assert padded["query"] == "кот"
    assert padded["results"] == plain["results"]


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_response_shape_and_order_in_every_mode(client: TestClient, mode: str) -> None:
    body = client.get("/search", params={"q": "кот", "k": 3, "mode": mode}).json()
    assert set(body) == {"query", "mode", "found", "results", "took_ms"}
    assert body["query"] == "кот"
    assert body["mode"] == mode
    assert body["found"] is True  # until the thresholds of slice 6
    assert 0 <= body["took_ms"] < 1000
    results = body["results"]
    assert len(results) == 3
    assert all(set(r) == {"id", "title", "score", "snippet"} for r in results)
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_bm25_mode_returns_raw_bm25_scores(client: TestClient) -> None:
    results = client.get("/search", params={"q": "кот", "k": 3, "mode": "bm25"}).json()["results"]
    positions, scores = BM25Index.build(TEXTS, "stem").search("кот", 3)
    assert [r["id"] for r in results] == [DOCS[p].id for p in positions]
    assert [r["score"] for r in results] == pytest.approx(scores.tolist())
    assert results[0]["id"] == "b"


def test_dense_mode_returns_cosine_scores(client: TestClient) -> None:
    results = client.get("/search", params={"q": "кот", "k": 2, "mode": "dense"}).json()["results"]
    assert [r["id"] for r in results] == ["a", "b"]
    # "a" and the query "кот" are both (1.1, 0.1, 0.1): cosine 1. "b" is (3.1, 0.1, 0.1).
    query, b = np.array([1.1, 0.1, 0.1]), np.array([3.1, 0.1, 0.1])
    cosine_b = query @ b / (np.linalg.norm(query) * np.linalg.norm(b))
    assert [r["score"] for r in results] == pytest.approx([1.0, cosine_b], abs=1e-6)


def test_hybrid_mode_returns_rrf_scores_and_gives_ties_to_dense(client: TestClient) -> None:
    results = client.get("/search", params={"q": "кот", "k": 2}).json()["results"]
    # Dense ranks a, b and BM25 ranks b, a: both score 1/61 + 1/62, and the dense list
    # goes first into RRF, so its top document wins the tie (decision 2026-12-07).
    assert [r["id"] for r in results] == ["a", "b"]
    assert [r["score"] for r in results] == pytest.approx([1 / 61 + 1 / 62] * 2)


def test_result_has_title_and_200_character_snippet(client: TestClient) -> None:
    results = client.get("/search", params={"q": "Нил", "k": 50, "mode": "bm25"}).json()["results"]
    nile = next(r for r in results if r["id"] == "e")
    assert nile["title"] == "Нил"
    assert nile["snippet"] == LONG_TEXT[:200]
    short = next(r for r in results if r["id"] == "b")
    assert short["snippet"] == "кот кот кот"


# --- Startup: what the service loads from disk -------------------------------------------


def write_data(root: Path, model: ModelName = "e5-small") -> Settings:
    """The tiny corpus, its BM25 "stem" index and its embeddings on disk, plus a selection."""
    prepared, index = root / "prepared", root / "index"
    prepared.mkdir()
    with (prepared / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for d in DOCS:
            f.write(json.dumps({"id": d.id, "title": d.title, "text": d.text}) + "\n")
    (index / "bm25_stem").mkdir(parents=True)
    BM25Index.build(TEXTS, "stem").save(index / "bm25_stem")
    save_embeddings(index / f"dense_{model}", embed_passages(TEXTS, model, FakeEncoder()))
    selection = root / "selection.json"
    Selection(bm25_variant="stem", dense_model=model).save(selection)
    return Settings(
        selection_path=selection, index_dir=index, prepared_dir=prepared, dense_backend="numpy"
    )


def test_startup_loads_only_the_selected_model_and_warms_it_up(tmp_path: Path) -> None:
    settings = write_data(tmp_path)
    made: list[tuple[str, FakeEncoder]] = []

    def make_encoder(model: ModelName) -> FakeEncoder:
        made.append((model, FakeEncoder()))
        return made[-1][1]

    searcher = load_searcher(settings, make_encoder)
    assert [model for model, _ in made] == ["e5-small"]
    assert len(made[0][1].seen) == 1  # one warm-up query, before any request
    hits = searcher.search("кот", 2, "dense")
    assert [doc.id for doc, _ in hits] == ["a", "b"]


def test_service_refuses_to_start_without_the_selection_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SELECTION_PATH", str(tmp_path / "selection.json"))
    monkeypatch.setenv("DENSE_BACKEND", "numpy")
    # Entering the client runs the startup (lifespan).
    with pytest.raises(RuntimeError, match="selection.json") as error, TestClient(app):
        pass
    assert "uv run python -m evals.run_eval" in str(error.value)


def test_dense_backend_defaults_to_pgvector(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DENSE_BACKEND", raising=False)
    assert Settings(_env_file=None).dense_backend == "pgvector"


def closed_port() -> int:
    """A local port nothing listens on: connecting to it is refused at once."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_service_refuses_to_start_when_the_database_is_unreachable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = write_data(tmp_path)
    port = closed_port()
    monkeypatch.setenv("SELECTION_PATH", str(settings.selection_path))
    monkeypatch.setenv("INDEX_DIR", str(settings.index_dir))
    monkeypatch.setenv("PREPARED_DIR", str(settings.prepared_dir))
    monkeypatch.setenv("DENSE_BACKEND", "pgvector")
    url = f"postgresql://search:s3cret@127.0.0.1:{port}/semantic_search"
    monkeypatch.setenv("DATABASE_URL", url)
    with (
        pytest.raises(RuntimeError, match=f"127.0.0.1:{port}/semantic_search") as error,
        TestClient(app),
    ):
        pass
    message = str(error.value)
    assert "docker compose up -d" in message
    assert "s3cret" not in message  # the password never reaches logs
