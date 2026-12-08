"""Checks for the search service (Claude, task 4.1), through HTTP with FastAPI's TestClient.

The search tests swap the loaded resources for a tiny in-memory corpus, a real BM25 index and
a fake encoder (dependency override), so no model or data file is needed. The startup tests
build the same tiny indexes on disk.
"""

import json
import socket
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from numpy.typing import NDArray

from app.bm25 import BM25Index
from app.config import HybridSignal, Selection, Settings, Thresholds
from app.corpus import Doc
from app.dense import MatrixIndex, ModelName, embed_passages, save_embeddings
from app.knn import KnnClassifier, embed_phrases, massive_path, phrase_index_dir
from app.main import (
    Searcher,
    app,
    get_classifier,
    get_searcher,
    get_thresholds,
    load_classifier,
    load_searcher,
)
from app.schemas import Mode
from data.prepare import write_part_b
from tests import test_knn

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


def make_searcher(docs: list[Doc] = DOCS) -> Searcher:
    texts = [d.full_text for d in docs]
    matrix = embed_passages(texts, "e5-small", FakeEncoder())
    bm25 = BM25Index.build(texts, "stem")
    return Searcher(docs, bm25, MatrixIndex(matrix), "e5-small", FakeEncoder())


HYBRID_DOCS = [Doc("z", "", "город"), Doc("x", "", "котик"), Doc("y", "", "кот река")]
"""Hybrid's #1 isn't dense's #1 here. For the query "кот": dense ranks x ("котик" points the
same way, cosine 1), then y, then z. BM25 matches only y ("котик" stems to a different word),
then ranks the zeros in corpus order: y, z, x. RRF: y = 1/62 + 1/61 beats x = 1/61 + 1/63."""


def cosine(a: list[float], b: list[float]) -> float:
    u, v = np.array(a), np.array(b)
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


COSINE_Y = cosine([1.1, 0.1, 0.1], [1.1, 1.1, 0.1])
"""The query "кот" against y, "кот река": about 0.77."""

FOUND_ALL = Thresholds(bm25=0.0, dense=-1.0, hybrid=0.0, hybrid_signal="rrf")
"""Every top-1 score reaches these, so every search is found."""


@pytest.fixture
def serve() -> Iterator[Callable[[Searcher, Thresholds], TestClient]]:
    """A client for the given searcher and thresholds, without loading anything from disk."""

    def make(searcher: Searcher, thresholds: Thresholds) -> TestClient:
        app.dependency_overrides[get_searcher] = lambda: searcher
        app.dependency_overrides[get_thresholds] = lambda: thresholds
        return TestClient(app)  # not entered as a context manager: startup loading is skipped

    yield make
    app.dependency_overrides.clear()


@pytest.fixture
def client(serve: Callable[[Searcher, Thresholds], TestClient]) -> TestClient:
    return serve(make_searcher(), FOUND_ALL)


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
    assert body["found"] is True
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


# --- found: false below the mode's threshold -----------------------------------------------


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_below_the_threshold_nothing_is_found(
    serve: Callable[[Searcher, Thresholds], TestClient], mode: Mode
) -> None:
    # No BM25 score reaches 1e9, no cosine 1.5 and no RRF score 1.5.
    thresholds = Thresholds(bm25=1e9, dense=1.5, hybrid=1.5, hybrid_signal="rrf")
    client = serve(make_searcher(), thresholds)
    body = client.get("/search", params={"q": "кот", "mode": mode}).json()
    assert body["found"] is False
    assert body["results"] == []
    assert body["query"] == "кот"
    assert body["mode"] == mode
    assert 0 <= body["took_ms"] < 1000


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_a_top_score_equal_to_the_threshold_is_found(
    serve: Callable[[Searcher, Thresholds], TestClient], mode: Mode
) -> None:
    searcher = make_searcher()
    top = searcher.search("кот", 1, mode).hits[0][1]
    thresholds = Thresholds(bm25=top, dense=top, hybrid=top, hybrid_signal="rrf")
    body = serve(searcher, thresholds).get("/search", params={"q": "кот", "mode": mode}).json()
    assert body["found"] is True  # refused only when below the threshold
    assert len(body["results"]) == 5


def test_the_other_modes_thresholds_do_not_matter(
    serve: Callable[[Searcher, Thresholds], TestClient],
) -> None:
    thresholds = Thresholds(bm25=0.0, dense=1.5, hybrid=1.5, hybrid_signal="rrf")
    body = serve(make_searcher(), thresholds).get("/search", params={"q": "кот", "mode": "bm25"})
    assert body.json()["found"] is True


def test_hybrid_reports_the_cosine_of_its_own_top_result() -> None:
    results = make_searcher(HYBRID_DOCS).search("кот", 3, "hybrid")
    assert [doc.id for doc, _ in results.hits] == ["y", "x", "z"]
    assert results.top_cosine == pytest.approx(COSINE_Y, abs=1e-6)  # y's, not x's cosine 1
    assert make_searcher(HYBRID_DOCS).search("кот", 3, "dense").top_cosine is None


@pytest.mark.parametrize(
    ("signal", "threshold", "found"),
    [
        ("dense", 0.7, True),  # y's cosine (0.77) reaches 0.7
        ("dense", 0.9, False),  # x's cosine 1 would, but hybrid shows y first
        ("rrf", 0.03, True),  # y's RRF score 1/62 + 1/61 is about 0.0325
        ("rrf", 0.7, False),  # the cosine threshold applied to the RRF score
    ],
)
def test_hybrid_found_uses_the_selected_signal(
    serve: Callable[[Searcher, Thresholds], TestClient],
    signal: HybridSignal,
    threshold: float,
    found: bool,
) -> None:
    thresholds = Thresholds(bm25=0.0, dense=0.0, hybrid=threshold, hybrid_signal=signal)
    client = serve(make_searcher(HYBRID_DOCS), thresholds)
    body = client.get("/search", params={"q": "кот", "mode": "hybrid"}).json()
    assert body["found"] is found
    assert [r["id"] for r in body["results"]] == (["y", "x", "z"] if found else [])


# --- Startup: what the service loads from disk -------------------------------------------


def write_data(
    root: Path,
    model: ModelName = "e5-small",
    thresholds: Thresholds | None = FOUND_ALL,
    knn_k: int | None = 3,
) -> Settings:
    """The tiny corpus, its BM25 "stem" index and its embeddings on disk, the Part B train
    phrases and their embeddings, plus a selection."""
    prepared, index = root / "prepared", root / "index"
    prepared.mkdir()
    with (prepared / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for d in DOCS:
            f.write(json.dumps({"id": d.id, "title": d.title, "text": d.text}) + "\n")
    (index / "bm25_stem").mkdir(parents=True)
    BM25Index.build(TEXTS, "stem").save(index / "bm25_stem")
    save_embeddings(index / f"dense_{model}", embed_passages(TEXTS, model, FakeEncoder()))
    write_part_b({"train": test_knn.PHRASES, "validation": [], "test": []}, prepared)
    phrase_texts = [p.text for p in test_knn.PHRASES]
    save_embeddings(
        phrase_index_dir(model, index),
        embed_phrases(phrase_texts, model, test_knn.FakeEncoder()),
    )
    selection = root / "selection.json"
    Selection(bm25_variant="stem", dense_model=model, thresholds=thresholds, knn_k=knn_k).save(
        selection
    )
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
    hits = searcher.search("кот", 2, "dense").hits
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


def test_service_refuses_to_start_without_thresholds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = write_data(tmp_path, thresholds=None)  # a selection from before slice 6
    monkeypatch.setenv("SELECTION_PATH", str(settings.selection_path))
    monkeypatch.setenv("INDEX_DIR", str(settings.index_dir))
    monkeypatch.setenv("PREPARED_DIR", str(settings.prepared_dir))
    monkeypatch.setenv("DENSE_BACKEND", "numpy")
    # Checked before the model loads: with no thresholds, nothing else is loaded.
    with pytest.raises(RuntimeError, match="no thresholds") as error, TestClient(app):
        pass
    assert "uv run python -m evals.thresholds" in str(error.value)


def test_service_refuses_to_start_without_knn_k(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = write_data(tmp_path, knn_k=None)  # a selection from before slice 7
    monkeypatch.setenv("SELECTION_PATH", str(settings.selection_path))
    monkeypatch.setenv("INDEX_DIR", str(settings.index_dir))
    monkeypatch.setenv("PREPARED_DIR", str(settings.prepared_dir))
    monkeypatch.setenv("DENSE_BACKEND", "numpy")
    # Checked before the model loads, like the thresholds.
    with pytest.raises(RuntimeError, match="no knn_k") as error, TestClient(app):
        pass
    assert "uv run python -m evals.part_b" in str(error.value)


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


# --- GET /similar: the intent of a Part B phrase ----------------------------------------------


@pytest.fixture
def similar() -> Iterator[Callable[[KnnClassifier], TestClient]]:
    """A client whose /similar uses the given classifier, without loading anything from disk."""

    def make(classifier: KnnClassifier) -> TestClient:
        app.dependency_overrides[get_classifier] = lambda: classifier
        return TestClient(app)

    yield make
    app.dependency_overrides.clear()


def test_similar_returns_the_vote_and_exactly_k_neighbours_best_first(
    similar: Callable[[KnnClassifier], TestClient],
) -> None:
    fake = test_knn.FakeVote()  # answers the last neighbour's intent: not the majority
    client = similar(test_knn.make_classifier(k=3, vote_fn=fake))
    response = client.get("/similar", params={"q": test_knn.QUERY})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"query", "intent", "neighbors", "took_ms"}
    assert body["query"] == test_knn.QUERY
    assert body["intent"] == "alarm_query"  # whatever the vote says
    assert [{"text": n["text"], "intent": n["intent"]} for n in body["neighbors"]] == [
        {"text": p.text, "intent": p.intent} for p, _ in test_knn.QUERY_NEIGHBORS
    ]
    scores = [n["score"] for n in body["neighbors"]]
    assert scores == pytest.approx([s for _, s in test_knn.QUERY_NEIGHBORS], abs=1e-6)
    assert fake.calls == [([n["intent"] for n in body["neighbors"]], scores)]
    assert 0 <= body["took_ms"] < 1000


def test_similar_uses_the_tuned_k_and_has_no_k_parameter(
    similar: Callable[[KnnClassifier], TestClient],
) -> None:
    client = similar(test_knn.make_classifier(k=2, vote_fn=test_knn.FakeVote()))
    body = client.get("/similar", params={"q": test_knn.QUERY, "k": 5}).json()
    assert len(body["neighbors"]) == 2


def test_similar_trims_the_query(similar: Callable[[KnnClassifier], TestClient]) -> None:
    client = similar(test_knn.make_classifier(vote_fn=test_knn.FakeVote()))
    padded = client.get("/similar", params={"q": f"  {test_knn.QUERY}\t"}).json()
    plain = client.get("/similar", params={"q": test_knn.QUERY}).json()
    assert padded["query"] == test_knn.QUERY
    assert padded["neighbors"] == plain["neighbors"]


@pytest.mark.parametrize("params", [{}, {"q": ""}, {"q": "   "}], ids=["no q", "empty", "spaces"])
def test_similar_rejects_an_empty_query(
    similar: Callable[[KnnClassifier], TestClient], params: dict[str, str]
) -> None:
    client = similar(test_knn.make_classifier(vote_fn=test_knn.FakeVote()))
    assert client.get("/similar", params=params).status_code == 422


def test_startup_loads_the_selected_models_phrase_embeddings(tmp_path: Path) -> None:
    settings = write_data(tmp_path, model="bge-m3")  # no massive_e5-small directory at all
    encoder = test_knn.FakeEncoder()
    neighbors = load_classifier(settings, 3, encoder).neighbors(test_knn.QUERY)
    assert [p for p, _ in neighbors] == [p for p, _ in test_knn.QUERY_NEIGHBORS]
    expected = [s for _, s in test_knn.QUERY_NEIGHBORS]
    assert [s for _, s in neighbors] == pytest.approx(expected, abs=1e-6)
    assert encoder.seen == [test_knn.QUERY]  # bge-m3: no prefix
    assert massive_path("train", settings.prepared_dir).exists()


@pytest.mark.student
def test_similar_predicts_the_majority_intent(
    similar: Callable[[KnnClassifier], TestClient],
) -> None:
    # The 3 nearest: alarm_set, alarm_set, alarm_query (task 7.3's vote).
    body = similar(test_knn.make_classifier(k=3)).get("/similar", params={"q": test_knn.QUERY})
    assert body.json()["intent"] == "alarm_set"
