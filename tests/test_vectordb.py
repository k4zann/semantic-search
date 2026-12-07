"""Checks for the pgvector backend (app/vectordb.py) against the real database.

Every test here is marked `db`: it needs `docker compose up -d` and is skipped when PostgreSQL
can't be reached. The tests work in a separate database, semantic_search_test, created on first
use, so the service's tables are never touched.

The `student` tests go through the table and query of task 5.3, so they fail with
NotImplementedError until it's done: see docs/tasks/5.3-pgvector-schema.md.
"""

from pathlib import Path

import numpy as np
import psycopg
import pytest
from numpy.typing import NDArray
from psycopg import sql
from psycopg.conninfo import make_conninfo

from app.config import Settings
from app.dense import (
    MODELS,
    MatrixIndex,
    embed_passages,
    load_embeddings,
    normalize,
    save_embeddings,
)
from app.main import load_searcher
from app.vectordb import PgVectorIndex, describe, load_table, open_index, table_name
from data.build_index import load_pgvector
from tests.test_api import DOCS, TEXTS, FakeEncoder, write_data

pytestmark = pytest.mark.db

TEST_DB = "semantic_search_test"


@pytest.fixture(scope="module")
def db_url() -> str:
    """The test database's connection string; skips the test if PostgreSQL isn't running."""
    url = Settings().database_url
    try:
        conn = psycopg.connect(url, autocommit=True, connect_timeout=2)
    except psycopg.OperationalError:
        pytest.skip(f"no database at {describe(url)}: start it with `docker compose up -d`")
    with conn:
        exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (TEST_DB,))
        if exists.fetchone() is None:
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(TEST_DB)))
    test_url = make_conninfo(url, dbname=TEST_DB)
    with psycopg.connect(test_url, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    return test_url


def test_searching_a_table_that_was_never_loaded_says_how_to_load_it(db_url: str) -> None:
    with pytest.raises(RuntimeError, match="paragraphs_never_loaded not found") as error:
        open_index(db_url, "paragraphs_never_loaded")
    assert "uv run python -m data.build_index --pgvector-only" in str(error.value)


# --- Task 5.3: the table and the query ------------------------------------------------------

rng = np.random.default_rng(42)
MATRIX = normalize(rng.normal(size=(50, 8)))
"""50 made-up unit-length paragraph vectors of 8 numbers."""
QUERIES = normalize(rng.normal(size=(10, 8)))


def load(db_url: str, table: str, matrix: NDArray[np.floating]) -> PgVectorIndex:
    """Load the rows as data.build_index does, then open the table as the service does."""
    with psycopg.connect(db_url, autocommit=True) as conn:
        load_table(conn, table, [f"p{i}" for i in range(len(matrix))], matrix)
    return open_index(db_url, table)


def assert_same_as_numpy(
    pg: PgVectorIndex, matrix: NDArray[np.floating], queries: NDArray[np.floating], k: int
) -> None:
    exact = MatrixIndex(matrix)
    for i, query in enumerate(queries):
        positions, scores = pg.search(query, k)
        want_positions, want_scores = exact.search(query, k)
        assert positions.tolist() == want_positions.tolist(), f"query {i}: different rows"
        assert scores == pytest.approx(want_scores, abs=1e-4), f"query {i}: different scores"


@pytest.mark.student
def test_every_paragraph_is_stored_once_in_corpus_order(db_url: str) -> None:
    load(db_url, "test_small", MATRIX)
    with psycopg.connect(db_url) as conn:
        rows = conn.execute("SELECT pos, id FROM test_small ORDER BY pos").fetchall()
    assert rows == [(i, f"p{i}") for i in range(len(MATRIX))]


@pytest.mark.student
def test_search_returns_the_same_top_k_as_numpy(db_url: str) -> None:
    assert_same_as_numpy(load(db_url, "test_small", MATRIX), MATRIX, QUERIES, k=10)


@pytest.mark.student
def test_score_is_cosine_similarity_not_distance(db_url: str) -> None:
    pg = load(db_url, "test_small", MATRIX)
    positions, scores = pg.search(MATRIX[3], 1)  # the same direction as row 3
    assert positions.tolist() == [3]
    assert scores[0] == pytest.approx(1.0, abs=1e-4)
    positions, scores = pg.search(-MATRIX[3], len(MATRIX))  # the opposite direction
    assert positions[-1] == 3
    assert scores[-1] == pytest.approx(-1.0, abs=1e-4)


@pytest.mark.student
def test_k_limits_the_number_of_results(db_url: str) -> None:
    pg = load(db_url, "test_small", MATRIX)
    assert len(pg.search(QUERIES[0], 1)[0]) == 1
    assert len(pg.search(QUERIES[0], 1000)[0]) == len(MATRIX)


@pytest.mark.student
def test_equal_scores_keep_corpus_order(db_url: str) -> None:
    tied = MATRIX.copy()
    tied[::2] = MATRIX[0]  # rows 0, 2, 4, ... 48 are the same vector: 25 rows tie for first
    positions, _ = load(db_url, "test_ties", tied).search(MATRIX[0], 20)
    assert positions.tolist() == list(range(0, 40, 2))


@pytest.mark.student
def test_a_bigger_table_still_matches_numpy_exactly(db_url: str) -> None:
    # Enough rows and dimensions that an approximate index can miss neighbours.
    big = np.random.default_rng(7)
    matrix = normalize(big.normal(size=(3000, 64)))
    queries = normalize(big.normal(size=(30, 64)))
    assert_same_as_numpy(load(db_url, "test_big", matrix), matrix, queries, k=20)


@pytest.mark.student
def test_build_index_loads_one_table_per_model(db_url: str, tmp_path: Path) -> None:
    for model in MODELS:
        save_embeddings(tmp_path / f"dense_{model}", embed_passages(TEXTS, model, FakeEncoder()))
    load_pgvector(DOCS, db_url, tmp_path)
    with psycopg.connect(db_url) as conn:
        for model in MODELS:
            count = sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(table_name(model)))
            assert conn.execute(count).fetchone() == (len(DOCS),)


@pytest.mark.student
def test_service_finds_through_pgvector_what_numpy_finds(db_url: str, tmp_path: Path) -> None:
    settings = write_data(tmp_path)  # the tiny API corpus, numpy backend
    numpy_searcher = load_searcher(settings, lambda model: FakeEncoder())
    npy = settings.index_dir / "dense_e5-small"
    with psycopg.connect(db_url, autocommit=True) as conn:
        load_table(conn, table_name("e5-small"), [d.id for d in DOCS], load_embeddings(npy))
    (npy / "embeddings.npy").unlink()  # the pgvector backend must not need it
    pg_settings = settings.model_copy(update={"dense_backend": "pgvector", "database_url": db_url})
    pg_searcher = load_searcher(pg_settings, lambda model: FakeEncoder())
    for mode in ("dense", "hybrid"):
        want = numpy_searcher.search("кот", 5, mode).hits
        got = pg_searcher.search("кот", 5, mode).hits
        assert [doc.id for doc, _ in got] == [doc.id for doc, _ in want], mode
        assert [s for _, s in got] == pytest.approx([s for _, s in want], abs=1e-4), mode
