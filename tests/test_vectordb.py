"""Checks for the pgvector backend (app/vectordb.py) against the real database.

Every test here is marked `db`: it needs `docker compose up -d` and is skipped when PostgreSQL
can't be reached. The tests work in a separate database, semantic_search_test, created on first
use, so the service's tables are never touched.
"""

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from app.config import Settings
from app.vectordb import describe, open_index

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
