"""pgvector: the table and query design (student) and the database plumbing around it (Claude).

`create_table_sql`, `create_index_sql`, `search_settings` and `search_sql` are STUDENT TASK 5.3:
see docs/tasks/5.3-pgvector-schema.md.

The database runs in Docker (`docker compose up -d`). `data.build_index` loads one table per
model from the saved embeddings, and the service searches the selected model's table.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
import psycopg
from numpy.typing import NDArray
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict

from app.dense import ModelName

Connection = psycopg.Connection[Any]


def table_name(model: ModelName) -> str:
    """The table that holds one model's corpus embeddings, e.g. paragraphs_bge_m3."""
    return "paragraphs_" + model.replace("-", "_")


# --- STUDENT TASK 5.3 -----------------------------------------------------------------------


def create_table_sql(table: str, dim: int) -> str:
    """The CREATE TABLE statement for one model's corpus embeddings.

    Columns, in this order:
    - pos: integer primary key, the paragraph's position in corpus.jsonl and embeddings.npy
    - id: text, the paragraph id
    - embedding: the paragraph's unit-length vector of `dim` numbers. The type is your choice.
    The loader drops any old table first and fills this one with COPY (vectors as text,
    e.g. "[0.1,0.2,...]").
    """
    raise NotImplementedError("task 5.3: see docs/tasks/5.3-pgvector-schema.md")


def create_index_sql(table: str) -> str | None:
    """The CREATE INDEX statement for the embedding column, or None for no index.

    It runs once, after all rows are loaded. Without an index every search compares the query
    with every row (exact). With an approximate index a search may miss rows.
    """
    raise NotImplementedError("task 5.3: see docs/tasks/5.3-pgvector-schema.md")


def search_settings() -> dict[str, str]:
    """PostgreSQL settings (name -> value) set on the service's connection before any search.

    For example, a setting your index needs. Return {} if there are none.
    """
    raise NotImplementedError("task 5.3: see docs/tasks/5.3-pgvector-schema.md")


def search_sql(table: str) -> str:
    """A SELECT that returns (pos, score) for the k rows most similar to the query, best first.

    Parameters: %(query)s is the unit-length query vector, %(k)s the number of rows.
    score is the cosine similarity (1 = same direction), not a distance, so it can be compared
    with the in-memory search. Equal scores keep corpus order: the lower pos comes first.
    """
    raise NotImplementedError("task 5.3: see docs/tasks/5.3-pgvector-schema.md")


# --- Plumbing --------------------------------------------------------------------------------


def describe(url: str) -> str:
    """host:port/dbname of a connection string, without the password."""
    info = conninfo_to_dict(url)
    return f"{info.get('host', 'localhost')}:{info.get('port', 5432)}/{info.get('dbname', '')}"


def connect(url: str) -> Connection:
    """An autocommit connection; RuntimeError naming the database if it can't be reached."""
    try:
        return psycopg.connect(url, autocommit=True, connect_timeout=5)
    except psycopg.OperationalError as error:
        raise RuntimeError(
            f"Cannot reach the vector database at {describe(url)} (DATABASE_URL): {error}\n"
            "Start it with `docker compose up -d`, or set DENSE_BACKEND=numpy to search the "
            "saved embeddings in memory."
        ) from error


def load_table(
    conn: Connection, table: str, ids: Sequence[str], matrix: NDArray[np.floating]
) -> None:
    """Replace `table` with one row per corpus paragraph: (position, id, embedding)."""
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)  # lets psycopg send numpy arrays as vectors
    name = sql.Identifier(table)
    with conn.transaction():
        conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(name))
        conn.execute(create_table_sql(table, matrix.shape[1]))
        copy_rows = sql.SQL("COPY {} (pos, id, embedding) FROM STDIN").format(name)
        with conn.cursor() as cur, cur.copy(copy_rows) as copy:
            for pos, (doc_id, vector) in enumerate(zip(ids, matrix, strict=True)):
                copy.write_row((pos, doc_id, vector))
        index = create_index_sql(table)
        if index is not None:
            conn.execute(index)


class PgVectorIndex:
    """Dense search in one pgvector table, with the same interface as MatrixIndex."""

    def __init__(self, conn: Connection, table: str) -> None:
        self._conn = conn
        self._sql = search_sql(table)

    def search(
        self, query_vec: NDArray[np.floating], k: int
    ) -> tuple[NDArray[np.intp], NDArray[np.floating]]:
        rows =self._conn.execute(self._sql, {"query": query_vec, "k": k}).fetchall()
        positions = np.array([row[0] for row in rows], dtype=np.intp)
        scores = np.array([row[1] for row in rows], dtype=np.float64)
        return positions, scores


def open_index(url: str, table: str) -> PgVectorIndex:
    """Connect for searching `table`; RuntimeError with the fix if the database isn't ready."""
    conn = connect(url)
    load_hint = "Load it with `uv run python -m data.build_index --pgvector-only`."
    try:
        register_vector(conn)
    except psycopg.ProgrammingError as error:  # the extension isn't created yet
        raise RuntimeError(f"{describe(url)} has no pgvector tables yet. {load_hint}") from error
    if conn.execute("SELECT to_regclass(%s)", (table,)).fetchone() == (None,):
        raise RuntimeError(f"Table {table} not found in {describe(url)}. {load_hint}")
    for name, value in search_settings().items():
        conn.execute("SELECT set_config(%s, %s, false)", (name, value))
    return PgVectorIndex(conn, table)
