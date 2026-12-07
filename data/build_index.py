"""Build the search indexes from the prepared corpus.

Run: uv run python -m data.build_index                  (needs `docker compose up -d`)
     uv run python -m data.build_index --pgvector-only  (reload only the database tables)
"""

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path

from app.bm25 import VARIANTS, BM25Index
from app.config import Settings
from app.corpus import Doc, load_corpus
from app.dense import (
    MODELS,
    Encoder,
    ModelName,
    SentenceEncoder,
    embed_passages,
    load_embeddings,
    save_embeddings,
)
from app.paths import INDEX_DIR
from app.vectordb import connect, load_table, table_name


def write_build_info(directory: Path, seconds: float) -> None:
    (directory / "build_info.json").write_text(json.dumps({"indexing_seconds": round(seconds, 3)}))


def read_indexing_seconds(directory: Path) -> float:
    return float(json.loads((directory / "build_info.json").read_text())["indexing_seconds"])


def build_bm25(docs: list[Doc], out_dir: Path = INDEX_DIR) -> dict[str, float]:
    """Build and save one BM25 index per tokenization variant; return seconds per variant."""
    texts = [d.full_text for d in docs]
    seconds: dict[str, float] = {}
    for variant in VARIANTS:
        start = time.perf_counter()
        index = BM25Index.build(texts, variant)
        seconds[variant] = time.perf_counter() - start
        directory = out_dir / f"bm25_{variant}"
        directory.mkdir(parents=True, exist_ok=True)
        index.save(directory)
        write_build_info(directory, seconds[variant])
    return seconds


def build_dense(
    docs: list[Doc], model: ModelName, encoder: Encoder, out_dir: Path = INDEX_DIR
) -> float:
    """Encode the corpus once with one model and save it; return the encoding seconds."""
    start = time.perf_counter()
    matrix = embed_passages([d.full_text for d in docs], model, encoder)
    seconds = time.perf_counter() - start
    directory = out_dir / f"dense_{model}"
    save_embeddings(directory, matrix)
    write_build_info(directory, seconds)
    return seconds


def load_pgvector(
    docs: list[Doc], database_url: str, index_dir: Path = INDEX_DIR
) -> dict[ModelName, float]:
    """Replace each model's pgvector table with its saved embeddings; return seconds per model."""
    ids = [d.id for d in docs]
    seconds: dict[ModelName, float] = {}
    with connect(database_url) as conn:
        for model in MODELS:
            start = time.perf_counter()
            load_table(conn, table_name(model), ids, load_embeddings(index_dir / f"dense_{model}"))
            seconds[model] = time.perf_counter() - start
    return seconds


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--pgvector-only",
        action="store_true",
        help="only reload the database tables from the saved embeddings (no re-encoding)",
    )
    args = parser.parse_args(argv)
    docs = load_corpus()
    if not args.pgvector_only:
        for variant, secs in build_bm25(docs).items():
            print(f"BM25 {variant}: {secs:.1f} s")
        for model in MODELS:
            encoder = SentenceEncoder(model)
            secs = build_dense(docs, model, encoder)
            print(f"dense {model} on {encoder.device}: {secs:.1f} s")
    try:
        loaded = load_pgvector(docs, Settings().database_url)
    except RuntimeError as error:
        raise SystemExit(
            f"{error}\nThe other indexes are saved. Once the database is up, load its tables with "
            "`uv run python -m data.build_index --pgvector-only`."
        ) from error
    for model, secs in loaded.items():
        print(f"pgvector {table_name(model)}: {secs:.1f} s")


if __name__ == "__main__":
    main()
