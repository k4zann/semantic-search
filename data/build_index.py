"""Build the search indexes from the prepared corpus.

Run: uv run python -m data.build_index
"""

import json
import time
from pathlib import Path

from app.bm25 import VARIANTS, BM25Index
from app.corpus import Doc, load_corpus
from app.paths import INDEX_DIR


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


def main() -> None:
    docs = load_corpus()
    for variant, secs in build_bm25(docs).items():
        print(f"BM25 {variant}: {secs:.1f} s")


if __name__ == "__main__":
    main()
