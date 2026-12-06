"""Build the search indexes from the prepared corpus.

Run: uv run python -m data.build_index
"""

import json
import time
from pathlib import Path

from app.bm25 import VARIANTS, BM25Index
from app.corpus import Doc, load_corpus
from app.dense import MODELS, Encoder, ModelName, SentenceEncoder, embed_passages, save_embeddings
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


def main() -> None:
    docs = load_corpus()
    for variant, secs in build_bm25(docs).items():
        print(f"BM25 {variant}: {secs:.1f} s")
    for model in MODELS:
        encoder = SentenceEncoder(model)
        secs = build_dense(docs, model, encoder)
        print(f"dense {model} on {encoder.device}: {secs:.1f} s")


if __name__ == "__main__":
    main()
