"""Checks for the dense plumbing (Claude): corpus embeddings saved as .npy and searched.

The end-to-end test goes through the student's functions in app/dense.py, so it is marked
`student`: it fails with NotImplementedError until tasks 2.3 and 2.4 are done.
"""

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from app.corpus import Doc
from app.dense import load_embeddings, save_embeddings
from data.build_index import build_dense, write_build_info
from evals.run_eval import DenseRetriever

KEYWORDS = ["кот", "река", "город"]


class FakeEncoder:
    """One axis per keyword: a text about a cat points along the "кот" axis."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def encode(self, texts: list[str]) -> NDArray[np.float32]:
        self.seen.extend(texts)
        return np.array([[t.count(w) + 0.1 for w in KEYWORDS] for t in texts], dtype=np.float32)


DOCS = [
    Doc("d1", "", "кот спит"),
    Doc("d2", "", "река течёт через город"),
    Doc("d3", "Волга", "река"),
]


def test_retriever_loads_saved_embeddings_without_encoding(tmp_path: Path) -> None:
    directory = tmp_path / "dense_e5-small"
    save_embeddings(directory, np.eye(3, dtype=np.float32))
    write_build_info(directory, 12.5)
    encoder = FakeEncoder()
    retriever = DenseRetriever("e5-small", DOCS, encoder, tmp_path)
    assert encoder.seen == []
    assert retriever.name == "dense e5-small"
    assert retriever.indexing_seconds == 12.5


def test_saved_embeddings_round_trip_as_float32(tmp_path: Path) -> None:
    matrix = np.array([[0.6, 0.8], [1.0, 0.0]], dtype=np.float64)
    save_embeddings(tmp_path / "dense_bge-m3", matrix)
    loaded = load_embeddings(tmp_path / "dense_bge-m3")
    assert loaded.dtype == np.float32
    np.testing.assert_allclose(loaded, matrix)


@pytest.mark.student
def test_built_index_encodes_passages_once_and_finds_the_matching_paragraph(
    tmp_path: Path,
) -> None:
    build_encoder = FakeEncoder()
    seconds = build_dense(DOCS, "e5-small", build_encoder, tmp_path)
    assert build_encoder.seen == [
        "passage: кот спит",
        "passage: река течёт через город",
        "passage: Волга. река",
    ]
    matrix = load_embeddings(tmp_path / "dense_e5-small")
    np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1.0, rtol=1e-6)

    query_encoder = FakeEncoder()
    retriever = DenseRetriever("e5-small", DOCS, query_encoder, tmp_path)
    assert retriever.indexing_seconds == pytest.approx(seconds, abs=1e-3)
    assert retriever.search("кот", 2)[0] == "d1"
    assert len(retriever.search("кот", 2)) == 2
    assert query_encoder.seen == ["query: кот", "query: кот"]
