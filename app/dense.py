"""Dense (embedding) search: the vector math (student) and the model plumbing around it (Claude).

`format_for_model` is STUDENT TASK 2.3 — see docs/tasks/2.3-prefixes.md.
`normalize` and `search` are STUDENT TASK 2.4 — see docs/tasks/2.4-cosine-search.md.
"""

from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from app.ranking import top_k

ModelName = Literal["e5-small", "bge-m3"]
Role = Literal["query", "passage"]

MODELS: dict[ModelName, str] = {
    "e5-small": "intfloat/multilingual-e5-small",
    "bge-m3": "BAAI/bge-m3",
}
"""Our short name -> Hugging Face model id."""
MAX_SEQ_LENGTH = 512
"""Tokens per text; longer texts are cut. Keeps encoding fast without cutting paragraphs."""


def format_for_model(text: str, role: Role, model: ModelName) -> str:
    """The text as this model expects it for this role.

    e5-small was trained with role prefixes: a paragraph becomes "passage: <text>" and a
    question "query: <text>". bge-m3 was trained without prefixes: the text stays as it is.
    Part B (intent phrases) is a symmetric task, so its callers pass role "query" for both
    the train phrases and the new phrase.
    """
    if model == "bge-m3":
        return text
    else:
        return f"{role}: {text}"


def normalize(matrix: NDArray[np.floating]) -> NDArray[np.float32]:
    """Every row scaled to unit length (L2 norm 1), as float32. The shape stays the same."""
    return (matrix / np.linalg.norm(matrix, axis=1, keepdims=True)).astype(np.float32)


def search(
    matrix: NDArray[np.floating], query_vec: NDArray[np.floating], k: int
) -> tuple[NDArray[np.intp], NDArray[np.floating]]:
    """Corpus positions and cosine scores of the k rows most similar to query_vec, best first.

    The rows of matrix and query_vec are unit length, so cosine similarity is their dot
    product. Equal scores keep corpus order (lower position first). If k is larger than the
    number of rows, every row is returned. Raises ValueError if k < 1.
    """
    scores = matrix @ query_vec

    return top_k(scores, k)

    


class DenseIndex(Protocol):
    """Corpus embeddings that can be searched: in memory (MatrixIndex) or in pgvector."""

    def search(
        self, query_vec: NDArray[np.floating], k: int
    ) -> tuple[NDArray[np.intp], NDArray[np.floating]]:
        """Corpus positions and cosine scores of the k best rows, best first."""
        ...


class MatrixIndex:
    """The saved embeddings in memory, searched with `search` above."""

    def __init__(self, matrix: NDArray[np.floating]) -> None:
        self._matrix = matrix

    def search(
        self, query_vec: NDArray[np.floating], k: int
    ) -> tuple[NDArray[np.intp], NDArray[np.floating]]:
        return search(self._matrix, query_vec, k)


class Encoder(Protocol):
    def encode(self, texts: list[str]) -> NDArray[np.float32]:
        """One raw (not normalized) embedding row per text."""
        ...


class SentenceEncoder:
    """A sentence-transformers model on MPS when available, otherwise CPU."""

    def __init__(self, model: ModelName) -> None:
        from sentence_transformers import SentenceTransformer  # slow import: only when used

        self._model = SentenceTransformer(MODELS[model])  # picks MPS/CPU by itself
        self._model.max_seq_length = MAX_SEQ_LENGTH
        self.device = str(self._model.device)

    def encode(self, texts: list[str]) -> NDArray[np.float32]:
        vectors = self._model.encode(
            texts, convert_to_numpy=True, show_progress_bar=len(texts) > 1000
        )
        return np.asarray(vectors, dtype=np.float32)


def embed_passages(texts: list[str], model: ModelName, encoder: Encoder) -> NDArray[np.float32]:
    """Unit-length embeddings of corpus texts, one row per text."""
    return normalize(encoder.encode([format_for_model(t, "passage", model) for t in texts]))


def embed_query(text: str, model: ModelName, encoder: Encoder) -> NDArray[np.float32]:
    """Unit-length embedding of one question."""
    return normalize(encoder.encode([format_for_model(text, "query", model)]))[0]


def save_embeddings(directory: Path, matrix: NDArray[np.floating]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "embeddings.npy", np.asarray(matrix, dtype=np.float32))


def load_embeddings(directory: Path) -> NDArray[np.float32]:
    return np.load(directory / "embeddings.npy")
