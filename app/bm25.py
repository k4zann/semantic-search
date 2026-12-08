"""Lexical search: text normalization (student) and the BM25 index around it (Claude).

`tokenize` is STUDENT TASK 1.7 (part 1) — see docs/tasks/1.7-tokenize-bm25.md.
"""

import json
import re
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import pymorphy3
import snowballstemmer
from numpy.typing import NDArray

from app.ranking import top_k

if TYPE_CHECKING:
    import bm25s

Variant = Literal["raw", "stem", "lemma"]
VARIANTS: tuple[Variant, ...] = ("raw", "stem", "lemma")

# Letters and digits, including Cyrillic. \w also matches "_", which is not part of a word here.
_WORDS = re.compile(r"[^\W_]+")
# Wikipedia marks stress with U+0301 COMBINING ACUTE ACCENT ("Ри́хтер"). It is not a letter, so
# without removing it first the word would split in two.
_STRESS = "\u0301"
_STEMMER = snowballstemmer.stemmer("russian")
_MORPH = pymorphy3.MorphAnalyzer()


@cache
def _lemma(word: str) -> str:
    """Dictionary form of one word. Cached because pymorphy3 is slow and words repeat."""
    return _MORPH.parse(word)[0].normal_form


def tokenize(text: str, variant: Variant) -> list[str]:
    """Normalize text into tokens.

    All variants: lowercase, drop stress marks, treat every punctuation character as a
    separator, split into words (letters and digits). Then:
      - "raw":   keep the words as they are
      - "stem":  replace each word by its Russian Snowball stem   (реке -> рек)
      - "lemma": replace each word by its pymorphy3 normal form   (реке -> река)
    Queries and documents must go through the same variant.
    """
    words = _WORDS.findall(text.lower().replace(_STRESS, ""))
    if variant == "raw":
        return words
    if variant == "stem":
        return [_STEMMER.stemWord(word) for word in words]
    if variant == "lemma":
        return [_lemma(word) for word in words]
    raise ValueError(f"unknown variant: {variant}")


class BM25Index:
    """A `bm25s` index over pre-tokenized documents, searched with `tokenize` + `top_k`."""

    def __init__(self, variant: Variant, retriever: "bm25s.BM25", n_docs: int) -> None:
        self.variant = variant
        self._retriever = retriever
        self.n_docs = n_docs

    @classmethod
    def build(cls, texts: list[str], variant: Variant) -> "BM25Index":
        import bm25s

        retriever = bm25s.BM25()
        retriever.index([tokenize(t, variant) for t in texts], show_progress=False)
        return cls(variant, retriever, len(texts))

    def scores(self, query: str) -> NDArray[np.floating]:
        """BM25 score of every document, in corpus order."""
        tokens = tokenize(query, self.variant)
        if not tokens:  # bm25s fails on an empty token list
            return np.zeros(self.n_docs, dtype=np.float32)
        return np.asarray(self._retriever.get_scores(tokens))

    def search(self, query: str, k: int) -> tuple[NDArray[np.intp], NDArray[np.floating]]:
        """Corpus positions and scores of the k best documents."""
        return top_k(self.scores(query), k)

    def save(self, directory: Path) -> None:
        self._retriever.save(str(directory), show_progress=False)
        (directory / "meta.json").write_text(
            json.dumps({"variant": self.variant, "n_docs": self.n_docs})
        )

    @classmethod
    def load(cls, directory: Path) -> "BM25Index":
        import bm25s

        meta = json.loads((directory / "meta.json").read_text())
        retriever = bm25s.BM25.load(str(directory), show_progress=False)
        return cls(meta["variant"], retriever, meta["n_docs"])
