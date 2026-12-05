"""Loading the prepared Part A files (written by data.prepare)."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.paths import PREPARED_DIR


@dataclass(frozen=True)
class Doc:
    id: str
    title: str
    text: str

    @property
    def full_text(self) -> str:
        """What every search method indexes: title and text (the MTEB convention)."""
        return f"{self.title}. {self.text}" if self.title else self.text


@dataclass(frozen=True)
class EvalQuery:
    id: str
    text: str
    relevant_ids: frozenset[str]
    answerable_50: bool = False


def _rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_corpus(path: Path = PREPARED_DIR / "corpus.jsonl") -> list[Doc]:
    return [Doc(str(r["id"]), str(r["title"]), str(r["text"])) for r in _rows(path)]


def load_queries(path: Path = PREPARED_DIR / "eval_queries.jsonl") -> list[EvalQuery]:
    return [
        EvalQuery(
            str(r["id"]),
            str(r["text"]),
            frozenset(r["relevant_ids"]),
            bool(r.get("answerable_50", False)),
        )
        for r in _rows(path)
    ]
