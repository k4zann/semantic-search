"""Download the source datasets and write the experiment's JSONL files.

Run: uv run python -m data.prepare
"""

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.paths import PREPARED_DIR
from data.sampling import SEED, Sample, build_sample

RUBQ_REPO = "mteb/RuBQRetrieval"
RUBQ_REVISION = "807ad9cf7faa4a35149a8c26d9f4033547aa9a19"


@dataclass(frozen=True)
class Paragraph:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Question:
    id: str
    text: str


@dataclass(frozen=True)
class RubqData:
    paragraphs: list[Paragraph]
    questions: list[Question]
    relevant: dict[str, set[str]]
    """question id -> ids of relevant paragraphs (qrels score > 0, paragraph exists)."""


Sampler = Callable[..., Sample]


def build_relevant(
    qrels: Iterable[tuple[str, str, int]], paragraph_ids: set[str]
) -> dict[str, set[str]]:
    """Turn qrels rows (question id, paragraph id, score) into question -> relevant ids.

    Only rows with score > 0 whose paragraph exists in the corpus count.
    """
    relevant: dict[str, set[str]] = {}
    for query_id, corpus_id, score in qrels:
        if score > 0 and corpus_id in paragraph_ids:
            relevant.setdefault(query_id, set()).add(corpus_id)
    return relevant


def load_rubq() -> RubqData:
    """Download RuBQ (corpus, queries, qrels) from the pinned Hub revision."""
    from datasets import load_dataset

    def split(config: str) -> Any:
        return load_dataset(RUBQ_REPO, config, split="test", revision=RUBQ_REVISION)

    paragraphs = [Paragraph(r["_id"], r["title"], r["text"]) for r in split("corpus")]
    questions = [Question(r["_id"], r["text"]) for r in split("queries")]
    qrels = [(r["query-id"], r["corpus-id"], r["score"]) for r in split("qrels")]
    relevant = build_relevant(qrels, {p.id for p in paragraphs})
    return RubqData(paragraphs, questions, relevant)


def write_jsonl(path: Path, rows: Iterable[dict[str, object]]) -> None:
    """Write rows as UTF-8 JSONL with a stable layout (byte-identical for equal input)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_part_a(
    data: RubqData, out_dir: Path = PREPARED_DIR, sampler: Sampler = build_sample
) -> Sample:
    """Sample Part A and write corpus.jsonl, eval_queries.jsonl and unanswerable.jsonl.

    Rows keep the dataset's original order, so the files don't depend on the order
    the sampler returns ids in.
    """
    sample = sampler(
        [q.id for q in data.questions],
        data.relevant,
        [p.id for p in data.paragraphs],
        seed=SEED,
    )
    corpus = set(sample.corpus_ids)
    eval_ids = set(sample.eval_query_ids)
    answerable = set(sample.answerable_ids)
    unanswerable = set(sample.unanswerable_ids)

    write_jsonl(
        out_dir / "corpus.jsonl",
        ({"id": p.id, "title": p.title, "text": p.text} for p in data.paragraphs if p.id in corpus),
    )
    write_jsonl(
        out_dir / "eval_queries.jsonl",
        (
            {
                "id": q.id,
                "text": q.text,
                "relevant_ids": sorted(data.relevant[q.id]),
                "answerable_50": q.id in answerable,
            }
            for q in data.questions
            if q.id in eval_ids
        ),
    )
    write_jsonl(
        out_dir / "unanswerable.jsonl",
        (
            {"id": q.id, "text": q.text, "relevant_ids": sorted(data.relevant[q.id])}
            for q in data.questions
            if q.id in unanswerable
        ),
    )
    return sample


def main() -> None:
    sample = write_part_a(load_rubq())
    print(
        f"Part A: {len(sample.eval_query_ids)} eval questions, "
        f"{len(sample.unanswerable_ids)} unanswerable, {len(sample.corpus_ids)} paragraphs "
        f"-> {PREPARED_DIR}/"
    )


if __name__ == "__main__":
    main()
