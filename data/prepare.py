"""Download the source datasets and write the experiment's JSONL files.

Run: uv run python -m data.prepare
"""

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.knn import SPLITS, Phrase, Split, massive_path
from app.paths import PREPARED_DIR
from data.sampling import SEED, Sample, build_sample

RUBQ_REPO = "mteb/RuBQRetrieval"
RUBQ_REVISION = "807ad9cf7faa4a35149a8c26d9f4033547aa9a19"
MASSIVE_REPO = "mteb/amazon_massive_intent"
MASSIVE_REVISION = "940fd47a81eaa7f2cc7b129674d945d618ac38c2"
"""MASSIVE ru-RU (Part B). Its `label` field is the intent, e.g. "alarm_set"."""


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


def load_massive() -> dict[Split, list[Phrase]]:
    """Download MASSIVE ru-RU (train, validation, test) from the pinned Hub revision."""
    from datasets import load_dataset

    return {
        split: [
            Phrase(r["text"], r["label"])
            for r in load_dataset(MASSIVE_REPO, "ru", split=split, revision=MASSIVE_REVISION)
        ]
        for split in SPLITS
    }


def write_part_b(
    splits: Mapping[Split, Sequence[Phrase]], out_dir: Path = PREPARED_DIR
) -> dict[Split, int]:
    """Write massive_<split>.jsonl for every split, in dataset order; return the row counts.

    Raises ValueError, before writing anything, if a row has an empty text or intent.
    """
    for split, phrases in splits.items():
        for i, p in enumerate(phrases):
            if not p.text.strip() or not p.intent.strip():
                raise ValueError(f"{split} row {i} has an empty text or intent: {p}")
    for split, phrases in splits.items():
        write_jsonl(
            massive_path(split, out_dir), ({"text": p.text, "intent": p.intent} for p in phrases)
        )
    return {split: len(phrases) for split, phrases in splits.items()}


def main() -> None:
    sample = write_part_a(load_rubq())
    print(
        f"Part A: {len(sample.eval_query_ids)} eval questions, "
        f"{len(sample.unanswerable_ids)} unanswerable, {len(sample.corpus_ids)} paragraphs "
        f"-> {PREPARED_DIR}/"
    )
    sizes = write_part_b(load_massive())
    print(
        "Part B: "
        + ", ".join(f"{n} {split}" for split, n in sizes.items())
        + f" phrases -> {PREPARED_DIR}/"
    )


if __name__ == "__main__":
    main()
