import json
from pathlib import Path

import pytest

from app.knn import Phrase, Split, load_phrases
from data.prepare import (
    Paragraph,
    Question,
    RubqData,
    build_relevant,
    write_part_a,
    write_part_b,
)
from data.sampling import Sample


def _data() -> RubqData:
    paragraphs = [Paragraph(str(i), f"T{i}", f"текст {i}") for i in range(6)]
    questions = [Question(f"q{i}", f"вопрос {i}?") for i in range(4)]
    relevant = {"q0": {"1"}, "q1": {"2", "0"}, "q2": {"4"}, "q3": {"5"}}
    return RubqData(paragraphs, questions, relevant)


def _fake_sampler(*_args: object, **_kwargs: object) -> Sample:
    # Deliberately out of dataset order: the files must still follow dataset order.
    return Sample(
        eval_query_ids=["q1", "q0"],
        answerable_ids=["q1"],
        unanswerable_ids=["q2"],
        corpus_ids=["3", "2", "1", "0"],
    )


def _read(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_build_relevant_keeps_positive_scores_of_existing_paragraphs() -> None:
    qrels = [("q0", "1", 1), ("q0", "2", 0), ("q1", "missing", 1), ("q1", "3", 2)]
    assert build_relevant(qrels, {"1", "2", "3"}) == {"q0": {"1"}, "q1": {"3"}}


def test_write_part_a_writes_files_in_dataset_order(tmp_path: Path) -> None:
    write_part_a(_data(), tmp_path, sampler=_fake_sampler)

    corpus = _read(tmp_path / "corpus.jsonl")
    assert [r["id"] for r in corpus] == ["0", "1", "2", "3"]
    assert corpus[0] == {"id": "0", "title": "T0", "text": "текст 0"}

    eval_rows = _read(tmp_path / "eval_queries.jsonl")
    assert eval_rows == [
        {"id": "q0", "text": "вопрос 0?", "relevant_ids": ["1"], "answerable_50": False},
        {"id": "q1", "text": "вопрос 1?", "relevant_ids": ["0", "2"], "answerable_50": True},
    ]
    assert _read(tmp_path / "unanswerable.jsonl") == [
        {"id": "q2", "text": "вопрос 2?", "relevant_ids": ["4"]}
    ]


def test_write_part_a_is_byte_identical_on_rerun(tmp_path: Path) -> None:
    write_part_a(_data(), tmp_path / "a", sampler=_fake_sampler)
    write_part_a(_data(), tmp_path / "b", sampler=_fake_sampler)
    for name in ["corpus.jsonl", "eval_queries.jsonl", "unanswerable.jsonl"]:
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_write_part_a_keeps_cyrillic_readable(tmp_path: Path) -> None:
    write_part_a(_data(), tmp_path, sampler=_fake_sampler)
    assert "текст" in (tmp_path / "corpus.jsonl").read_text(encoding="utf-8")


# --- Part B: MASSIVE ru-RU ---------------------------------------------------------------

MASSIVE: dict[Split, list[Phrase]] = {
    "train": [
        Phrase("разбуди меня в девять утра", "alarm_set"),
        Phrase("включи свет", "iot_hue_lighton"),
        Phrase("поставь будильник", "alarm_set"),
    ],
    "validation": [Phrase("выключи свет пожалуйста", "iot_hue_lightoff")],
    "test": [Phrase("тише", "audio_volume_mute"), Phrase("какая погода", "weather_query")],
}


def test_write_part_b_writes_every_split_in_dataset_order(tmp_path: Path) -> None:
    sizes = write_part_b(MASSIVE, tmp_path)
    assert sizes == {"train": 3, "validation": 1, "test": 2}
    assert _read(tmp_path / "massive_train.jsonl") == [
        {"text": "разбуди меня в девять утра", "intent": "alarm_set"},
        {"text": "включи свет", "intent": "iot_hue_lighton"},
        {"text": "поставь будильник", "intent": "alarm_set"},
    ]
    for split, phrases in MASSIVE.items():
        assert load_phrases(tmp_path / f"massive_{split}.jsonl") == phrases


def test_write_part_b_is_byte_identical_on_rerun_and_keeps_cyrillic_readable(
    tmp_path: Path,
) -> None:
    write_part_b(MASSIVE, tmp_path / "a")
    write_part_b(MASSIVE, tmp_path / "b")
    for split in MASSIVE:
        name = f"massive_{split}.jsonl"
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    assert "будильник" in (tmp_path / "a" / "massive_train.jsonl").read_text(encoding="utf-8")


@pytest.mark.parametrize("bad", [Phrase("  ", "alarm_set"), Phrase("тише", "")])
def test_write_part_b_rejects_an_empty_text_or_intent_before_writing(
    tmp_path: Path, bad: Phrase
) -> None:
    with pytest.raises(ValueError, match="test row 1"):
        write_part_b({**MASSIVE, "test": [MASSIVE["test"][0], bad]}, tmp_path)
    assert list(tmp_path.iterdir()) == []
