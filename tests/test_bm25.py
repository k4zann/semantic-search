"""Checks for student task 1.7 (app/bm25.py tokenize, app/ranking.py top_k).

See docs/tasks/1.7-tokenize-bm25.md.
"""

import numpy as np
import pytest

from app.bm25 import VARIANTS, tokenize
from app.ranking import top_k

pytestmark = pytest.mark.student


@pytest.mark.parametrize("variant", VARIANTS)
def test_case_and_punctuation_do_not_matter(variant) -> None:  # type: ignore[no-untyped-def]
    assert tokenize("Багдад.", variant) == tokenize("багдад", variant)
    assert len(tokenize("Багдад.", variant)) == 1


def test_raw_splits_on_punctuation_and_keeps_numbers() -> None:
    assert tokenize("Санкт-Петербург, основан в 1703 г.!", "raw") == [
        "санкт",
        "петербург",
        "основан",
        "в",
        "1703",
        "г",
    ]


@pytest.mark.parametrize("variant", VARIANTS)
def test_empty_and_punctuation_only_give_no_tokens(variant) -> None:  # type: ignore[no-untyped-def]
    assert tokenize("", variant) == []
    assert tokenize(" ... — !? ", variant) == []


@pytest.mark.parametrize("variant", VARIANTS)
def test_stress_mark_does_not_split_a_word(variant) -> None:  # type: ignore[no-untyped-def]
    # Wikipedia marks stress with U+0301 COMBINING ACUTE ACCENT: "Ри́хтер" = "Ри" + U+0301 + "хтер".
    assert tokenize("Ри́хтер", variant) == tokenize("Рихтер", variant)
    assert len(tokenize("Ри́хтер", variant)) == 1


def test_raw_keeps_word_forms_apart() -> None:
    assert tokenize("реке", "raw") != tokenize("река", "raw")


@pytest.mark.parametrize("variant", ["stem", "lemma"])
def test_word_forms_merge(variant) -> None:  # type: ignore[no-untyped-def]
    assert tokenize("реке", variant) == tokenize("река", variant) == tokenize("рекой", variant)


def test_stem_and_lemma_outputs() -> None:
    assert tokenize("На какой реке", "stem") == ["на", "как", "рек"]
    assert tokenize("На какой реке", "lemma") == ["на", "какой", "река"]


def test_top_k_orders_by_score_then_position() -> None:
    positions, scores = top_k(np.array([0.5, 0.9, 0.9, 0.1]), 3)
    assert positions.tolist() == [1, 2, 0]
    assert scores.tolist() == pytest.approx([0.9, 0.9, 0.5])


def test_top_k_all_ties_keep_corpus_order() -> None:
    positions, _ = top_k(np.zeros(5), 3)
    assert positions.tolist() == [0, 1, 2]


def test_top_k_larger_than_corpus_returns_everything() -> None:
    positions, _ = top_k(np.array([0.2, 0.7]), 10)
    assert positions.tolist() == [1, 0]


def test_top_k_rejects_k_below_one() -> None:
    with pytest.raises(ValueError):
        top_k(np.array([1.0]), 0)


DOCS = [
    "Москва стоит на реке Москве",
    "Багдад расположен на реке Тигр",
    "Река Волга впадает в Каспийское море",
]


def test_index_rare_word_wins() -> None:
    from app.bm25 import BM25Index

    positions, scores = BM25Index.build(DOCS, "raw").search("на какой реке Багдад", 3)
    assert positions[0] == 1
    assert scores[0] > scores[1]


@pytest.mark.parametrize("query", ["Хоккей", "...", ""])
def test_index_query_without_known_words_returns_k_zero_scores(query) -> None:  # type: ignore[no-untyped-def]
    from app.bm25 import BM25Index

    positions, scores = BM25Index.build(DOCS, "lemma").search(query, 2)
    assert positions.tolist() == [0, 1]
    assert scores.tolist() == [0.0, 0.0]


def test_index_save_and_load_give_the_same_scores(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from app.bm25 import BM25Index

    index = BM25Index.build(DOCS, "stem")
    index.save(tmp_path)
    loaded = BM25Index.load(tmp_path)
    assert loaded.scores("реки").tolist() == pytest.approx(index.scores("реки").tolist())
