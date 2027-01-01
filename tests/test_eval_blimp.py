"""Unit tests for the minimal-pair PLL evaluation harness."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from pangloss_transformer.eval import (
    MinimalPair,
    SentenceScorer,
    evaluate_minimal_pairs,
    load_minimal_pairs,
)


class _DictScorer:
    """Deterministic fake scorer implementing SentenceScorer."""

    def __init__(self, scores: dict[str, tuple[float, int]]) -> None:
        self._scores = scores
        self.calls: list[str] = []

    def score_sentence(self, text: str) -> tuple[float, int]:
        self.calls.append(text)
        return self._scores[text]


def test_eval_blimp_import_does_not_require_torch() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.modules['torch'] = None; "
                "import pangloss_transformer.eval.blimp; "
                "assert sys.modules['torch'] is None"
            ),
        ],
        check=True,
    )


def test_load_minimal_pairs_jsonl_and_tsv(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "pairs.jsonl"
    jsonl_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "sentence_good": "The cat sleeps.",
                        "sentence_bad": "The cat sleep.",
                        "phenomenon": "agr",
                        "language": "eng",
                        "pair_id": "p1",
                    }
                ),
                "",
                json.dumps(
                    {
                        "sentence_good": "Dogs run fast.",
                        "sentence_bad": "Dogs runs fast.",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    loaded_jsonl = load_minimal_pairs(jsonl_path)
    assert loaded_jsonl == [
        MinimalPair("The cat sleeps.", "The cat sleep.", "agr", "eng", "p1"),
        MinimalPair("Dogs run fast.", "Dogs runs fast.", None, None, None),
    ]

    tsv_path = tmp_path / "custom.tsv"
    tsv_path.write_text(
        "id\tgood\tbad\tcat\tlang\n"
        "1\tThe bird sings.\tThe bird sing.\tsubj_verb\teng\n"
        "2\tBirds sing.\tBirds sings.\tsubj_verb\teng\n",
        encoding="utf-8",
    )
    loaded_tsv = load_minimal_pairs(
        tsv_path,
        good_col="good",
        bad_col="bad",
        phenomenon_col="cat",
        language_col="lang",
        id_col="id",
    )
    assert loaded_tsv == [
        MinimalPair("The bird sings.", "The bird sing.", "subj_verb", "eng", "1"),
        MinimalPair("Birds sing.", "Birds sings.", "subj_verb", "eng", "2"),
    ]


def test_load_minimal_pairs_tsv_preserves_literal_leading_quotes(tmp_path: Path) -> None:
    tsv_path = tmp_path / "quotes.tsv"
    tsv_path.write_text(
        "sentence_good\tsentence_bad\tphenomenon\n"
        '"The cat sleeps.\tThe cat sleep.\tagr\n'
        'Dogs "run" fast.\tDogs "runs" fast.\tagr\n',
        encoding="utf-8",
    )
    loaded = load_minimal_pairs(tsv_path)
    assert loaded == [
        MinimalPair('"The cat sleeps.', "The cat sleep.", "agr", None, None),
        MinimalPair('Dogs "run" fast.', 'Dogs "runs" fast.', "agr", None, None),
    ]


def test_load_minimal_pairs_validation(tmp_path: Path) -> None:
    unknown_ext = tmp_path / "pairs.txt"
    unknown_ext.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        load_minimal_pairs(unknown_ext)

    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text('{"sentence_good": "ok"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_minimal_pairs(bad_jsonl)

    bad_tsv = tmp_path / "bad.tsv"
    bad_tsv.write_text("a\tb\n1\t2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_minimal_pairs(bad_tsv)

    empty_sentence = tmp_path / "empty.jsonl"
    empty_sentence.write_text(
        '{"sentence_good": "  ", "sentence_bad": "bad"}\n', encoding="utf-8"
    )
    with pytest.raises(ValueError):
        load_minimal_pairs(empty_sentence)


def test_evaluate_minimal_pairs_raw_vs_word_normalized_and_ties() -> None:
    pairs = [
        # Good wins on both raw (-6 > -8) and word-normalized (-2.0 > -2.67).
        MinimalPair("g1", "b1", phenomenon="agr", language="eng"),
        # Good loses raw (-10 < -8) due to extra word, but WINS normalized (-2.0 > -2.67).
        MinimalPair("g2", "b2", phenomenon="case", language="tur"),
        # Exact tie on raw (-4 == -4) and normalized (-2.0 == -2.0).
        MinimalPair("g3", "b3", phenomenon="agr", language="tur"),
        # Good sentence reused to exercise caching.
        MinimalPair("g1", "b4", phenomenon="case", language="eng"),
    ]
    scorer = _DictScorer(
        {
            "g1": (-6.0, 3),
            "b1": (-8.0, 3),
            "g2": (-10.0, 5),
            "b2": (-8.0, 3),
            "g3": (-4.0, 2),
            "b3": (-4.0, 2),
            "b4": (-9.0, 3),
        }
    )
    assert isinstance(scorer, SentenceScorer)

    half = evaluate_minimal_pairs(pairs, scorer, tie_policy="half", cache_scores=True)
    # g1 was only scored once despite appearing in two pairs.
    assert scorer.calls.count("g1") == 1
    assert half.overall.n_pairs == 4
    assert half.overall.raw_n_correct == 2
    assert half.overall.raw_n_ties == 1
    assert math.isclose(half.overall.raw_accuracy, 2.5 / 4.0)
    assert half.overall.norm_n_correct == 3
    assert half.overall.norm_n_ties == 1
    assert math.isclose(half.overall.norm_accuracy, 3.5 / 4.0)

    # Check phenomenon and language breakdowns.
    assert sorted(half.by_phenomenon) == ["agr", "case"]
    assert math.isclose(half.by_phenomenon["agr"].raw_accuracy, 1.5 / 2.0)
    assert math.isclose(half.by_phenomenon["case"].raw_accuracy, 1.0 / 2.0)
    assert math.isclose(half.by_phenomenon["case"].norm_accuracy, 1.0)
    assert sorted(half.by_language) == ["eng", "tur"]
    assert math.isclose(half.by_language["eng"].raw_accuracy, 1.0)
    assert math.isclose(half.by_language["tur"].norm_accuracy, 1.5 / 2.0)

    # Strict tie policy counts ties as 0.0.
    strict = evaluate_minimal_pairs(pairs, scorer, tie_policy="strict", cache_scores=False)
    assert strict.overall.raw_n_ties == 1
    assert math.isclose(strict.overall.raw_accuracy, 2.0 / 4.0)
    assert math.isclose(strict.overall.norm_accuracy, 3.0 / 4.0)
    assert strict.to_dict()["tie_policy"] == "strict"


def test_evaluate_minimal_pairs_validation() -> None:
    scorer = _DictScorer({"a": (-1.0, 1), "b": (-2.0, 1)})
    with pytest.raises(ValueError):
        evaluate_minimal_pairs([], scorer)
    with pytest.raises(ValueError):
        evaluate_minimal_pairs([MinimalPair("a", "b")], scorer, tie_policy="bad")  # type: ignore[arg-type]

    bad_word_count = _DictScorer({"a": (-1.0, 0), "b": (-2.0, 1)})
    with pytest.raises(ValueError):
        evaluate_minimal_pairs([MinimalPair("a", "b")], bad_word_count)

    bad_nan = _DictScorer({"a": (float("nan"), 1), "b": (-2.0, 1)})
    with pytest.raises(ValueError):
        evaluate_minimal_pairs([MinimalPair("a", "b")], bad_nan)
