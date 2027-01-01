"""Pure-Python tests for corpus quality filtering, dedup, and decontamination."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from pangloss_transformer.corpus import (
    BENCHMARK_SOURCES,
    Decontaminator,
    alpha_char_ratio,
    filter_and_decontaminate,
    filter_sources,
    hash_normalized_sentence,
    normalize_for_match,
    passes_quality,
    tokenize_words,
)


def test_module_does_not_import_torch() -> None:
    assert "pangloss_transformer.corpus.decontaminate" in sys.modules
    # Confirm importing the module alone does not require torch.
    mod = sys.modules["pangloss_transformer.corpus.decontaminate"]
    assert not hasattr(mod, "torch")


def test_normalization_and_quality_thresholds() -> None:
    assert normalize_for_match("  Hello\t\tWORLD!  ") == "hello world!"
    assert tokenize_words("Hello, world! foo_bar 123.") == ["hello", "world", "foo", "bar", "123"]
    assert hash_normalized_sentence("Hello   World") == hash_normalized_sentence("hello world")

    # Word count bounds: 4 <= words <= 120.
    assert not passes_quality("too short now")
    assert passes_quality("this sentence is fine")
    assert passes_quality(" ".join(["word"] * 4))
    assert passes_quality(" ".join(["word"] * 120))
    assert not passes_quality(" ".join(["word"] * 121))

    # Alpha character ratio >= 0.60 over non-whitespace characters.
    assert alpha_char_ratio("   ") == 0.0
    assert alpha_char_ratio("ab12") == pytest.approx(0.5)
    assert not passes_quality("ab12 cd34 ef56 gh78")
    assert passes_quality("abc1 def2 ghi3 jkl4")
    # Unicode letters (e.g. accented Latin / Turkish) count as alpha.
    assert passes_quality("öğrenci bugün okula hızlıca gitti")


def test_quality_validation_errors() -> None:
    with pytest.raises(ValueError, match="word-count bounds"):
        passes_quality("one two three four", min_words=5, max_words=4)
    with pytest.raises(ValueError, match="min_alpha_ratio"):
        passes_quality("one two three four", min_alpha_ratio=1.5)


def test_exact_and_ngram_decontamination() -> None:
    benchmarks = {
        "multiblimp-1.0": ["The tall students who read books walk quickly home."],
        "turblimp": ["Bu kedi bahçede uzun süre uyudu ve sonra koştu."],
        "flores200-dev": [
            "Scientists discovered a remarkable new species living deep under the ocean surface."
        ],
        "flores200-devtest": [
            "Local communities gathered early in the morning to celebrate the harvest festival."
        ],
        "pangloss-heldout": ["Held out reference sentence for final morphology evaluation."],
    }
    assert set(benchmarks.keys()) == set(BENCHMARK_SOURCES)
    dec = Decontaminator.from_benchmarks(benchmarks)
    assert dec.ngram_sizes == (8, 10)
    st = dec.stats()
    assert st["exact_count"] == 5
    assert st["ngram_counts"]["8"] > 0
    assert st["ngram_counts"]["10"] > 0
    assert st["source_counts"]["multiblimp-1.0"] == 1

    # Exact match (ignoring case, whitespace, and NFC differences).
    assert dec.check("  the TALL students who read books walk quickly home. ") == "exact"
    assert dec.is_contaminated("held out reference sentence for final morphology evaluation.")

    # 8-gram overlap (different prefix and suffix).
    overlap_8 = "Yesterday the tall students who read books walk quickly far away."
    assert dec.check(overlap_8) == "ngram"

    # 10-gram overlap inside a longer sentence.
    overlap_10 = (
        "Earlier today scientists discovered a remarkable new species living deep "
        "under the ice near Greenland."
    )
    assert dec.check(overlap_10) == "ngram"

    # Clean sentence sharing fewer than 8 consecutive words passes.
    clean = "A clean training sentence about morphology and universal grammar models."
    assert dec.check(clean) is None
    assert not dec.is_contaminated(clean)


def test_k10_only_vs_k8_and_k10() -> None:
    ref = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda"
    cand_8_only = "prefix alpha beta gamma delta epsilon zeta eta theta suffix words"
    cand_10 = "prefix alpha beta gamma delta epsilon zeta eta theta iota kappa suffix"

    dec_8_10 = Decontaminator(ngram_sizes=(8, 10))
    dec_8_10.add_text(ref, source="ref")
    assert dec_8_10.check(cand_8_only) == "ngram"
    assert dec_8_10.check(cand_10) == "ngram"

    dec_10 = Decontaminator(ngram_sizes=(10,))
    dec_10.add_text(ref, source="ref")
    assert dec_10.check(cand_8_only) is None
    assert dec_10.check(cand_10) == "ngram"


def test_add_benchmark_file_formats(tmp_path: Path) -> None:
    txt_file = tmp_path / "flores_dev.txt"
    txt_file.write_text(
        "First benchmark line with more than eight distinct words here.\n\n"
        "Second clean benchmark line containing several ordinary words today.\n",
        encoding="utf-8",
    )

    jsonl_file = tmp_path / "multiblimp.jsonl"
    jsonl_file.write_text(
        json.dumps(
            {
                "sentence_good": "The dogs run fast across the wide green meadow every day.",
                "sentence_bad": "The dogs runs fast across the wide green meadow every day.",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    json_file = tmp_path / "heldout.json"
    json_file.write_text(
        json.dumps({"items": [{"text": "Held out JSON sentence with plenty of tokens here."}]}),
        encoding="utf-8",
    )

    dec = Decontaminator()
    assert dec.add_benchmark_file(txt_file, source="flores200-dev") == 2
    assert dec.add_benchmark_file(jsonl_file, source="multiblimp-1.0") == 2
    assert dec.add_benchmark_file(json_file, source="pangloss-heldout") == 1
    assert dec.check("The dogs runs fast across the wide green meadow every day.") == "exact"
    assert dec.check("Held out JSON sentence with plenty of tokens here.") == "exact"


def test_filter_and_decontaminate_stats_and_cross_source_dedup() -> None:
    dec = Decontaminator.from_benchmarks(
        {
            "flores200-devtest": [
                "Exact benchmark sentence that must always be excluded from pretraining."
            ],
            "turblimp": [
                "one two three four five six seven eight nine ten eleven twelve"
            ],
        }
    )

    sources = {
        "source_a": [
            "too short",  # dropped_quality (< 4 words)
            "111 222 333 444 555",  # dropped_quality (alpha ratio < 0.60)
            "A perfectly valid training sentence for universal pretraining.",  # kept
            "a perfectly valid training sentence for universal pretraining.",  # dropped_dedup
            "Exact benchmark sentence that must always be excluded from pretraining.",  # exact
            "exact benchmark sentence that must always be excluded from pretraining!",  # exact dup
            "prefix one two three four five six seven eight suffix",  # ngram
        ],
        "source_b": [
            "A   perfectly valid training sentence for universal pretraining.",  # cross-src dedup
            "Another clean sentence from the second corpus source.",  # kept
        ],
    }

    kept_by_src, stats = filter_sources(sources, decontaminator=dec)

    assert kept_by_src["source_a"] == [
        "A perfectly valid training sentence for universal pretraining."
    ]
    assert kept_by_src["source_b"] == [
        "Another clean sentence from the second corpus source."
    ]
    assert stats == {
        "total_in": 9,
        "dropped_quality": 2,
        "dropped_dedup": 2,
        "dropped_exact_decontam": 2,
        "dropped_ngram_decontam": 1,
        "kept": 2,
    }
    assert (
        stats["dropped_quality"]
        + stats["dropped_dedup"]
        + stats["dropped_exact_decontam"]
        + stats["dropped_ngram_decontam"]
        + stats["kept"]
        == stats["total_in"]
    )

    # Also verify single-stream helper returns identical schema.
    kept_single, st_single = filter_and_decontaminate(
        ["alpha beta gamma delta", "alpha beta gamma delta"],
        decontaminator=None,
    )
    assert kept_single == ["alpha beta gamma delta"]
    assert st_single == {
        "total_in": 2,
        "dropped_quality": 0,
        "dropped_dedup": 1,
        "dropped_exact_decontam": 0,
        "dropped_ngram_decontam": 0,
        "kept": 1,
    }


def test_unicode_format_c1_turkish_and_exact_short_matching() -> None:
    # P1: Turkish dotted capital I (İstanbul) folds cleanly to istanbul;
    # combining marks (Mn) stay attached inside tokens.
    assert normalize_for_match("Bugün İstanbul çok güzel.") == "bugün istanbul çok güzel."
    assert tokenize_words("Bugün İstanbul'un havası") == ["bugün", "istanbul", "un", "havası"]
    assert tokenize_words("a\u0301b") == ["áb"]
    assert tokenize_words("inter\u00adnational") == ["international"]
    assert tokenize_words("ctrl\x80\x90word") == ["ctrlword"]
    assert tokenize_words("line1\x85line2") == ["line1", "line2"]

    dec_tr = Decontaminator.from_benchmarks(
        {"turblimp": ["Bugün İstanbul hava çok güzel görünüyor."]}
    )
    assert dec_tr.check("bugün istanbul hava çok güzel görünüyor") == "exact"
    assert dec_tr.check("bugün\u00ad istanbul\x90 hava çok güzel görünüyor!") == "exact"

    # P1: Soft hyphen inside a word matches benchmark n-grams and exact text.
    dec_sh = Decontaminator.from_benchmarks(
        {"flores200-dev": ["International cooperation requires steady long term commitment daily."]}
    )
    assert (
        dec_sh.check("Inter\u00adnational cooperation requires steady long term commitment daily.")
        == "exact"
    )

    # P2: Exact matching on short (< k) sentences ignores punctuation, BOM, and ZWSP.
    dec_short = Decontaminator.from_benchmarks(
        {"pangloss-heldout": ["The cat sat on the mat."]}
    )
    assert dec_short.check("\ufeffThe cat sat on the mat.") == "exact"
    assert dec_short.check("The cat\u200bsat on the mat.") == "exact"
    assert dec_short.check("The cat sat on the mat!") == "exact"
    assert dec_short.check("The dog sat on the mat.") is None
