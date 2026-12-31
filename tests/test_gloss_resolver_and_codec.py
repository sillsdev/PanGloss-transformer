"""Unit tests for en-x-unique gloss resolution and ordered qualifier encoding.

Runs with zero ``torch`` dependency (pure Python + NumPy).
"""

from __future__ import annotations

import subprocess
import sys
import time
import uuid

import numpy as np
import pytest

from pangloss_transformer.schema import has_guid
from pangloss_transformer.semantics import (
    QualifierCodec,
    StaticGlossTable,
    clean_gloss,
    combine_head_and_qualifiers,
    encode_qualified_gloss,
    film_modulate,
    is_form_echo,
    parse_qualified_gloss,
    resolve_gloss,
    resolve_sense_gloss,
    split_gloss_senses,
)


def _fake_guid(n: int = 1) -> str:
    return str(uuid.UUID(int=n))


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    assert denom > 0.0
    return float(np.dot(a, b) / denom)


def _unit(rng: np.random.Generator, dim: int) -> np.ndarray:
    v = rng.standard_normal(dim)
    return (v / np.linalg.norm(v)).astype(np.float32)


def _ortho_basis(dim: int, count: int, seed: int = 42) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((dim, count))
    q, _ = np.linalg.qr(mat)
    return [q[:, i].astype(np.float32) for i in range(count)]


# ---------------------------------------------------------------------------
# Torch-free import guarantee
# ---------------------------------------------------------------------------


def test_semantics_import_does_not_load_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, pangloss_transformer.semantics; assert 'torch' not in sys.modules",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# Gloss resolver tests
# ---------------------------------------------------------------------------


def test_en_x_unique_overrides_plain_en() -> None:
    res = resolve_gloss(en_x_unique="bank.river", en="bank", form="kingo")
    assert res.primary == "bank.river"
    assert res.alternatives == ()
    assert res.source == "en-x-unique"
    assert res.is_echo is False
    assert res.is_unglossed is False
    assert res.skipped_guid is False


def test_fallback_to_cleaned_en_when_en_x_unique_absent_empty_or_note_only() -> None:
    for missing in (None, "", "   ", "(archaic)", "(lit. old usage)"):
        res = resolve_gloss(en_x_unique=missing, en="  river (n.) (esp. (wide) bank)  ")
        assert res.primary == "river"
        assert res.source == "en"
        assert res.skipped_guid is False
        assert res.is_unglossed is False


def test_guid_rejection_and_zero_surviving_guids() -> None:
    g1 = _fake_guid(1)
    g2 = _fake_guid(2)

    # GUID in en-x-unique falls back to cleaned en.
    res = resolve_gloss(en_x_unique=g1, en="walk.slow (archaic)")
    assert res.primary == "walk.slow"
    assert res.source == "en"
    assert res.skipped_guid is True
    assert not has_guid(res.primary)

    # Embedded GUID inside a multi-sense en-x-unique is rejected completely.
    res_embedded = resolve_gloss(en_x_unique=f"walk.slow; {g1}", en="move")
    assert res_embedded.primary == "move"
    assert res_embedded.source == "en"
    assert res_embedded.skipped_guid is True
    assert all(not has_guid(g) for g in res_embedded.all_glosses)

    # GUID in both fields leaves nothing surviving.
    res_both = resolve_gloss(en_x_unique=g1, en=f"prefix {g2}")
    assert res_both.primary == ""
    assert res_both.alternatives == ()
    assert res_both.source == "none"
    assert res_both.is_unglossed is True
    assert res_both.skipped_guid is True

    # Direct helpers reject GUIDs too.
    assert clean_gloss(g1) == ""
    assert split_gloss_senses(f"ok; {g1}") == ()


def test_semicolon_multi_sense_splitting_and_note_stripping() -> None:
    res = resolve_gloss(
        en_x_unique="walk.slow (v.); stroll.slow (archaic); walk.slow; ; ambulate (lit. step)",
        en="walk",
    )
    assert res.primary == "walk.slow"
    assert res.alternatives == ("stroll.slow", "ambulate")
    assert res.all_glosses == ("walk.slow", "stroll.slow", "ambulate")
    assert res.source == "en-x-unique"

    # Unmatched opening '(' must not consume subsequent senses or text.
    res_unclosed = resolve_gloss(en_x_unique="walk.slow (note; run.fast")
    assert res_unclosed.primary == "walk.slow (note"
    assert res_unclosed.alternatives == ("run.fast",)
    assert clean_gloss("(note walk.slow") == "(note walk.slow"
    assert clean_gloss("walk (unclosed (inner) note") == "walk (unclosed note"


def test_echo_detection_case_and_diacritic_normalized() -> None:
    # Exact, case, diacritic, and edge-punctuation echoes are flagged.
    assert is_form_echo("Casa", "casa") is True
    assert is_form_echo("cásá", "casa") is True
    assert is_form_echo("  CAFE  ", "café") is True
    assert is_form_echo("casa.", "casa") is True
    assert is_form_echo('"casa"', "casa") is True
    assert is_form_echo("walk.slow", "walk") is False
    assert is_form_echo("house", "") is False

    res = resolve_gloss(en_x_unique="  Cásá (n.) ", en="house", form="casa")
    assert res.primary == "Cásá"
    assert res.is_echo is True
    assert res.is_unglossed is True
    assert res.source == "en-x-unique"

    # Multi-sense gloss falls through past echoed segments to first non-echo sense.
    res_fallthrough = resolve_gloss(en_x_unique="casa; house; dwelling", form="casa")
    assert res_fallthrough.primary == "house"
    assert res_fallthrough.alternatives == ("dwelling",)
    assert res_fallthrough.is_echo is False
    assert res_fallthrough.is_unglossed is False

    # All-echo multi-sense stays flagged as echo/unglossed.
    res_all_echo = resolve_gloss(en_x_unique='casa; "CASA."', form="casa")
    assert res_all_echo.is_echo is True
    assert res_all_echo.is_unglossed is True

    # Qualified gloss sharing the stem word is NOT an echo.
    res_qual = resolve_gloss(en_x_unique="walk.slow", en="walk", form="walk")
    assert res_qual.is_echo is False
    assert res_qual.is_unglossed is False


def test_resolve_sense_gloss_dict_shapes() -> None:
    nested = {
        "form": "casa",
        "glosses": {"en-x-unique": "house.small (archaic)", "en": "house"},
    }
    res_nested = resolve_sense_gloss(nested)
    assert res_nested.primary == "house.small"
    assert res_nested.source == "en-x-unique"
    assert res_nested.is_echo is False

    flat = {
        "citation_form": "café",
        "gloss_en_x_unique": "",
        "gloss_en": "CAFE (loanword)",
    }
    res_flat = resolve_sense_gloss(flat)
    assert res_flat.primary == "CAFE"
    assert res_flat.source == "en"
    assert res_flat.is_echo is True
    assert res_flat.is_unglossed is True

    direct = {"en-x-unique": "bank.river", "en": "bank"}
    res_direct = resolve_sense_gloss(direct, form="bank")
    assert res_direct.primary == "bank.river"
    assert res_direct.is_echo is False


# ---------------------------------------------------------------------------
# Qualified gloss parser tests
# ---------------------------------------------------------------------------


def test_parse_qualified_gloss_cases() -> None:
    assert parse_qualified_gloss("bank.river") == ("bank", ("river",))
    assert parse_qualified_gloss("walk.slow.confident") == ("walk", ("slow", "confident"))
    assert parse_qualified_gloss("not.good") == ("not", ("good",))
    assert parse_qualified_gloss("  take  off . very  slow . confident  ") == (
        "take off",
        ("very slow", "confident"),
    )
    assert parse_qualified_gloss("walk.") == ("walk", ())
    assert parse_qualified_gloss(".walk..slow.") == ("walk", ("slow",))
    assert parse_qualified_gloss("") == ("", ())
    assert parse_qualified_gloss("  ...  ") == ("", ())
    assert parse_qualified_gloss(_fake_guid(9)) == ("", ())


# ---------------------------------------------------------------------------
# Gram-Schmidt geometric-decay codec tests
# ---------------------------------------------------------------------------


def test_order_asymmetry_and_head_dominance() -> None:
    e_walk, e_slow, e_conf = _ortho_basis(64, 3, seed=7)
    table = StaticGlossTable({"walk": e_walk, "slow": e_slow, "confident": e_conf})
    codec = QualifierCodec(table, w_0=0.5, lambda_decay=0.5)

    v_sc = codec.encode("walk.slow.confident")
    v_cs = codec.encode("walk.confident.slow")
    v_walk = codec.encode("walk")
    v_slow = codec.encode("slow")
    v_conf = codec.encode("confident")

    assert np.all(np.isfinite(v_sc))
    assert np.isclose(np.linalg.norm(v_sc), 1.0, atol=1e-5)
    assert not np.allclose(v_sc, v_cs)
    assert _cos(v_sc, v_cs) < 1.0

    # At w_0=0.5, lambda=0.5: head (1.0) > q1 (0.5) > q2 (0.25).
    c_walk = _cos(v_sc, v_walk)
    c_slow = _cos(v_sc, v_slow)
    c_conf = _cos(v_sc, v_conf)
    assert c_walk > c_slow > c_conf

    expected_norm = np.sqrt(1.0 + 0.5**2 + 0.25**2)
    assert np.isclose(c_walk, 1.0 / expected_norm, atol=1e-5)
    assert np.isclose(c_slow, 0.5 / expected_norm, atol=1e-5)
    assert np.isclose(c_conf, 0.25 / expected_norm, atol=1e-5)


def test_collinear_and_degenerate_qualifiers_stay_finite() -> None:
    rng = np.random.default_rng(11)
    v_walk = _unit(rng, 64)
    table = StaticGlossTable(
        {
            "walk": v_walk,
            "zero": np.zeros(64, dtype=np.float32),
            "bad": np.full(64, np.nan, dtype=np.float32),
        },
        normalize=False,
    )
    codec = QualifierCodec(table)

    for gloss in ("walk.walk", "walk.walk.walk", "walk.zero", "walk.bad", "walk.missing"):
        vec = codec.encode(gloss)
        assert vec.shape == (64,)
        assert np.all(np.isfinite(vec))
        assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)
        assert np.allclose(vec, v_walk, atol=1e-5)

    # All-missing returns finite zero vector without NaNs.
    missing = codec.encode("unknown.missing")
    assert missing.shape == (64,)
    assert np.all(np.isfinite(missing))
    assert np.allclose(missing, 0.0)


def test_missing_or_degenerate_head_returns_zero_never_promotes_qualifier() -> None:
    e_walk, e_slow, e_conf = _ortho_basis(32, 3, seed=23)
    table = StaticGlossTable(
        {
            "walk": e_walk,
            "slow": e_slow,
            "confident": e_conf,
            "zero": np.zeros(32, dtype=np.float32),
            "bad": np.full(32, np.nan, dtype=np.float32),
        },
        normalize=False,
    )
    codec = QualifierCodec(table, w_0=0.5, lambda_decay=0.5)

    for gloss in ("missing.slow", "zero.slow", "bad.slow", "not.confident"):
        vec = codec.encode(gloss)
        assert vec.dtype == np.float32
        assert np.all(vec == 0.0)

    assert np.all(combine_head_and_qualifiers(None, [e_slow]) == 0.0)

    # Skipped qualifier preserves positional decay weight for subsequent qualifiers.
    skipped = codec.encode("walk.missing.confident")
    expected_norm = np.sqrt(1.0 + 0.25**2)
    assert np.isclose(_cos(skipped, e_walk), 1.0 / expected_norm, atol=1e-5)
    assert np.isclose(_cos(skipped, e_conf), 0.25 / expected_norm, atol=1e-5)


def test_encode_qualified_gloss_matches_codec_case_multiword_and_dtype() -> None:
    v_take, v_off, v_quick = _ortho_basis(16, 3, seed=31)
    raw_f64 = {
        "Take": v_take.astype(np.float64),
        "Off": v_off.astype(np.float64),
        "quick": v_quick.astype(np.float64),
    }
    codec = QualifierCodec(raw_f64)
    standalone = encode_qualified_gloss("Take Off.quick", raw_f64)
    assert standalone.dtype == np.float32
    assert np.allclose(standalone, codec.encode("take off.quick"), atol=1e-6)


def test_encode_batch_standalone_and_validation() -> None:
    vecs = _ortho_basis(32, 3, seed=19)
    raw_map = {"bank": vecs[0], "river": vecs[1], "money": vecs[2]}
    codec = QualifierCodec(raw_map)

    batch = codec.encode_batch(["bank.river", "bank.money", ""])
    assert batch.shape == (3, 32)
    assert np.allclose(batch[0], encode_qualified_gloss("bank.river", raw_map), atol=1e-6)
    assert np.allclose(batch[1], codec.encode("bank.money"), atol=1e-6)
    assert np.allclose(batch[2], 0.0)
    assert codec.encode_batch([]).shape == (0, 32)

    with pytest.raises(ValueError):
        QualifierCodec(raw_map, w_0=-0.1)
    with pytest.raises(ValueError):
        QualifierCodec(raw_map, lambda_decay=float("nan"))
    with pytest.raises(ValueError):
        combine_head_and_qualifiers(None, [])


def test_static_table_case_insensitive_multiword_and_guid_skip() -> None:
    v_take, v_off, v_quick = _ortho_basis(16, 3, seed=3)
    table = StaticGlossTable(
        {
            "Take": v_take,
            "Off": v_off,
            "quick": v_quick,
            _fake_guid(5): v_take,
        }
    )
    assert len(table) == 3
    assert table.get(_fake_guid(5)) is None
    take_vec = table.get("take")
    assert take_vec is not None
    assert take_vec.flags.writeable is False
    assert np.allclose(take_vec, v_take, atol=1e-6)

    phrase_vec = table.get("take off")
    assert phrase_vec is not None
    assert phrase_vec.flags.writeable is False
    expected = (v_take + v_off) / np.linalg.norm(v_take + v_off)
    assert np.allclose(phrase_vec, expected, atol=1e-6)

    # Duplicate whitespace-collapsed keys overwrite consistently in both indexes.
    dup = StaticGlossTable({"Take": v_take, "  Take  ": v_quick})
    assert np.allclose(dup.get("Take"), v_quick, atol=1e-6)
    assert np.allclose(dup.get("take"), v_quick, atol=1e-6)


# ---------------------------------------------------------------------------
# FiLM modulation tests
# ---------------------------------------------------------------------------


def test_film_modulate_exact_finite_and_non_commutative() -> None:
    rng = np.random.default_rng(29)
    dim = 32
    e_dog = _unit(rng, dim)
    e_house = _unit(rng, dim)
    u_gamma = (rng.standard_normal((dim, dim)) * 0.5).astype(np.float32)
    u_beta = (rng.standard_normal((dim, dim)) * 0.3).astype(np.float32)

    dog_house = film_modulate(e_dog, e_house, u_gamma, u_beta)
    house_dog = film_modulate(e_house, e_dog, u_gamma, u_beta)

    expected = (1.0 + 2.0 * np.tanh(u_gamma @ e_house)) * e_dog + u_beta @ e_house
    assert np.all(np.isfinite(dog_house))
    assert np.all(np.isfinite(house_dog))
    assert np.allclose(dog_house, expected, atol=1e-5)
    assert not np.allclose(dog_house, house_dog)

    unit_out = film_modulate(e_dog, e_house, u_gamma, u_beta, normalize=True)
    assert np.all(np.isfinite(unit_out))
    assert np.isclose(np.linalg.norm(unit_out), 1.0, atol=1e-5)

    with pytest.raises(ValueError):
        film_modulate(e_dog, e_house, np.zeros((dim, dim - 1)), u_beta)
    with pytest.raises(ValueError):
        film_modulate(e_dog, e_house, u_gamma, np.zeros((dim - 1, dim)))
    with pytest.raises(ValueError):
        film_modulate(e_dog, e_house, u_gamma, u_beta, eps=0.0)
    with pytest.raises(ValueError):
        film_modulate(e_dog, e_house, u_gamma, u_beta, eps=float("nan"))
    bad_head = e_dog.copy()
    bad_head[0] = float("nan")
    with pytest.raises(ValueError):
        film_modulate(bad_head, e_house, u_gamma, u_beta)


# ---------------------------------------------------------------------------
# Latency sanity check
# ---------------------------------------------------------------------------


def test_encode_latency_is_sub_millisecond_on_cpu() -> None:
    rng = np.random.default_rng(123)
    dim = 768
    vocab = [f"w{i}" for i in range(40)]
    table = StaticGlossTable({word: _unit(rng, dim) for word in vocab})
    codec = QualifierCodec(table)

    stems = [
        f"{vocab[i % len(vocab)]}.{vocab[(i + 7) % len(vocab)]}.{vocab[(i + 13) % len(vocab)]}"
        for i in range(100)
    ]
    # Warm up once before timing.
    _ = codec.encode(stems[0])

    samples_ms: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        for stem in stems:
            _ = codec.encode(stem)
        samples_ms.append((time.perf_counter() - t0) * 1000.0 / len(stems))

    median_ms = float(np.median(samples_ms))
    # Generous CI-safe ceiling; local median is ~0.04 ms/stem.
    assert median_ms < 0.5, (
        f"expected median < 0.5 ms/stem, got {median_ms:.4f} ms/stem (runs={samples_ms})"
    )

    batch = codec.encode_batch(stems)
    assert batch.shape == (len(stems), dim)
    assert batch.dtype == np.float32
