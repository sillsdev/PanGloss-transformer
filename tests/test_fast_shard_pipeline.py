"""Unit and integration tests for ``pangloss_transformer.fast_parse.pipeline``."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from pangloss_transformer import cli  # noqa: E402
from pangloss_transformer.corpus.manifest import compute_file_sha256  # noqa: E402
from pangloss_transformer.corpus.registry import CorpusConfigError, ExcludePolicy  # noqa: E402
from pangloss_transformer.fast_parse.pipeline import (  # noqa: E402
    ROOT_BOS_ID,
    ROOT_EOS_ID,
    ROOT_MASK_ID,
    ROOT_PAD_ID,
    ROOT_SPECIAL_TOKENS,
    ROOT_UNK_ID,
    ROOT_UNPARSED_ID,
    AnnotatedLangData,
    _annotate_with_spacy_gpu,
    _pack_shard_tensors,
    build_morph_lookup,
    build_upos_lookup,
    build_uv2_shards,
    compute_temperature_probs,
    interleave_language_sentences,
    resolve_default_exclude_policy,
    validate_shard_languages,
)
from pangloss_transformer.fast_parse.rust_frontend import read_safetensors_pure  # noqa: E402
from pangloss_transformer.fast_parse.spacy_exact_gpu import (  # noqa: E402
    DEFAULT_HASH_COLUMNS,
    DEFAULT_HASH_SEEDS,
    DEFAULT_TABLE_ROWS,
)
from pangloss_transformer.models.vocab import (  # noqa: E402
    ID_BOS,
    ID_EOS,
    ID_MASK,
    ID_PAD,
    ID_UNK,
    ID_UNPARSED,
    SPECIAL_TOKS,
)
from pangloss_transformer.schema.pangloss_u_v2 import (  # noqa: E402
    SCHEMA_DIGEST,
    SCHEMA_VERSION,
    UFEAT_V2_DIM,
    UORD_VOCAB_SIZE,
    UPOS_TO_ID,
    UPOS_VOCAB_SIZE,
    USLOT_VOCAB_SIZE,
    has_guid,
    map_ud_to_uv2,
    ud_feats_to_ufeat_ids,
)

_FAKE_GUID = "12345678-1234-5678-1234-567812345678"

_DIVERSE_UD_CLASSES: list[tuple[str, str]] = [
    ("PUNCT", ""),
    ("X", "_"),
    ("NOUN", "Case=Nom|Number=Sing"),
    ("NOUN", "Case=Gen|Gender=Masc|Number=Plur|Definite=Def"),
    ("NOUN", "Case=Ine|Number=Sing|Animacy=Inan"),
    ("VERB", "Mood=Ind|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin"),
    ("VERB", "Aspect=Perf|Mood=Sub|Number=Plur|Person=1|Polarity=Neg|Tense=Past|Voice=Pass"),
    ("VERB", "Number[psor]=Plur|Person[psor]=2|Voice=Afoc|VerbForm=Part"),
    ("VERB", "Person[subj]=1|Number[subj]=Sing|Person[obj]=3|Number[obj]=Plur"),
    ("ADJ", "Case=Dat|Degree=Cmp|Gender=Fem|Number=Sing"),
    ("ADV", "Degree=Sup|PronType=Rel"),
    ("PRON", "Case=Acc|Clusivity=In|Person=1|Number=Plur|Polite=Form"),
    ("AUX", "Evident=Fh|Mood=Cnd|Tense=Fut|VerbForm=Fin"),
    ("NOUN", "Derivation=Dim|Case=Abe|Number=Dual"),
    ("PROPN", f"Case=Nom|Guid={_FAKE_GUID}"),
    ("UNKNOWN_TAG", "Number=Sing"),
]


def test_pipeline_does_not_import_torch_or_spacy_at_top_level() -> None:
    code = (
        "import sys; "
        "import pangloss_transformer.fast_parse.pipeline; "
        "assert 'torch' not in sys.modules, 'torch imported at top level'; "
        "assert 'spacy' not in sys.modules, 'spacy imported at top level'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_vectorized_morph_lookup_matches_ud_mapper_exactly() -> None:
    pos_list = [p for p, _ in _DIVERSE_UD_CLASSES]
    feats_list = [f for _, f in _DIVERSE_UD_CLASSES]

    upos_lut = build_upos_lookup(pos_list)
    table = build_morph_lookup(pos_list, feats_list)

    assert table.skipped_guids >= 1
    assert np.array_equal(upos_lut, table.upos_ids)

    expected_upos = np.asarray(
        [UPOS_TO_ID.get(p, UPOS_TO_ID["UNK"]) for p in pos_list],
        dtype=np.int32,
    )
    assert np.array_equal(table.upos_ids, expected_upos)

    expected_feats = [ud_feats_to_ufeat_ids(f, upos=p) for p, f in _DIVERSE_UD_CLASSES]
    assert list(table.ufeat_lists) == expected_feats

    rng = np.random.default_rng(123)
    cls_ids = rng.integers(0, len(_DIVERSE_UD_CLASSES), size=2048, dtype=np.int32)
    got_upos, got_ufeat, got_offsets = table.map_classes(cls_ids)
    got_upos_pad, got_padded = table.map_classes_padded(cls_ids)

    assert got_upos.dtype == np.int32
    assert got_ufeat.dtype == np.uint8
    assert got_offsets.dtype == np.int64
    assert got_offsets.shape == (cls_ids.shape[0] + 1,)
    assert int(got_offsets[0]) == 0
    assert int(got_offsets[-1]) == int(got_ufeat.shape[0])
    assert np.array_equal(got_upos, got_upos_pad)

    for i, cid in enumerate(cls_ids.tolist()):
        assert int(got_upos[i]) == int(expected_upos[cid])
        f0 = int(got_offsets[i])
        f1 = int(got_offsets[i + 1])
        assert tuple(int(x) for x in got_ufeat[f0:f1]) == expected_feats[cid]
        pad_row = tuple(int(x) for x in got_padded[i] if x >= 0)
        assert pad_row == expected_feats[cid]

    # Empty input returns empty typed arrays with zero-length sentinel offset.
    e_upos, e_ufeat, e_off = table.map_classes(np.empty(0, dtype=np.int32))
    assert e_upos.shape == (0,)
    assert e_ufeat.shape == (0,)
    assert np.array_equal(e_off, np.zeros(1, dtype=np.int64))

    # v2 slot-grouped lookup preserves MorphElem slots, order buckets, and CSR invariants.
    (
        v2_upos,
        v2_ufeat,
        v2_uoff,
        v2_aoff,
        v2_slot,
        v2_ord,
        v2_afoff,
    ) = table.map_classes_v2(cls_ids)
    assert np.array_equal(v2_upos, got_upos)
    assert np.array_equal(v2_afoff[v2_aoff], v2_uoff)
    for i, cid in enumerate(cls_ids.tolist()):
        tok_ref = map_ud_to_uv2(pos_list[cid], feats_list[cid])
        a0, a1 = int(v2_aoff[i]), int(v2_aoff[i + 1])
        got_elems = [
            (
                int(v2_slot[a]),
                int(v2_ord[a]),
                tuple(int(x) for x in v2_ufeat[int(v2_afoff[a]) : int(v2_afoff[a + 1])]),
            )
            for a in range(a0, a1)
        ]
        ref_elems = [(m.slot_id(), m.ord_bucket, m.feat_ids()) for m in tok_ref.morphs]
        assert got_elems == ref_elems

    # Out-of-bounds class ID raises IndexError.
    with pytest.raises(IndexError, match="out of bounds"):
        table.map_classes(np.array([len(_DIVERSE_UD_CLASSES)], dtype=np.int32))


def test_vectorized_lookup_handles_large_token_batch() -> None:
    pos_list = [p for p, _ in _DIVERSE_UD_CLASSES]
    feats_list = [f for _, f in _DIVERSE_UD_CLASSES]
    table = build_morph_lookup(pos_list, feats_list)
    rng = np.random.default_rng(7)
    cls_ids = rng.integers(0, len(_DIVERSE_UD_CLASSES), size=100_000, dtype=np.int32)
    upos, ufeat, offsets = table.map_classes(cls_ids)
    assert upos.shape == (100_000,)
    assert offsets.shape == (100_001,)
    assert int(offsets[-1]) == int(ufeat.shape[0])


def test_temperature_interleaving_balance_and_determinism() -> None:
    counts = {"en": 900, "fi": 100}
    probs_half = compute_temperature_probs(counts, alpha=0.5)
    assert probs_half["en"] == pytest.approx(0.75, abs=1e-9)
    assert probs_half["fi"] == pytest.approx(0.25, abs=1e-9)

    probs_one = compute_temperature_probs(counts, alpha=1.0)
    assert probs_one["en"] == pytest.approx(0.9, abs=1e-9)
    assert probs_one["fi"] == pytest.approx(0.1, abs=1e-9)

    probs_zero = compute_temperature_probs(counts, alpha=0.0)
    assert probs_zero["en"] == pytest.approx(0.5, abs=1e-9)
    assert probs_zero["fi"] == pytest.approx(0.5, abs=1e-9)

    shards_a = interleave_language_sentences(counts, n_shards=4, alpha=0.5, seed=99)
    shards_b = interleave_language_sentences(
        {"fi": 100, "en": 900}, n_shards=4, alpha=0.5, seed=99
    )
    assert shards_a == shards_b
    assert len(shards_a) == 4

    sizes = [len(s) for s in shards_a]
    assert max(sizes) - min(sizes) <= 1
    assert sum(sizes) == 1000

    for shard in shards_a:
        en_c = sum(1 for lang, _ in shard if lang == "en")
        fi_c = sum(1 for lang, _ in shard if lang == "fi")
        assert abs(en_c - 187.5) <= 1.0
        assert abs(fi_c - 62.5) <= 1.0

    # alpha=1.0 visits every sentence index exactly once.
    raw_shards = interleave_language_sentences(counts, n_shards=5, alpha=1.0, seed=11)
    seen = [pair for shard in raw_shards for pair in shard]
    assert len(seen) == 1000
    assert len(set(seen)) == 1000

    # Invalid parameters fail cleanly.
    with pytest.raises(ValueError, match="alpha"):
        compute_temperature_probs(counts, alpha=1.5)
    with pytest.raises(ValueError, match="n_shards"):
        interleave_language_sentences(counts, n_shards=0)
    with pytest.raises(ValueError, match="total_sents"):
        interleave_language_sentences(counts, n_shards=2, total_sents=-1)


@pytest.mark.parametrize("blocked_lang", ["swh", "tur", "tam", "ceb", "swh-KE", "zul", "ind"])
def test_hard_language_exclusion_guardrail(tmp_path: Path, blocked_lang: str) -> None:
    policy = resolve_default_exclude_policy()
    with pytest.raises(CorpusConfigError, match="forbidden"):
        validate_shard_languages(["en", blocked_lang], policy)

    en_file = tmp_path / "en.txt"
    bad_file = tmp_path / f"{blocked_lang}.txt"
    en_file.write_text("Hello world.\n", encoding="utf-8")
    bad_file.write_text("Sample text.\n", encoding="utf-8")

    with pytest.raises((CorpusConfigError, ValueError), match="forbidden"):
        build_uv2_shards(
            {"en": en_file, blocked_lang: bad_file},
            tmp_path / "out",
            n_shards=2,
            dry_run=True,
        )


def _mock_annotator(
    lang: str,
    sentences: Sequence[Sequence[str]],
) -> list[dict[str, list[str]]]:
    results: list[dict[str, list[str]]] = []
    for s_idx, toks in enumerate(sentences):
        upos: list[str] = []
        morph: list[str] = []
        lemma: list[str] = []
        for t_idx, tok in enumerate(toks):
            if tok in {".", ",", "!", "?"}:
                upos.append("PUNCT")
                morph.append("")
                lemma.append(tok)
            elif tok == "GUIDTOKEN":
                upos.append("NOUN")
                morph.append("Number=Sing")
                lemma.append(_FAKE_GUID)
            elif t_idx == 0:
                upos.append("NOUN")
                morph.append("Case=Nom|Number=Sing" if lang != "en" else "Number=Sing")
                lemma.append(tok.lower())
            elif t_idx == 1:
                upos.append("VERB")
                morph.append("Mood=Ind|Tense=Pres|Person=3|Number=Sing")
                lemma.append(tok.lower())
            else:
                upos.append("ADJ")
                morph.append("Degree=Pos" if s_idx % 2 == 0 else "Degree=Cmp")
                lemma.append(tok.lower())
        results.append({"upos": upos, "morph": morph, "lemma": lemma})
    return results


def test_end_to_end_synthetic_shards_vocab_and_manifest(tmp_path: Path) -> None:
    en_path = tmp_path / "en.txt"
    de_path = tmp_path / "de.txt"
    fi_path = tmp_path / "fi.txt"

    en_lines = [f"Cat runs fast {i} ." for i in range(18)] + ["Cat sees GUIDTOKEN ."]
    de_lines = [f"Hund rennt schnell {i} ." for i in range(6)]
    fi_lines = [f"Kissa juoksee nopeasti {i} ." for i in range(3)]

    en_path.write_text("\n".join(en_lines) + "\n", encoding="utf-8")
    de_path.write_text("\n".join(de_lines) + "\n", encoding="utf-8")
    fi_path.write_text("\n".join(fi_lines) + "\n", encoding="utf-8")

    out_a = tmp_path / "shards_a"
    out_b = tmp_path / "shards_b"
    inputs = {"en": en_path, "de": de_path, "fi": fi_path}

    res_a = build_uv2_shards(
        inputs,
        out_a,
        n_shards=3,
        alpha=0.5,
        seed=42,
        min_root_freq=2,
        use_rust=False,
        annotator=_mock_annotator,
        command=["pg-transformer", "fast-shard", "--dry-run"],
    )
    res_b = build_uv2_shards(
        {"fi": fi_path, "en": en_path, "de": de_path},
        out_b,
        n_shards=3,
        alpha=0.5,
        seed=42,
        min_root_freq=2,
        use_rust=False,
        annotator=_mock_annotator,
    )

    assert not res_a.dry_run
    assert len(res_a.shard_paths) == 3
    assert [p.name for p in res_a.shard_paths] == [
        "shard_0000.safetensors",
        "shard_0001.safetensors",
        "shard_0002.safetensors",
    ]
    assert res_a.root_vocab_path is not None and res_a.root_vocab_path.is_file()
    assert res_a.manifest_path is not None and res_a.manifest_path.is_file()

    # Byte-identical shard and root vocab outputs across repeated runs.
    assert res_a.root_vocab_path.read_bytes() == res_b.root_vocab_path.read_bytes()
    for pa, pb in zip(res_a.shard_paths, res_b.shard_paths, strict=True):
        assert pa.read_bytes() == pb.read_bytes()

    # Verify root_vocab.json structure, 6 reserved specials, min_root_freq, and zero GUIDs.
    vocab_doc = json.loads(res_a.root_vocab_path.read_text(encoding="utf-8"))
    assert vocab_doc["format"] == "pg-uv2-root-vocab-v1"
    assert vocab_doc["schema_version"] == SCHEMA_VERSION
    assert vocab_doc["schema_digest"] == SCHEMA_DIGEST
    assert tuple(vocab_doc["special_tokens"]) == ROOT_SPECIAL_TOKENS == SPECIAL_TOKS
    assert (ROOT_PAD_ID, ROOT_UNK_ID, ROOT_MASK_ID, ROOT_UNPARSED_ID, ROOT_BOS_ID, ROOT_EOS_ID) == (
        ID_PAD,
        ID_UNK,
        ID_MASK,
        ID_UNPARSED,
        ID_BOS,
        ID_EOS,
    )
    assert len(ROOT_SPECIAL_TOKENS) == 6
    token_to_id = vocab_doc["token_to_id"]
    for idx, tok in enumerate(ROOT_SPECIAL_TOKENS):
        assert token_to_id[tok] == idx
    assert vocab_doc["vocab_size"] == len(token_to_id)
    assert all(not has_guid(tok) for tok in token_to_id)
    assert "cat" in token_to_id
    assert "runs" in token_to_id
    # Singleton token "sees" must be filtered out by min_root_freq=2.
    assert "sees" not in token_to_id

    # Verify manifest.json checksums, counts, and absence of private absolute paths.
    manifest = json.loads(res_a.manifest_path.read_text(encoding="utf-8"))
    assert manifest["format"] == "pg-uv2-shard-manifest-v1"
    assert manifest["shard_format"] == "pg-uv2-shard-v2"
    assert manifest["schema_version"] == SCHEMA_VERSION
    assert manifest["schema_digest"] == SCHEMA_DIGEST
    assert manifest["schema"]["version"] == SCHEMA_VERSION
    assert manifest["schema"]["digest"] == SCHEMA_DIGEST
    assert manifest["schema"]["upos_vocab_size"] == UPOS_VOCAB_SIZE
    assert manifest["schema"]["ufeat_dim"] == UFEAT_V2_DIM
    assert manifest["schema"]["uslot_vocab_size"] == USLOT_VOCAB_SIZE
    assert manifest["schema"]["uord_vocab_size"] == UORD_VOCAB_SIZE
    assert manifest["root_vocab"]["sha256"] == compute_file_sha256(res_a.root_vocab_path)
    assert manifest["totals"]["skipped_guids"] >= 1
    assert str(tmp_path) not in res_a.manifest_path.read_text(encoding="utf-8")

    # Verify every shard's .safetensors tensors and CSR invariants.
    total_sents = 0
    total_toks = 0
    total_ufeat = 0
    total_aff = 0
    shard_sizes: list[int] = []
    for entry, shard_path in zip(manifest["shards"], res_a.shard_paths, strict=True):
        assert entry["filename"] == shard_path.name
        assert entry["sha256"] == compute_file_sha256(shard_path)

        tensors, meta = read_safetensors_pure(shard_path, return_metadata=True)
        assert meta["format"] == "pg-uv2-shard-v2"
        assert meta["schema_version"] == SCHEMA_VERSION
        assert meta["schema_digest"] == SCHEMA_DIGEST
        assert set(tensors.keys()) == {
            "root_ids",
            "upos_ids",
            "root_upos_ids",
            "ufeat_ids",
            "ufeat_offsets",
            "aff_offsets",
            "aff_slot_ids",
            "aff_ord_ids",
            "aff_feat_offsets",
            "sent_offsets",
            "lang_ids",
        }
        root_ids = tensors["root_ids"]
        upos_ids = tensors["upos_ids"]
        root_upos_ids = tensors["root_upos_ids"]
        ufeat_ids = tensors["ufeat_ids"]
        ufeat_offsets = tensors["ufeat_offsets"]
        aff_offsets = tensors["aff_offsets"]
        aff_slot_ids = tensors["aff_slot_ids"]
        aff_ord_ids = tensors["aff_ord_ids"]
        aff_feat_offsets = tensors["aff_feat_offsets"]
        sent_offsets = tensors["sent_offsets"]
        lang_ids = tensors["lang_ids"]

        assert root_ids.dtype == np.int32
        assert upos_ids.dtype == np.int32
        assert root_upos_ids.dtype == np.int32
        assert ufeat_ids.dtype == np.uint8
        assert ufeat_offsets.dtype == np.int64
        assert aff_offsets.dtype == np.int64
        assert aff_slot_ids.dtype == np.uint8
        assert aff_ord_ids.dtype == np.uint8
        assert aff_feat_offsets.dtype == np.int64
        assert sent_offsets.dtype == np.int64
        assert lang_ids.dtype == np.int32

        n_sents = int(lang_ids.shape[0])
        n_toks = int(root_ids.shape[0])
        n_aff = int(aff_slot_ids.shape[0])
        assert sent_offsets.shape == (n_sents + 1,)
        assert int(sent_offsets[0]) == 0
        assert int(sent_offsets[-1]) == n_toks
        assert np.all(np.diff(sent_offsets) >= 0)

        assert upos_ids.shape == (n_toks,)
        assert root_upos_ids.shape == (n_toks,)
        assert ufeat_offsets.shape == (n_toks + 1,)
        assert int(ufeat_offsets[0]) == 0
        assert int(ufeat_offsets[-1]) == int(ufeat_ids.shape[0])
        assert np.all(np.diff(ufeat_offsets) >= 0)

        assert aff_offsets.shape == (n_toks + 1,)
        assert int(aff_offsets[0]) == 0
        assert int(aff_offsets[-1]) == n_aff
        assert np.all(np.diff(aff_offsets) >= 0)
        assert aff_ord_ids.shape == (n_aff,)
        assert aff_feat_offsets.shape == (n_aff + 1,)
        assert int(aff_feat_offsets[0]) == 0
        assert int(aff_feat_offsets[-1]) == int(ufeat_ids.shape[0])
        assert np.all(np.diff(aff_feat_offsets) >= 0)
        assert np.array_equal(aff_feat_offsets[aff_offsets], ufeat_offsets)
        if n_aff > 0:
            assert int(aff_slot_ids.min()) >= 1
            assert int(aff_slot_ids.max()) < USLOT_VOCAB_SIZE
            assert int(aff_ord_ids.max()) < UORD_VOCAB_SIZE

        assert int(root_ids.min()) >= 0
        assert int(root_ids.max()) < len(token_to_id)
        assert int(upos_ids.min()) >= 0
        assert int(upos_ids.max()) < UPOS_VOCAB_SIZE
        if ufeat_ids.size > 0:
            assert int(ufeat_ids.max()) < UFEAT_V2_DIM
        assert int(lang_ids.min()) >= 0
        assert int(lang_ids.max()) < 3

        assert entry["n_sents"] == n_sents
        assert entry["n_tokens"] == n_toks
        assert entry["n_ufeat"] == int(ufeat_ids.shape[0])
        assert entry["n_aff"] == n_aff
        shard_sizes.append(n_sents)
        total_sents += n_sents
        total_toks += n_toks
        total_ufeat += int(ufeat_ids.shape[0])
        total_aff += n_aff

    assert max(shard_sizes) - min(shard_sizes) <= 1
    assert total_sents == manifest["totals"]["n_sents"] == len(en_lines) + len(de_lines) + len(
        fi_lines
    )
    assert total_toks == manifest["totals"]["n_tokens"]
    assert total_ufeat == manifest["totals"]["n_ufeat"]
    assert total_aff == manifest["totals"]["n_aff"]
    assert total_aff > 0
    assert manifest["root_vocab"]["oov_tokens"] >= 1
    assert ROOT_UNK_ID == 1


def test_empty_corpus_emits_valid_empty_shards(tmp_path: Path) -> None:
    empty = tmp_path / "en.txt"
    empty.write_text("\n   \n", encoding="utf-8")
    res = build_uv2_shards(
        {"en": empty},
        tmp_path / "out",
        n_shards=2,
        use_rust=False,
        annotator=_mock_annotator,
    )
    assert len(res.shard_paths) == 2
    assert res.manifest["totals"]["n_sents"] == 0
    for sp in res.shard_paths:
        tensors = read_safetensors_pure(sp)
        assert tensors["root_ids"].shape == (0,)
        assert np.array_equal(tensors["sent_offsets"], np.zeros(1, dtype=np.int64))
        assert np.array_equal(tensors["ufeat_offsets"], np.zeros(1, dtype=np.int64))


def test_cli_fast_shard_dry_run_and_guardrail(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    en_file = tmp_path / "en.txt"
    swh_file = tmp_path / "swh.txt"
    en_file.write_text("Hello world.\n", encoding="utf-8")
    swh_file.write_text("Habari dunia.\n", encoding="utf-8")

    rc_ok = cli.main(
        [
            "fast-shard",
            "--input",
            f"en={en_file}",
            "--out-dir",
            str(tmp_path / "out"),
            "--n-shards",
            "2",
            "--alpha",
            "0.5",
            "--seed",
            "7",
            "--device",
            "cpu",
            "--min-root-freq",
            "2",
            "--no-rust",
            "--dry-run",
        ]
    )
    assert rc_ok == 0
    assert "OK [dry-run]: fast-shard validated" in capsys.readouterr().out

    rc_bad_lang = cli.main(
        [
            "fast-shard",
            "--input",
            f"en={en_file}",
            "--input",
            f"swh={swh_file}",
            "--out-dir",
            str(tmp_path / "out_bad"),
            "--dry-run",
        ]
    )
    assert rc_bad_lang == 2
    assert "forbidden" in capsys.readouterr().err

    rc_bad_kv = cli.main(
        [
            "fast-shard",
            "--input",
            "en_missing_equals",
            "--out-dir",
            str(tmp_path / "out_bad2"),
            "--dry-run",
        ]
    )
    assert rc_bad_kv == 2
    assert "LANG=VALUE" in capsys.readouterr().err

    rc_empty_out = cli.main(
        [
            "fast-shard",
            "--input",
            f"en={en_file}",
            "--out-dir",
            "   ",
            "--dry-run",
        ]
    )
    assert rc_empty_out == 2
    assert "--out-dir" in capsys.readouterr().err


def test_cli_sanitized_cmd_includes_spacy_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    en_file = tmp_path / "en.txt"
    en_file.write_text("Hello world.\n", encoding="utf-8")
    captured: dict[str, object] = {}

    import pangloss_transformer.fast_parse.pipeline as pipe_mod

    real_build = pipe_mod.build_uv2_shards

    def _spy(*args: object, **kwargs: object) -> object:
        captured["command"] = kwargs.get("command")
        return real_build(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pipe_mod, "build_uv2_shards", _spy)
    rc = cli.main(
        [
            "fast-shard",
            "--input",
            f"en={en_file}",
            "--spacy-model",
            "en=/opt/models/en_core_web_sm",
            "--out-dir",
            str(tmp_path / "out"),
            "--dry-run",
        ]
    )
    assert rc == 0
    cmd = list(captured["command"])  # type: ignore[arg-type]
    assert "--spacy-model" in cmd
    assert "en=en_core_web_sm" in cmd
    assert "/opt/models/" not in " ".join(cmd)


def test_upos_lookup_restricts_to_upos_17_set() -> None:
    labels = ["PAD", "UNK", "BOS", "EOS", "NOUN", "VERB", "punct", "UNKNOWN"]
    got = build_upos_lookup(labels)
    unk = UPOS_TO_ID["UNK"]
    assert got.tolist() == [
        unk,
        unk,
        unk,
        unk,
        UPOS_TO_ID["NOUN"],
        UPOS_TO_ID["VERB"],
        UPOS_TO_ID["PUNCT"],
        unk,
    ]


def test_additive_exclude_policy_preserves_default_blocks(tmp_path: Path) -> None:
    extra_yaml = tmp_path / "extra_exclude.yaml"
    extra_yaml.write_text(
        "version: 1\n"
        "excluded_families:\n"
        "  custom:\n"
        "    - eus\n"
        "blocked_licenses:\n"
        "  - custom-bad\n"
        "blocked_corpus_ids:\n"
        "  - custom-corpus\n",
        encoding="utf-8",
    )
    merged = resolve_default_exclude_policy(extra_yaml)
    assert merged.is_language_excluded("eus")
    for target in ("swh", "tur", "tam", "ceb"):
        assert merged.is_language_excluded(target)

    # Explicit ExcludePolicy passed to build_uv2_shards is also merged with defaults.
    weak_policy = ExcludePolicy(
        excluded_families=("custom",),
        excluded_languages=frozenset({"eus"}),
        family_languages={"custom": ("eus",)},
        blocked_licenses=(),
        blocked_corpus_ids=(),
    )
    en_file = tmp_path / "en.txt"
    bad_file = tmp_path / "swh.txt"
    en_file.write_text("Hello world.\n", encoding="utf-8")
    bad_file.write_text("Habari dunia.\n", encoding="utf-8")
    with pytest.raises(CorpusConfigError, match="forbidden"):
        build_uv2_shards(
            {"en": en_file, "swh": bad_file},
            tmp_path / "out",
            exclude_policy=weak_policy,
            dry_run=True,
        )


def test_license_validation_and_manifest_metadata(tmp_path: Path) -> None:
    en_file = tmp_path / "en.txt"
    de_file = tmp_path / "de.txt"
    en_file.write_text("Cat runs fast .\n", encoding="utf-8")
    de_file.write_text("Hund rennt schnell .\n", encoding="utf-8")

    # Permissive license accepted and written to manifest.
    res = build_uv2_shards(
        {"en": en_file, "de": de_file},
        tmp_path / "out_ok",
        n_shards=2,
        license="CC-BY-4.0",
        use_rust=False,
        annotator=_mock_annotator,
    )
    assert res.manifest["licenses"] == {"de": "CC-BY-4.0", "en": "CC-BY-4.0"}
    assert res.manifest["inputs"]["en"]["license"] == "CC-BY-4.0"
    assert res.manifest["config"]["allow_share_alike"] is False

    # NC license strictly blocked.
    with pytest.raises(CorpusConfigError):
        build_uv2_shards(
            {"en": en_file},
            tmp_path / "out_nc",
            license="CC-BY-NC-4.0",
            dry_run=True,
        )

    # ShareAlike blocked by default, allowed when opted in.
    with pytest.raises(CorpusConfigError, match="ShareAlike"):
        build_uv2_shards(
            {"en": en_file},
            tmp_path / "out_sa_bad",
            licenses={"en": "CC-BY-SA-4.0"},
            dry_run=True,
        )
    res_sa = build_uv2_shards(
        {"en": en_file},
        tmp_path / "out_sa_ok",
        licenses={"en": "CC-BY-SA-4.0"},
        allow_share_alike=True,
        dry_run=True,
    )
    assert res_sa.manifest["licenses"] == {"en": "CC-BY-SA-4.0"}
    assert res_sa.manifest["config"]["allow_share_alike"] is True

    # Unknown language in licenses mapping fails loudly.
    with pytest.raises(ValueError, match="unknown language"):
        build_uv2_shards(
            {"en": en_file},
            tmp_path / "out_unknown",
            licenses={"fr": "CC0-1.0"},
            dry_run=True,
        )


def test_atomic_staging_cleans_stale_shards_and_preserves_on_failure(tmp_path: Path) -> None:
    en_file = tmp_path / "en.txt"
    en_file.write_text("\n".join(f"Cat runs {i} ." for i in range(6)) + "\n", encoding="utf-8")
    out_dir = tmp_path / "out"

    # Initial 4-shard build plus a stray file.
    build_uv2_shards(
        {"en": en_file},
        out_dir,
        n_shards=4,
        use_rust=False,
        annotator=_mock_annotator,
    )
    (out_dir / "stale.txt").write_text("leftover", encoding="utf-8")
    assert (out_dir / "shard_0003.safetensors").is_file()

    # Re-run with fewer shards removes stale shard_0002, shard_0003, and stale.txt.
    res = build_uv2_shards(
        {"en": en_file},
        out_dir,
        n_shards=2,
        use_rust=False,
        annotator=_mock_annotator,
    )
    present = sorted(p.name for p in out_dir.iterdir())
    assert present == [
        "manifest.json",
        "root_vocab.json",
        "shard_0000.safetensors",
        "shard_0001.safetensors",
    ]
    assert len(res.shard_paths) == 2

    # Out path pointing to an existing regular file raises NotADirectoryError.
    not_a_dir = tmp_path / "existing_file"
    not_a_dir.write_text("file", encoding="utf-8")
    with pytest.raises(NotADirectoryError, match="not a directory"):
        build_uv2_shards(
            {"en": en_file},
            not_a_dir,
            n_shards=1,
            use_rust=False,
            annotator=_mock_annotator,
        )

    # Failing run leaves existing out_dir untouched and removes temp staging dir.
    before_manifest = (out_dir / "manifest.json").read_bytes()

    def _boom(lang: str, sents: Sequence[Sequence[str]]) -> list[dict[str, list[str]]]:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        build_uv2_shards(
            {"en": en_file},
            out_dir,
            n_shards=2,
            use_rust=False,
            annotator=_boom,
        )
    assert (out_dir / "manifest.json").read_bytes() == before_manifest
    leftover_tmps = [p.name for p in tmp_path.iterdir() if ".tmp." in p.name or ".bak." in p.name]
    assert leftover_tmps == []


def test_reserved_special_lemmas_map_to_unk_in_pack() -> None:
    lemmas = [*ROOT_SPECIAL_TOKENS, "cat"]
    data = AnnotatedLangData(
        lang="en",
        lang_id=0,
        lemmas=lemmas,
        upos_ids=np.full(len(lemmas), UPOS_TO_ID["NOUN"], dtype=np.int32),
        ufeat_ids=np.empty(0, dtype=np.uint8),
        ufeat_offsets=np.zeros(len(lemmas) + 1, dtype=np.int64),
        sent_offsets=np.array([0, len(lemmas)], dtype=np.int64),
    )
    # Even if a caller supplies a custom vocab containing reserved specials, guard maps to UNK.
    custom_vocab = {tok: i for i, tok in enumerate(ROOT_SPECIAL_TOKENS)}
    custom_vocab["cat"] = 6
    tensors, _, _ = _pack_shard_tensors([("en", 0)], {"en": data}, custom_vocab)
    assert tensors["root_ids"].tolist() == [ROOT_UNK_ID] * len(ROOT_SPECIAL_TOKENS) + [6]


def test_vectorized_attr_overrides_in_spacy_gpu_annotator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr)

        def to(self, device: object = None, non_blocking: bool = False) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

    fake_torch = types.ModuleType("torch")
    fake_torch.inference_mode = lambda: nullcontext()  # type: ignore[attr-defined]
    fake_torch.from_numpy = lambda arr: _FakeTensor(arr)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    meta = types.SimpleNamespace(
        morph_pos=("NOUN", "PROPN"),
        morph_feats=("Number=Sing", f"Case=Nom|Guid={_FAKE_GUID}"),
        tag_labels=("NN", "VB"),
        attr_rule_entries={
            ("NN", "special"): ((0, "VERB", "Tense=Past|Number=Plur|Person=3", None),),
        },
        tag_attr_rules={},
        tag_lower_attr_rules={},
        lower_attr_rules={},
        lexeme_norm={},
        symbol_ids={},
    )

    class _FakeModel:
        weights_meta = meta
        embed_table = types.SimpleNamespace(device="cpu")
        n_cols = len(DEFAULT_HASH_COLUMNS)
        hash_columns = DEFAULT_HASH_COLUMNS
        hash_seeds = DEFAULT_HASH_SEEDS
        table_rows = DEFAULT_TABLE_ROWS

        def predict_ids(
            self,
            idx_t: _FakeTensor,
            mask_t: _FakeTensor,
            *,
            indices_are_offset: bool = False,
        ) -> dict[str, _FakeTensor]:
            bsz, seqlen = mask_t.arr.shape
            morph = np.zeros((bsz, seqlen), dtype=np.int32)
            tag = np.zeros((bsz, seqlen), dtype=np.int32)
            return {"morph": _FakeTensor(morph), "tag": _FakeTensor(tag)}

        def _decode_lemma(
            self,
            text: str,
            upos: str,
            morph_str: str,
            lem_cls: int | None,
            lemma_override: str | None,
            is_sent_start: bool,
        ) -> str:
            return text.lower()

    res = _annotate_with_spacy_gpu(
        "en",
        0,
        [["cat", "special", "dog"]],
        precomputed_indices=None,
        whitespace_after=None,
        model=_FakeModel(),
        batch_size=8,
    )
    assert res.upos_ids.tolist() == [UPOS_TO_ID["NOUN"], UPOS_TO_ID["VERB"], UPOS_TO_ID["NOUN"]]
    expected_cat = ud_feats_to_ufeat_ids("Number=Sing", upos="NOUN")
    expected_spec = ud_feats_to_ufeat_ids("Tense=Past|Number=Plur|Person=3", upos="VERB")
    assert tuple(int(x) for x in res.ufeat_ids[res.ufeat_offsets[0] : res.ufeat_offsets[1]]) == (
        expected_cat
    )
    assert tuple(int(x) for x in res.ufeat_ids[res.ufeat_offsets[1] : res.ufeat_offsets[2]]) == (
        expected_spec
    )
    assert tuple(int(x) for x in res.ufeat_ids[res.ufeat_offsets[2] : res.ufeat_offsets[3]]) == (
        expected_cat
    )
    # Base morph_feats contains 1 GUID once; must not be double-counted on override rebuild.
    assert res.skipped_guids == 1


def test_attr_overrides_with_empty_base_morph_classes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a pipeline has no morph head (base_n_cls == 0), slot 0 stays empty UNK."""

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr)

        def to(self, device: object = None, non_blocking: bool = False) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

    fake_torch = types.ModuleType("torch")
    fake_torch.inference_mode = lambda: nullcontext()  # type: ignore[attr-defined]
    fake_torch.from_numpy = lambda arr: _FakeTensor(arr)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    meta = types.SimpleNamespace(
        morph_pos=(),
        morph_feats=(),
        tag_labels=("NN", "VBZ"),
        attr_rule_entries={
            ("VBZ", "runs"): ((0, "VERB", "Number=Sing|Person=3|Tense=Pres", None),),
        },
        tag_attr_rules={},
        tag_lower_attr_rules={},
        lower_attr_rules={},
        lexeme_norm={},
        symbol_ids={},
    )

    class _NoMorphModel:
        weights_meta = meta
        embed_table = types.SimpleNamespace(device="cpu")
        n_cols = len(DEFAULT_HASH_COLUMNS)
        hash_columns = DEFAULT_HASH_COLUMNS
        hash_seeds = DEFAULT_HASH_SEEDS
        table_rows = DEFAULT_TABLE_ROWS

        def predict_ids(
            self,
            idx_t: _FakeTensor,
            mask_t: _FakeTensor,
            *,
            indices_are_offset: bool = False,
        ) -> dict[str, _FakeTensor]:
            # Only tag head present: [0 (NN), 1 (VBZ), 0 (NN)]
            tag = np.array([[0, 1, 0]], dtype=np.int32)
            return {"tag": _FakeTensor(tag)}

        def _decode_lemma(
            self,
            text: str,
            upos: str,
            morph_str: str,
            lem_cls: int | None,
            lemma_override: str | None,
            is_sent_start: bool,
        ) -> str:
            return text.lower()

    res = _annotate_with_spacy_gpu(
        "en",
        0,
        [["cat", "runs", "dog"]],
        precomputed_indices=None,
        whitespace_after=None,
        model=_NoMorphModel(),
        batch_size=8,
    )
    assert res.upos_ids.tolist() == [UPOS_TO_ID["UNK"], UPOS_TO_ID["VERB"], UPOS_TO_ID["UNK"]]
    assert res.ufeat_offsets[0] == res.ufeat_offsets[1]
    expected_runs = ud_feats_to_ufeat_ids("Number=Sing|Person=3|Tense=Pres", upos="VERB")
    assert tuple(int(x) for x in res.ufeat_ids[res.ufeat_offsets[1] : res.ufeat_offsets[2]]) == (
        expected_runs
    )
    assert res.ufeat_offsets[2] == res.ufeat_offsets[3]


def test_interleave_edge_cases() -> None:
    # alpha=0.0 with 3 unequal languages gives uniform 1/3 probabilities.
    p3 = compute_temperature_probs({"en": 1000, "de": 100, "fi": 10}, alpha=0.0)
    for v in p3.values():
        assert v == pytest.approx(1.0 / 3.0, abs=1e-9)

    # Single language preserves count across shards.
    single = interleave_language_sentences({"en": 7}, n_shards=3, alpha=0.5, seed=5)
    assert sorted(len(s) for s in single) == [2, 2, 3]
    assert sorted(idx for s in single for _, idx in s) == list(range(7))

    # n_shards > n_sents produces valid empty trailing/unassigned shards with diff <= 1.
    sparse = interleave_language_sentences({"en": 2, "de": 1}, n_shards=6, alpha=1.0, seed=5)
    sizes = [len(s) for s in sparse]
    assert len(sparse) == 6
    assert sum(sizes) == 3
    assert max(sizes) - min(sizes) <= 1


def test_map_classes_v2_handles_shared_atom_across_slots() -> None:
    """Finnish-style Number=Plur|Number[psor]=Plur emits NUM_PL in both NUM_GEN and POSS."""
    pos_list = ["NOUN", "NOUN"]
    feats_list = ["Case=Nom|Number=Plur|Number[psor]=Plur|Person[psor]=1", "Number=Sing"]
    table = build_morph_lookup(pos_list, feats_list)
    cls_ids = np.array([0, 1, 0], dtype=np.int32)

    v2_upos, v2_ufeat, v2_uoff, v2_aoff, v2_slot, v2_ord, v2_afoff = table.map_classes_v2(cls_ids)
    assert v2_upos.tolist() == [UPOS_TO_ID["NOUN"]] * 3
    assert np.array_equal(v2_afoff[v2_aoff], v2_uoff)
    assert int(v2_afoff[-1]) == int(v2_ufeat.shape[0])
    tok0_ref = map_ud_to_uv2(pos_list[0], feats_list[0])
    a0, a1 = int(v2_aoff[0]), int(v2_aoff[1])
    got_elems = [
        (
            int(v2_slot[a]),
            int(v2_ord[a]),
            tuple(int(x) for x in v2_ufeat[int(v2_afoff[a]) : int(v2_afoff[a + 1])]),
        )
        for a in range(a0, a1)
    ]
    assert got_elems == [(m.slot_id(), m.ord_bucket, m.feat_ids()) for m in tok0_ref.morphs]
    # NUM_PL appears twice (once in NUM_GEN, once in POSS).
    assert int(v2_uoff[1] - v2_uoff[0]) == sum(len(m.feats) for m in tok0_ref.morphs)
    assert int(v2_uoff[1] - v2_uoff[0]) > len(table.ufeat_lists[0])


def test_pack_shard_tensors_rejects_partial_and_nonempty_v1_lang_data() -> None:
    partial = AnnotatedLangData(
        lang="en",
        lang_id=0,
        lemmas=["cat"],
        upos_ids=np.array([UPOS_TO_ID["NOUN"]], dtype=np.int32),
        ufeat_ids=np.empty(0, dtype=np.uint8),
        ufeat_offsets=np.array([0, 0], dtype=np.int64),
        sent_offsets=np.array([0, 1], dtype=np.int64),
        aff_offsets=np.array([0, 0], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="partial v2 affix fields"):
        _pack_shard_tensors([("en", 0)], {"en": partial}, {"cat": 6})

    v1_nonempty = AnnotatedLangData(
        lang="en",
        lang_id=0,
        lemmas=["cats"],
        upos_ids=np.array([UPOS_TO_ID["NOUN"]], dtype=np.int32),
        ufeat_ids=np.array([2], dtype=np.uint8),
        ufeat_offsets=np.array([0, 1], dtype=np.int64),
        sent_offsets=np.array([0, 1], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="without v2 affix slot fields"):
        _pack_shard_tensors([("en", 0)], {"en": v1_nonempty}, {"cats": 6})
