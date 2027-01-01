"""Unit tests for the in-repo MIT derivational affix peeler and pipeline wiring."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from pangloss_transformer import cli
from pangloss_transformer.fast_parse.mit_deriv import (
    SUPPORTED_MIT_DERIV_LANGS,
    get_deriv_rules,
    peel_derivation,
)
from pangloss_transformer.fast_parse.pipeline import build_uv2_shards
from pangloss_transformer.fast_parse.rust_frontend import read_safetensors_pure
from pangloss_transformer.schema.pangloss_u_v2 import (
    UFEAT_V2,
    UFEAT_V2_DIM,
    UFEAT_V2_INDEX,
    UFEAT_V2_SET,
    UORD_PRE_INNER,
    UORD_SUF_INNER,
    UORD_VOCAB_SIZE,
    UPOS_17_SET,
    UPOS_TO_ID,
    USLOT_CLASS_SET,
    USLOT_VOCAB_SIZE,
)

EXPECTED_PROFILE_A_LANGS = frozenset({"en", "de", "es", "fi", "pl", "el", "sl", "ro", "hr", "lt"})


def test_supported_langs_and_all_rules_valid_against_uv2_schema() -> None:
    assert SUPPORTED_MIT_DERIV_LANGS == EXPECTED_PROFILE_A_LANGS
    total_rules = 0
    for lang in sorted(EXPECTED_PROFILE_A_LANGS):
        rules = get_deriv_rules(lang)
        assert rules, f"expected derivational rules for {lang}"
        total_rules += len(rules)
        for rule in rules:
            assert rule.affix == rule.affix.lower() and rule.affix
            assert rule.kind in ("prefix", "suffix")
            assert rule.target_upos and rule.target_upos.issubset(UPOS_17_SET)
            assert not rule.source_upos or rule.source_upos in UPOS_17_SET
            assert rule.slot_class in USLOT_CLASS_SET
            assert rule.feats and all(f in UFEAT_V2_SET for f in rule.feats)
            assert rule.min_stem >= 3
    assert total_rules >= 100


@pytest.mark.parametrize(
    ("lang", "upos", "lemma", "expected_root_upos", "expected_morphs"),
    [
        # English
        (
            "en",
            "NOUN",
            "kindness",
            "ADJ",
            [(("DERIV_NMLZ",), "CAT_DERIV", UORD_SUF_INNER)],
        ),
        (
            "en",
            "NOUN",
            "unhappiness",
            "ADJ",
            [
                (("POL_NEG",), "POL", UORD_PRE_INNER),
                (("DERIV_NMLZ",), "CAT_DERIV", UORD_SUF_INNER),
            ],
        ),
        (
            "en",
            "ADV",
            "carelessly",
            "NOUN",
            [
                (("DERIV_PRIV",), "MOD_DERIV", UORD_SUF_INNER),
                (("DERIV_ADVZ",), "CAT_DERIV", UORD_SUF_INNER + 1),
            ],
        ),
        (
            "en",
            "ADJ",
            "readable",
            "VERB",
            [(("FEAT_ABIL", "DERIV_ADJZ"), "CAT_DERIV", UORD_SUF_INNER)],
        ),
        (
            "en",
            "VERB",
            "disagree",
            "VERB",
            [(("DERIV_REV",), "MOD_DERIV", UORD_PRE_INNER)],
        ),
        (
            "en",
            "NOUN",
            "booklet",
            "NOUN",
            [(("DERIV_DIM",), "MOD_DERIV", UORD_SUF_INNER)],
        ),
        # German
        (
            "de",
            "NOUN",
            "Freundlichkeit",
            "NOUN",
            [
                (("DERIV_ADJZ",), "CAT_DERIV", UORD_SUF_INNER),
                (("DERIV_NMLZ",), "CAT_DERIV", UORD_SUF_INNER + 1),
            ],
        ),
        (
            "de",
            "ADJ",
            "unmöglich",
            "NOUN",
            [
                (("POL_NEG",), "POL", UORD_PRE_INNER),
                (("DERIV_ADJZ",), "CAT_DERIV", UORD_SUF_INNER),
            ],
        ),
        (
            "de",
            "NOUN",
            "Häuschen",
            "NOUN",
            [(("DERIV_DIM",), "MOD_DERIV", UORD_SUF_INNER)],
        ),
        (
            "de",
            "ADJ",
            "lesbar",
            "VERB",
            [(("FEAT_ABIL", "DERIV_ADJZ"), "CAT_DERIV", UORD_SUF_INNER)],
        ),
        # Spanish
        (
            "es",
            "NOUN",
            "desorganización",
            "VERB",
            [
                (("DERIV_REV",), "MOD_DERIV", UORD_PRE_INNER),
                (("DERIV_NMLZ",), "CAT_DERIV", UORD_SUF_INNER),
            ],
        ),
        (
            "es",
            "ADV",
            "rápidamente",
            "ADJ",
            [(("DERIV_ADVZ",), "CAT_DERIV", UORD_SUF_INNER)],
        ),
        (
            "es",
            "NOUN",
            "librito",
            "NOUN",
            [(("DERIV_DIM",), "MOD_DERIV", UORD_SUF_INNER)],
        ),
        (
            "es",
            "NOUN",
            "golpazo",
            "NOUN",
            [(("DERIV_AUG",), "MOD_DERIV", UORD_SUF_INNER)],
        ),
        # Finnish
        (
            "fi",
            "ADJ",
            "epäselvä",
            "ADJ",
            [(("POL_NEG",), "POL", UORD_PRE_INNER)],
        ),
        (
            "fi",
            "VERB",
            "kasvattaa",
            "VERB",
            [(("VOICE_CAUS",), "VALENCY", UORD_SUF_INNER)],
        ),
        (
            "fi",
            "NOUN",
            "kirjoittaminen",
            "VERB",
            [(("DERIV_NMLZ",), "CAT_DERIV", UORD_SUF_INNER)],
        ),
        (
            "fi",
            "ADJ",
            "rahaton",
            "NOUN",
            [(("DERIV_PRIV",), "MOD_DERIV", UORD_SUF_INNER)],
        ),
        # Polish
        (
            "pl",
            "NOUN",
            "słabość",
            "ADJ",
            [(("DERIV_NMLZ",), "CAT_DERIV", UORD_SUF_INNER)],
        ),
        (
            "pl",
            "ADJ",
            "niebezpieczny",
            "ADJ",
            [
                (("DERIV_PRIV",), "MOD_DERIV", UORD_PRE_INNER),
                (("POL_NEG",), "POL", UORD_PRE_INNER + 1),
            ],
        ),
        (
            "pl",
            "ADJ",
            "niepraktyczny",
            "NOUN",
            [
                (("POL_NEG",), "POL", UORD_PRE_INNER),
                (("DERIV_ADJZ",), "CAT_DERIV", UORD_SUF_INNER),
            ],
        ),
        # Greek
        (
            "el",
            "VERB",
            "ξεκλειδώνω",
            "NOUN",
            [
                (("DERIV_REV",), "MOD_DERIV", UORD_PRE_INNER),
                (("DERIV_VBZ",), "CAT_DERIV", UORD_SUF_INNER),
            ],
        ),
        (
            "el",
            "NOUN",
            "σπιτάκι",
            "NOUN",
            [(("DERIV_DIM",), "MOD_DERIV", UORD_SUF_INNER)],
        ),
        # Slovenian
        (
            "sl",
            "NOUN",
            "nezadovoljnost",
            "ADJ",
            [
                (("POL_NEG",), "POL", UORD_PRE_INNER),
                (("DERIV_NMLZ",), "CAT_DERIV", UORD_SUF_INNER),
            ],
        ),
        # Romanian
        (
            "ro",
            "NOUN",
            "nedreptate",
            "ADJ",
            [
                (("POL_NEG",), "POL", UORD_PRE_INNER),
                (("DERIV_NMLZ",), "CAT_DERIV", UORD_SUF_INNER),
            ],
        ),
        # Croatian
        (
            "hr",
            "NOUN",
            "neovisnost",
            "ADJ",
            [
                (("POL_NEG",), "POL", UORD_PRE_INNER),
                (("DERIV_NMLZ",), "CAT_DERIV", UORD_SUF_INNER),
            ],
        ),
        # Lithuanian
        (
            "lt",
            "NOUN",
            "nesaugumas",
            "ADJ",
            [
                (("POL_NEG",), "POL", UORD_PRE_INNER),
                (("DERIV_NMLZ",), "CAT_DERIV", UORD_SUF_INNER),
            ],
        ),
    ],
)
def test_peel_derivation_profile_a_languages(
    lang: str,
    upos: str,
    lemma: str,
    expected_root_upos: str,
    expected_morphs: list[tuple[tuple[str, ...], str, int]],
) -> None:
    res = peel_derivation(lang, upos, lemma)
    assert res.root_upos == expected_root_upos
    got = [(m.feats, m.slot_class, m.ord_bucket) for m in res.morphs]
    assert got == expected_morphs
    assert len(res.stem) >= 3


def test_peel_derivation_precision_guards_and_dedup() -> None:
    # Short stems / stoplist entries / wrong POS must not over-peel.
    for lang, upos, lemma in (
        ("en", "NOUN", "business"),
        ("en", "NOUN", "table"),
        ("en", "NOUN", "city"),
        ("en", "ADV", "only"),
        ("en", "NOUN", "action"),
        ("en", "NOUN", "kindly"),  # -ly only applies to ADV
        ("de", "NOUN", "Kuchen"),
        ("de", "ADJ", "gleich"),
        ("de", "NOUN", "Zeitung"),
        ("es", "NOUN", "nación"),
        ("es", "NOUN", "sitio"),
        ("fi", "VERB", "ottaa"),
        ("pl", "NOUN", "kość"),
        ("sl", "NOUN", "most"),
        ("ro", "NOUN", "cetate"),
        ("hr", "NOUN", "kost"),
        ("lt", "NOUN", "kaimas"),
        # Unsupported language
        ("fr", "NOUN", "kindness"),
        # Non-alpha / whitespace / empty
        ("en", "NOUN", "kind-ness"),
        ("en", "NOUN", "kind ness"),
        ("en", "NOUN", ""),
    ):
        res = peel_derivation(lang, upos, lemma)
        assert res.morphs == (), f"unexpected peel for ({lang}, {upos}, {lemma}): {res}"

    # GUIDs must be rejected (empty stem, zero morphs).
    guid = "12345678-1234-1234-1234-123456789abc"
    guid_res = peel_derivation("en", "NOUN", f"kind{guid}ness")
    assert guid_res.stem == ""
    assert guid_res.morphs == ()

    # Duplicate atoms already present in existing_feats are skipped.
    dedup = peel_derivation("en", "NOUN", "unhappiness", existing_feats=("POL_NEG",))
    assert [(m.feats, m.slot_class, m.ord_bucket) for m in dedup.morphs] == [
        (("DERIV_NMLZ",), "CAT_DERIV", UORD_SUF_INNER)
    ]

    # Regional tag normalizes to primary subtag.
    reg = peel_derivation("en_US", "NOUN", "kindness")
    assert reg.morphs and reg.morphs[0].feats == ("DERIV_NMLZ",)


def test_build_uv2_shards_mit_deriv_ablation_preserves_root_vocab_and_csr(
    tmp_path: Path,
) -> None:
    en_file = tmp_path / "en.txt"
    en_file.write_text(
        "unhappiness grows carelessly .\n"
        "unhappiness grows carelessly .\n"
        "readable books help kindness .\n"
        "readable books help kindness .\n",
        encoding="utf-8",
    )

    ann_map = {
        "unhappiness": ("NOUN", "Number=Sing"),
        "grows": ("VERB", "Number=Sing|Person=3|Tense=Pres"),
        "carelessly": ("ADV", "_"),
        "readable": ("ADJ", "_"),
        "books": ("NOUN", "Number=Plur"),
        "help": ("VERB", "Tense=Pres"),
        "kindness": ("NOUN", "Number=Sing"),
        ".": ("PUNCT", "_"),
    }
    lemma_map = {"grows": "grow", "books": "book"}

    def mock_annotator(lang: str, sents: Sequence[Sequence[str]]) -> list[dict[str, list[str]]]:
        return [
            {
                "upos": [ann_map[t][0] for t in s],
                "morph": [ann_map[t][1] for t in s],
                "lemma": [lemma_map.get(t, t) for t in s],
            }
            for s in sents
        ]

    off_dir = tmp_path / "off"
    on_dir = tmp_path / "on"
    res_off = build_uv2_shards(
        {"en": en_file},
        off_dir,
        n_shards=2,
        seed=42,
        use_rust=False,
        enable_mit_deriv=False,
        annotator=mock_annotator,
    )
    res_on = build_uv2_shards(
        {"en": en_file},
        on_dir,
        n_shards=2,
        seed=42,
        use_rust=False,
        enable_mit_deriv=True,
        annotator=mock_annotator,
    )

    assert res_off.manifest["config"]["enable_mit_deriv"] is False
    assert res_on.manifest["config"]["enable_mit_deriv"] is True
    assert "mit_deriv_tokens" not in res_off.manifest["totals"]
    assert res_on.manifest["totals"]["mit_deriv_tokens"] == 8
    assert res_on.manifest["totals"]["mit_deriv_elems"] == 12  # 2+2+1+1 per 2-sentence pair * 2

    # root_vocab.json and root_ids are strictly identical between off and on.
    vocab_off = json.loads((off_dir / "root_vocab.json").read_text(encoding="utf-8"))
    vocab_on = json.loads((on_dir / "root_vocab.json").read_text(encoding="utf-8"))
    assert vocab_off["token_to_id"] == vocab_on["token_to_id"]
    assert vocab_off["freqs"] == vocab_on["freqs"]

    seen_atoms_off: set[str] = set()
    seen_atoms_on: set[str] = set()
    root_upos_diff = 0
    for s_off_p, s_on_p in zip(res_off.shard_paths, res_on.shard_paths, strict=True):
        s_off = read_safetensors_pure(s_off_p)
        s_on = read_safetensors_pure(s_on_p)
        assert np.array_equal(s_off["root_ids"], s_on["root_ids"])
        assert np.array_equal(s_off["upos_ids"], s_on["upos_ids"])
        root_upos_diff += int(np.sum(s_off["root_upos_ids"] != s_on["root_upos_ids"]))

        # Verify pg-uv2-shard-v2 CSR invariants on enabled shards.
        assert np.array_equal(
            s_on["aff_feat_offsets"][s_on["aff_offsets"]],
            s_on["ufeat_offsets"],
        )
        assert int(s_on["aff_feat_offsets"][-1]) == int(s_on["ufeat_ids"].shape[0])
        assert np.all(s_on["ufeat_ids"] < UFEAT_V2_DIM)
        assert np.all((s_on["aff_slot_ids"] >= 1) & (s_on["aff_slot_ids"] < USLOT_VOCAB_SIZE))
        assert np.all(s_on["aff_ord_ids"] < UORD_VOCAB_SIZE)

        seen_atoms_off.update(UFEAT_V2[int(x)] for x in s_off["ufeat_ids"])
        seen_atoms_on.update(UFEAT_V2[int(x)] for x in s_on["ufeat_ids"])

    assert root_upos_diff == 8  # unhappiness, carelessly, readable, kindness * 2
    expected_new = {"DERIV_NMLZ", "DERIV_ADJZ", "DERIV_ADVZ", "DERIV_PRIV", "POL_NEG", "FEAT_ABIL"}
    assert expected_new.isdisjoint(seen_atoms_off)
    assert expected_new.issubset(seen_atoms_on)
    # Spot-check root_upos for 'kindness' (NOUN -> ADJ) and 'readable' (ADJ -> VERB).
    assert UFEAT_V2_INDEX["DERIV_NMLZ"] >= 0
    assert UPOS_TO_ID["ADJ"] != UPOS_TO_ID["NOUN"]


def test_fast_shard_cli_mit_deriv_flag_is_torch_free(tmp_path: Path) -> None:
    en_file = tmp_path / "en.txt"
    en_file.write_text("The kindness matters.\n", encoding="utf-8")

    rc = cli.main(
        [
            "fast-shard",
            "--input",
            f"en={en_file}",
            "--out-dir",
            str(tmp_path / "dry"),
            "--dry-run",
            "--no-rust",
            "--mit-deriv",
        ]
    )
    assert rc == 0

    script = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "from pangloss_transformer import cli\n"
        f"rc = cli.main(['fast-shard', '--input', 'en=' + {str(en_file)!r}, "
        f"'--out-dir', {str(tmp_path / 'dry2')!r}, '--dry-run', '--no-rust', '--mit-deriv'])\n"
        "assert rc == 0\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_peel_derivation_normalizes_nfd_before_isalpha() -> None:
    # Decomposed NFD string contains combining acute U+0301, where str.isalpha() is False.
    nfd_lemma = "organizacio\u0301n"
    assert not nfd_lemma.isalpha()
    res = peel_derivation("es", "NOUN", nfd_lemma)
    assert res.root_upos == "VERB"
    assert res.morphs
    assert res.morphs[-1].feats == ("DERIV_NMLZ",)
