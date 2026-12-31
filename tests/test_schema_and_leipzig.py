"""Unit tests for ``pangloss_transformer.schema`` (PanGloss-U v2 & ``leipzig-uv2-v1``)."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from pangloss_transformer.schema import (
    LEIPZIG_BRIDGE_VERSION,
    UFEAT_V2,
    UFEAT_V2_DIM,
    UFEAT_V2_INDEX,
    UORD_11,
    UORD_COMP_LEFT,
    UORD_INFIX_CIRCUMFIX,
    UORD_PRE_INNER,
    UORD_SUF_INNER,
    UORD_TO_ID,
    UORD_UNORDERED,
    UORD_VOCAB_SIZE,
    UPOS_17,
    UPOS_TO_ID,
    UPOS_VOCAB,
    UPOS_VOCAB_SIZE,
    USLOT_12,
    USLOT_TO_ID,
    USLOT_VOCAB_SIZE,
    MorphElem,
    encode_analysis_to_uv2,
    flatten_to_unordered_bundle,
    has_guid,
    inventory_coverage_stats,
    map_pangloss_to_uv2,
    map_pangloss_to_uv2_leipzig,
    map_smor_to_uv2,
    map_ud_to_uv2,
    parse_leipzig_gloss,
    ud_feats_to_ufeat_ids,
)


@dataclass(frozen=True)
class _Label:
    id: str
    label: str = ""


@dataclass(frozen=True)
class _RootEntry:
    id: str
    cls: str
    pos: str = ""
    glosses: tuple[str, ...] = ()


@dataclass(frozen=True)
class _RootClass:
    id: str
    pos: str = ""


@dataclass(frozen=True)
class _Morpheme:
    id: str
    kind: str = "suffix"
    gloss: str = ""


@dataclass(frozen=True)
class _Slot:
    id: str
    name: str
    side: str = "suf"
    options: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Template:
    id: str
    pos: str = ""
    slots: tuple[_Slot, ...] = ()


@dataclass(frozen=True)
class _Inventory:
    grammar_id: str
    language: str
    pos: tuple[_Label, ...] = ()
    root_classes: tuple[_RootClass, ...] = ()
    roots: tuple[_RootEntry, ...] = ()
    morphemes: tuple[_Morpheme, ...] = ()
    features: tuple[_Label, ...] = ()
    templates: tuple[_Template, ...] = ()


@dataclass(frozen=True)
class _Root:
    id: str
    cls: str
    pos: str = ""
    gloss: str = ""


@dataclass(frozen=True)
class _Layer:
    id: str
    gloss: str = ""
    side: str = "suf"


@dataclass(frozen=True)
class _Analysis:
    root: _Root
    layers: tuple[_Layer, ...] = ()
    pos: str = ""
    features: tuple[str, ...] = ()
    nonheads: tuple[_Root, ...] = ()


# ---------------------------------------------------------------------------------------------
# PanGloss-U v2 Schema Invariants
# ---------------------------------------------------------------------------------------------
def test_schema_vocab_invariants() -> None:
    assert UPOS_VOCAB_SIZE == 21
    assert len(UPOS_VOCAB) == 21
    assert len(UPOS_17) == 17
    assert UPOS_TO_ID["PAD"] == 0
    assert UPOS_TO_ID["NOUN"] >= 4

    assert UFEAT_V2_DIM == 83
    assert len(UFEAT_V2) == 83
    assert len(UFEAT_V2_INDEX) == 83
    assert len(set(UFEAT_V2)) == 83

    assert USLOT_VOCAB_SIZE == 13
    assert len(USLOT_12) == 13
    assert USLOT_TO_ID["PAD"] == 0

    assert UORD_VOCAB_SIZE == 11
    assert len(UORD_11) == 11
    assert UORD_TO_ID["UNORDERED"] == UORD_UNORDERED == 0
    assert UORD_TO_ID["PRE_INNER"] == UORD_PRE_INNER == 1
    assert UORD_TO_ID["SUF_INNER"] == UORD_SUF_INNER == 5
    assert UORD_TO_ID["INFIX_CIRCUMFIX"] == UORD_INFIX_CIRCUMFIX == 9
    assert UORD_TO_ID["COMP_LEFT"] == UORD_COMP_LEFT == 10

    for tok in UPOS_VOCAB + UFEAT_V2 + USLOT_12 + UORD_11:
        assert not has_guid(tok)


def test_morph_elem_validation_and_flatten() -> None:
    elem = MorphElem(feats=("NUM_PL", "CASE_DAT"), slot_class="CASE", ord_bucket=UORD_SUF_INNER)
    assert elem.feat_ids() == (UFEAT_V2_INDEX["NUM_PL"], UFEAT_V2_INDEX["CASE_DAT"])
    assert elem.slot_id() == USLOT_TO_ID["CASE"]

    with pytest.raises(ValueError, match="slot_class"):
        MorphElem(feats=("NUM_SG",), slot_class="PAD")
    with pytest.raises(ValueError, match="ord_bucket"):
        MorphElem(feats=("NUM_SG",), slot_class="NUM_GEN", ord_bucket=99)
    with pytest.raises(ValueError, match="ufeat atom"):
        MorphElem(feats=("NOT_A_FEAT",), slot_class="NUM_GEN")

    flat = flatten_to_unordered_bundle(
        (
            MorphElem(feats=("TENSE_PST",), slot_class="TAM", ord_bucket=UORD_PRE_INNER),
            MorphElem(feats=("ASP_PROG",), slot_class="TAM", ord_bucket=UORD_SUF_INNER),
        )
    )
    assert len(flat) == 1
    assert flat[0].ord_bucket == UORD_UNORDERED
    assert set(flat[0].feats) == {"TENSE_PST", "ASP_PROG"}


def test_ud_mapping_and_ufeat_ids() -> None:
    tok = map_ud_to_uv2(
        "VERB",
        "Mood=Ind|Number=Plur|Person=3|Tense=Past|Polarity=Neg|Person[obj]=1",
        lemma="walk",
    )
    assert tok.upos == "VERB"
    assert tok.upos_id() == UPOS_TO_ID["VERB"]
    assert tok.lemma == "walk"
    assert tok.all_feats() >= {"MOOD_IND", "NUM_PL", "PERS_3", "TENSE_PST", "POL_NEG", "PERS_1"}
    assert tok.all_feats() <= set(UFEAT_V2)

    tags = tok.to_bundle_tags(include_order=False)
    assert tags[0] == "+U:POS_VERB"
    assert "+U:TENSE_PST" in tags

    ids = ud_feats_to_ufeat_ids("Case=Nom|Number=Plur|Gender=Fem")
    expected = tuple(
        sorted(
            (
                UFEAT_V2_INDEX["CASE_NOM"],
                UFEAT_V2_INDEX["NUM_PL"],
                UFEAT_V2_INDEX["FEM"],
            )
        )
    )
    assert ids == expected
    assert ud_feats_to_ufeat_ids("_") == ()
    assert ud_feats_to_ufeat_ids("") == ()

    guid = "12345678-1234-5678-1234-567812345678"
    tok_g = map_ud_to_uv2("NOUN", f"Case=Nom|X={guid}", lemma=guid)
    assert tok_g.skipped_guids == 2
    assert tok_g.lemma == ""
    assert tok_g.all_feats() == {"CASE_NOM"}


def test_to_ufeat_multihot_numpy() -> None:
    np = pytest.importorskip("numpy")
    tok = map_ud_to_uv2("NOUN", "Case=Dat|Number=Plur")
    vec = tok.to_ufeat_multihot()
    assert vec.shape == (UFEAT_V2_DIM,)
    assert vec.dtype == np.float32
    assert vec[UFEAT_V2_INDEX["CASE_DAT"]] == 1.0
    assert vec[UFEAT_V2_INDEX["NUM_PL"]] == 1.0
    assert float(vec.sum()) == 2.0


def test_smor_and_encode_analysis_helpers() -> None:
    tok = map_smor_to_uv2("ge<PREF>mach<V>t<+V><PPast>")
    assert tok.upos == "VERB"
    assert "VF_PTCP" in tok.all_feats()
    assert any(m.ord_bucket == UORD_INFIX_CIRCUMFIX for m in tok.morphs)

    inv = _Inventory(
        grammar_id="test-swh-enc",
        language="swh",
        pos=(_Label(id="p_v", label="v"),),
        root_classes=(_RootClass(id="c_v", pos="p_v"),),
        roots=(_RootEntry(id="r1", cls="c_v", pos="p_v", glosses=("go",)),),
        morphemes=(
            _Morpheme(id="m_sm", kind="prefix", gloss="SM.1SG"),
            _Morpheme(id="m_tam", kind="prefix", gloss="PST"),
        ),
        features=(_Label(id="f_loc", label="loc=yes"),),
    )
    uv2_inv = map_pangloss_to_uv2(inv, lang="swh")
    stats = inventory_coverage_stats(inv, uv2_inv)
    assert stats["guid_leaks"] == 0
    assert stats["pos_mapped"] == 1

    analysis = _Analysis(
        root=_Root(id="r1", cls="c_v", pos="p_v", gloss="go"),
        layers=(
            _Layer(id="m_tam", gloss="PST", side="pre"),
            _Layer(id="m_sm", gloss="SM.1SG", side="pre"),
        ),
        pos="p_v",
        features=("f_loc",),
    )
    enc = encode_analysis_to_uv2(analysis, uv2_inv)
    assert enc.upos == "VERB"
    assert enc.all_feats() >= {"PERS_1", "NUM_SG", "TENSE_PST", "CASE_LOC"}


# ---------------------------------------------------------------------------------------------
# Leipzig Bridge (leipzig-uv2-v1)
# ---------------------------------------------------------------------------------------------
def test_atomic_tags_and_version() -> None:
    assert LEIPZIG_BRIDGE_VERSION == "leipzig-uv2-v1"
    for gloss, expected_feats, expected_slot in (
        ("SG", ("NUM_SG",), "NUM_GEN"),
        ("PL", ("NUM_PL",), "NUM_GEN"),
        ("DU", ("NUM_DU",), "NUM_GEN"),
        ("ACC", ("CASE_ACC",), "CASE"),
        ("DAT", ("CASE_DAT",), "CASE"),
        ("ABL", ("CASE_ABL",), "CASE"),
        ("INS", ("CASE_INS",), "CASE"),
        ("PST", ("TENSE_PST",), "TAM"),
        ("FUT", ("TENSE_FUT",), "TAM"),
        ("AOR", ("TENSE_AOR",), "TAM"),
        ("PROG", ("ASP_PROG",), "TAM"),
        ("PRF", ("ASP_PRF",), "TAM"),
        ("EVID", ("FEAT_EVID",), "TAM"),
        ("NEG", ("POL_NEG",), "POL"),
        ("PASS", ("VOICE_PASS",), "VALENCY"),
        ("CAUS", ("VOICE_CAUS",), "VALENCY"),
        ("NMLZ", ("DERIV_NMLZ",), "CAT_DERIV"),
        ("DIM", ("DERIV_DIM",), "MOD_DERIV"),
    ):
        res = parse_leipzig_gloss(gloss)
        assert res.feats == expected_feats, f"{gloss}: got {res.feats}, expected {expected_feats}"
        assert res.slot_class == expected_slot, (
            f"{gloss}: got {res.slot_class}, expected {expected_slot}"
        )
        assert res.conflicts_dropped == 0
        assert not res.skipped_guid


def test_portmanteaus_and_fused_tags() -> None:
    r_1sg = parse_leipzig_gloss("1SG")
    assert set(r_1sg.feats) == {"PERS_1", "NUM_SG"}
    assert r_1sg.slot_class == "AGR_SUBJ"

    r_3pl_sbj = parse_leipzig_gloss("3PL.SBJ")
    assert set(r_3pl_sbj.feats) == {"PERS_3", "NUM_PL"}
    assert r_3pl_sbj.slot_class == "AGR_SUBJ"

    r_pst_prog = parse_leipzig_gloss("PST.PROG")
    assert set(r_pst_prog.feats) == {"TENSE_PST", "ASP_PROG"}
    assert r_pst_prog.slot_class == "TAM"

    r_pstprog = parse_leipzig_gloss("PSTPROG")
    assert set(r_pstprog.feats) == {"TENSE_PST", "ASP_PROG"}

    r_p1sg = parse_leipzig_gloss("P1SG")
    assert set(r_p1sg.feats) == {"POSS_YES", "PERS_1", "NUM_SG"}
    assert r_p1sg.slot_class == "POSS"

    r_3sf = parse_leipzig_gloss("3SF")
    assert set(r_3sf.feats) == {"PERS_3", "NUM_SG", "FEM"}

    r_3sh = parse_leipzig_gloss("3SH")
    assert set(r_3sh.feats) == {"PERS_3", "NUM_SG", "HUM"}

    r_imp2pl = parse_leipzig_gloss("IMP2PL")
    assert set(r_imp2pl.feats) == {"MOOD_IMP", "PERS_2", "NUM_PL"}

    r_negaor = parse_leipzig_gloss("NEGAOR")
    assert set(r_negaor.feats) == {"POL_NEG", "TENSE_AOR"}

    r_om = parse_leipzig_gloss("3SG.OBJ")
    assert set(r_om.feats) == {"PERS_3", "NUM_SG"}
    assert r_om.slot_class == "AGR_OBJ"


def test_slash_conflict_resolution() -> None:
    for sp in ("SG/PL", "SG / PL", "SG /PL", "SG/ PL"):
        r_sg_pl = parse_leipzig_gloss(sp)
        assert r_sg_pl.feats == (), f"{sp}: got {r_sg_pl.feats}"
        assert r_sg_pl.conflicts_dropped >= 1, f"{sp}: expected conflicts_dropped >= 1"

    for sp in ("1SG/2SG", "1SG / 2SG"):
        r_12sg = parse_leipzig_gloss(sp)
        assert "PERS_1" not in r_12sg.feats
        assert "PERS_2" not in r_12sg.feats
        assert "NUM_SG" in r_12sg.feats
        assert r_12sg.conflicts_dropped == 1

    r_pst_prs = parse_leipzig_gloss("PST / PRS")
    assert r_pst_prs.feats == ()
    assert r_pst_prs.conflicts_dropped == 1

    r_sm = parse_leipzig_gloss("SM.2SG/3/11/14")
    assert "PERS_2" not in r_sm.feats
    assert "PERS_3" not in r_sm.feats
    assert r_sm.slot_class == "AGR_SUBJ"
    assert r_sm.conflicts_dropped >= 1

    r_tense = parse_leipzig_gloss("REL.PST/PRS")
    assert r_tense.feats == ("FEAT_REL",)
    assert r_tense.conflicts_dropped == 1

    r_both = parse_leipzig_gloss("SBJ.2SG/3PL")
    assert r_both.feats == ()
    assert r_both.slot_class == "AGR_SUBJ"
    assert r_both.conflicts_dropped == 2


def test_noun_class_markers_tier1_slot_only() -> None:
    for gloss in (
        "CL1",
        "CL12",
        "NC7",
        "NC.5",
        "AC.1",
        "AC.9/10",
        "PC.4",
        "CL1/2",
        "NC1/2",
        "AC1/2",
        "AC1/3",
        "PC1/2",
        "AC.1.2",
    ):
        res = parse_leipzig_gloss(gloss)
        assert res.feats == (), f"{gloss}: Tier 1 should emit empty feats, got {res.feats}"
        assert res.slot_class == "NUM_GEN", f"{gloss}: expected NUM_GEN, got {res.slot_class}"
        assert res.is_noun_class


@pytest.mark.parametrize(
    "gloss",
    [
        "2/CL1",
        "3/NC2",
        "1/AC2",
        "2/PC1",
        "1/2/CL3",
        "2 / CL1",
        "2/CL.1",
        "CL1/2",
    ],
)
def test_reversed_noun_class_slash_glosses_emit_no_person(gloss: str) -> None:
    res = parse_leipzig_gloss(gloss)
    assert res.feats == (), f"{gloss}: expected empty feats, got {res.feats}"
    assert "PERS_1" not in res.feats
    assert "PERS_2" not in res.feats
    assert "PERS_3" not in res.feats
    assert res.slot_class == "NUM_GEN", f"{gloss}: expected NUM_GEN, got {res.slot_class}"
    assert res.is_noun_class
    assert res.conflicts_dropped == 0


def test_lowercase_grammatical_abbreviations_preserved() -> None:
    assert "MASC" in parse_leipzig_gloss("3SG.m").feats
    assert "FEM" in parse_leipzig_gloss("3SG.f").feats
    assert "NEUT" in parse_leipzig_gloss("3SG.n").feats
    assert "FEAT_INTERR" in parse_leipzig_gloss("PRS.q").feats
    assert parse_leipzig_gloss("AGT.NMLZ.i").feats == ("DERIV_NMLZ",)


def test_delimiters_parentheticals_semicolons_and_allomorphs() -> None:
    r1 = parse_leipzig_gloss("COM+REF.10 (with them (class 10))")
    assert "CASE_COM" in r1.feats

    r2 = parse_leipzig_gloss("CAUS; directional toward")
    assert r2.feats == ("VOICE_CAUS",)
    assert r2.slot_class == "VALENCY"

    r3 = parse_leipzig_gloss("AGT.NMLZ.i")
    assert r3.feats == ("DERIV_NMLZ",)
    assert r3.slot_class == "CAT_DERIV"

    r4 = parse_leipzig_gloss("APPL-loan")
    assert r4.feats == ("VOICE_APPL",)
    assert r4.slot_class == "VALENCY"

    r5 = parse_leipzig_gloss("PST_PROG-1SG")
    assert set(r5.feats) == {"TENSE_PST", "ASP_PROG", "PERS_1", "NUM_SG"}

    r6 = parse_leipzig_gloss("(particle)")
    assert r6.feats == ()


def test_unknown_glosses_and_guid_guard() -> None:
    for unk in ("", "XYZFOO", "HING", "SANDHI", "UNKNOWNGLOSS"):
        res = parse_leipzig_gloss(unk)
        assert res.feats == (), f"{unk}: expected empty feats, got {res.feats}"
        assert not res.skipped_guid
    assert parse_leipzig_gloss("SANDHI").slot_class == "CLITIC"

    g = "12345678-1234-5678-1234-567812345678"
    res_g = parse_leipzig_gloss(f"NMLZ.{g}")
    assert res_g.skipped_guid
    assert res_g.feats == ()


def test_context_disambiguation_n_ind_cons() -> None:
    assert parse_leipzig_gloss("N").feats == ()
    assert "NEUT" in parse_leipzig_gloss("3PL.N").feats
    assert "MOOD_IND" in parse_leipzig_gloss("PRS.IND").feats
    assert parse_leipzig_gloss("IND").feats == ("DEF_IND",)
    assert "ASP_CONS" in parse_leipzig_gloss("PST.CONS").feats
    assert parse_leipzig_gloss("CONS").feats == ("DEF_CONS",)


def test_inventory_mapper_unseen_language_and_overlay() -> None:
    inv = _Inventory(
        grammar_id="test-isl-v1",
        language="isl",
        pos=(_Label(id="p_n", label="n"), _Label(id="p_v", label="v")),
        root_classes=(),
        roots=(_RootEntry(id="r1", cls="c_n", pos="p_n", glosses=("dog",)),),
        morphemes=(
            _Morpheme(id="m1", kind="suffix", gloss="1SG"),
            _Morpheme(id="m2", kind="suffix", gloss="DAT.PL"),
            _Morpheme(id="m3", kind="prefix", gloss="CL1"),
            _Morpheme(id="m4", kind="suffix", gloss="12345678-1234-5678-1234-567812345678"),
            _Morpheme(id="m5", kind="suffix", gloss="XYZZY"),
        ),
        features=(),
        templates=(
            _Template(
                id="t1",
                pos="p_v",
                slots=(_Slot(id="s1", name="SM", side="pre", options=("m3",)),),
            ),
        ),
    )

    uv2, rep = map_pangloss_to_uv2_leipzig(inv, lang="isl", lang_overlay=False)
    uv2.assert_no_guid_leaks()
    assert rep.language == "isl"
    assert rep.bridge_version == LEIPZIG_BRIDGE_VERSION
    assert rep.lang_overlay is False
    assert rep.n_morphs == 5
    assert rep.n_mapped == 2
    assert rep.n_unmapped == 3
    assert rep.n_skipped_guids == 1
    assert set(uv2.morph_map["m1"].feats) == {"PERS_1", "NUM_SG"}
    assert set(uv2.morph_map["m2"].feats) == {"CASE_DAT", "NUM_PL"}
    assert uv2.morph_map["m3"].feats == ()
    assert uv2.morph_map["m3"].slot_class == "NUM_GEN"
    assert uv2.morph_map["m4"].feats == ()
    assert uv2.morph_map["m5"].feats == ()

    swh_inv = _Inventory(
        grammar_id="test-swh-v1",
        language="swh",
        pos=(_Label(id="p_n", label="n"),),
        root_classes=(),
        roots=(),
        morphemes=(
            _Morpheme(id="ac910", kind="prefix", gloss="AC.9/10"),
            _Morpheme(id="ac1", kind="prefix", gloss="AC.1"),
            _Morpheme(id="sm_syn", kind="prefix", gloss="SM.2SG/3/11/14"),
        ),
        features=(),
        templates=(),
    )
    uv2_t1, rep_t1 = map_pangloss_to_uv2_leipzig(swh_inv, lang="swh", lang_overlay=False)
    assert uv2_t1.morph_map["ac1"].feats == ()
    assert uv2_t1.morph_map["ac910"].feats == ()
    assert "PERS_2" not in uv2_t1.morph_map["sm_syn"].feats
    assert "PERS_3" not in uv2_t1.morph_map["sm_syn"].feats
    assert rep_t1.n_conflicts_dropped == 1

    uv2_t2, rep_t2 = map_pangloss_to_uv2_leipzig(swh_inv, lang="swh", lang_overlay=True)
    assert set(uv2_t2.morph_map["ac1"].feats) >= {"ANIM", "HUM", "NUM_SG"}
    assert "NUM_SG" not in uv2_t2.morph_map["ac910"].feats
    assert "NUM_PL" not in uv2_t2.morph_map["ac910"].feats
    assert "PERS_2" not in uv2_t2.morph_map["sm_syn"].feats
    assert "PERS_3" not in uv2_t2.morph_map["sm_syn"].feats
    assert rep_t2.n_conflicts_dropped == 2
