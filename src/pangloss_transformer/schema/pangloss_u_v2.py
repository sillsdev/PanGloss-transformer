"""PanGloss-U v2 universal morphology schema and deterministic mappers.

Bridges three heterogeneous morphological representations into one canonical,
GUID-free schema suitable for universal pretraining of compact masked-morpheme
transformers and universal translation models:

  1. **UD / CoNLL-U** (``map_ud_to_uv2``): unordered feature bundles from Universal
     Dependencies treebanks (English, German, Finnish, Indonesian, Arabic, etc.).
  2. **SMOR / Zmorge** (``map_smor_to_uv2``): ordered German FST analyses with
     prefixes, circumfixes, compounds, derivational chains, and inflection.
  3. **PanGloss MSR** (``map_pangloss_to_uv2``, ``encode_analysis_to_uv2``):
     PanGloss inventory/analysis structures across ``swh``, ``tur``, ``tam``, and
     ``ceb``, with strict UUID/GUID rejection.

Canonical vocabularies (zero raw GUIDs/UUIDs ever):
  * ``UPOS_21``: 4 specials (``PAD``, ``UNK``, ``BOS``, ``EOS``) + 17 UD UPOS tags.
  * ``UFEAT_V2``: 83 canonical UniMorph/UD feature atoms including Gender/Animacy
    (``MASC``, ``FEM``, ``NEUT``, ``ANIM``, ``INAN``, ``HUM``), Definiteness, Degree,
    Austronesian Voice/Focus (``AV_FOC``, ``PV_FOC``, ``LV_FOC``, ``BV_FOC``), and
    Derivational/Compound atoms.
  * ``USLOT_12``: ``PAD`` + 12 universal functional slot classes (= 13 IDs).
  * ``UORD_11``: 11 root-relative order buckets (``0=UNORDERED``, ``1..4=PRE``,
    ``5..8=SUF``, ``9=INFIX/CIRCUMFIX``, ``10=COMP_LEFT``).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

# ---------------------------------------------------------------------------------------------
# Strict UUID / GUID rejection
# ---------------------------------------------------------------------------------------------
_GUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)


def has_guid(text: str) -> bool:
    """Return True if ``text`` contains a raw UUID/GUID substring."""
    return bool(_GUID_RE.search(text or ""))


def _reject_guid(text: str) -> str:
    """Return stripped ``text``, or ``""`` if empty or containing a raw GUID."""
    s = (text or "").strip()
    if not s or has_guid(s):
        return ""
    return s


# ---------------------------------------------------------------------------------------------
# Canonical PanGloss-U v2 Vocabularies
# ---------------------------------------------------------------------------------------------
UPOS_SPECIAL: tuple[str, ...] = ("PAD", "UNK", "BOS", "EOS")
UPOS_17: tuple[str, ...] = (
    "ADJ",
    "ADP",
    "ADV",
    "AUX",
    "CCONJ",
    "DET",
    "INTJ",
    "NOUN",
    "NUM",
    "PART",
    "PRON",
    "PROPN",
    "PUNCT",
    "SCONJ",
    "SYM",
    "VERB",
    "X",
)
UPOS_VOCAB: tuple[str, ...] = UPOS_SPECIAL + UPOS_17
UPOS_TO_ID: dict[str, int] = {tag: i for i, tag in enumerate(UPOS_VOCAB)}
UPOS_17_SET: frozenset[str] = frozenset(UPOS_17)
UPOS_VOCAB_SIZE: int = len(UPOS_VOCAB)  # 21

# 83 canonical UniMorph / UD feature atoms (within 80-84 target window; zero GUIDs).
UFEAT_V2: tuple[str, ...] = (
    # Number (3)
    "NUM_SG",
    "NUM_DU",
    "NUM_PL",
    # Person & Clusivity (5)
    "PERS_1",
    "PERS_2",
    "PERS_3",
    "PERS_INCL",
    "PERS_EXCL",
    # Case (12)
    "CASE_NOM",
    "CASE_ACC",
    "CASE_DAT",
    "CASE_GEN",
    "CASE_LOC",
    "CASE_ABL",
    "CASE_INS",
    "CASE_COM",
    "CASE_VOC",
    "CASE_PAR",
    "CASE_ESS",
    "CASE_TRA",
    # Gender / Animacy (6)
    "MASC",
    "FEM",
    "NEUT",
    "ANIM",
    "INAN",
    "HUM",
    # Definiteness (3)
    "DEF_DEF",
    "DEF_IND",
    "DEF_CONS",
    # Tense (5)
    "TENSE_PRS",
    "TENSE_PST",
    "TENSE_FUT",
    "TENSE_AOR",
    "TENSE_IMP",
    # Aspect (6)
    "ASP_PRF",
    "ASP_PROG",
    "ASP_HAB",
    "ASP_CONS",
    "ASP_PFV",
    "ASP_IPFV",
    # Mood / VerbForm (9)
    "MOOD_IND",
    "MOOD_SBJV",
    "MOOD_OPT",
    "MOOD_IMP",
    "MOOD_COND",
    "MOOD_POT",
    "VF_INF",
    "VF_PTCP",
    "VF_CONV",
    # Polarity (2)
    "POL_POS",
    "POL_NEG",
    # Degree (3)
    "DEG_POS",
    "DEG_CMP",
    "DEG_SUP",
    # Evidentiality / Politeness / Modality (4)
    "FEAT_EVID",
    "POLITE_FORM",
    "FEAT_ABIL",
    "FEAT_NECES",
    # Possession (1) - paired with PERS_*/NUM_* inside a POSS slot MorphElem
    "POSS_YES",
    # Voice / Valency / Austronesian Focus (12)
    "VOICE_ACT",
    "VOICE_PASS",
    "VOICE_MID",
    "VOICE_CAUS",
    "VOICE_APPL",
    "VOICE_STAT",
    "VOICE_REFL",
    "VOICE_RECP",
    "AV_FOC",
    "PV_FOC",
    "LV_FOC",
    "BV_FOC",
    # Derivation / Compound / Discourse / Other (12)
    "DERIV_NMLZ",
    "DERIV_ADJZ",
    "DERIV_VBZ",
    "DERIV_ADVZ",
    "DERIV_DIM",
    "DERIV_AUG",
    "DERIV_PRIV",
    "DERIV_REV",
    "FEAT_REL",
    "FEAT_INTERR",
    "FEAT_COMP",
    "FEAT_REDUP",
)
UFEAT_V2_INDEX: dict[str, int] = {name: i for i, name in enumerate(UFEAT_V2)}
UFEAT_V2_SET: frozenset[str] = frozenset(UFEAT_V2)
UFEAT_V2_DIM: int = len(UFEAT_V2)  # 83

# PAD + 12 universal functional slot classes (= 13 total).
USLOT_12_CLASSES: tuple[str, ...] = (
    "AGR_SUBJ",
    "AGR_OBJ",
    "TAM",
    "CASE",
    "NUM_GEN",
    "POSS",
    "POL",
    "VALENCY",
    "CAT_DERIV",
    "MOD_DERIV",
    "COMP_MOD",
    "CLITIC",
)
USLOT_12: tuple[str, ...] = ("PAD",) + USLOT_12_CLASSES
USLOT_TO_ID: dict[str, int] = {name: i for i, name in enumerate(USLOT_12)}
USLOT_CLASS_SET: frozenset[str] = frozenset(USLOT_12_CLASSES)
USLOT_VOCAB_SIZE: int = len(USLOT_12)  # 13

# 11 root-relative order buckets (0..10).
UORD_11: tuple[str, ...] = (
    "UNORDERED",  # 0 = unordered / fusional (UD-style)
    "PRE_INNER",  # 1 = prefix distance 1 from root
    "PRE_2",  # 2 = prefix distance 2 from root
    "PRE_3",  # 3 = prefix distance 3 from root
    "PRE_OUTER",  # 4 = prefix distance >= 4 from root
    "SUF_INNER",  # 5 = suffix distance 1 from root
    "SUF_2",  # 6 = suffix distance 2 from root
    "SUF_3",  # 7 = suffix distance 3 from root
    "SUF_OUTER",  # 8 = suffix distance >= 4 from root
    "INFIX_CIRCUMFIX",  # 9 = infix or circumfix
    "COMP_LEFT",  # 10 = left-hand compound modifier
)
UORD_TO_ID: dict[str, int] = {name: i for i, name in enumerate(UORD_11)}
UORD_UNORDERED = 0
UORD_PRE_INNER = 1
UORD_PRE_OUTER = 4
UORD_SUF_INNER = 5
UORD_SUF_OUTER = 8
UORD_INFIX_CIRCUMFIX = 9
UORD_COMP_LEFT = 10
UORD_VOCAB_SIZE: int = len(UORD_11)  # 11

# Sanity checks on canonical vocab invariants (locked at import time).
assert UPOS_VOCAB_SIZE == 21
assert 80 <= UFEAT_V2_DIM <= 84
assert USLOT_VOCAB_SIZE == 13
assert UORD_VOCAB_SIZE == 11
assert all(not has_guid(x) for x in UPOS_VOCAB + UFEAT_V2 + USLOT_12 + UORD_11)

SCHEMA_VERSION: str = "pangloss-u-v2.0"


def compute_schema_digest() -> str:
    """Return a deterministic SHA-256 digest of the canonical PanGloss-U v2 vocabularies."""
    payload = [list(UPOS_VOCAB), list(UFEAT_V2), list(USLOT_12), list(UORD_11)]
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


SCHEMA_DIGEST: str = compute_schema_digest()


def validate_schema_identity(
    schema_version: str | None,
    schema_digest: str | None,
    *,
    context: str = "",
) -> None:
    """Fail fast when a shard, manifest, or checkpoint schema disagrees with this build."""
    prefix = f"{context}: " if context else ""
    if schema_version is not None and schema_version != SCHEMA_VERSION:
        raise ValueError(
            f"{prefix}schema_version mismatch: got {schema_version!r}, expected {SCHEMA_VERSION!r}"
        )
    if schema_digest is not None and schema_digest != SCHEMA_DIGEST:
        raise ValueError(
            f"{prefix}schema_digest mismatch: got {schema_digest!r}, expected {SCHEMA_DIGEST!r}"
        )


# ---------------------------------------------------------------------------------------------
# Shared Data Structures
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MorphElem:
    """One universal morpheme / feature-group element."""

    feats: tuple[str, ...]
    slot_class: str
    ord_bucket: int = UORD_UNORDERED

    def __post_init__(self) -> None:
        if self.slot_class not in USLOT_CLASS_SET:
            raise ValueError(f"invalid slot_class {self.slot_class!r}")
        if not (0 <= self.ord_bucket < UORD_VOCAB_SIZE):
            raise ValueError(f"invalid ord_bucket {self.ord_bucket!r}")
        for f in self.feats:
            if f not in UFEAT_V2_SET:
                raise ValueError(f"invalid ufeat atom {f!r}")

    def feat_ids(self) -> tuple[int, ...]:
        return tuple(UFEAT_V2_INDEX[f] for f in self.feats)

    def slot_id(self) -> int:
        return USLOT_TO_ID[self.slot_class]


@dataclass(frozen=True)
class UV2Token:
    """Canonical ``PanGloss-U v2`` representation of one word token."""

    upos: str
    root_upos: str
    morphs: tuple[MorphElem, ...]
    lemma: str = ""
    skipped_guids: int = 0

    def upos_id(self) -> int:
        return UPOS_TO_ID.get(self.upos, UPOS_TO_ID["UNK"])

    def root_upos_id(self) -> int:
        return UPOS_TO_ID.get(self.root_upos, UPOS_TO_ID["UNK"])

    def all_feats(self) -> frozenset[str]:
        out: set[str] = set()
        for m in self.morphs:
            out.update(m.feats)
        return frozenset(out)

    def to_ufeat_multihot(self) -> np.ndarray:
        """Return a float32 multi-hot vector of length ``UFEAT_V2_DIM``.

        Imports ``numpy`` lazily so pure-Python environments can use the schema
        module without requiring NumPy.
        """
        import numpy as np

        vec = np.zeros(UFEAT_V2_DIM, dtype=np.float32)
        for m in self.morphs:
            for f in m.feats:
                vec[UFEAT_V2_INDEX[f]] = 1.0
        return vec

    def to_bundle_tags(self, *, include_order: bool = True) -> list[str]:
        """Emit atomic ``+U:*`` tokens for unordered/ordered tag-bundle consumers."""
        tags = [f"+U:POS_{self.upos}"]
        for m in self.morphs:
            if include_order and m.ord_bucket != UORD_UNORDERED:
                if UORD_PRE_INNER <= m.ord_bucket <= UORD_PRE_OUTER:
                    prefix = "+P:"
                elif UORD_SUF_INNER <= m.ord_bucket <= UORD_SUF_OUTER:
                    prefix = "+S:"
                elif m.ord_bucket == UORD_INFIX_CIRCUMFIX:
                    prefix = "+X:"
                else:
                    prefix = "+C:"
            else:
                prefix = "+U:"
            for f in m.feats:
                tags.append(f"{prefix}{f}")
        return tags


def _make_elem(feats: Sequence[str] | set[str], slot_class: str, ord_bucket: int) -> MorphElem:
    ordered = tuple(sorted(set(feats), key=lambda x: UFEAT_V2_INDEX[x]))
    return MorphElem(feats=ordered, slot_class=slot_class, ord_bucket=ord_bucket)


def _clamp_pre_ord(dist_from_root: int) -> int:
    return min(UORD_PRE_OUTER, max(UORD_PRE_INNER, dist_from_root))


def _clamp_suf_ord(dist_from_root: int) -> int:
    return min(UORD_SUF_OUTER, max(UORD_SUF_INNER, UORD_SUF_INNER + dist_from_root - 1))


def flatten_to_unordered_bundle(morph_elems: Sequence[MorphElem]) -> tuple[MorphElem, ...]:
    """Drop order buckets to ``0`` (``UNORDERED``) and merge atoms within each ``slot_class``.

    Implements the unordered-bundle dropout bridge between ordered SMOR/PanGloss
    chains and flat UD-style feature bundles. Output is strictly deterministic.
    """
    if not morph_elems:
        return ()
    by_slot: dict[str, set[str]] = {}
    for elem in morph_elems:
        bucket = by_slot.setdefault(elem.slot_class, set())
        bucket.update(elem.feats)
    out = [
        _make_elem(feats, slot_class, UORD_UNORDERED)
        for slot_class, feats in sorted(by_slot.items(), key=lambda kv: USLOT_TO_ID[kv[0]])
    ]
    return tuple(out)


# ---------------------------------------------------------------------------------------------
# Mapper 1: UD / CoNLL-U -> PanGloss-U v2
# ---------------------------------------------------------------------------------------------
_UD_CASE: dict[str, str] = {
    "Nom": "CASE_NOM",
    "Acc": "CASE_ACC",
    "Dat": "CASE_DAT",
    "Gen": "CASE_GEN",
    "Loc": "CASE_LOC",
    "Abl": "CASE_ABL",
    "Ins": "CASE_INS",
    "Inst": "CASE_INS",
    "Com": "CASE_COM",
    "Voc": "CASE_VOC",
    "Par": "CASE_PAR",
    "Ess": "CASE_ESS",
    "Tra": "CASE_TRA",
    # Local/spatial case folding into canonical 12-case core
    "Ine": "CASE_LOC",
    "Ade": "CASE_LOC",
    "Ela": "CASE_ABL",
    "Ill": "CASE_DAT",
    "All": "CASE_DAT",
    "Lat": "CASE_DAT",
    "Abe": "DERIV_PRIV",
}

_UD_NUMBER: dict[str, str] = {
    "Sing": "NUM_SG",
    "Dual": "NUM_DU",
    "Plur": "NUM_PL",
    "Ptan": "NUM_PL",
    "Coll": "NUM_PL",
}

_UD_PERSON: dict[str, str] = {
    "0": "PERS_3",
    "1": "PERS_1",
    "2": "PERS_2",
    "3": "PERS_3",
    "4": "PERS_3",
}

_UD_CLUSIVITY: dict[str, str] = {
    "In": "PERS_INCL",
    "Ex": "PERS_EXCL",
}

_UD_GENDER: dict[str, str] = {
    "Masc": "MASC",
    "Fem": "FEM",
    "Neut": "NEUT",
    "Com": "ANIM",
}

_UD_ANIMACY: dict[str, str] = {
    "Anim": "ANIM",
    "Inan": "INAN",
    "Hum": "HUM",
    "Nhum": "ANIM",
}

_UD_DEFINITE: dict[str, str] = {
    "Def": "DEF_DEF",
    "Ind": "DEF_IND",
    "Cons": "DEF_CONS",
    "Spec": "DEF_IND",
}

_UD_TENSE: dict[str, tuple[str, ...]] = {
    "Pres": ("TENSE_PRS",),
    "Past": ("TENSE_PST",),
    "Fut": ("TENSE_FUT",),
    "Aor": ("TENSE_AOR",),
    "Imp": ("TENSE_IMP",),
    "Pqp": ("TENSE_PST", "ASP_PRF"),
}

_UD_ASPECT: dict[str, str] = {
    "Perf": "ASP_PFV",
    "Imp": "ASP_IPFV",
    "Prog": "ASP_PROG",
    "Hab": "ASP_HAB",
    "Iter": "ASP_HAB",
    "Prosp": "TENSE_FUT",
    "Cons": "ASP_CONS",
}

_UD_MOOD: dict[str, str] = {
    "Ind": "MOOD_IND",
    "Sub": "MOOD_SBJV",
    "Jus": "MOOD_SBJV",
    "Qot": "MOOD_SBJV",
    "Opt": "MOOD_OPT",
    "Imp": "MOOD_IMP",
    "Cnd": "MOOD_COND",
    "Pot": "MOOD_POT",
    "Nec": "FEAT_NECES",
}

_UD_VERBFORM: dict[str, tuple[str, str]] = {
    "Inf": ("VF_INF", "TAM"),
    "Sup": ("VF_INF", "TAM"),
    "Part": ("VF_PTCP", "TAM"),
    "Conv": ("VF_CONV", "TAM"),
    "Ger": ("VF_CONV", "TAM"),
    "Vnoun": ("DERIV_NMLZ", "CAT_DERIV"),
}

_UD_POLARITY: dict[str, str] = {
    "Pos": "POL_POS",
    "Neg": "POL_NEG",
}

_UD_DEGREE: dict[str, str] = {
    "Pos": "DEG_POS",
    "Cmp": "DEG_CMP",
    "Sup": "DEG_SUP",
    "Abs": "DEG_SUP",
}

_UD_POLITE: dict[str, str] = {
    "Form": "POLITE_FORM",
    "Elev": "POLITE_FORM",
    "Humb": "POLITE_FORM",
}

_UD_VOICE: dict[str, str] = {
    "Act": "VOICE_ACT",
    "Pass": "VOICE_PASS",
    "Mid": "VOICE_MID",
    "Cau": "VOICE_CAUS",
    "Appl": "VOICE_APPL",
    "Stat": "VOICE_STAT",
    "Rfl": "VOICE_REFL",
    "Rcp": "VOICE_RECP",
    "Afoc": "AV_FOC",
    "Pfoc": "PV_FOC",
    "Lfoc": "LV_FOC",
    "Bfoc": "BV_FOC",
}

_UD_PRONTYPE: dict[str, str] = {
    "Rel": "FEAT_REL",
    "Int": "FEAT_INTERR",
    "Neg": "POL_NEG",
}

_UD_KEY_LAYER_RE = re.compile(r"^([A-Za-z]+)(?:\[([a-z]+)\])?$")
_VERBAL_UPOS = frozenset(("VERB", "AUX"))


def map_ud_to_uv2(
    upos: str,
    feats_str: str = "",
    *,
    root_upos: str | None = None,
    lemma: str = "",
) -> UV2Token:
    """Map a UD/CoNLL-U ``(upos, feats_str)`` pair to a canonical ``UV2Token``.

    All emitted ``MorphElem`` items use ``ord_bucket = 0`` (``UNORDERED``) and are
    grouped by functional ``slot_class`` in deterministic order.
    """
    skipped = 0
    upos_clean = (upos or "").strip().upper()
    if has_guid(upos_clean):
        skipped += 1
        upos_norm = "UNK"
    elif upos_clean in UPOS_17_SET:
        upos_norm = upos_clean
    else:
        upos_norm = "UNK"

    if root_upos is None:
        r_upos_norm = upos_norm
    else:
        rc = root_upos.strip().upper()
        if has_guid(rc):
            skipped += 1
            r_upos_norm = upos_norm
        elif rc in UPOS_17_SET:
            r_upos_norm = rc
        else:
            r_upos_norm = upos_norm

    lemma_clean = _reject_guid(lemma)
    if lemma and not lemma_clean and has_guid(lemma):
        skipped += 1

    raw = (feats_str or "").strip()
    if not raw or raw == "_":
        return UV2Token(
            upos=upos_norm,
            root_upos=r_upos_norm,
            morphs=(),
            lemma=lemma_clean,
            skipped_guids=skipped,
        )

    slots: dict[str, set[str]] = {}

    def put(slot_class: str, atom: str) -> None:
        slots.setdefault(slot_class, set()).add(atom)

    is_verbal = upos_norm in _VERBAL_UPOS

    for part in raw.split("|"):
        part = part.strip()
        if not part or "=" not in part:
            continue
        if has_guid(part):
            skipped += 1
            continue
        key_raw, vals_raw = part.split("=", 1)
        m = _UD_KEY_LAYER_RE.match(key_raw.strip())
        if not m:
            continue
        key, layer = m.group(1), (m.group(2) or "")
        for val in vals_raw.split(","):
            val = val.strip()
            if not val:
                continue
            # Layered features (e.g. Person[psor]=1, Number[psor]=Plur, Person[obj]=3)
            if layer == "psor":
                put("POSS", "POSS_YES")
                if key == "Person" and val in _UD_PERSON:
                    put("POSS", _UD_PERSON[val])
                elif key == "Number" and val in _UD_NUMBER:
                    put("POSS", _UD_NUMBER[val])
                elif key == "Gender" and val in _UD_GENDER:
                    put("POSS", _UD_GENDER[val])
                elif key == "Clusivity" and val in _UD_CLUSIVITY:
                    put("POSS", _UD_CLUSIVITY[val])
                continue
            if layer in ("obj", "iobj", "dat"):
                if key == "Person" and val in _UD_PERSON:
                    put("AGR_OBJ", _UD_PERSON[val])
                elif key == "Number" and val in _UD_NUMBER:
                    put("AGR_OBJ", _UD_NUMBER[val])
                elif key == "Gender" and val in _UD_GENDER:
                    put("AGR_OBJ", _UD_GENDER[val])
                continue
            if layer == "subj":
                if key == "Person" and val in _UD_PERSON:
                    put("AGR_SUBJ", _UD_PERSON[val])
                elif key == "Number" and val in _UD_NUMBER:
                    put("AGR_SUBJ", _UD_NUMBER[val])
                elif key == "Gender" and val in _UD_GENDER:
                    put("AGR_SUBJ", _UD_GENDER[val])
                continue

            if key == "Case":
                atom = _UD_CASE.get(val)
                if atom:
                    put("MOD_DERIV" if atom == "DERIV_PRIV" else "CASE", atom)
            elif key == "Number":
                atom = _UD_NUMBER.get(val)
                if atom:
                    put("AGR_SUBJ" if is_verbal else "NUM_GEN", atom)
            elif key == "Person":
                atom = _UD_PERSON.get(val)
                if atom:
                    put("AGR_SUBJ", atom)
            elif key == "Clusivity":
                atom = _UD_CLUSIVITY.get(val)
                if atom:
                    put("AGR_SUBJ", atom)
            elif key == "Gender":
                atom = _UD_GENDER.get(val)
                if atom:
                    put("AGR_SUBJ" if is_verbal else "NUM_GEN", atom)
            elif key == "Animacy":
                atom = _UD_ANIMACY.get(val)
                if atom:
                    put("NUM_GEN", atom)
            elif key == "Definite":
                atom = _UD_DEFINITE.get(val)
                if atom:
                    put("NUM_GEN", atom)
            elif key == "Tense":
                for atom in _UD_TENSE.get(val, ()):
                    put("TAM", atom)
            elif key == "Aspect":
                atom = _UD_ASPECT.get(val)
                if atom:
                    put("TAM", atom)
            elif key == "Mood":
                atom = _UD_MOOD.get(val)
                if atom:
                    put("TAM", atom)
            elif key == "VerbForm":
                spec = _UD_VERBFORM.get(val)
                if spec:
                    put(spec[1], spec[0])
            elif key == "Polarity":
                atom = _UD_POLARITY.get(val)
                if atom:
                    put("POL", atom)
            elif key == "Degree":
                atom = _UD_DEGREE.get(val)
                if atom:
                    put("MOD_DERIV", atom)
            elif key == "Evident":
                if val in ("Fh", "Nfh"):
                    put("TAM", "FEAT_EVID")
            elif key == "Polite":
                atom = _UD_POLITE.get(val)
                if atom:
                    put("CLITIC", atom)
            elif key == "Poss":
                if val == "Yes":
                    put("POSS", "POSS_YES")
            elif key == "Voice":
                atom = _UD_VOICE.get(val)
                if atom:
                    put("VALENCY", atom)
            elif key == "Reflex":
                if val == "Yes":
                    put("VALENCY", "VOICE_REFL")
            elif key == "PronType":
                atom = _UD_PRONTYPE.get(val)
                if atom:
                    put("POL" if atom == "POL_NEG" else "MOD_DERIV", atom)
            elif key == "Derivation":
                if val in ("Dim", "Min"):
                    put("MOD_DERIV", "DERIV_DIM")
                elif val == "Aug":
                    put("MOD_DERIV", "DERIV_AUG")
                elif val == "Vnoun":
                    put("CAT_DERIV", "DERIV_NMLZ")
                elif val == "Priv":
                    put("MOD_DERIV", "DERIV_PRIV")
            elif key == "PartType" and val == "Neg":
                put("POL", "POL_NEG")

    morphs = tuple(
        _make_elem(feats, sc, UORD_UNORDERED)
        for sc, feats in sorted(slots.items(), key=lambda kv: USLOT_TO_ID[kv[0]])
    )
    return UV2Token(
        upos=upos_norm,
        root_upos=r_upos_norm,
        morphs=morphs,
        lemma=lemma_clean,
        skipped_guids=skipped,
    )


def ud_feats_to_ufeat_ids(feats_str: str, *, upos: str = "X") -> tuple[int, ...]:
    """Map a UD/CoNLL-U feature string to sorted unique canonical ``UFEAT_V2`` IDs."""
    tok = map_ud_to_uv2(upos, feats_str)
    ids = sorted({UFEAT_V2_INDEX[f] for m in tok.morphs for f in m.feats})
    return tuple(ids)


# ---------------------------------------------------------------------------------------------
# Mapper 2: SMOR / Zmorge (German FST) -> PanGloss-U v2
# ---------------------------------------------------------------------------------------------
_SMOR_TAG_RE = re.compile(r"<([^>]+)>")

_SMOR_POS_MAP: dict[str, str] = {
    "NN": "NOUN",
    "N": "NOUN",
    "NPROP": "PROPN",
    "NE": "PROPN",
    "V": "VERB",
    "VV": "VERB",
    "VA": "AUX",
    "VM": "AUX",
    "VFIN": "VERB",
    "ADJ": "ADJ",
    "ADJA": "ADJ",
    "ADJD": "ADJ",
    "ADV": "ADV",
    "PROADV": "ADV",
    "ART": "DET",
    "DET": "DET",
    "DEM": "DET",
    "PDAT": "DET",
    "PIAT": "DET",
    "PPOSAT": "DET",
    "PRO": "PRON",
    "PPER": "PRON",
    "PRF": "PRON",
    "PREL": "PRON",
    "PRELS": "PRON",
    "PIS": "PRON",
    "PDS": "PRON",
    "PPOSS": "PRON",
    "PWS": "PRON",
    "PW": "PRON",
    "INDEF": "PRON",
    "POSS": "PRON",
    "REL": "PRON",
    "INT": "PRON",
    "PREP": "ADP",
    "APPR": "ADP",
    "APPRART": "ADP",
    "POSTP": "ADP",
    "CIRCP": "ADP",
    "KONJ": "CCONJ",
    "KON": "CCONJ",
    "KOUS": "SCONJ",
    "KOUI": "SCONJ",
    "KOKOM": "CCONJ",
    "CARD": "NUM",
    "ORD": "ADJ",
    "NUM": "NUM",
    "PTK": "PART",
    "PTKZU": "PART",
    "PTKNEG": "PART",
    "PTKANT": "PART",
    "PTKA": "PART",
    "INTJ": "INTJ",
    "ITJ": "INTJ",
    "FM": "X",
    "TRUNC": "X",
    "SYM": "SYM",
    "PUNCT": "PUNCT",
}

_SMOR_FEAT_MAP: dict[str, tuple[str, str]] = {
    # Case
    "Nom": ("CASE_NOM", "CASE"),
    "Acc": ("CASE_ACC", "CASE"),
    "Dat": ("CASE_DAT", "CASE"),
    "Gen": ("CASE_GEN", "CASE"),
    # Gender
    "Masc": ("MASC", "NUM_GEN"),
    "Fem": ("FEM", "NUM_GEN"),
    "Neut": ("NEUT", "NUM_GEN"),
    # Number
    "Sg": ("NUM_SG", "NUM_GEN"),
    "Pl": ("NUM_PL", "NUM_GEN"),
    # Person
    "1": ("PERS_1", "AGR_SUBJ"),
    "2": ("PERS_2", "AGR_SUBJ"),
    "3": ("PERS_3", "AGR_SUBJ"),
    # Tense / Mood / VerbForm
    "Pres": ("TENSE_PRS", "TAM"),
    "Past": ("TENSE_PST", "TAM"),
    "Ind": ("MOOD_IND", "TAM"),
    "Subj": ("MOOD_SBJV", "TAM"),
    "Konj": ("MOOD_SBJV", "TAM"),
    "Imp": ("MOOD_IMP", "TAM"),
    "Inf": ("VF_INF", "TAM"),
    "PPast": ("VF_PTCP", "TAM"),
    "PPres": ("VF_PTCP", "TAM"),
    "Zu": ("VF_INF", "TAM"),
    # Degree
    "Pos": ("DEG_POS", "MOD_DERIV"),
    "Comp": ("DEG_CMP", "MOD_DERIV"),
    "Sup": ("DEG_SUP", "MOD_DERIV"),
    # Definiteness
    "Def": ("DEF_DEF", "NUM_GEN"),
    "Indef": ("DEF_IND", "NUM_GEN"),
}

_SMOR_SKIP_TAGS: frozenset[str] = frozenset(
    (
        "St",
        "Wk",
        "Mix",
        "Pred",
        "Attr",
        "Adv",
        "Subst",
        "NoGend",
        "OLDORTH",
        "NEWORTH",
        "CAP",
        "FL",
        "ORTH",
        "-",
    )
)

_SMOR_DERIV_SUFFS: dict[str, tuple[str, str]] = {
    "ung": ("DERIV_NMLZ", "CAT_DERIV"),
    "heit": ("DERIV_NMLZ", "CAT_DERIV"),
    "keit": ("DERIV_NMLZ", "CAT_DERIV"),
    "nis": ("DERIV_NMLZ", "CAT_DERIV"),
    "schaft": ("DERIV_NMLZ", "CAT_DERIV"),
    "tum": ("DERIV_NMLZ", "CAT_DERIV"),
    "ion": ("DERIV_NMLZ", "CAT_DERIV"),
    "er": ("DERIV_NMLZ", "CAT_DERIV"),
    "in": ("DERIV_NMLZ", "CAT_DERIV"),
    "chen": ("DERIV_DIM", "MOD_DERIV"),
    "lein": ("DERIV_DIM", "MOD_DERIV"),
    "lich": ("DERIV_ADJZ", "CAT_DERIV"),
    "ig": ("DERIV_ADJZ", "CAT_DERIV"),
    "isch": ("DERIV_ADJZ", "CAT_DERIV"),
    "bar": ("DERIV_ADJZ", "CAT_DERIV"),
    "sam": ("DERIV_ADJZ", "CAT_DERIV"),
    "haft": ("DERIV_ADJZ", "CAT_DERIV"),
    "los": ("DERIV_PRIV", "CAT_DERIV"),
    "ier": ("DERIV_VBZ", "CAT_DERIV"),
    "weis": ("DERIV_ADVZ", "CAT_DERIV"),
    "weise": ("DERIV_ADVZ", "CAT_DERIV"),
}

_SMOR_NEG_PREFS: frozenset[str] = frozenset(("un", "nicht", "miss", "miß"))
_SMOR_SEPARABLE_PREFS: frozenset[str] = frozenset(
    (
        "ab",
        "an",
        "auf",
        "aus",
        "bei",
        "ein",
        "fort",
        "her",
        "hin",
        "mit",
        "nach",
        "nieder",
        "vor",
        "weg",
        "zu",
        "zurück",
        "zusammen",
    )
)
_SMOR_VERB_PREFS: frozenset[str] = _SMOR_SEPARABLE_PREFS | frozenset(
    (
        "ver",
        "be",
        "ent",
        "emp",
        "er",
        "zer",
        "ge",
        "durch",
        "los",
        "über",
        "um",
        "unter",
        "wider",
        "wieder",
    )
)
_SMOR_PREFIX_TAGS: frozenset[str] = frozenset(("PREF", "VPART", "PREV"))
_SMOR_COMP_POS_TAGS: frozenset[str] = frozenset(
    ("NN", "N", "NPROP", "NE", "ADJ", "V", "ADV", "CARD", "NUM", "TRUNC")
)


def _clean_smor_chunk(text: str) -> str:
    """Collapse SMOR ``a:b`` transducer alignment notation if present."""
    if ":" in text:
        return text.split(":", 1)[0]
    return text


def map_smor_to_uv2(smor_analysis: str) -> UV2Token:
    """Map a Zmorge/SMOR German FST analysis string to a canonical ``UV2Token``.

    Handles:
      * Ordered prefixes (``ver<PREF>``, ``ab<VPART>``, ``un<PREF>`` -> ``ord_bucket 1..4``)
      * Circumfixes (``ge<PREF>...<PPast>`` or unsegmented ``ge...t/en<+V><PPast>`` -> ``9``)
      * Compounds (``Haus<NN>tür<+NN>...`` or ``Haus+tür<+NN>...`` -> ``10``)
      * Derivational suffixes (``mach<V>ung<+NN>...`` -> ``CAT_DERIV``, ``ord_bucket 5``)
      * Inflectional suffixes (``<+V><1><Pl><Pres><Ind>`` -> ``ord_bucket 5..8``)
    """
    raw = (smor_analysis or "").strip()
    if not raw:
        return UV2Token(upos="UNK", root_upos="UNK", morphs=())
    if has_guid(raw):
        return UV2Token(upos="UNK", root_upos="UNK", morphs=(), skipped_guids=1)

    # Parse sequence of (text_before_tag, tag_name) pairs + trailing text
    items: list[tuple[str, str]] = []
    pos = 0
    for m in _SMOR_TAG_RE.finditer(raw):
        seg = _clean_smor_chunk(raw[pos : m.start()]).strip()
        tag = m.group(1).strip()
        items.append((seg, tag))
        pos = m.end()
    tail = _clean_smor_chunk(raw[pos:]).strip()

    # Locate the head POS tag (marked with '+', e.g. '<+NN>', '<+V>', '<+ADJ>')
    head_idx = -1
    for i, (_, tag) in enumerate(items):
        if tag.startswith("+"):
            head_idx = i
            break
    if head_idx < 0:
        for i in range(len(items) - 1, -1, -1):
            if items[i][1] in _SMOR_POS_MAP:
                head_idx = i
                break

    if head_idx < 0:
        return UV2Token(upos="UNK", root_upos="UNK", morphs=(), lemma=raw)

    head_tag = items[head_idx][1].lstrip("+")
    upos = _SMOR_POS_MAP.get(head_tag, "UNK")

    # Separate pre-head structure (prefixes, compounds, derivation) and post-head inflection tags
    pre_items = items[: head_idx + 1]
    infl_tags = [tag for _, tag in items[head_idx + 1 :]]

    # Support explicit '+' compound delimiter inside a segment (e.g. "Haus+tür<+NN>...")
    expanded_pre: list[tuple[str, str]] = []
    for seg, tag in pre_items:
        if "+" in seg:
            parts = [p for p in seg.split("+") if p]
            if not parts:
                expanded_pre.append(("", tag))
                continue
            for p in parts[:-1]:
                expanded_pre.append((p, "COMP"))
            expanded_pre.append((parts[-1], tag))
        else:
            expanded_pre.append((seg, tag))

    # Classify pre-head items into prefixes, compounds, root stem, and derivational suffixes
    root_upos = upos
    prefix_elems: list[MorphElem] = []
    compound_elems: list[MorphElem] = []
    deriv_elems: list[MorphElem] = []
    has_ge_prefix = False
    is_ppast = "PPast" in infl_tags
    lemma_parts: list[str] = []

    raw_pre = expanded_pre[:-1]
    head_seg = expanded_pre[-1][0]

    has_head_deriv = head_seg.lower() in _SMOR_DERIV_SUFFS
    has_explicit_deriv = any(tag in ("SUFF", "DERIV") for _, tag in raw_pre)

    stem_idx = len(raw_pre)
    if (has_head_deriv or has_explicit_deriv) and raw_pre:
        base_idx = len(raw_pre) - 1
        while base_idx > 0:
            bseg, btag = raw_pre[base_idx]
            if bseg.lower() in _SMOR_DERIV_SUFFS or btag in ("SUFF", "DERIV"):
                base_idx -= 1
            else:
                break
        if raw_pre[base_idx][1] not in _SMOR_PREFIX_TAGS and raw_pre[base_idx][1] != "COMP":
            stem_idx = base_idx
    elif raw_pre and (
        raw_pre[-1][1] in ("V", "VV")
        or (
            upos in _VERBAL_UPOS
            and raw_pre[-1][1] not in _SMOR_PREFIX_TAGS
            and raw_pre[-1][1] != "COMP"
        )
    ):
        stem_idx = len(raw_pre) - 1

    left_items = raw_pre[:stem_idx]
    deriv_chain = raw_pre[stem_idx:]

    pure_prefixes: list[tuple[str, str]] = []
    for seg, tag in left_items:
        sl = seg.lower()
        if tag in _SMOR_PREFIX_TAGS:
            if sl == "ge":
                has_ge_prefix = True
            pure_prefixes.append((sl, tag))
            lemma_parts.append(sl)
        elif tag == "COMP" or tag in _SMOR_COMP_POS_TAGS:
            compound_elems.append(_make_elem(("FEAT_COMP",), "COMP_MOD", UORD_COMP_LEFT))
            if seg:
                lemma_parts.append(seg)

    n_pre = len(pure_prefixes)
    for idx_from_left, (sl, _tag) in enumerate(pure_prefixes):
        dist = n_pre - idx_from_left
        if sl == "ge" and is_ppast:
            continue
        if sl in _SMOR_NEG_PREFS and upos in ("ADJ", "NOUN", "ADV"):
            prefix_elems.append(_make_elem(("POL_NEG",), "POL", _clamp_pre_ord(dist)))
        elif sl in _SMOR_VERB_PREFS or upos in ("VERB", "AUX"):
            feats_p = ("FEAT_COMP",) if sl in _SMOR_SEPARABLE_PREFS else ()
            prefix_elems.append(_make_elem(feats_p, "MOD_DERIV", _clamp_pre_ord(dist)))
        else:
            prefix_elems.append(_make_elem((), "MOD_DERIV", _clamp_pre_ord(dist)))

    stem_text = deriv_chain[0][0] if deriv_chain else head_seg
    if is_ppast and not has_ge_prefix and stem_text.lower().startswith("ge") and len(stem_text) > 3:
        has_ge_prefix = True

    suf_dist = 1
    if deriv_chain:
        base_seg, base_tag = deriv_chain[0]
        if base_seg:
            lemma_parts.append(base_seg)
        if base_tag in _SMOR_POS_MAP:
            root_upos = _SMOR_POS_MAP[base_tag]
        for dseg, dtag in deriv_chain[1:]:
            if dseg:
                lemma_parts.append(dseg)
            spec = _SMOR_DERIV_SUFFS.get(dseg.lower())
            if spec:
                deriv_elems.append(_make_elem((spec[0],), spec[1], _clamp_suf_ord(suf_dist)))
                suf_dist += 1
            elif dtag == "SUFF":
                deriv_elems.append(_make_elem((), "CAT_DERIV", _clamp_suf_ord(suf_dist)))
                suf_dist += 1
        hs_l = head_seg.lower()
        if hs_l:
            lemma_parts.append(hs_l)
            spec = _SMOR_DERIV_SUFFS.get(hs_l)
            if spec:
                deriv_elems.append(_make_elem((spec[0],), spec[1], _clamp_suf_ord(suf_dist)))
                suf_dist += 1
    else:
        if head_seg:
            lemma_parts.append(head_seg)
        if tail:
            lemma_parts.append(tail)

    infl_slots: dict[str, set[str]] = {}
    is_verbal = upos in _VERBAL_UPOS
    for tag in infl_tags:
        if tag in _SMOR_SKIP_TAGS or tag in ("SUFF", "DERIV"):
            continue
        spec = _SMOR_FEAT_MAP.get(tag)
        if spec is None:
            continue
        atom, sc = spec
        if is_verbal and sc == "NUM_GEN" and atom.startswith("NUM_"):
            sc = "AGR_SUBJ"
        infl_slots.setdefault(sc, set()).add(atom)

    infl_elems: list[MorphElem] = []
    if is_ppast and has_ge_prefix:
        tam_feats = infl_slots.pop("TAM", set())
        tam_feats.add("VF_PTCP")
        infl_elems.append(_make_elem(tam_feats, "TAM", UORD_INFIX_CIRCUMFIX))

    for sc, feats in sorted(infl_slots.items(), key=lambda kv: USLOT_TO_ID[kv[0]]):
        infl_elems.append(_make_elem(feats, sc, _clamp_suf_ord(suf_dist)))
        suf_dist += 1

    morphs = tuple(compound_elems + prefix_elems + deriv_elems + infl_elems)
    return UV2Token(upos=upos, root_upos=root_upos, morphs=morphs, lemma="".join(lemma_parts))


# ---------------------------------------------------------------------------------------------
# Mapper 3: PanGloss MSR (swh / tur / tam / ceb) -> PanGloss-U v2
# ---------------------------------------------------------------------------------------------
_PG_POS_TO_UPOS: dict[str, str] = {
    "n": "NOUN",
    "noun": "NOUN",
    "kin": "NOUN",
    "foreign": "NOUN",
    "prop": "PROPN",
    "nprop": "PROPN",
    "v": "VERB",
    "verb": "VERB",
    "vdef": "VERB",
    "cop": "AUX",
    "adj": "ADJ",
    "adj.inv": "ADJ",
    "qnt": "ADJ",
    "qnt.inv": "ADJ",
    "adv": "ADV",
    "art": "DET",
    "dem": "DET",
    "pron": "PRON",
    "pro": "PRON",
    "pers": "PRON",
    "rel": "PRON",
    "poss": "PRON",
    "interrog": "PRON",
    "prep": "ADP",
    "assoc": "ADP",
    "pp": "ADP",
    "conj": "CCONJ",
    "conn": "SCONJ",
    "interj": "INTJ",
    "num": "NUM",
    "num.inv": "NUM",
    "num_": "NUM",
    "ptcl": "PART",
    "part": "PART",
    "ptc": "PART",
    "neg.part": "PART",
    "prt": "PART",
    "cmpl": "PART",
    "ltr": "X",
}

_SWH_TAM_FEATS = frozenset(
    (
        "TENSE_PST",
        "TENSE_PRS",
        "TENSE_FUT",
        "ASP_PRF",
        "ASP_HAB",
        "ASP_CONS",
        "ASP_PROG",
        "MOOD_SBJV",
        "MOOD_IMP",
        "MOOD_COND",
        "MOOD_IND",
        "VF_INF",
    )
)
_TAM_CASE_FEATS = frozenset(
    (
        "CASE_ACC",
        "CASE_DAT",
        "CASE_GEN",
        "CASE_LOC",
        "CASE_ABL",
        "CASE_INS",
        "CASE_COM",
        "CASE_VOC",
    )
)
_TAM_VERBAL_FEATS = frozenset(
    (
        "TENSE_PST",
        "TENSE_PRS",
        "TENSE_FUT",
        "ASP_PRF",
        "ASP_PFV",
        "MOOD_COND",
        "MOOD_IMP",
        "MOOD_OPT",
        "VF_INF",
        "VF_PTCP",
        "VF_CONV",
        "FEAT_ABIL",
        "FEAT_NECES",
        "VOICE_STAT",
    )
)
_TAM_POL_BLOCKERS = frozenset(
    ("TENSE_PST", "TENSE_PRS", "TENSE_FUT", "MOOD_IMP", "MOOD_COND", "FEAT_ABIL")
)
_CEB_TAM_FEATS = frozenset(
    (
        "TENSE_FUT",
        "TENSE_PST",
        "ASP_IPFV",
        "ASP_PFV",
        "ASP_PROG",
        "ASP_HAB",
        "MOOD_POT",
        "MOOD_SBJV",
    )
)
_CEB_NMLZ_PHRASES = (
    "nominal",
    "occupational agent",
    "owner of",
    "resident of",
    "native of",
    "household",
    "un-ness",
    "manner or act",
    "place, recipient",
    "things to be",
    "thing/person",
    "local result",
    "measure of being",
    "being (proper noun)",
    "source-listed hin noun",
)
_CEB_ADJ_PHRASES = (
    "characteristic",
    "like a",
    "prone to",
    "having, made of",
    "pertaining to",
    "used for",
)
_CEB_VBZ_PHRASES = (
    "become",
    "strive to have",
    "act intensely",
    "seek to",
    "ask for more",
    "hin get/remove",
    "hin base-forming",
)


def map_pos_to_upos(raw_pos_label: str) -> str | None:
    """Map a human-readable PanGloss POS label to one of the 17 UD UPOS tags.

    Rejects raw UUID/GUID strings unconditionally.
    """
    s = _reject_guid(raw_pos_label).lower()
    if not s:
        return None
    return _PG_POS_TO_UPOS.get(s)


def _split_gloss_tokens(gloss: str) -> list[str]:
    head = gloss.split("(", 1)[0].strip().upper()
    return [p for p in re.split(r"[.\-+/\s;,:]+", head) if p]


def _classify_swh_slot_name(slot_name: str) -> str | None:
    sn = (slot_name or "").upper()
    if not sn or has_guid(sn):
        return None
    if sn.startswith(("S-SM", "S-ASM", "S-NEGSM")):
        return "AGR_SUBJ"
    if sn.startswith("S-OM"):
        return "AGR_OBJ"
    if sn.startswith(("S-NEG", "S-SNEG", "S-INFNEG")):
        return "POL"
    if sn.startswith(("S-TAM", "S-NTAM", "S-HAB", "S-INF", "S-SHA", "S-SIPO", "S-KAS")):
        return "TAM"
    if sn.startswith(("S-NC", "S-AC", "S-PC", "S-INVADJ")):
        return "NUM_GEN"
    if sn.startswith(("S-LOC",)):
        return "CASE"
    if sn.startswith(("S-NAENC", "S-LOCENC", "S-JE", "S-POST", "S-REL")):
        return "CLITIC"
    return None


def _map_swh_morph(gloss: str, slot_name: str = "") -> tuple[set[str], str]:
    feats: set[str] = set()
    slot_class = _classify_swh_slot_name(slot_name) or ""
    gu = gloss.strip().upper()
    head = gu.split("(", 1)[0].strip()
    parts = _split_gloss_tokens(gloss)
    pset = set(parts)

    if "1SG" in head:
        feats.update(("PERS_1", "NUM_SG"))
    if "2SG" in head:
        feats.update(("PERS_2", "NUM_SG"))
    if "3SG" in head:
        feats.update(("PERS_3", "NUM_SG"))
    if "1PL" in head:
        feats.update(("PERS_1", "NUM_PL"))
    if "2PL" in head:
        feats.update(("PERS_2", "NUM_PL"))
    if "3PL" in head:
        feats.update(("PERS_3", "NUM_PL"))
    if "SG" in pset:
        feats.add("NUM_SG")
    if "PL" in pset:
        feats.add("NUM_PL")

    if pset & {"NC", "AC", "PC", "SM", "OM"}:
        if not slot_class:
            if "SM" in pset:
                slot_class = "AGR_SUBJ"
            elif "OM" in pset:
                slot_class = "AGR_OBJ"
            else:
                slot_class = "NUM_GEN"
        nc_nums = [int(p) for p in parts if p.isdigit() and 1 <= int(p) <= 18]
        if any(n in (1, 2) for n in nc_nums):
            feats.update(("ANIM", "HUM"))
        if any(n in (1, 3, 5, 7, 9, 11) for n in nc_nums):
            feats.add("NUM_SG")
        if any(n in (2, 4, 6, 8, 10) for n in nc_nums):
            feats.add("NUM_PL")
        if 15 in nc_nums:
            feats.add("VF_INF")
        if any(n in (16, 17, 18) for n in nc_nums):
            feats.add("CASE_LOC")
        if ("SM" in pset or "OM" in pset) and not (feats & {"PERS_1", "PERS_2", "PERS_3"}):
            feats.add("PERS_3")
        if "1B" in pset or "1C" in pset:
            feats.update(("ANIM", "HUM", "NUM_SG"))
        if any(x in pset for x in ("2B", "2C", "2D")):
            feats.update(("ANIM", "HUM", "NUM_PL"))
        if any(x in pset for x in ("3B", "7B", "11B")):
            feats.add("NUM_SG")
        if "8B" in pset:
            feats.add("NUM_PL")

    if "SM" in pset and not slot_class:
        slot_class = "AGR_SUBJ"
    if "OM" in pset:
        if not slot_class:
            slot_class = "AGR_OBJ"
        feats.add("CASE_ACC")
    if "POSS" in pset:
        feats.add("POSS_YES")
        slot_class = "POSS"
    if "COM+REF" in gu:
        feats.add("CASE_COM")
        slot_class = "CLITIC"
    if "LOC" in pset:
        feats.add("CASE_LOC")
        if not slot_class:
            slot_class = "CASE"

    if "PST" in pset:
        feats.add("TENSE_PST")
    if "PRS" in pset:
        feats.add("TENSE_PRS")
    if "FUT" in pset:
        feats.add("TENSE_FUT")
    if "PRF" in pset or "ALREADY" in pset:
        feats.add("ASP_PRF")
    if "HAB" in pset or "GNO" in pset:
        feats.add("ASP_HAB")
    if "CONS" in pset:
        feats.add("ASP_CONS")
    if "SIT" in pset:
        feats.add("ASP_PROG")
    if "SBJV" in pset:
        feats.add("MOOD_SBJV")
    if "IMP" in pset:
        feats.add("MOOD_IMP")
    if "COND" in pset or "CTRF" in pset:
        feats.add("MOOD_COND")
    if "IND" in pset:
        feats.add("MOOD_IND")
    if "INF" in pset:
        feats.add("VF_INF")

    if "NEG" in pset:
        feats.add("POL_NEG")
        if not slot_class:
            slot_class = "POL"

    for tok, atom in (
        ("PASS", "VOICE_PASS"),
        ("CAUS", "VOICE_CAUS"),
        ("APPL", "VOICE_APPL"),
        ("RECP", "VOICE_RECP"),
        ("REFL", "VOICE_REFL"),
        ("STAT", "VOICE_STAT"),
    ):
        if tok in pset:
            feats.add(atom)
            slot_class = "VALENCY"

    if "NMLZ" in pset or "ABSTR" in pset:
        feats.add("DERIV_NMLZ")
        slot_class = "CAT_DERIV"
    if "MANNER" in pset:
        feats.add("DERIV_ADVZ")
        slot_class = "CAT_DERIV"
    if "REV" in pset:
        feats.add("DERIV_REV")
        slot_class = "MOD_DERIV"

    if "REL" in pset:
        feats.add("FEAT_REL")
        if "OBJ" in pset:
            feats.add("CASE_ACC")
        if "OBL" in pset:
            feats.add("CASE_DAT")
        if not slot_class:
            slot_class = "CLITIC"
    if "HOW" in pset or "INTERROGATIVE" in gu:
        feats.add("FEAT_INTERR")
        slot_class = "CLITIC"

    if not slot_class:
        if feats & _SWH_TAM_FEATS:
            slot_class = "TAM"
        elif feats & {"NUM_SG", "NUM_PL"}:
            slot_class = "NUM_GEN"
        else:
            slot_class = "MOD_DERIV"
    return feats, slot_class


def _map_tam_morph(gloss: str, slot_name: str = "") -> tuple[set[str], str]:
    feats: set[str] = set()
    slot_class = ""
    gu = gloss.strip().upper()
    parts = _split_gloss_tokens(gloss)
    pset = set(parts)

    if pset & {"F", "3SF"}:
        feats.add("FEM")
    if pset & {"M", "3SM"}:
        feats.add("MASC")
    if gu not in ("N.BECOME", "N.DO") and (pset & {"N", "3SN"}):
        feats.update(("NEUT", "INAN"))
    if pset & {"HUM", "RAT", "3SH"}:
        feats.add("HUM")
    if "HON" in pset:
        feats.update(("POLITE_FORM", "HUM"))

    if "1SG" in pset:
        feats.update(("PERS_1", "NUM_SG"))
    if "2SG" in pset:
        feats.update(("PERS_2", "NUM_SG"))
    if pset & {"3SG", "3SF", "3SM", "3SH", "3SN"}:
        feats.update(("PERS_3", "NUM_SG"))
    if "1PL" in pset:
        feats.update(("PERS_1", "NUM_PL"))
    if "2PL" in pset:
        feats.update(("PERS_2", "NUM_PL"))
    if "3PL" in pset:
        feats.update(("PERS_3", "NUM_PL"))
    if "PL" in pset:
        feats.add("NUM_PL")

    for tok, atom in (
        ("ACC", "CASE_ACC"),
        ("DAT", "CASE_DAT"),
        ("FOR", "CASE_DAT"),
        ("GEN", "CASE_GEN"),
        ("OBL", "CASE_GEN"),
        ("LOC", "CASE_LOC"),
        ("ABL", "CASE_ABL"),
        ("INST", "CASE_INS"),
        ("COM", "CASE_COM"),
        ("SOC", "CASE_COM"),
        ("VOC", "CASE_VOC"),
    ):
        if tok in pset:
            feats.add(atom)
    if gu in ("ON", "UPON"):
        feats.add("CASE_LOC")
    if gu in ("BEFORE", "UNTIL"):
        slot_class = "CLITIC"

    if "COMPAR" in pset:
        feats.add("DEG_CMP")
        slot_class = "MOD_DERIV"

    if "PST" in pset:
        feats.add("TENSE_PST")
    if "PRS" in pset:
        feats.add("TENSE_PRS")
    if "FUT" in pset:
        feats.add("TENSE_FUT")
    if "PRF" in pset:
        feats.add("ASP_PRF")
    if "COMPL" in pset:
        feats.add("ASP_PFV")
    if "COND" in pset:
        feats.add("MOOD_COND")
    if "IMP" in pset or "PROHIB" in pset:
        feats.add("MOOD_IMP")
    if "OPT" in pset:
        feats.add("MOOD_OPT")
    if "INF" in pset or "UM" in pset:
        feats.add("VF_INF")
    if pset & {"VPT", "ADN", "RPHEAD"}:
        feats.add("VF_PTCP")
    if "CONV" in pset:
        feats.add("VF_CONV")
    if pset & {"NEG", "PROHIB"}:
        feats.add("POL_NEG")
    if pset & {"PRIV", "WITHOUT"}:
        feats.update(("POL_NEG", "DERIV_PRIV"))
    if "PASS" in pset:
        feats.add("VOICE_PASS")
        slot_class = "VALENCY"
    if "EX" in pset or "EXIST" in pset:
        feats.add("VOICE_STAT")
    if "ABIL" in pset or "PERM" in pset:
        feats.add("FEAT_ABIL")
    if "OBLIG" in pset:
        feats.add("FEAT_NECES")
    if "REL" in pset:
        feats.add("FEAT_REL")
    if "Q" in pset:
        feats.add("FEAT_INTERR")
    if "POSS" in pset:
        feats.add("POSS_YES")
        slot_class = "POSS"

    if pset & {"NMLZ", "VN", "RPNOM"}:
        feats.add("DERIV_NMLZ")
        slot_class = "CAT_DERIV"
    if "ADJ" in pset:
        feats.add("DERIV_ADJZ")
        slot_class = "CAT_DERIV"
    if gu in ("N.BECOME", "N.DO"):
        feats.add("DERIV_VBZ")
        slot_class = "CAT_DERIV"
    if gu in ("ADV.AS", "LIKE", "NEG.ADV"):
        feats.add("DERIV_ADVZ")
        slot_class = "CAT_DERIV"

    if "CLITIC" in pset or "EUPH" in pset or "SANDHI" in pset:
        slot_class = "CLITIC"

    if not slot_class:
        if "CASE" in (slot_name or "").upper() or (feats & _TAM_CASE_FEATS):
            slot_class = "CASE"
        elif feats & {"PERS_1", "PERS_2", "PERS_3"}:
            slot_class = "AGR_SUBJ"
        elif "POL_NEG" in feats and not (feats & _TAM_POL_BLOCKERS):
            slot_class = "POL"
        elif feats & _TAM_VERBAL_FEATS:
            slot_class = "TAM"
        elif feats & {"NUM_PL", "MASC", "FEM", "NEUT", "HUM"}:
            slot_class = "NUM_GEN"
        else:
            slot_class = "MOD_DERIV"
    return feats, slot_class


_TUR_GLOSS_MAP: dict[str, tuple[tuple[str, ...], str]] = {
    "PL": (("NUM_PL",), "NUM_GEN"),
    "1SG": (("PERS_1", "NUM_SG"), "AGR_SUBJ"),
    "2SG": (("PERS_2", "NUM_SG"), "AGR_SUBJ"),
    "1PL": (("PERS_1", "NUM_PL"), "AGR_SUBJ"),
    "2PL": (("PERS_2", "NUM_PL"), "AGR_SUBJ"),
    "3PL": (("PERS_3", "NUM_PL"), "AGR_SUBJ"),
    "P1SG": (("POSS_YES", "PERS_1", "NUM_SG"), "POSS"),
    "P2SG": (("POSS_YES", "PERS_2", "NUM_SG"), "POSS"),
    "P3SG": (("POSS_YES", "PERS_3", "NUM_SG"), "POSS"),
    "P1PL": (("POSS_YES", "PERS_1", "NUM_PL"), "POSS"),
    "P2PL": (("POSS_YES", "PERS_2", "NUM_PL"), "POSS"),
    "P3PL": (("POSS_YES", "PERS_3", "NUM_PL"), "POSS"),
    "ACC": (("CASE_ACC",), "CASE"),
    "DAT": (("CASE_DAT",), "CASE"),
    "GEN": (("CASE_GEN",), "CASE"),
    "LOC": (("CASE_LOC",), "CASE"),
    "ABL": (("CASE_ABL",), "CASE"),
    "INS": (("CASE_INS",), "CASE"),
    "DIKTAN": (("CASE_ABL", "VF_PTCP"), "TAM"),
    "PAST": (("TENSE_PST",), "TAM"),
    "FUT": (("TENSE_FUT",), "TAM"),
    "ACAK": (("TENSE_FUT", "VF_PTCP"), "TAM"),
    "AOR": (("TENSE_AOR",), "TAM"),
    "PROG": (("ASP_PROG",), "TAM"),
    "PRF": (("ASP_PRF",), "TAM"),
    "MIS": (("ASP_PRF", "FEAT_EVID"), "TAM"),
    "EVID": (("FEAT_EVID",), "TAM"),
    "COND": (("MOOD_COND",), "TAM"),
    "IMP2PL": (("MOOD_IMP", "PERS_2", "NUM_PL"), "TAM"),
    "IMP3SG": (("MOOD_IMP", "PERS_3", "NUM_SG"), "TAM"),
    "IMP3PL": (("MOOD_IMP", "PERS_3", "NUM_PL"), "TAM"),
    "OPT1SG": (("MOOD_OPT", "PERS_1", "NUM_SG"), "TAM"),
    "OPT2SG": (("MOOD_OPT", "PERS_2", "NUM_SG"), "TAM"),
    "OPT1PL": (("MOOD_OPT", "PERS_1", "NUM_PL"), "TAM"),
    "OPT2PL": (("MOOD_OPT", "PERS_2", "NUM_PL"), "TAM"),
    "INF": (("VF_INF",), "TAM"),
    "AN": (("VF_PTCP", "FEAT_REL"), "TAM"),
    "DIK": (("VF_PTCP",), "TAM"),
    "IP": (("VF_CONV",), "TAM"),
    "ARAK": (("VF_CONV",), "TAM"),
    "KEN": (("VF_CONV",), "TAM"),
    "INCA": (("VF_CONV",), "TAM"),
    "INCAYA": (("VF_CONV",), "TAM"),
    "DIKCA": (("VF_CONV",), "TAM"),
    "MADAN": (("VF_CONV", "POL_NEG"), "TAM"),
    "NEG": (("POL_NEG",), "POL"),
    "NEGAOR": (("POL_NEG", "TENSE_AOR"), "TAM"),
    "NEGABIL": (("POL_NEG", "FEAT_ABIL"), "TAM"),
    "NABIL": (("FEAT_ABIL",), "TAM"),
    "NABILABIL": (("FEAT_ABIL",), "TAM"),
    "NABILNEGAOR": (("POL_NEG", "FEAT_ABIL", "TENSE_AOR"), "TAM"),
    "NABILMADAN": (("POL_NEG", "FEAT_ABIL", "VF_CONV"), "TAM"),
    "ABIL": (("FEAT_ABIL",), "TAM"),
    "NECES": (("FEAT_NECES",), "TAM"),
    "PASS": (("VOICE_PASS",), "VALENCY"),
    "CAUS": (("VOICE_CAUS",), "VALENCY"),
    "MA": (("DERIV_NMLZ",), "CAT_DERIV"),
    "LIK": (("DERIV_NMLZ",), "CAT_DERIV"),
    "CI": (("DERIV_NMLZ",), "CAT_DERIV"),
    "A": (("DERIV_NMLZ",), "CAT_DERIV"),
    "SIZ": (("POL_NEG", "DERIV_PRIV", "DERIV_ADJZ"), "CAT_DERIV"),
    "LI": (("DERIV_ADJZ",), "CAT_DERIV"),
    "ALI": (("DERIV_ADJZ",), "CAT_DERIV"),
    "KI": (("FEAT_REL", "DERIV_ADJZ"), "MOD_DERIV"),
    "CA": (("DERIV_ADVZ",), "CAT_DERIV"),
    "DIR": (("MOOD_IND", "PERS_3"), "TAM"),
    "DIRLAR": (("MOOD_IND", "PERS_3", "NUM_PL"), "TAM"),
    "TITLE": (("POLITE_FORM",), "CLITIC"),
}


def _map_tur_morph(gloss: str, _slot_name: str = "") -> tuple[set[str], str]:
    gu = gloss.strip().upper()
    spec = _TUR_GLOSS_MAP.get(gu)
    if spec is not None:
        return set(spec[0]), spec[1]
    return set(), "MOD_DERIV"


def _map_ceb_morph(gloss: str, slot_name: str = "") -> tuple[set[str], str]:
    feats: set[str] = set()
    slot_class = ""
    gs = gloss.strip()
    gu = gs.upper()
    gl = gs.lower()
    parts = _split_gloss_tokens(gs)
    pset = set(parts)

    if "INSTR" in pset or "INST" in pset:
        if "NMLZ" in pset:
            feats.add("DERIV_NMLZ")
            slot_class = "CAT_DERIV"
        else:
            feats.update(("BV_FOC", "VOICE_PASS"))
            slot_class = "VALENCY"
    elif "LOC" in pset and "PASS" in pset:
        feats.update(("LV_FOC", "VOICE_PASS"))
        slot_class = "VALENCY"
    elif "DIR" in pset and "PASS" in pset:
        feats.update(("PV_FOC", "VOICE_PASS"))
        slot_class = "VALENCY"
    elif "PASS" in pset or "L-UN" in gu:
        feats.update(("PV_FOC", "VOICE_PASS"))
        slot_class = "VALENCY"
    elif "L-AN" in gu:
        feats.update(("LV_FOC", "VOICE_PASS"))
        slot_class = "VALENCY"
    elif pset & {"ACT", "UM", "AGT"} or "PANGA" in gu or "PANI" in gu:
        if "NMLZ" not in pset:
            feats.update(("AV_FOC", "VOICE_ACT"))
            slot_class = "VALENCY"
    elif gl == "-in- (verb base)":
        feats.update(("PV_FOC", "VOICE_PASS"))
        slot_class = "VALENCY"

    if pset & {"FUT", "IRR"} or "irrealis" in gl or "about to" in gl or "non-past" in gl:
        feats.add("TENSE_FUT")
    if pset & {"PST", "PAST", "REAL"} or "realis" in gl or "volitional past" in gl:
        feats.add("TENSE_PST")
    if "DUR" in pset:
        feats.add("ASP_IPFV")
    if "PUNC" in pset or "completed" in gl:
        feats.add("ASP_PFV")
    if "PROG" in pset:
        feats.add("ASP_PROG")
    if pset & {"HAB", "HABIT", "TEND"} or "fond of" in gl:
        feats.add("ASP_HAB")
    if pset & {"POT", "ACCID"} or "involuntarily" in gl:
        feats.add("MOOD_POT")
    if "SUBJ" in pset:
        feats.add("MOOD_SBJV")
    if pset & {"STAT", "STATE"} or "state" in gl:
        feats.add("VOICE_STAT")
    if pset & {"RECIP", "RECP"} or "with others" in gl:
        feats.add("VOICE_RECP")
    if "CAUS" in pset or gu.startswith("PAKA "):
        feats.add("VOICE_CAUS")
        slot_class = "VALENCY"
    if pset & {"PLUR", "PLURAL"} or "in lots" in gl:
        feats.add("NUM_PL")
    if pset & {"RED", "REDUP"} or "CULU" in pset:
        feats.add("FEAT_REDUP")
        if "CULU" in pset:
            feats.add("DERIV_DIM")
    if pset & {"SUPERL"} or "strong.deg" in gl or "the most" in gl or "heart of" in gl:
        feats.add("DEG_SUP")
    if "ORD" in pset:
        feats.add("DERIV_ADJZ")
        slot_class = "CAT_DERIV"
    if "NMLZ" in pset or any(k in gl for k in _CEB_NMLZ_PHRASES):
        feats.add("DERIV_NMLZ")
        slot_class = "CAT_DERIV"
    if "ADJ" in pset or any(k in gl for k in _CEB_ADJ_PHRASES):
        feats.add("DERIV_ADJZ")
        slot_class = "CAT_DERIV"
    if "VBLZ" in pset or any(k in gl for k in _CEB_VBZ_PHRASES):
        feats.add("DERIV_VBZ")
        slot_class = "CAT_DERIV"
    if "in (adjective) manner" in gl:
        feats.add("DERIV_ADVZ")
        slot_class = "CAT_DERIV"
    if any(k in gl for k in ("un-, non-", "non-, un-", "anti-, against")):
        feats.update(("POL_NEG", "DERIV_PRIV"))
        slot_class = "POL"
    if any(k in gl for k in ("particle", "deic", "linker", "and, a")) or gl == "sa":
        slot_class = "CLITIC"
    if "each, every" in gl:
        feats.add("NUM_SG")
        slot_class = "MOD_DERIV"
    if "fellow" in gl or "vice-, deputy" in gl:
        slot_class = "MOD_DERIV"

    if not slot_class:
        sn = (slot_name or "").upper()
        if "PASSIVE" in sn:
            slot_class = "VALENCY"
        elif "DEIC" in sn:
            slot_class = "CLITIC"
        elif "MA-ADJ" in sn:
            feats.add("DERIV_ADJZ")
            slot_class = "CAT_DERIV"
        elif "VOICE-ASPECT" in sn or "PANGA" in sn:
            slot_class = "TAM"
        elif feats & _CEB_TAM_FEATS:
            slot_class = "TAM"
        elif "NUM_PL" in feats:
            slot_class = "NUM_GEN"
        else:
            slot_class = "MOD_DERIV"
    return feats, slot_class


def _map_non_guid_feature(feat_label: str) -> tuple[str, ...]:
    fl = _reject_guid(feat_label).lower()
    if not fl or fl == "=":
        return ()
    if fl == "num=sg":
        return ("NUM_SG",)
    if fl == "num=pl":
        return ("NUM_PL",)
    if fl == "tam=pst":
        return ("TENSE_PST",)
    if fl == "tam=prs":
        return ("TENSE_PRS",)
    if fl == "tam=fut":
        return ("TENSE_FUT",)
    if fl == "tam=prf":
        return ("ASP_PRF",)
    if fl in ("tam=cond", "tam=ctrf"):
        return ("MOOD_COND",)
    if fl == "vform=inf":
        return ("VF_INF",)
    if fl == "obj=obj":
        return ("CASE_ACC",)
    if fl == "vvoice=act":
        return ("AV_FOC", "VOICE_ACT")
    if fl in ("vvoice=pass", "wpass=yes"):
        return ("PV_FOC", "VOICE_PASS")
    if fl == "pvfocus=direct":
        return ("PV_FOC",)
    if fl == "pvfocus=local":
        return ("LV_FOC",)
    if fl == "pvfocus=instrumental":
        return ("BV_FOC",)
    if fl == "pvmood=real":
        return ("TENSE_PST",)
    if fl == "pvmood=subj":
        return ("MOOD_SBJV",)
    if fl == "wdur=yes":
        return ("ASP_IPFV",)
    if fl == "wpunc=yes":
        return ("ASP_PFV",)
    if fl == "wpot=yes":
        return ("MOOD_POT",)
    if fl == "wmagka=yes":
        return ("VOICE_STAT",)
    if fl == "acond=yes":
        return ("MOOD_COND",)
    if fl == "loc=yes":
        return ("CASE_LOC",)
    if fl == "gen=g1/2":
        return ("ANIM", "HUM")
    return ()


@dataclass(frozen=True)
class PanGlossUV2Inventory:
    """GUID-free ``PanGloss-U v2`` projection of a PanGloss MSR inventory."""

    language: str
    grammar_id: str
    pos_map: dict[str, str]
    morph_map: dict[str, MorphElem]
    slot_map: dict[str, tuple[str, int]]
    feat_map: dict[str, tuple[str, ...]]
    root_upos_map: dict[str, str]
    skipped_guid_count: int = 0

    def assert_no_guid_leaks(self) -> None:
        """Raise ``AssertionError`` if any mapped value contains a raw UUID/GUID."""
        for k, v in self.pos_map.items():
            assert not has_guid(v), f"GUID leaked in pos_map[{k!r}]={v!r}"
        for k, elem in self.morph_map.items():
            assert not has_guid(elem.slot_class), f"GUID leaked in morph_map[{k!r}].slot_class"
            for f in elem.feats:
                assert not has_guid(f), f"GUID leaked in morph_map[{k!r}].feats={f!r}"
        for k, (sc, _) in self.slot_map.items():
            assert not has_guid(sc), f"GUID leaked in slot_map[{k!r}]={sc!r}"
        for k, fts in self.feat_map.items():
            for f in fts:
                assert not has_guid(f), f"GUID leaked in feat_map[{k!r}]={f!r}"
        for k, v in self.root_upos_map.items():
            assert not has_guid(v), f"GUID leaked in root_upos_map[{k!r}]={v!r}"


def _infer_pangloss_lang(inv: Any) -> str:
    lang = (inv.language or "").strip().lower()
    if lang in ("swh", "tur", "tam", "ceb"):
        return lang
    labels = {p.label.lower() for p in inv.pos}
    if "nprop" in labels or "cmpl" in labels:
        return "ceb"
    if "num_" in labels or "prop" in labels:
        return "tur"
    if "neg.part" in labels:
        return "tam"
    return "swh"


_LANG_MORPH_MAPPERS = {
    "swh": _map_swh_morph,
    "tur": _map_tur_morph,
    "tam": _map_tam_morph,
    "ceb": _map_ceb_morph,
}

_TAM_SLOT_KEYWORDS = ("TENSE", "ASP", "MODAL", "OPT", "IMP", "COND", "INF", "VPT", "REL", "PANGA")


def map_pangloss_to_uv2(
    inventory: Any,
    *,
    lang: str | None = None,
) -> PanGlossUV2Inventory:
    """Deterministically map a PanGloss MSR inventory into ``PanGloss-U v2``.

    Accepts any MSR v1 inventory object exposing ``language``, ``grammar_id``,
    ``pos``, ``templates``, ``morphemes``, ``features``, ``root_classes``, and
    ``roots``. Strictly rejects raw UUID/GUID strings in all emitted values.
    """
    lang_code = (lang or _infer_pangloss_lang(inventory)).strip().lower()
    if lang_code not in _LANG_MORPH_MAPPERS:
        raise ValueError(
            f"unsupported PanGloss language {lang_code!r}; "
            f"expected one of {tuple(_LANG_MORPH_MAPPERS)}"
        )
    morph_mapper = _LANG_MORPH_MAPPERS[lang_code]

    skipped_guids = 0

    pos_map: dict[str, str] = {}
    for p in inventory.pos:
        upos = map_pos_to_upos(p.label)
        if upos is not None:
            pos_map[p.id] = upos
        elif has_guid(p.label):
            skipped_guids += 1

    slot_map: dict[str, tuple[str, int]] = {}
    morph_default_slot: dict[str, tuple[str, int]] = {}
    for tmpl in inventory.templates:
        pre_count = 0
        suf_count = 0
        for s in tmpl.slots:
            if s.side == "pre":
                pre_count += 1
                ord_b = _clamp_pre_ord(pre_count)
            elif s.side == "suf":
                suf_count += 1
                ord_b = _clamp_suf_ord(suf_count)
            else:
                ord_b = UORD_INFIX_CIRCUMFIX
            sc = _classify_swh_slot_name(s.name) if lang_code == "swh" else None
            if sc is None:
                sn = (s.name or "").upper()
                if "CLITIC" in sn or "DEIC" in sn:
                    sc = "CLITIC"
                elif "CASE" in sn:
                    sc = "CASE"
                elif "PASS" in sn or "VOICE" in sn:
                    sc = "VALENCY"
                elif "NEG" in sn:
                    sc = "POL"
                elif "POSS" in sn:
                    sc = "POSS"
                elif "PLURAL" in sn:
                    sc = "NUM_GEN"
                elif "NMLZ" in sn or "MA-ADJ" in sn:
                    sc = "CAT_DERIV"
                elif any(k in sn for k in _TAM_SLOT_KEYWORDS):
                    sc = "TAM"
                elif "PERSON" in sn or "PNG" in sn or "3PL" in sn:
                    sc = "AGR_SUBJ"
                else:
                    sc = "MOD_DERIV"
            slot_map[s.id] = (sc, ord_b)
            for opt_mid in s.options:
                if opt_mid not in morph_default_slot:
                    morph_default_slot[opt_mid] = (s.name, ord_b)

    morph_map: dict[str, MorphElem] = {}
    for m in inventory.morphemes:
        gloss_raw = m.gloss or ""
        if has_guid(gloss_raw):
            skipped_guids += 1
            gloss_clean = ""
        else:
            gloss_clean = gloss_raw.strip()

        slot_name, tmpl_ord = morph_default_slot.get(m.id, ("", 0))
        if gloss_clean:
            feats, sc = morph_mapper(gloss_clean, slot_name)
        else:
            feats, sc = set(), "MOD_DERIV"

        if m.kind in ("infix", "circumfix"):
            ord_b = UORD_INFIX_CIRCUMFIX
        elif m.kind == "compound":
            ord_b = UORD_COMP_LEFT
            feats.add("FEAT_COMP")
            sc = "COMP_MOD"
        elif tmpl_ord > 0:
            ord_b = tmpl_ord
        elif m.kind == "prefix":
            ord_b = UORD_PRE_INNER
        elif m.kind == "clitic":
            ord_b = UORD_SUF_OUTER
            if sc == "MOD_DERIV":
                sc = "CLITIC"
        else:
            ord_b = UORD_SUF_INNER

        morph_map[m.id] = _make_elem(feats, sc, ord_b)

    feat_map: dict[str, tuple[str, ...]] = {}
    for f in inventory.features:
        if has_guid(f.label):
            skipped_guids += 1
            continue
        atoms = _map_non_guid_feature(f.label)
        if atoms:
            feat_map[f.id] = atoms

    cls_pos = {c.id: c.pos for c in inventory.root_classes}
    root_upos_map: dict[str, str] = {}
    for r in inventory.roots:
        raw_p = r.pos or cls_pos.get(r.cls, "")
        if raw_p in pos_map:
            root_upos_map[r.id] = pos_map[raw_p]

    uv2_inv = PanGlossUV2Inventory(
        language=lang_code,
        grammar_id=inventory.grammar_id,
        pos_map=pos_map,
        morph_map=morph_map,
        slot_map=slot_map,
        feat_map=feat_map,
        root_upos_map=root_upos_map,
        skipped_guid_count=skipped_guids,
    )
    uv2_inv.assert_no_guid_leaks()
    return uv2_inv


def encode_analysis_to_uv2(
    analysis: Any,
    uv2_inv: PanGlossUV2Inventory,
) -> UV2Token:
    """Encode a single PanGloss MSR analysis object into a ``UV2Token``."""
    skipped = 0
    upos = uv2_inv.pos_map.get(analysis.pos, "UNK")
    root_upos = (
        uv2_inv.root_upos_map.get(analysis.root.id)
        or uv2_inv.pos_map.get(analysis.root.pos)
        or upos
    )
    if has_guid(upos) or has_guid(root_upos):
        skipped += 1
        upos = "UNK"
        root_upos = "UNK"

    pre_dist = 0
    suf_dist = 0
    elems: list[MorphElem] = []
    for lyr in analysis.layers:
        base = uv2_inv.morph_map.get(lyr.id)
        if base is None:
            if has_guid(lyr.gloss):
                skipped += 1
            continue
        if base.ord_bucket in (UORD_INFIX_CIRCUMFIX, UORD_COMP_LEFT):
            ord_b = base.ord_bucket
        elif lyr.side == "pre":
            pre_dist += 1
            ord_b = _clamp_pre_ord(pre_dist)
        elif lyr.side == "other":
            ord_b = UORD_INFIX_CIRCUMFIX
        else:
            suf_dist += 1
            ord_b = _clamp_suf_ord(suf_dist)
        elems.append(_make_elem(base.feats, base.slot_class, ord_b))

    for _nh in analysis.nonheads:
        elems.append(_make_elem(("FEAT_COMP",), "COMP_MOD", UORD_COMP_LEFT))

    existing = {f for e in elems for f in e.feats}
    extra_feats: set[str] = set()
    for fid in analysis.features:
        mapped = uv2_inv.feat_map.get(fid)
        if mapped:
            for a in mapped:
                if a not in existing:
                    extra_feats.add(a)
        elif has_guid(fid):
            skipped += 1
    if extra_feats:
        elems.append(_make_elem(extra_feats, "MOD_DERIV", UORD_UNORDERED))

    lemma = _reject_guid(analysis.root.gloss)
    return UV2Token(
        upos=upos,
        root_upos=root_upos,
        morphs=tuple(elems),
        lemma=lemma,
        skipped_guids=skipped,
    )


def inventory_coverage_stats(inv: Any, uv2_inv: PanGlossUV2Inventory) -> dict[str, Any]:
    """Compute exact deterministic mapping coverage and GUID-leak audit for an inventory."""
    uv2_inv.assert_no_guid_leaks()
    pos_total = len(inv.pos)
    pos_mapped = len(uv2_inv.pos_map)

    morph_total = len(inv.morphemes)
    morph_nonempty = sum(1 for m in inv.morphemes if _reject_guid(m.gloss))
    morph_nonempty_mapped = sum(
        1 for m in inv.morphemes if _reject_guid(m.gloss) and m.id in uv2_inv.morph_map
    )
    morph_nonempty_with_ufeat = sum(
        1
        for m in inv.morphemes
        if _reject_guid(m.gloss)
        and m.id in uv2_inv.morph_map
        and len(uv2_inv.morph_map[m.id].feats) > 0
    )

    all_slots = [s for t in inv.templates for s in t.slots]
    slot_total = len(all_slots)
    slot_mapped = sum(1 for s in all_slots if s.id in uv2_inv.slot_map)

    cls_pos = {c.id: c.pos for c in inv.root_classes}
    roots_with_pos = sum(1 for r in inv.roots if (r.pos or cls_pos.get(r.cls, "")))
    roots_mapped = len(uv2_inv.root_upos_map)

    return {
        "lang": uv2_inv.language,
        "grammar_id": uv2_inv.grammar_id,
        "pos_mapped": pos_mapped,
        "pos_total": pos_total,
        "pos_coverage": round(pos_mapped / max(1, pos_total), 4),
        "morph_nonempty_mapped": morph_nonempty_mapped,
        "morph_nonempty_total": morph_nonempty,
        "morph_nonempty_with_ufeat": morph_nonempty_with_ufeat,
        "morph_total": morph_total,
        "morph_slot_coverage": round(morph_nonempty_mapped / max(1, morph_nonempty), 4),
        "morph_ufeat_coverage": round(morph_nonempty_with_ufeat / max(1, morph_nonempty), 4),
        "slot_mapped": slot_mapped,
        "slot_total": slot_total,
        "slot_coverage": round(slot_mapped / max(1, slot_total), 4),
        "roots_mapped": roots_mapped,
        "roots_with_pos": roots_with_pos,
        "root_upos_coverage": round(roots_mapped / max(1, roots_with_pos), 4),
        "skipped_guid_count": uv2_inv.skipped_guid_count,
        "guid_leaks": 0,
    }


def _inventory_from_json_dict(d: dict[str, Any]) -> SimpleNamespace:
    """Load minimal MSR v1 inventory attributes from a parsed JSON dict."""
    return SimpleNamespace(
        language=d.get("language", ""),
        grammar_id=d.get("grammarId", "") or d.get("grammar_sha", ""),
        pos=tuple(
            SimpleNamespace(id=p["id"], label=p.get("label", "")) for p in d.get("pos", ())
        ),
        features=tuple(
            SimpleNamespace(id=f["id"], label=f.get("label", "")) for f in d.get("features", ())
        ),
        morphemes=tuple(
            SimpleNamespace(
                id=m["id"],
                kind=m.get("kind", "suffix"),
                gloss=m.get("gloss", ""),
            )
            for m in d.get("morphemes", ())
        ),
        root_classes=tuple(
            SimpleNamespace(id=c["id"], pos=c.get("pos", "")) for c in d.get("root_classes", ())
        ),
        roots=tuple(
            SimpleNamespace(id=r["id"], cls=r["class"], pos=r.get("pos", ""))
            for r in d.get("roots", ())
        ),
        templates=tuple(
            SimpleNamespace(
                id=t["id"],
                pos=t.get("pos", ""),
                slots=tuple(
                    SimpleNamespace(
                        id=s.get("id", ""),
                        name=s["name"],
                        side=s.get("side", "suf"),
                        options=tuple(s.get("options", ())),
                    )
                    for s in t.get("slots", ())
                ),
            )
            for t in d.get("templates", ())
        ),
    )


def main(argv: list[str] | None = None) -> int:
    """CLI audit: verify ``PanGloss-U v2`` coverage & zero GUID leaks on MSR inventory JSONs."""
    import argparse

    ap = argparse.ArgumentParser(description="Audit PanGloss-U v2 coverage on MSR inventories")
    ap.add_argument("inventory_paths", nargs="+", type=Path, help="Path(s) to *.inventory.json")
    ap.add_argument("--lang", default=None, help="Optional language override (single inventory)")
    args = ap.parse_args(argv)

    reports = []
    for path in args.inventory_paths:
        raw = json.loads(path.read_text(encoding="utf-8"))
        inv = _inventory_from_json_dict(raw)
        uv2_inv = map_pangloss_to_uv2(
            inv,
            lang=args.lang if len(args.inventory_paths) == 1 else None,
        )
        reports.append(inventory_coverage_stats(inv, uv2_inv))
    print(json.dumps(reports, indent=2))
    return 0


__all__ = [
    "MorphElem",
    "PanGlossUV2Inventory",
    "UFEAT_V2",
    "UFEAT_V2_DIM",
    "UFEAT_V2_INDEX",
    "UFEAT_V2_SET",
    "UORD_11",
    "UORD_COMP_LEFT",
    "UORD_INFIX_CIRCUMFIX",
    "UORD_PRE_INNER",
    "UORD_PRE_OUTER",
    "UORD_SUF_INNER",
    "UORD_SUF_OUTER",
    "UORD_TO_ID",
    "UORD_UNORDERED",
    "UORD_VOCAB_SIZE",
    "UPOS_17",
    "UPOS_17_SET",
    "UPOS_SPECIAL",
    "UPOS_TO_ID",
    "UPOS_VOCAB",
    "UPOS_VOCAB_SIZE",
    "USLOT_12",
    "USLOT_12_CLASSES",
    "USLOT_CLASS_SET",
    "USLOT_TO_ID",
    "USLOT_VOCAB_SIZE",
    "UV2Token",
    "encode_analysis_to_uv2",
    "flatten_to_unordered_bundle",
    "has_guid",
    "inventory_coverage_stats",
    "main",
    "map_pangloss_to_uv2",
    "map_pos_to_upos",
    "map_smor_to_uv2",
    "map_ud_to_uv2",
    "ud_feats_to_ufeat_ids",
]


if __name__ == "__main__":
    raise SystemExit(main())
