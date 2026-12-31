"""Deterministic, versioned Leipzig gloss -> ``PanGloss-U v2`` affix-seeding bridge.

Implements ``leipzig-uv2-v1``:
  - **Tier 1 (universal Leipzig parser, default):** works on ANY language at step 0
    without per-language code changes (including unseen field grammars like ``isl``/``sme``).
    Handles:
      * Strict UUID/GUID rejection.
      * NFKC normalization, parenthetical/bracketed usage-note stripping, ``;`` clauses.
      * Compound delimiter splitting (``.``, ``-``, ``_``, ``:``, ``+``, whitespace) with
        lowercase allomorph suffix stripping (e.g. ``AGT.NMLZ.i``) and ``-loan`` skipping.
      * Syncretic ``/`` disjunction splitting with mutually-exclusive axis conflict
        resolution (e.g. ``AC.9/10`` or ``SG/PL`` drops conflicting ``NUMBER``;
        ``SM.2SG/3/11/14`` drops conflicting ``PERSON`` while keeping compatible tags).
      * Fused PNG / possessive regex (``1SG``, ``3PL``, ``3SF``, ``3SH``, ``P1SG``..``P3PL``).
      * Exhaustive fused TAM/Polarity/Mood + PNG partitioner (``IMP2PL``, ``OPT1SG``,
        ``NEGAOR``, ``NEGABIL``, ``PST.PROG``, ``PSTPROG``).
      * Noun-class markers (``CL*``, ``NC*``, ``AC*``, ``PC*``) mapped strictly to
        ``slot_class = "NUM_GEN"`` with ``feats = ()`` in Tier 1 (never leaking bare class
        digits as ``PERS_1``/``PERS_2``/``PERS_3``).
      * Canonical ``LEIPZIG_ATOMS_V1`` table covering number, person, clusivity, case,
        gender/animacy, definiteness, TAM, verbform, polarity, degree, modality, politeness,
        evidentiality, voice/valency/Austronesian focus, derivation, and discourse tags.
  - **Tier 2 (optional additive language overlay, ``lang_overlay=False`` by default):**
    handles non-Leipzig inventory conventions for ``{swh, tur, tam, ceb}`` (Bantu noun-class
    semantics, Turkish surface-allomorph glosses, Austronesian prose glosses, Tamil
    abbreviations).

Zero raw UUID/GUID strings ever leave this module.
"""

from __future__ import annotations

import collections
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from .pangloss_u_v2 import (
    _LANG_MORPH_MAPPERS,
    UFEAT_V2_INDEX,
    UORD_COMP_LEFT,
    UORD_INFIX_CIRCUMFIX,
    UORD_PRE_INNER,
    UORD_SUF_INNER,
    UORD_SUF_OUTER,
    MorphElem,
    PanGlossUV2Inventory,
    _clamp_pre_ord,
    _clamp_suf_ord,
    _classify_swh_slot_name,
    _infer_pangloss_lang,
    _make_elem,
    _map_non_guid_feature,
    has_guid,
    map_pos_to_upos,
)

LEIPZIG_BRIDGE_VERSION = "leipzig-uv2-v1"

# ---------------------------------------------------------------------------------------------
# Mutually Exclusive Axes (for syncretic '/' conflict resolution)
# ---------------------------------------------------------------------------------------------
_MUTEX_AXES: tuple[frozenset[str], ...] = (
    frozenset(("NUM_SG", "NUM_DU", "NUM_PL")),
    frozenset(("PERS_1", "PERS_2", "PERS_3")),
    frozenset(("POL_POS", "POL_NEG")),
    frozenset(("TENSE_PRS", "TENSE_PST", "TENSE_FUT", "TENSE_AOR", "TENSE_IMP")),
    frozenset(("MASC", "FEM", "NEUT")),
)

# ---------------------------------------------------------------------------------------------
# Canonical Versioned Leipzig Atom Table (Tier 1)
# ---------------------------------------------------------------------------------------------
LEIPZIG_ATOMS_V1: dict[str, tuple[str, ...]] = {
    # Number
    "SG": ("NUM_SG",),
    "SING": ("NUM_SG",),
    "DU": ("NUM_DU",),
    "DUAL": ("NUM_DU",),
    "PL": ("NUM_PL",),
    "PLUR": ("NUM_PL",),
    "PLURAL": ("NUM_PL",),
    # Person & Clusivity
    "1": ("PERS_1",),
    "2": ("PERS_2",),
    "3": ("PERS_3",),
    "INCL": ("PERS_INCL",),
    "INC": ("PERS_INCL",),
    "EXCL": ("PERS_EXCL",),
    "EXC": ("PERS_EXCL",),
    # Case
    "NOM": ("CASE_NOM",),
    "ACC": ("CASE_ACC",),
    "DAT": ("CASE_DAT",),
    "GEN": ("CASE_GEN",),
    "LOC": ("CASE_LOC",),
    "ABL": ("CASE_ABL",),
    "INS": ("CASE_INS",),
    "INST": ("CASE_INS",),
    "INSTR": ("CASE_INS",),
    "COM": ("CASE_COM",),
    "SOC": ("CASE_COM",),
    "VOC": ("CASE_VOC",),
    "PAR": ("CASE_PAR",),
    "PART": ("CASE_PAR",),
    "ESS": ("CASE_ESS",),
    "TRA": ("CASE_TRA",),
    "TRANS": ("CASE_TRA",),
    "OBL": ("CASE_GEN",),
    "INE": ("CASE_LOC",),
    "ADE": ("CASE_LOC",),
    "ELA": ("CASE_ABL",),
    "ILL": ("CASE_DAT",),
    "ALL": ("CASE_DAT",),
    "LAT": ("CASE_DAT",),
    "ABE": ("DERIV_PRIV",),
    # Gender / Animacy
    "M": ("MASC",),
    "MASC": ("MASC",),
    "F": ("FEM",),
    "FEM": ("FEM",),
    "NEUT": ("NEUT",),
    # Note: 'N' is context-disambiguated separately (only with PERS_*/NUM_*/DERIV_NMLZ)
    "ANIM": ("ANIM",),
    "INAN": ("INAN",),
    "HUM": ("HUM",),
    "RAT": ("HUM",),
    # Definiteness
    "DEF": ("DEF_DEF",),
    "INDF": ("DEF_IND",),
    # Note: 'IND' and 'CONS' are context-disambiguated separately
    # Tense
    "PRS": ("TENSE_PRS",),
    "PRES": ("TENSE_PRS",),
    "PST": ("TENSE_PST",),
    "PAST": ("TENSE_PST",),
    "REAL": ("TENSE_PST",),
    "FUT": ("TENSE_FUT",),
    "IRR": ("TENSE_FUT",),
    "AOR": ("TENSE_AOR",),
    "IMPF": ("TENSE_IMP",),
    # Aspect
    "PRF": ("ASP_PRF",),
    "PERF": ("ASP_PRF",),
    "PROG": ("ASP_PROG",),
    "HAB": ("ASP_HAB",),
    "HABIT": ("ASP_HAB",),
    "PFV": ("ASP_PFV",),
    "PUNC": ("ASP_PFV",),
    "COMPL": ("ASP_PFV",),
    "IPFV": ("ASP_IPFV",),
    "DUR": ("ASP_IPFV",),
    # Mood / VerbForm
    "SBJV": ("MOOD_SBJV",),
    "SUBJ": ("MOOD_SBJV",),
    "OPT": ("MOOD_OPT",),
    "IMP": ("MOOD_IMP",),
    "IMPV": ("MOOD_IMP",),
    "PROHIB": ("MOOD_IMP", "POL_NEG"),
    "COND": ("MOOD_COND",),
    "CTRF": ("MOOD_COND",),
    "POT": ("MOOD_POT",),
    "ACCID": ("MOOD_POT",),
    "INF": ("VF_INF",),
    "PTCP": ("VF_PTCP",),
    "VPT": ("VF_PTCP",),
    "ADN": ("VF_PTCP",),
    "CONV": ("VF_CONV",),
    "CVB": ("VF_CONV",),
    "GER": ("VF_CONV",),
    # Polarity / Degree / Modality / Politeness / Evidentiality
    "POS": ("POL_POS",),
    "NEG": ("POL_NEG",),
    "CMP": ("DEG_CMP",),
    "COMPAR": ("DEG_CMP",),
    "SUP": ("DEG_SUP",),
    "SUPERL": ("DEG_SUP",),
    "EVID": ("FEAT_EVID",),
    "HSY": ("FEAT_EVID",),
    "HON": ("POLITE_FORM",),
    "POLITE": ("POLITE_FORM",),
    "FORM": ("POLITE_FORM",),
    "ABIL": ("FEAT_ABIL",),
    "PERM": ("FEAT_ABIL",),
    "NEC": ("FEAT_NECES",),
    "NECES": ("FEAT_NECES",),
    "OBLIG": ("FEAT_NECES",),
    "POSS": ("POSS_YES",),
    # Voice / Valency / Austronesian Focus
    "ACT": ("VOICE_ACT",),
    "PASS": ("VOICE_PASS",),
    "MID": ("VOICE_MID",),
    "CAUS": ("VOICE_CAUS",),
    "APPL": ("VOICE_APPL",),
    "STAT": ("VOICE_STAT",),
    "REFL": ("VOICE_REFL",),
    "RECP": ("VOICE_RECP",),
    "RECIP": ("VOICE_RECP",),
    "AV": ("AV_FOC",),
    "AF": ("AV_FOC",),
    "PV": ("PV_FOC",),
    "PF": ("PV_FOC",),
    "LV": ("LV_FOC",),
    "LF": ("LV_FOC",),
    "BV": ("BV_FOC",),
    "BF": ("BV_FOC",),
    # Derivational & Discourse
    "NMLZ": ("DERIV_NMLZ",),
    "NMZ": ("DERIV_NMLZ",),
    "VN": ("DERIV_NMLZ",),
    "ABSTR": ("DERIV_NMLZ",),
    "AGT": ("DERIV_NMLZ",),
    "AG": ("DERIV_NMLZ",),
    "ADJZ": ("DERIV_ADJZ",),
    "ADJ": ("DERIV_ADJZ",),
    "VBZ": ("DERIV_VBZ",),
    "VBLZ": ("DERIV_VBZ",),
    "ADVZ": ("DERIV_ADVZ",),
    "DIM": ("DERIV_DIM",),
    "AUG": ("DERIV_AUG",),
    "PRIV": ("DERIV_PRIV", "POL_NEG"),
    "REV": ("DERIV_REV",),
    "REL": ("FEAT_REL",),
    "INT": ("FEAT_INTERR",),
    "INTERR": ("FEAT_INTERR",),
    "Q": ("FEAT_INTERR",),
    "COMP": ("FEAT_COMP",),
    "RED": ("FEAT_REDUP",),
    "REDUP": ("FEAT_REDUP",),
}

# Slot-only role markers (set slot_class ONLY; emit zero spurious UFeats)
_ROLE_SUBJ_TAGS = frozenset(("SBJ", "SM"))
_ROLE_OBJ_TAGS = frozenset(("OBJ", "OM"))
_ROLE_NC_PREFIXES = frozenset(("CL", "NC", "AC", "PC"))
_ROLE_CLITIC_TAGS = frozenset(("ENCL", "CLITIC", "PTCL", "DEIC", "SANDHI", "EUPH"))

# Fused PNG / Possessive regex
_FUSED_PNG_RE = re.compile(
    r"^(?P<poss>P)?(?P<pers>[123])(?P<num>SG|PL|DU|S|P)(?P<gend>M|F|N|H|HUM|ANIM|INAN|INCL|EXCL)?$"
)
_FUSED_NC_RE = re.compile(r"^(?:CL|NC|AC|PC)\d+[A-Z]?$")
_NC_CLASS_NUM_RE = re.compile(r"^\d+[A-Z]?$")

_FUSED_NUM_MAP = {
    "SG": "NUM_SG",
    "S": "NUM_SG",
    "PL": "NUM_PL",
    "P": "NUM_PL",
    "DU": "NUM_DU",
}
_FUSED_GEND_MAP = {
    "M": "MASC",
    "F": "FEM",
    "N": "NEUT",
    "H": "HUM",
    "HUM": "HUM",
    "ANIM": "ANIM",
    "INAN": "INAN",
    "INCL": "PERS_INCL",
    "EXCL": "PERS_EXCL",
}

# Closed fusion whitelist for exhaustive decomposition (max 3 pieces, 4..14 chars)
_FUSION_WHITELIST: tuple[str, ...] = tuple(
    sorted(
        (
            "NEG",
            "IMP",
            "OPT",
            "SBJV",
            "COND",
            "PRS",
            "PST",
            "FUT",
            "AOR",
            "PRF",
            "PROG",
            "PASS",
            "CAUS",
            "POSS",
            "ABIL",
            "1SG",
            "2SG",
            "3SG",
            "1PL",
            "2PL",
            "3PL",
            "1DU",
            "2DU",
            "3DU",
            "SG",
            "PL",
            "DU",
        ),
        key=lambda t: (-len(t), t),
    )
)
_FUSION_TOKEN_MAP: dict[str, tuple[str, ...]] = {
    "NEG": ("POL_NEG",),
    "IMP": ("MOOD_IMP",),
    "OPT": ("MOOD_OPT",),
    "SBJV": ("MOOD_SBJV",),
    "COND": ("MOOD_COND",),
    "PRS": ("TENSE_PRS",),
    "PST": ("TENSE_PST",),
    "FUT": ("TENSE_FUT",),
    "AOR": ("TENSE_AOR",),
    "PRF": ("ASP_PRF",),
    "PROG": ("ASP_PROG",),
    "PASS": ("VOICE_PASS",),
    "CAUS": ("VOICE_CAUS",),
    "POSS": ("POSS_YES",),
    "ABIL": ("FEAT_ABIL",),
    "1SG": ("PERS_1", "NUM_SG"),
    "2SG": ("PERS_2", "NUM_SG"),
    "3SG": ("PERS_3", "NUM_SG"),
    "1PL": ("PERS_1", "NUM_PL"),
    "2PL": ("PERS_2", "NUM_PL"),
    "3PL": ("PERS_3", "NUM_PL"),
    "1DU": ("PERS_1", "NUM_DU"),
    "2DU": ("PERS_2", "NUM_DU"),
    "3DU": ("PERS_3", "NUM_DU"),
    "SG": ("NUM_SG",),
    "PL": ("NUM_PL",),
    "DU": ("NUM_DU",),
}

_PAREN_RE = re.compile(r"\(([^()]*)\)|\[([^\[\]]*)\]")
_SPLIT_DELIM_RE = re.compile(r"[.\-_:+\s,]+")

_TAM_FEATS = frozenset(
    (
        "TENSE_PRS",
        "TENSE_PST",
        "TENSE_FUT",
        "TENSE_AOR",
        "TENSE_IMP",
        "ASP_PRF",
        "ASP_PROG",
        "ASP_HAB",
        "ASP_CONS",
        "ASP_PFV",
        "ASP_IPFV",
        "MOOD_IND",
        "MOOD_SBJV",
        "MOOD_OPT",
        "MOOD_IMP",
        "MOOD_COND",
        "MOOD_POT",
        "VF_INF",
        "VF_PTCP",
        "VF_CONV",
        "FEAT_EVID",
        "FEAT_ABIL",
        "FEAT_NECES",
    )
)
_CASE_FEATS = frozenset(
    (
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
    )
)
_VOICE_FEATS = frozenset(
    (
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
    )
)
_CAT_DERIV_FEATS = frozenset(
    ("DERIV_NMLZ", "DERIV_ADJZ", "DERIV_VBZ", "DERIV_ADVZ", "DERIV_PRIV")
)
_MOD_DERIV_FEATS = frozenset(
    ("DERIV_DIM", "DERIV_AUG", "DERIV_REV", "DEG_CMP", "DEG_SUP", "FEAT_REDUP")
)
_VERBAL_CONTEXT_TOKENS = frozenset(
    (
        "PRS",
        "PRES",
        "PST",
        "PAST",
        "REAL",
        "FUT",
        "IRR",
        "AOR",
        "IMPF",
        "PRF",
        "PERF",
        "PROG",
        "HAB",
        "HABIT",
        "PFV",
        "PUNC",
        "COMPL",
        "IPFV",
        "DUR",
        "SBJV",
        "SUBJ",
        "OPT",
        "IMP",
        "IMPV",
        "PROHIB",
        "COND",
        "CTRF",
        "POT",
        "ACCID",
        "INF",
        "PTCP",
        "VPT",
        "ADN",
        "CONV",
        "CVB",
        "GER",
        "PASS",
        "CAUS",
        "APPL",
        "REFL",
        "RECP",
        "RECIP",
        "ACT",
        "MID",
        "STAT",
        "NEG",
        "POS",
        "ABIL",
        "NECES",
        "OBLIG",
        "EVID",
        "SM",
        "OM",
        "SBJ",
        "OBJ",
    )
)
_TAM_SLOT_KEYWORDS = ("TENSE", "ASP", "MODAL", "OPT", "IMP", "COND", "INF", "VPT", "REL", "PANGA")
_IGNORED_SUFFIX_TAGS = frozenset(("LOAN",))


# ---------------------------------------------------------------------------------------------
# Public Result Dataclasses
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LeipzigParseResult:
    """Result of parsing a single gloss string via ``leipzig-uv2-v1``."""

    feats: tuple[str, ...]
    slot_class: str
    conflicts_dropped: int = 0
    skipped_guid: bool = False
    is_noun_class: bool = False
    dropped_axes: frozenset[int] = frozenset()


@dataclass
class LeipzigMappingReport:
    """Diagnostic summary returned by ``map_pangloss_to_uv2_leipzig``."""

    language: str
    bridge_version: str = LEIPZIG_BRIDGE_VERSION
    lang_overlay: bool = False
    n_morphs: int = 0
    n_mapped: int = 0
    n_unmapped: int = 0
    n_skipped_guids: int = 0
    n_conflicts_dropped: int = 0
    arity_hist: dict[int, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "language": self.language,
            "bridge_version": self.bridge_version,
            "lang_overlay": self.lang_overlay,
            "n_morphs": self.n_morphs,
            "n_mapped": self.n_mapped,
            "n_unmapped": self.n_unmapped,
            "n_skipped_guids": self.n_skipped_guids,
            "n_conflicts_dropped": self.n_conflicts_dropped,
            "arity_hist": dict(sorted(self.arity_hist.items())),
        }


# ---------------------------------------------------------------------------------------------
# Internal Parsing Helpers
# ---------------------------------------------------------------------------------------------
def _strip_parentheticals(text: str) -> str:
    """Remove nested/trailing ``(...)`` and ``[...]`` notes; fallback to inner text if empty."""
    cur = text
    while True:
        nxt = _PAREN_RE.sub("", cur).strip()
        if nxt == cur:
            break
        cur = nxt
    if cur:
        return cur
    return re.sub(r"[\[\]()]", " ", text).strip()


def _partition_fused_token(tok: str, max_pieces: int = 3) -> tuple[str, ...] | None:
    """Exhaustively partition an uppercase fused tag (4..14 chars) using ``_FUSION_WHITELIST``."""
    n = len(tok)
    if not (4 <= n <= 14) or not tok.isalnum():
        return None

    def _dfs(pos: int, used: int) -> list[str] | None:
        if pos == n:
            return []
        if used >= max_pieces:
            return None
        for piece in _FUSION_WHITELIST:
            if tok.startswith(piece, pos):
                rest = _dfs(pos + len(piece), used + 1)
                if rest is not None:
                    return [piece] + rest
        return None

    pieces = _dfs(0, 0)
    if not pieces or len(pieces) < 2:
        return None
    out: list[str] = []
    for p in pieces:
        out.extend(_FUSION_TOKEN_MAP[p])
    return tuple(out)


def _resolve_mutex_conflicts(atom_sets: list[set[str]]) -> tuple[set[str], set[int]]:
    """Union disjunction branches, dropping any mutually exclusive axis that conflicts.

    Returns ``(resolved_atoms, dropped_axis_indices)`` where indices refer to ``_MUTEX_AXES``.
    """
    if not atom_sets:
        return set(), set()
    union: set[str] = set()
    for s in atom_sets:
        union.update(s)
    if len(atom_sets) == 1:
        return union, set()
    dropped: set[int] = set()
    for idx, axis in enumerate(_MUTEX_AXES):
        present = union & axis
        if len(present) >= 2:
            union.difference_update(axis)
            dropped.add(idx)
    return union, dropped


def _is_nc_marker(tok_raw: str) -> bool:
    """Return True if ``tok_raw`` is a noun-class prefix or fused class token."""
    tok = tok_raw.upper()
    return tok in _ROLE_NC_PREFIXES or _FUSED_NC_RE.match(tok) is not None


def _parse_single_atom(
    tok_raw: str,
    *,
    in_nc_context: bool,
    has_verbal_ctx: bool,
    has_png_or_nmlz_ctx: bool,
    has_prior_known: bool,
) -> tuple[set[str], str | None, bool]:
    """Parse one atomic token (no ``/``).

    Returns ``(feats, slot_hint, is_nc_marker)``.
    """
    if not tok_raw:
        return set(), None, False
    tok = tok_raw.upper()

    if tok in _IGNORED_SUFFIX_TAGS:
        return set(), None, False
    # Ignore trailing lowercase single-letter allomorph tag (e.g. '.i' in 'AGT.NMLZ.i'),
    # preserving grammatical abbreviations '.m', '.f', '.n', '.q'.
    if (
        has_prior_known
        and len(tok_raw) == 1
        and tok_raw.islower()
        and tok_raw.isalpha()
        and tok not in ("M", "F", "N", "Q")
    ):
        return set(), None, False

    # Noun-class markers (strictly slot=NUM_GEN, feats=() in Tier 1)
    if tok in _ROLE_NC_PREFIXES or _FUSED_NC_RE.match(tok):
        return set(), "NUM_GEN", True
    if in_nc_context and _NC_CLASS_NUM_RE.match(tok):
        return set(), "NUM_GEN", True

    # Slot-only role markers
    if tok in _ROLE_SUBJ_TAGS:
        return set(), "AGR_SUBJ", False
    if tok in _ROLE_OBJ_TAGS:
        return set(), "AGR_OBJ", False
    if tok in _ROLE_CLITIC_TAGS:
        return set(), "CLITIC", False

    # Fused PNG / Possessive regex (e.g. 1SG, 3PL, 3SF, 3SH, P1SG, 1S, 3P)
    m_png = _FUSED_PNG_RE.match(tok)
    if m_png is not None:
        feats: set[str] = {
            f"PERS_{m_png.group('pers')}",
            _FUSED_NUM_MAP[m_png.group("num")],
        }
        slot_hint: str | None = None
        if m_png.group("poss"):
            feats.add("POSS_YES")
            slot_hint = "POSS"
        gend = m_png.group("gend")
        if gend:
            feats.add(_FUSED_GEND_MAP[gend])
        return feats, slot_hint, False

    # Context-disambiguated single tags
    if tok == "IND":
        return ({("MOOD_IND" if has_verbal_ctx else "DEF_IND")}, None, False)
    if tok == "CONS":
        return ({("ASP_CONS" if has_verbal_ctx else "DEF_CONS")}, None, False)
    if tok == "N":
        if has_png_or_nmlz_ctx:
            return {"NEUT"}, None, False
        return set(), None, False

    # Canonical Leipzig atom table
    atoms = LEIPZIG_ATOMS_V1.get(tok)
    if atoms is not None:
        slot_hint = "POSS" if tok == "POSS" else None
        return set(atoms), slot_hint, False

    # Exhaustive fused TAM/Polarity/Mood + PNG partitioner
    fused = _partition_fused_token(tok)
    if fused is not None:
        feats_f = set(fused)
        slot_hint_f = "POSS" if "POSS_YES" in feats_f else None
        return feats_f, slot_hint_f, False

    return set(), None, False


def _infer_slot_class(feats: set[str], slot_hints: list[str], slot_name: str) -> str:
    """Pick the most specific ``USLOT_12`` class from explicit hints, feats, and slot name."""
    for preferred in ("AGR_SUBJ", "AGR_OBJ", "POSS", "NUM_GEN", "CLITIC"):
        if preferred in slot_hints:
            return preferred

    sn = (slot_name or "").upper()
    if sn and not has_guid(sn):
        if "CASE" in sn:
            return "CASE"
        if "PASS" in sn or "VOICE" in sn:
            return "VALENCY"
        if "POSS" in sn:
            return "POSS"
        if "CLITIC" in sn or "DEIC" in sn:
            return "CLITIC"

    if feats & _VOICE_FEATS:
        return "VALENCY"
    if feats & _CAT_DERIV_FEATS:
        return "CAT_DERIV"
    if "POSS_YES" in feats:
        return "POSS"
    if feats & _CASE_FEATS:
        return "CASE"
    if feats & _TAM_FEATS:
        return "TAM"
    if "POL_NEG" in feats or "POL_POS" in feats:
        return "POL"
    if feats & {"PERS_1", "PERS_2", "PERS_3"}:
        return "AGR_SUBJ"
    if feats & {"NUM_SG", "NUM_DU", "NUM_PL", "MASC", "FEM", "NEUT", "ANIM", "INAN", "HUM"}:
        return "NUM_GEN"
    if feats & _MOD_DERIV_FEATS:
        return "MOD_DERIV"
    return "MOD_DERIV"


def _parse_clause(clause: str, slot_name: str) -> tuple[set[str], list[str], set[int], bool]:
    """Parse one semicolon-delimited gloss clause."""
    raw_segs = [s for s in _SPLIT_DELIM_RE.split(clause.strip()) if s]
    if not raw_segs:
        return set(), [], set(), False

    all_upper_toks: list[str] = []
    for seg in raw_segs:
        for alt in seg.split("/"):
            if alt:
                all_upper_toks.append(alt.upper())
    has_verbal_ctx = any(
        (t in _VERBAL_CONTEXT_TOKENS) or (_partition_fused_token(t) is not None)
        for t in all_upper_toks
    )
    has_png_or_nmlz_ctx = any(
        (_FUSED_PNG_RE.match(t) is not None)
        or (t in ("SG", "PL", "DU", "1", "2", "3", "NMLZ", "NMZ", "VN", "ABSTR"))
        for t in all_upper_toks
    )

    feats_out: set[str] = set()
    slot_hints: list[str] = []
    dropped_axes: set[int] = set()
    saw_nc = False
    nc_ctx = False
    has_prior_known = False

    for seg in raw_segs:
        if "/" in seg:
            alts = [a for a in seg.split("/") if a]
            branch_sets: list[set[str]] = []
            seg_keep_nc = False
            # Pre-scan all '/' alternatives so reversed glosses like '2/CL1' share NC context.
            branch_nc_ctx = nc_ctx or any(_is_nc_marker(a) for a in alts)
            for alt in alts:
                af, sh, keep_nc = _parse_single_atom(
                    alt,
                    in_nc_context=branch_nc_ctx,
                    has_verbal_ctx=has_verbal_ctx,
                    has_png_or_nmlz_ctx=has_png_or_nmlz_ctx,
                    has_prior_known=False,
                )
                branch_sets.append(af)
                if sh:
                    slot_hints.append(sh)
                if keep_nc:
                    branch_nc_ctx = True
                    seg_keep_nc = True
                    saw_nc = True
                if af or sh:
                    has_prior_known = True
            resolved, seg_dropped = _resolve_mutex_conflicts(branch_sets)
            feats_out.update(resolved)
            dropped_axes.update(seg_dropped)
            nc_ctx = seg_keep_nc
        else:
            af, sh, keep_nc = _parse_single_atom(
                seg,
                in_nc_context=nc_ctx,
                has_verbal_ctx=has_verbal_ctx,
                has_png_or_nmlz_ctx=has_png_or_nmlz_ctx,
                has_prior_known=has_prior_known,
            )
            feats_out.update(af)
            if sh:
                slot_hints.append(sh)
            if keep_nc:
                saw_nc = True
                nc_ctx = True
            else:
                nc_ctx = False
            if af or sh:
                has_prior_known = True

    return feats_out, slot_hints, dropped_axes, saw_nc


# ---------------------------------------------------------------------------------------------
# Public Tier-1 Leipzig Parser
# ---------------------------------------------------------------------------------------------
def parse_leipzig_gloss(gloss: str, slot_name: str = "") -> LeipzigParseResult:
    """Parse one gloss string deterministically using ``leipzig-uv2-v1`` Tier-1 rules."""
    if has_guid(gloss):
        return LeipzigParseResult(
            feats=(),
            slot_class="MOD_DERIV",
            conflicts_dropped=0,
            skipped_guid=True,
            is_noun_class=False,
            dropped_axes=frozenset(),
        )
    norm = unicodedata.normalize("NFKC", gloss or "").strip()
    if not norm:
        return LeipzigParseResult(feats=(), slot_class="MOD_DERIV")

    cleaned = _strip_parentheticals(norm)
    cleaned = re.sub(r"\s*/\s*", "/", cleaned)
    clauses = [c.strip() for c in cleaned.split(";") if c.strip()]
    if not clauses:
        return LeipzigParseResult(feats=(), slot_class="MOD_DERIV")

    best_feats: set[str] = set()
    best_hints: list[str] = []
    best_dropped: set[int] = set()
    best_nc = False

    # Parse gloss-like clauses in order; stop at the first yielding features, role/NC, or conflict.
    for cl in clauses:
        fs, sh, dropped_ax, saw_nc = _parse_clause(cl, slot_name)
        if fs or sh or dropped_ax:
            best_feats, best_hints, best_dropped, best_nc = fs, sh, dropped_ax, saw_nc
            break

    slot_class = _infer_slot_class(best_feats, best_hints, slot_name)
    ordered = tuple(sorted(best_feats, key=lambda f: UFEAT_V2_INDEX[f]))
    return LeipzigParseResult(
        feats=ordered,
        slot_class=slot_class,
        conflicts_dropped=len(best_dropped),
        skipped_guid=False,
        is_noun_class=best_nc,
        dropped_axes=frozenset(best_dropped),
    )


# ---------------------------------------------------------------------------------------------
# Inventory-Level Mapper (Tier 1 Universal + Optional Tier 2 Overlay)
# ---------------------------------------------------------------------------------------------
def map_pangloss_to_uv2_leipzig(
    inventory: Any,
    *,
    lang: str | None = None,
    lang_overlay: bool = False,
) -> tuple[PanGlossUV2Inventory, LeipzigMappingReport]:
    """Map any PanGloss MSR inventory into ``PanGloss-U v2`` via ``leipzig-uv2-v1``.

    With ``lang_overlay=False`` (default), uses pure Tier-1 universal Leipzig rules and
    works on ANY language code without raising ``ValueError``. With ``lang_overlay=True``,
    additively applies Tier-2 language overlays for ``{swh, tur, tam, ceb}`` (preserving
    syncretic ``/`` mutex conflict resolution).
    """
    raw_lang = (lang or inventory.language or "").strip().lower()
    if not raw_lang:
        raw_lang = _infer_pangloss_lang(inventory)
    overlay_fn = _LANG_MORPH_MAPPERS.get(raw_lang) if lang_overlay else None

    skipped_guids = 0
    conflicts_dropped = 0
    n_mapped = 0
    n_unmapped = 0
    arity_counts: collections.Counter[int] = collections.Counter()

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
            sc = _classify_swh_slot_name(s.name) if (lang_overlay and raw_lang == "swh") else None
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
                elif "PERSON" in sn or "PNG" in sn or "3PL" in sn or "SUBJ" in sn or "SBJ" in sn:
                    sc = "AGR_SUBJ"
                elif "OBJ" in sn:
                    sc = "AGR_OBJ"
                else:
                    sc = "MOD_DERIV"
            slot_map[s.id] = (sc, ord_b)
            for opt_mid in s.options:
                if opt_mid not in morph_default_slot:
                    morph_default_slot[opt_mid] = (s.name, ord_b)

    morph_map: dict[str, MorphElem] = {}
    for m in inventory.morphemes:
        gloss_raw = m.gloss or ""
        slot_name, tmpl_ord = morph_default_slot.get(m.id, ("", 0))

        if has_guid(gloss_raw):
            skipped_guids += 1
            feats: set[str] = set()
            sc = "MOD_DERIV"
        else:
            parsed = parse_leipzig_gloss(gloss_raw, slot_name)
            feats = set(parsed.feats)
            sc = parsed.slot_class
            conflicts_dropped += parsed.conflicts_dropped

            if overlay_fn is not None and gloss_raw.strip():
                ov_feats_raw, ov_sc = overlay_fn(gloss_raw.strip(), slot_name)
                if ov_feats_raw:
                    ov_feats = set(ov_feats_raw)
                    tier1_dropped = set(parsed.dropped_axes)
                    for ax_idx in tier1_dropped:
                        ov_feats.difference_update(_MUTEX_AXES[ax_idx])
                    newly_dropped: set[int] = set()
                    if "/" in gloss_raw:
                        for ax_idx, axis in enumerate(_MUTEX_AXES):
                            if ax_idx not in tier1_dropped and len(ov_feats & axis) >= 2:
                                ov_feats.difference_update(axis)
                                newly_dropped.add(ax_idx)
                    combined, comb_dropped = _resolve_mutex_conflicts([feats, ov_feats])
                    newly_dropped.update(comb_dropped - tier1_dropped)
                    feats = combined
                    conflicts_dropped += len(newly_dropped)
                if not feats and sc == "MOD_DERIV" and ov_sc:
                    sc = ov_sc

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

        elem = _make_elem(feats, sc, ord_b)
        morph_map[m.id] = elem
        arity_counts[len(elem.feats)] += 1
        if elem.feats:
            n_mapped += 1
        else:
            n_unmapped += 1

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
        language=raw_lang,
        grammar_id=inventory.grammar_id,
        pos_map=pos_map,
        morph_map=morph_map,
        slot_map=slot_map,
        feat_map=feat_map,
        root_upos_map=root_upos_map,
        skipped_guid_count=skipped_guids,
    )
    uv2_inv.assert_no_guid_leaks()

    report = LeipzigMappingReport(
        language=raw_lang,
        bridge_version=LEIPZIG_BRIDGE_VERSION,
        lang_overlay=lang_overlay,
        n_morphs=len(inventory.morphemes),
        n_mapped=n_mapped,
        n_unmapped=n_unmapped,
        n_skipped_guids=skipped_guids,
        n_conflicts_dropped=conflicts_dropped,
        arity_hist=dict(sorted(arity_counts.items())),
    )
    return uv2_inv, report


__all__ = [
    "LEIPZIG_ATOMS_V1",
    "LEIPZIG_BRIDGE_VERSION",
    "LeipzigMappingReport",
    "LeipzigParseResult",
    "map_pangloss_to_uv2_leipzig",
    "parse_leipzig_gloss",
]
