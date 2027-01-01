"""In-repo MIT-licensed productive derivational affix peeler for Profile A languages.

Maps high-precision productive derivational prefixes and suffixes for the 10
Profile A languages (``en``, ``de``, ``es``, ``fi``, ``pl``, ``el``, ``sl``,
``ro``, ``hr``, ``lt``) to canonical ``PanGloss-U v2`` ``MorphElem`` entries
using only verified ``UFEAT_V2`` atoms, ``USLOT_12_CLASSES`` slots, and
root-relative ``UORD_11`` order buckets.

All rules are authored from scratch in this repository under the MIT license
with zero external lexicons or ShareAlike/copyleft data sources. This module
is strictly pure Python (zero ``torch``, ``numpy``, or ``spacy`` imports).
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

from pangloss_transformer.schema.pangloss_u_v2 import (
    UFEAT_V2_INDEX,
    UFEAT_V2_SET,
    UPOS_17_SET,
    USLOT_CLASS_SET,
    MorphElem,
    _clamp_pre_ord,
    _clamp_suf_ord,
    has_guid,
)

SUPPORTED_MIT_DERIV_LANGS: frozenset[str] = frozenset(
    {"en", "de", "es", "fi", "pl", "el", "sl", "ro", "hr", "lt"}
)

_NOUN = frozenset({"NOUN"})
_ADJ = frozenset({"ADJ"})
_VERB = frozenset({"VERB"})
_ADV = frozenset({"ADV"})
_NOUN_ADJ = frozenset({"NOUN", "ADJ"})
_ADJ_ADV = frozenset({"ADJ", "ADV"})


@dataclass(frozen=True)
class DerivRule:
    """One deterministic productive derivational prefix or suffix rule."""

    affix: str
    kind: str  # "prefix" or "suffix"
    target_upos: frozenset[str]
    source_upos: str
    feats: tuple[str, ...]
    slot_class: str
    min_stem: int = 4
    stoplist: frozenset[str] = frozenset()


@dataclass(frozen=True)
class DerivPeelResult:
    """Result of peeling productive derivational affixes from a lemma."""

    stem: str
    root_upos: str
    morphs: tuple[MorphElem, ...]


def _sfx(
    affix: str,
    target_upos: frozenset[str],
    source_upos: str,
    feats: tuple[str, ...],
    slot_class: str = "CAT_DERIV",
    *,
    min_stem: int = 4,
    stoplist: Iterable[str] = (),
) -> DerivRule:
    return DerivRule(
        affix=affix,
        kind="suffix",
        target_upos=target_upos,
        source_upos=source_upos,
        feats=tuple(sorted(set(feats), key=lambda x: UFEAT_V2_INDEX[x])),
        slot_class=slot_class,
        min_stem=min_stem,
        stoplist=frozenset(w.lower() for w in stoplist),
    )


def _pfx(
    affix: str,
    target_upos: frozenset[str],
    source_upos: str,
    feats: tuple[str, ...],
    slot_class: str = "POL",
    *,
    min_stem: int = 4,
    stoplist: Iterable[str] = (),
) -> DerivRule:
    return DerivRule(
        affix=affix,
        kind="prefix",
        target_upos=target_upos,
        source_upos=source_upos,
        feats=tuple(sorted(set(feats), key=lambda x: UFEAT_V2_INDEX[x])),
        slot_class=slot_class,
        min_stem=min_stem,
        stoplist=frozenset(w.lower() for w in stoplist),
    )


_RULES_BY_LANG: dict[str, tuple[DerivRule, ...]] = {
    "en": (
        # Nominalizers
        _sfx(
            "ness",
            _NOUN,
            "ADJ",
            ("DERIV_NMLZ",),
            min_stem=3,
            stoplist=("business", "harness", "witness", "lioness", "princess", "baroness"),
        ),
        _sfx("ation", _NOUN, "VERB", ("DERIV_NMLZ",), min_stem=3, stoplist=("nation", "station")),
        _sfx("ition", _NOUN, "VERB", ("DERIV_NMLZ",), min_stem=3, stoplist=("position",)),
        _sfx(
            "tion",
            _NOUN,
            "VERB",
            ("DERIV_NMLZ",),
            min_stem=3,
            stoplist=("action", "mention", "motion", "notion", "option", "potion", "section"),
        ),
        _sfx(
            "ment",
            _NOUN,
            "VERB",
            ("DERIV_NMLZ",),
            min_stem=4,
            stoplist=("moment", "comment", "element", "document", "garment", "segment", "cement"),
        ),
        _sfx(
            "ity",
            _NOUN,
            "ADJ",
            ("DERIV_NMLZ",),
            min_stem=4,
            stoplist=("city", "pity", "entity", "deity", "parity", "charity", "quality"),
        ),
        _sfx(
            "ship",
            _NOUN,
            "NOUN",
            ("DERIV_NMLZ",),
            min_stem=4,
            stoplist=("worship", "starship", "warship", "spaceship", "battleship", "airship"),
        ),
        _sfx(
            "hood",
            _NOUN,
            "NOUN",
            ("DERIV_NMLZ",),
            min_stem=4,
            stoplist=("robinhood",),
        ),
        _sfx(
            "ance",
            _NOUN,
            "VERB",
            ("DERIV_NMLZ",),
            min_stem=4,
            stoplist=("chance", "dance", "finance", "glance", "romance", "balance", "advance"),
        ),
        _sfx(
            "ence",
            _NOUN,
            "VERB",
            ("DERIV_NMLZ",),
            min_stem=4,
            stoplist=("fence", "hence", "science", "silence", "sentence", "evidence", "essence"),
        ),
        _sfx("ism", _NOUN, "NOUN", ("DERIV_NMLZ",), min_stem=4, stoplist=("prism", "schism")),
        _sfx(
            "ist",
            _NOUN,
            "NOUN",
            ("DERIV_NMLZ",),
            min_stem=4,
            stoplist=("assist", "resist", "consist", "exist", "insist"),
        ),
        # Diminutives
        _sfx(
            "let",
            _NOUN,
            "NOUN",
            ("DERIV_DIM",),
            "MOD_DERIV",
            min_stem=4,
            stoplist=(
                "bullet",
                "wallet",
                "helmet",
                "tablet",
                "outlet",
                "toilet",
                "market",
                "basket",
                "carpet",
                "jacket",
                "packet",
                "pocket",
                "rocket",
                "ticket",
                "violet",
            ),
        ),
        # Adjectivizers / privatives
        _sfx("less", _ADJ, "NOUN", ("DERIV_PRIV",), "MOD_DERIV", min_stem=3, stoplist=("bless",)),
        _sfx(
            "able",
            _ADJ,
            "VERB",
            ("DERIV_ADJZ", "FEAT_ABIL"),
            min_stem=3,
            stoplist=("table", "cable", "fable", "gable", "sable", "stable"),
        ),
        _sfx("ible", _ADJ, "VERB", ("DERIV_ADJZ", "FEAT_ABIL"), min_stem=3, stoplist=("bible",)),
        _sfx("ful", _ADJ, "NOUN", ("DERIV_ADJZ",), min_stem=3, stoplist=("awful",)),
        _sfx(
            "ous",
            _ADJ,
            "NOUN",
            ("DERIV_ADJZ",),
            min_stem=4,
            stoplist=("famous", "serious", "various", "curious", "previous", "obvious", "enormous"),
        ),
        _sfx(
            "ive",
            _ADJ,
            "VERB",
            ("DERIV_ADJZ",),
            min_stem=4,
            stoplist=("alive", "drive", "olive", "naive", "motive", "native", "active", "passive"),
        ),
        # Verbalizers
        _sfx("ize", _VERB, "ADJ", ("DERIV_VBZ",), min_stem=4, stoplist=("seize", "prize")),
        _sfx(
            "ise",
            _VERB,
            "ADJ",
            ("DERIV_VBZ",),
            min_stem=4,
            stoplist=(
                "arise",
                "raise",
                "praise",
                "advise",
                "devise",
                "revise",
                "surprise",
                "promise",
            ),
        ),
        _sfx(
            "ify",
            _VERB,
            "ADJ",
            ("DERIV_VBZ",),
            min_stem=4,
            stoplist=("modify", "notify", "verify", "testify", "certify", "qualify", "identify"),
        ),
        # Adverbializers
        _sfx("wards", _ADV, "NOUN", ("DERIV_ADVZ",), min_stem=3),
        _sfx(
            "ward",
            _ADV,
            "NOUN",
            ("DERIV_ADVZ",),
            min_stem=3,
            stoplist=("award", "reward", "toward"),
        ),
        _sfx("wise", _ADV, "NOUN", ("DERIV_ADVZ",), min_stem=4, stoplist=("likewise", "otherwise")),
        _sfx(
            "ly",
            _ADV,
            "ADJ",
            ("DERIV_ADVZ",),
            min_stem=3,
            stoplist=("only", "early", "daily", "ally", "rely", "holy", "ugly", "silly", "july"),
        ),
        # Prefixes
        _pfx(
            "un",
            _ADJ_ADV | _VERB,
            "",
            ("POL_NEG",),
            "POL",
            min_stem=4,
            stoplist=(
                "under",
                "unite",
                "union",
                "unique",
                "unit",
                "universal",
                "uncle",
                "until",
                "unless",
            ),
        ),
        _pfx("non", _NOUN_ADJ, "", ("POL_NEG",), "POL", min_stem=4, stoplist=("none", "nonprofit")),
        _pfx(
            "dis",
            _VERB | _NOUN_ADJ,
            "",
            ("DERIV_REV",),
            "MOD_DERIV",
            min_stem=4,
            stoplist=(
                "disc",
                "dish",
                "disk",
                "discuss",
                "display",
                "distant",
                "district",
                "distinct",
                "distribute",
                "disaster",
                "disease",
                "dismiss",
                "dispose",
            ),
        ),
    ),
    "de": (
        # Nominalizers (keep -heit/-keit separate from -lich/-ig so chains like
        # freundlich+keit decompose into two ordered MorphElem entries)
        _sfx("heit", _NOUN, "ADJ", ("DERIV_NMLZ",), min_stem=3, stoplist=("scheit",)),
        _sfx("keit", _NOUN, "ADJ", ("DERIV_NMLZ",), min_stem=3),
        _sfx("schaft", _NOUN, "NOUN", ("DERIV_NMLZ",), min_stem=3),
        _sfx(
            "ung",
            _NOUN,
            "VERB",
            ("DERIV_NMLZ",),
            min_stem=4,
            stoplist=("sprung", "schwung", "dung", "jung", "lunge", "zunge", "zeitung"),
        ),
        _sfx(
            "tum",
            _NOUN,
            "NOUN",
            ("DERIV_NMLZ",),
            min_stem=4,
            stoplist=("datum", "faktum", "zentrum", "forum", "album"),
        ),
        _sfx("nis", _NOUN, "VERB", ("DERIV_NMLZ",), min_stem=4, stoplist=("tennis", "penis")),
        # Diminutives
        _sfx(
            "chen",
            _NOUN,
            "NOUN",
            ("DERIV_DIM",),
            "MOD_DERIV",
            min_stem=3,
            stoplist=(
                "kuchen",
                "kochen",
                "suchen",
                "machen",
                "lachen",
                "wochen",
                "brechen",
                "rechen",
                "rachen",
                "zeichen",
                "leichen",
                "weichen",
                "reichen",
            ),
        ),
        _sfx(
            "lein",
            _NOUN,
            "NOUN",
            ("DERIV_DIM",),
            "MOD_DERIV",
            min_stem=3,
            stoplist=("klein", "allein"),
        ),
        # Adjectivizers / privatives
        _sfx(
            "lich",
            _ADJ_ADV,
            "NOUN",
            ("DERIV_ADJZ",),
            min_stem=3,
            stoplist=("gleich", "reich", "weich", "teich", "bleich", "seicht"),
        ),
        _sfx(
            "isch",
            _ADJ,
            "NOUN",
            ("DERIV_ADJZ",),
            min_stem=4,
            stoplist=("frisch", "tisch", "fisch", "wisch"),
        ),
        _sfx("bar", _ADJ, "VERB", ("DERIV_ADJZ", "FEAT_ABIL"), min_stem=3, stoplist=("nachbar",)),
        _sfx("sam", _ADJ, "VERB", ("DERIV_ADJZ",), min_stem=4, stoplist=("balsam",)),
        _sfx("haft", _ADJ, "NOUN", ("DERIV_ADJZ",), min_stem=4),
        _sfx(
            "los",
            _ADJ,
            "NOUN",
            ("DERIV_PRIV",),
            "MOD_DERIV",
            min_stem=3,
            stoplist=("schloss", "klos"),
        ),
        # Verbalizers
        _sfx(
            "ieren",
            _VERB,
            "NOUN",
            ("DERIV_VBZ",),
            min_stem=4,
            stoplist=("frieren", "verlieren", "schmieren", "stieren", "zieren"),
        ),
        # Adverbializers
        _sfx("weise", _ADV, "NOUN", ("DERIV_ADVZ",), min_stem=4),
        # Prefixes
        _pfx(
            "un",
            _ADJ_ADV | _NOUN,
            "",
            ("POL_NEG",),
            "POL",
            min_stem=4,
            stoplist=("unser", "unten", "unter", "unfall", "universum", "union", "unze", "ungar"),
        ),
        _pfx(
            "miss",
            _VERB | _NOUN,
            "",
            ("DERIV_REV",),
            "MOD_DERIV",
            min_stem=4,
            stoplist=("mission", "missen"),
        ),
    ),
    "es": (
        # Nominalizers
        _sfx(
            "ación",
            _NOUN,
            "VERB",
            ("DERIV_NMLZ",),
            min_stem=3,
            stoplist=("nación", "estación", "oración"),
        ),
        _sfx("ición", _NOUN, "VERB", ("DERIV_NMLZ",), min_stem=3, stoplist=("posición", "edición")),
        _sfx(
            "ción",
            _NOUN,
            "VERB",
            ("DERIV_NMLZ",),
            min_stem=3,
            stoplist=("acción", "opción", "sección", "función"),
        ),
        _sfx(
            "sión",
            _NOUN,
            "VERB",
            ("DERIV_NMLZ",),
            min_stem=3,
            stoplist=("misión", "visión", "versión", "pasión", "sesión"),
        ),
        _sfx("miento", _NOUN, "VERB", ("DERIV_NMLZ",), min_stem=4),
        _sfx("idad", _NOUN, "ADJ", ("DERIV_NMLZ",), min_stem=3, stoplist=("ciudad",)),
        _sfx(
            "dad",
            _NOUN,
            "ADJ",
            ("DERIV_NMLZ",),
            min_stem=4,
            stoplist=("verdad", "ciudad", "mitad", "edad"),
        ),
        _sfx("tad", _NOUN, "ADJ", ("DERIV_NMLZ",), min_stem=4, stoplist=("mitad",)),
        _sfx(
            "eza",
            _NOUN,
            "ADJ",
            ("DERIV_NMLZ",),
            min_stem=4,
            stoplist=("cabeza", "cereza", "pieza", "mesa"),
        ),
        _sfx("ismo", _NOUN, "NOUN", ("DERIV_NMLZ",), min_stem=4),
        _sfx(
            "ista",
            _NOUN_ADJ,
            "NOUN",
            ("DERIV_NMLZ",),
            min_stem=4,
            stoplist=("lista", "vista", "pista", "artista"),
        ),
        _sfx(
            "dor",
            _NOUN,
            "VERB",
            ("DERIV_NMLZ",),
            min_stem=4,
            stoplist=("olor", "color", "dolor", "calor", "valor", "sudor", "ardor", "favor"),
        ),
        _sfx(
            "dora", _NOUN, "VERB", ("DERIV_NMLZ",), min_stem=4, stoplist=("hora", "mora", "flora")
        ),
        # Diminutives & augmentatives
        _sfx(
            "ito",
            _NOUN_ADJ,
            "NOUN",
            ("DERIV_DIM",),
            "MOD_DERIV",
            min_stem=4,
            stoplist=(
                "sitio",
                "mito",
                "rito",
                "grito",
                "frito",
                "éxito",
                "hábito",
                "delito",
                "crédito",
                "mérito",
            ),
        ),
        _sfx(
            "ita",
            _NOUN_ADJ,
            "NOUN",
            ("DERIV_DIM",),
            "MOD_DERIV",
            min_stem=4,
            stoplist=("cita", "pita", "visita", "receta", "maleta", "planeta", "poeta", "cometa"),
        ),
        _sfx(
            "illo",
            _NOUN_ADJ,
            "NOUN",
            ("DERIV_DIM",),
            "MOD_DERIV",
            min_stem=4,
            stoplist=(
                "brillo",
                "grillo",
                "sencillo",
                "amarillo",
                "cuchillo",
                "bolsillo",
                "pasillo",
                "castillo",
            ),
        ),
        _sfx(
            "illa",
            _NOUN_ADJ,
            "NOUN",
            ("DERIV_DIM",),
            "MOD_DERIV",
            min_stem=4,
            stoplist=("silla", "villa", "orilla", "rodilla", "semilla", "tortilla", "pantalla"),
        ),
        _sfx(
            "azo",
            _NOUN,
            "NOUN",
            ("DERIV_AUG",),
            "MOD_DERIV",
            min_stem=4,
            stoplist=(
                "brazo",
                "plazo",
                "trazo",
                "lazo",
                "mazo",
                "pedazo",
                "rechazo",
                "abrazo",
                "reemplazo",
            ),
        ),
        # Adjectivizers
        _sfx(
            "ble",
            _ADJ,
            "VERB",
            ("DERIV_ADJZ", "FEAT_ABIL"),
            min_stem=4,
            stoplist=("noble", "doble", "cable", "sable", "tabla", "roble", "posible"),
        ),
        _sfx(
            "oso",
            _ADJ,
            "NOUN",
            ("DERIV_ADJZ",),
            min_stem=4,
            stoplist=("esposo", "famoso", "reposo", "oso"),
        ),
        _sfx(
            "osa",
            _ADJ,
            "NOUN",
            ("DERIV_ADJZ",),
            min_stem=4,
            stoplist=("esposa", "cosa", "rosa", "losa", "famosa", "mariposa"),
        ),
        _sfx(
            "ivo",
            _ADJ,
            "VERB",
            ("DERIV_ADJZ",),
            min_stem=4,
            stoplist=("vivo", "olivo", "motivo", "archivo", "objetivo", "cultivo"),
        ),
        _sfx(
            "iva",
            _ADJ,
            "VERB",
            ("DERIV_ADJZ",),
            min_stem=4,
            stoplist=("viva", "oliva", "saliva", "alternativa"),
        ),
        # Verbalizers
        _sfx("ificar", _VERB, "ADJ", ("DERIV_VBZ",), min_stem=3),
        _sfx("izar", _VERB, "ADJ", ("DERIV_VBZ",), min_stem=4),
        # Adverbializers
        _sfx("mente", _ADV, "ADJ", ("DERIV_ADVZ",), min_stem=4, stoplist=("solamente",)),
        # Prefixes
        _pfx(
            "des",
            _VERB | _NOUN_ADJ,
            "",
            ("DERIV_REV",),
            "MOD_DERIV",
            min_stem=4,
            stoplist=("desde", "deseo", "destino", "desierto", "descanso", "desastre", "desfile"),
        ),
    ),
    "fi": (
        # Nominalizers
        _sfx("laisuus", _NOUN, "ADJ", ("DERIV_NMLZ",), min_stem=3),
        _sfx("läisyys", _NOUN, "ADJ", ("DERIV_NMLZ",), min_stem=3),
        _sfx("minen", _NOUN, "VERB", ("DERIV_NMLZ",), min_stem=3),
        _sfx("uus", _NOUN, "ADJ", ("DERIV_NMLZ",), min_stem=3, stoplist=("kuusi", "tuusi")),
        _sfx("yys", _NOUN, "ADJ", ("DERIV_NMLZ",), min_stem=3),
        _sfx(
            "sto",
            _NOUN,
            "NOUN",
            ("DERIV_NMLZ",),
            min_stem=4,
            stoplist=("osto", "nosto", "kosto", "posto", "toisto"),
        ),
        _sfx("stö", _NOUN, "NOUN", ("DERIV_NMLZ",), min_stem=4),
        # Adjectivizers / privatives
        _sfx("lainen", _NOUN_ADJ, "NOUN", ("DERIV_ADJZ",), min_stem=3),
        _sfx("läinen", _NOUN_ADJ, "NOUN", ("DERIV_ADJZ",), min_stem=3),
        _sfx("llinen", _ADJ, "NOUN", ("DERIV_ADJZ",), min_stem=3),
        _sfx("ton", _ADJ, "NOUN", ("DERIV_PRIV",), "MOD_DERIV", min_stem=3),
        _sfx("tön", _ADJ, "NOUN", ("DERIV_PRIV",), "MOD_DERIV", min_stem=3),
        # Causative verbalizers
        _sfx(
            "ttaa",
            _VERB,
            "VERB",
            ("VOICE_CAUS",),
            "VALENCY",
            min_stem=4,
            stoplist=("ottaa", "jättää", "antaa", "sättää"),
        ),
        _sfx(
            "ttää",
            _VERB,
            "VERB",
            ("VOICE_CAUS",),
            "VALENCY",
            min_stem=4,
            stoplist=("jättää", "pitää", "tietää"),
        ),
        # Adverbializers
        _sfx(
            "sti",
            _ADV,
            "ADJ",
            ("DERIV_ADVZ",),
            min_stem=4,
            stoplist=(
                "posti",
                "kasti",
                "risti",
                "tasti",
                "lasti",
                "pesti",
                "testi",
                "viesti",
                "muisti",
            ),
        ),
        # Prefixes
        _pfx("epä", _NOUN_ADJ | _ADV, "", ("POL_NEG",), "POL", min_stem=4),
    ),
    "pl": (
        # Nominalizers
        _sfx(
            "ość",
            _NOUN,
            "ADJ",
            ("DERIV_NMLZ",),
            min_stem=3,
            stoplist=("gość", "kość", "złość", "dość"),
        ),
        _sfx(
            "enie", _NOUN, "VERB", ("DERIV_NMLZ",), min_stem=4, stoplist=("kamienie", "promienie")
        ),
        _sfx("anie", _NOUN, "VERB", ("DERIV_NMLZ",), min_stem=4, stoplist=("tanie",)),
        _sfx("stwo", _NOUN, "NOUN", ("DERIV_NMLZ",), min_stem=4),
        _sfx("ctwo", _NOUN, "NOUN", ("DERIV_NMLZ",), min_stem=4),
        _sfx(
            "acja",
            _NOUN,
            "VERB",
            ("DERIV_NMLZ",),
            min_stem=4,
            stoplist=("stacja", "nacja", "racja", "gracja"),
        ),
        _sfx("izm", _NOUN, "NOUN", ("DERIV_NMLZ",), min_stem=4),
        _sfx("yzm", _NOUN, "NOUN", ("DERIV_NMLZ",), min_stem=4),
        _sfx("ista", _NOUN, "NOUN", ("DERIV_NMLZ",), min_stem=4, stoplist=("lista",)),
        _sfx("ysta", _NOUN, "NOUN", ("DERIV_NMLZ",), min_stem=4),
        # Adjectivizers
        _sfx("iczny", _ADJ, "NOUN", ("DERIV_ADJZ",), min_stem=3),
        _sfx("yczna", _ADJ, "NOUN", ("DERIV_ADJZ",), min_stem=3),
        _sfx("yczny", _ADJ, "NOUN", ("DERIV_ADJZ",), min_stem=3),
        _sfx("liwy", _ADJ, "VERB", ("DERIV_ADJZ", "FEAT_ABIL"), min_stem=4),
        _sfx("liwa", _ADJ, "VERB", ("DERIV_ADJZ", "FEAT_ABIL"), min_stem=4),
        _sfx("owy", _ADJ, "NOUN", ("DERIV_ADJZ",), min_stem=4, stoplist=("nowy", "gotowy")),
        _sfx(
            "owa",
            _ADJ,
            "NOUN",
            ("DERIV_ADJZ",),
            min_stem=4,
            stoplist=("głowa", "mowa", "sowa", "krowa", "nowa"),
        ),
        # Verbalizers
        _sfx("izować", _VERB, "NOUN", ("DERIV_VBZ",), min_stem=3),
        _sfx("ować", _VERB, "NOUN", ("DERIV_VBZ",), min_stem=4),
        _sfx("ywać", _VERB, "VERB", ("DERIV_VBZ",), min_stem=4),
        # Adverbializers
        _sfx("liwie", _ADV, "ADJ", ("DERIV_ADVZ",), min_stem=4),
        # Prefixes
        _pfx(
            "nie",
            _ADJ_ADV | _NOUN,
            "",
            ("POL_NEG",),
            "POL",
            min_stem=4,
            stoplist=("niebo", "niedziela", "niedźwiedź", "niemy"),
        ),
        _pfx(
            "bez",
            _NOUN_ADJ,
            "",
            ("DERIV_PRIV",),
            "MOD_DERIV",
            min_stem=4,
            stoplist=("beza", "bezik"),
        ),
        _pfx(
            "roz",
            _VERB | _NOUN,
            "",
            ("DERIV_REV",),
            "MOD_DERIV",
            min_stem=4,
            stoplist=("rozum", "rozmiar", "rozdział"),
        ),
    ),
    "el": (
        # Nominalizers
        _sfx("ότητα", _NOUN, "ADJ", ("DERIV_NMLZ",), min_stem=3),
        _sfx("ύτητα", _NOUN, "ADJ", ("DERIV_NMLZ",), min_stem=3),
        _sfx("ισμός", _NOUN, "NOUN", ("DERIV_NMLZ",), min_stem=3),
        _sfx("ιστής", _NOUN, "NOUN", ("DERIV_NMLZ",), min_stem=3),
        _sfx(
            "μός",
            _NOUN,
            "VERB",
            ("DERIV_NMLZ",),
            min_stem=4,
            stoplist=("ρυθμός", "αριθμός", "σεισμός", "θεσμός"),
        ),
        # Diminutives & augmentatives
        _sfx("άκι", _NOUN, "NOUN", ("DERIV_DIM",), "MOD_DERIV", min_stem=3, stoplist=("σακάκι",)),
        _sfx("ούλα", _NOUN, "NOUN", ("DERIV_DIM",), "MOD_DERIV", min_stem=3),
        _sfx(
            "άρα",
            _NOUN,
            "NOUN",
            ("DERIV_AUG",),
            "MOD_DERIV",
            min_stem=4,
            stoplist=("χαρά", "φορά", "παρά", "ώρα"),
        ),
        # Adjectivizers
        _sfx("ικός", _ADJ, "NOUN", ("DERIV_ADJZ",), min_stem=3),
        _sfx("ική", _ADJ, "NOUN", ("DERIV_ADJZ",), min_stem=3),
        _sfx("ικό", _ADJ, "NOUN", ("DERIV_ADJZ",), min_stem=3),
        _sfx("ιμος", _ADJ, "VERB", ("DERIV_ADJZ", "FEAT_ABIL"), min_stem=4),
        # Verbalizers
        _sfx(
            "ίζω",
            _VERB,
            "NOUN",
            ("DERIV_VBZ",),
            min_stem=4,
            stoplist=("νομίζω", "αρχίζω", "ελπίζω"),
        ),
        _sfx("ώνω", _VERB, "NOUN", ("DERIV_VBZ",), min_stem=4, stoplist=("δίνω", "μένω")),
        # Prefixes
        _pfx("ξε", _VERB, "", ("DERIV_REV",), "MOD_DERIV", min_stem=4, stoplist=("ξένος", "ξέρω")),
        _pfx("απο", _VERB | _NOUN, "", ("DERIV_REV",), "MOD_DERIV", min_stem=4),
    ),
    "sl": (
        # Nominalizers
        _sfx("nost", _NOUN, "ADJ", ("DERIV_NMLZ",), min_stem=3),
        _sfx(
            "ost",
            _NOUN,
            "ADJ",
            ("DERIV_NMLZ",),
            min_stem=4,
            stoplist=("most", "kost", "gost", "post"),
        ),
        _sfx("enje", _NOUN, "VERB", ("DERIV_NMLZ",), min_stem=4),
        _sfx("anje", _NOUN, "VERB", ("DERIV_NMLZ",), min_stem=4, stoplist=("stanje",)),
        _sfx("stvo", _NOUN, "NOUN", ("DERIV_NMLZ",), min_stem=4),
        _sfx("izem", _NOUN, "NOUN", ("DERIV_NMLZ",), min_stem=4),
        _sfx("acija", _NOUN, "VERB", ("DERIV_NMLZ",), min_stem=4, stoplist=("nacija",)),
        # Diminutives
        _sfx("ček", _NOUN, "NOUN", ("DERIV_DIM",), "MOD_DERIV", min_stem=3),
        # Adjectivizers
        _sfx("ljiv", _ADJ, "VERB", ("DERIV_ADJZ", "FEAT_ABIL"), min_stem=4),
        _sfx("ljiva", _ADJ, "VERB", ("DERIV_ADJZ", "FEAT_ABIL"), min_stem=4),
        _sfx("ski", _ADJ, "NOUN", ("DERIV_ADJZ",), min_stem=4),
        _sfx("ska", _ADJ, "NOUN", ("DERIV_ADJZ",), min_stem=4),
        _sfx("sko", _ADJ, "NOUN", ("DERIV_ADJZ",), min_stem=4),
        # Verbalizers
        _sfx("irati", _VERB, "NOUN", ("DERIV_VBZ",), min_stem=4),
        _sfx("ovati", _VERB, "NOUN", ("DERIV_VBZ",), min_stem=4),
        # Prefixes
        _pfx(
            "ne",
            _ADJ_ADV | _NOUN,
            "",
            ("POL_NEG",),
            "POL",
            min_stem=4,
            stoplist=("nebo", "nedelja", "nemec", "nekaj", "neko"),
        ),
        _pfx("brez", _NOUN_ADJ, "", ("DERIV_PRIV",), "MOD_DERIV", min_stem=4, stoplist=("breza",)),
        _pfx(
            "raz",
            _VERB | _NOUN,
            "",
            ("DERIV_REV",),
            "MOD_DERIV",
            min_stem=4,
            stoplist=("razum", "razred"),
        ),
    ),
    "ro": (
        # Nominalizers
        _sfx("itate", _NOUN, "ADJ", ("DERIV_NMLZ",), min_stem=3),
        _sfx("tate", _NOUN, "ADJ", ("DERIV_NMLZ",), min_stem=4, stoplist=("cetate", "unitate")),
        _sfx(
            "siune",
            _NOUN,
            "VERB",
            ("DERIV_NMLZ",),
            min_stem=4,
            stoplist=("misiune", "versiune", "sesiune"),
        ),
        _sfx(
            "ție",
            _NOUN,
            "VERB",
            ("DERIV_NMLZ",),
            min_stem=4,
            stoplist=("nație", "stație", "secție", "funcție"),
        ),
        _sfx(
            "ment",
            _NOUN,
            "VERB",
            ("DERIV_NMLZ",),
            min_stem=4,
            stoplist=("moment", "element", "segment", "document"),
        ),
        _sfx("ism", _NOUN, "NOUN", ("DERIV_NMLZ",), min_stem=4),
        _sfx("ist", _NOUN_ADJ, "NOUN", ("DERIV_NMLZ",), min_stem=4, stoplist=("trist", "exist")),
        # Diminutives
        _sfx("ișor", _NOUN_ADJ, "NOUN", ("DERIV_DIM",), "MOD_DERIV", min_stem=3),
        _sfx("ișoară", _NOUN_ADJ, "NOUN", ("DERIV_DIM",), "MOD_DERIV", min_stem=3),
        _sfx("uț", _NOUN_ADJ, "NOUN", ("DERIV_DIM",), "MOD_DERIV", min_stem=3, stoplist=("măruț",)),
        _sfx("uță", _NOUN_ADJ, "NOUN", ("DERIV_DIM",), "MOD_DERIV", min_stem=3),
        # Adjectivizers
        _sfx(
            "bil",
            _ADJ,
            "VERB",
            ("DERIV_ADJZ", "FEAT_ABIL"),
            min_stem=4,
            stoplist=("mobil", "nobil", "stabil"),
        ),
        _sfx("bilă", _ADJ, "VERB", ("DERIV_ADJZ", "FEAT_ABIL"), min_stem=4, stoplist=("mobilă",)),
        _sfx("os", _ADJ, "NOUN", ("DERIV_ADJZ",), min_stem=4, stoplist=("frumos", "faimos")),
        _sfx(
            "oasă", _ADJ, "NOUN", ("DERIV_ADJZ",), min_stem=4, stoplist=("casă", "masă", "frumoasă")
        ),
        # Verbalizers
        _sfx("ifica", _VERB, "ADJ", ("DERIV_VBZ",), min_stem=3),
        _sfx("iza", _VERB, "ADJ", ("DERIV_VBZ",), min_stem=4),
        # Prefixes
        _pfx(
            "ne",
            _ADJ_ADV | _NOUN,
            "",
            ("POL_NEG",),
            "POL",
            min_stem=4,
            stoplist=("negru", "nevoie", "nepot", "nerv"),
        ),
        _pfx("dez", _VERB | _NOUN, "", ("DERIV_REV",), "MOD_DERIV", min_stem=4),
        _pfx(
            "des",
            _VERB | _NOUN,
            "",
            ("DERIV_REV",),
            "MOD_DERIV",
            min_stem=4,
            stoplist=("destin", "desen", "despre"),
        ),
    ),
    "hr": (
        # Nominalizers
        _sfx("nost", _NOUN, "ADJ", ("DERIV_NMLZ",), min_stem=3),
        _sfx(
            "ost",
            _NOUN,
            "ADJ",
            ("DERIV_NMLZ",),
            min_stem=4,
            stoplist=("most", "kost", "gost", "post"),
        ),
        _sfx("enje", _NOUN, "VERB", ("DERIV_NMLZ",), min_stem=4),
        _sfx("anje", _NOUN, "VERB", ("DERIV_NMLZ",), min_stem=4, stoplist=("stanje", "imanje")),
        _sfx("stvo", _NOUN, "NOUN", ("DERIV_NMLZ",), min_stem=4),
        _sfx("izam", _NOUN, "NOUN", ("DERIV_NMLZ",), min_stem=4),
        _sfx("acija", _NOUN, "VERB", ("DERIV_NMLZ",), min_stem=4, stoplist=("nacija",)),
        # Diminutives
        _sfx("čić", _NOUN, "NOUN", ("DERIV_DIM",), "MOD_DERIV", min_stem=3),
        # Adjectivizers
        _sfx("ljiv", _ADJ, "VERB", ("DERIV_ADJZ", "FEAT_ABIL"), min_stem=4),
        _sfx("ljiva", _ADJ, "VERB", ("DERIV_ADJZ", "FEAT_ABIL"), min_stem=4),
        _sfx("ski", _ADJ, "NOUN", ("DERIV_ADJZ",), min_stem=4),
        _sfx("ska", _ADJ, "NOUN", ("DERIV_ADJZ",), min_stem=4),
        _sfx("sko", _ADJ, "NOUN", ("DERIV_ADJZ",), min_stem=4),
        # Verbalizers
        _sfx("izirati", _VERB, "NOUN", ("DERIV_VBZ",), min_stem=3),
        _sfx("irati", _VERB, "NOUN", ("DERIV_VBZ",), min_stem=4),
        _sfx("ovati", _VERB, "NOUN", ("DERIV_VBZ",), min_stem=4),
        # Prefixes
        _pfx(
            "ne",
            _ADJ_ADV | _NOUN,
            "",
            ("POL_NEG",),
            "POL",
            min_stem=4,
            stoplist=("nebo", "nedjelja", "neki", "neko"),
        ),
        _pfx("bez", _NOUN_ADJ, "", ("DERIV_PRIV",), "MOD_DERIV", min_stem=4, stoplist=("beza",)),
        _pfx(
            "raz",
            _VERB | _NOUN,
            "",
            ("DERIV_REV",),
            "MOD_DERIV",
            min_stem=4,
            stoplist=("razum", "razred"),
        ),
    ),
    "lt": (
        # Nominalizers
        _sfx("imas", _NOUN, "VERB", ("DERIV_NMLZ",), min_stem=3, stoplist=("kaimas",)),
        _sfx("ymas", _NOUN, "VERB", ("DERIV_NMLZ",), min_stem=3),
        _sfx("umas", _NOUN, "ADJ", ("DERIV_NMLZ",), min_stem=3, stoplist=("dūmas", "kūnas")),
        _sfx("ybė", _NOUN, "ADJ", ("DERIV_NMLZ",), min_stem=3),
        _sfx("ystė", _NOUN, "NOUN", ("DERIV_NMLZ",), min_stem=3),
        _sfx("izmas", _NOUN, "NOUN", ("DERIV_NMLZ",), min_stem=4),
        _sfx("istas", _NOUN, "NOUN", ("DERIV_NMLZ",), min_stem=4),
        _sfx("acija", _NOUN, "VERB", ("DERIV_NMLZ",), min_stem=4, stoplist=("nacija",)),
        # Diminutives
        _sfx("elis", _NOUN, "NOUN", ("DERIV_DIM",), "MOD_DERIV", min_stem=3, stoplist=("kelis",)),
        _sfx("elė", _NOUN, "NOUN", ("DERIV_DIM",), "MOD_DERIV", min_stem=3),
        _sfx("iukas", _NOUN, "NOUN", ("DERIV_DIM",), "MOD_DERIV", min_stem=3),
        _sfx("iukė", _NOUN, "NOUN", ("DERIV_DIM",), "MOD_DERIV", min_stem=3),
        # Adjectivizers
        _sfx("iškas", _ADJ, "NOUN", ("DERIV_ADJZ",), min_stem=3),
        _sfx("iška", _ADJ, "NOUN", ("DERIV_ADJZ",), min_stem=3),
        _sfx("ingas", _ADJ, "NOUN", ("DERIV_ADJZ",), min_stem=3),
        _sfx("inga", _ADJ, "NOUN", ("DERIV_ADJZ",), min_stem=3),
        _sfx("inis", _ADJ, "NOUN", ("DERIV_ADJZ",), min_stem=4, stoplist=("kūnis",)),
        _sfx("inė", _ADJ, "NOUN", ("DERIV_ADJZ",), min_stem=4),
        # Verbalizers
        _sfx("izuoti", _VERB, "NOUN", ("DERIV_VBZ",), min_stem=3),
        _sfx("uoti", _VERB, "NOUN", ("DERIV_VBZ",), min_stem=4),
        _sfx("inti", _VERB, "ADJ", ("DERIV_VBZ",), min_stem=4, stoplist=("pinti", "tinti")),
        # Adverbializers
        _sfx("iškai", _ADV, "ADJ", ("DERIV_ADVZ",), min_stem=3),
        _sfx("ingai", _ADV, "ADJ", ("DERIV_ADVZ",), min_stem=3),
        # Prefixes
        _pfx(
            "ne",
            _ADJ_ADV | _NOUN | _VERB,
            "",
            ("POL_NEG",),
            "POL",
            min_stem=4,
            stoplist=("nėra", "nesvarbu"),
        ),
        _pfx("be", _NOUN_ADJ, "", ("DERIV_PRIV",), "MOD_DERIV", min_stem=4, stoplist=("beržas",)),
    ),
}


def _validate_rules() -> None:
    assert set(_RULES_BY_LANG.keys()) == SUPPORTED_MIT_DERIV_LANGS
    for lang, rules in _RULES_BY_LANG.items():
        for rule in rules:
            if not rule.affix or rule.affix != rule.affix.lower():
                raise ValueError(f"mit_deriv({lang}): affix must be lowercase non-empty: {rule}")
            if rule.kind not in ("prefix", "suffix"):
                raise ValueError(f"mit_deriv({lang}): invalid kind {rule.kind!r}")
            if not rule.target_upos or not rule.target_upos.issubset(UPOS_17_SET):
                raise ValueError(f"mit_deriv({lang}): invalid target_upos {rule.target_upos!r}")
            if rule.source_upos and rule.source_upos not in UPOS_17_SET:
                raise ValueError(f"mit_deriv({lang}): invalid source_upos {rule.source_upos!r}")
            if rule.slot_class not in USLOT_CLASS_SET:
                raise ValueError(f"mit_deriv({lang}): invalid slot_class {rule.slot_class!r}")
            if not rule.feats:
                raise ValueError(f"mit_deriv({lang}): rule {rule.affix!r} has empty feats")
            for feat in rule.feats:
                if feat not in UFEAT_V2_SET:
                    raise ValueError(f"mit_deriv({lang}): invalid ufeat atom {feat!r}")
            if rule.min_stem < 3:
                raise ValueError(f"mit_deriv({lang}): min_stem must be >= 3 for {rule.affix!r}")


_validate_rules()

# Pre-index rules per language sorted by descending affix length so longest matches win.
_SUFFIXES_BY_LANG: dict[str, tuple[DerivRule, ...]] = {
    lang: tuple(
        sorted((r for r in rules if r.kind == "suffix"), key=lambda r: (-len(r.affix), r.affix))
    )
    for lang, rules in _RULES_BY_LANG.items()
}
_PREFIXES_BY_LANG: dict[str, tuple[DerivRule, ...]] = {
    lang: tuple(
        sorted((r for r in rules if r.kind == "prefix"), key=lambda r: (-len(r.affix), r.affix))
    )
    for lang, rules in _RULES_BY_LANG.items()
}


def _normalize_lang(lang: str) -> str:
    return (lang or "").strip().lower().replace("_", "-").split("-", 1)[0]


def get_deriv_rules(lang: str) -> tuple[DerivRule, ...]:
    """Return the immutable tuple of MIT derivational rules for ``lang``."""
    return _RULES_BY_LANG.get(_normalize_lang(lang), ())


def _match_rule(
    stem: str,
    cur_upos: str,
    rules: tuple[DerivRule, ...],
    *,
    is_suffix: bool,
) -> DerivRule | None:
    for rule in rules:
        if cur_upos not in rule.target_upos:
            continue
        if stem in rule.stoplist:
            continue
        alen = len(rule.affix)
        if len(stem) - alen < rule.min_stem:
            continue
        if is_suffix and stem.endswith(rule.affix):
            return rule
        if not is_suffix and stem.startswith(rule.affix):
            return rule
    return None


def peel_derivation(
    lang: str,
    upos: str,
    lemma: str,
    *,
    existing_feats: Iterable[str] = (),
    max_steps: int = 3,
) -> DerivPeelResult:
    """Peel high-precision productive derivational affixes from ``lemma``.

    Args:
        lang: ISO language code (normalized to primary subtag). Unsupported
            languages return an empty ``morphs`` tuple unchanged.
        upos: Canonical UD UPOS tag for the whole word token.
        lemma: Token lemma string. Strings containing a UUID/GUID or whitespace
            are left unpeeled.
        existing_feats: ``UFEAT_V2`` atoms already emitted on the token (e.g.
            from UD features). Matching atoms are skipped to avoid duplicates.
        max_steps: Maximum recursive peel steps (default 3).

    Returns:
        ``DerivPeelResult`` containing ``stem``, inferred ``root_upos``, and
        ordered ``MorphElem`` entries with root-relative ``UORD_11`` buckets
        (prefixes inner->outer, suffixes inner->outer).
    """
    upos_norm = (upos or "").strip().upper()
    if upos_norm not in UPOS_17_SET:
        upos_norm = "UNK"

    clean_lemma = (lemma or "").strip()
    if not clean_lemma or has_guid(clean_lemma):
        return DerivPeelResult(stem="", root_upos=upos_norm, morphs=())

    norm_lang = _normalize_lang(lang)
    sfx_rules = _SUFFIXES_BY_LANG.get(norm_lang)
    pfx_rules = _PREFIXES_BY_LANG.get(norm_lang)
    if not sfx_rules and not pfx_rules:
        return DerivPeelResult(stem=clean_lemma, root_upos=upos_norm, morphs=())

    if any(ch.isspace() for ch in clean_lemma) or max_steps < 1:
        return DerivPeelResult(stem=clean_lemma, root_upos=upos_norm, morphs=())

    cur_stem = unicodedata.normalize("NFC", clean_lemma.lower())
    if not cur_stem.isalpha():
        return DerivPeelResult(stem=clean_lemma, root_upos=upos_norm, morphs=())

    cur_upos = upos_norm
    peeled_suffixes: list[DerivRule] = []
    peeled_prefixes: list[DerivRule] = []
    seen_affixes: set[tuple[str, str]] = set()
    used_feats: set[str] = set(existing_feats)

    for _ in range(max_steps):
        matched_any = False
        # Try prefixes before category-changing suffixes so prefixes attach to the
        # outer word's POS (e.g. el ξεκλειδώνω, de unmöglich, es desorganización).
        # Prefixes that only target ADJ/VERB (e.g. en un-) still wait for outer
        # nominalizers like -ness to peel first (unhappiness -> unhappi -> happi).
        if pfx_rules:
            rule = _match_rule(cur_stem, cur_upos, pfx_rules, is_suffix=False)
            if rule is not None and ("prefix", rule.affix) not in seen_affixes:
                peeled_prefixes.append(rule)
                seen_affixes.add(("prefix", rule.affix))
                cur_stem = cur_stem[len(rule.affix) :]
                if rule.source_upos:
                    cur_upos = rule.source_upos
                matched_any = True
        if not matched_any and sfx_rules:
            rule = _match_rule(cur_stem, cur_upos, sfx_rules, is_suffix=True)
            if rule is not None and ("suffix", rule.affix) not in seen_affixes:
                peeled_suffixes.append(rule)
                seen_affixes.add(("suffix", rule.affix))
                cur_stem = cur_stem[: -len(rule.affix)]
                if rule.source_upos:
                    cur_upos = rule.source_upos
                matched_any = True
        if not matched_any:
            break

    if not peeled_prefixes and not peeled_suffixes:
        return DerivPeelResult(stem=clean_lemma, root_upos=upos_norm, morphs=())

    # Reverse from outermost->innermost peel order to root-relative inner->outer order.
    morphs: list[MorphElem] = []
    for dist, rule in enumerate(reversed(peeled_prefixes), start=1):
        new_feats = tuple(f for f in rule.feats if f not in used_feats)
        if not new_feats:
            continue
        used_feats.update(new_feats)
        morphs.append(
            MorphElem(
                feats=new_feats,
                slot_class=rule.slot_class,
                ord_bucket=_clamp_pre_ord(dist),
            )
        )
    for dist, rule in enumerate(reversed(peeled_suffixes), start=1):
        new_feats = tuple(f for f in rule.feats if f not in used_feats)
        if not new_feats:
            continue
        used_feats.update(new_feats)
        morphs.append(
            MorphElem(
                feats=new_feats,
                slot_class=rule.slot_class,
                ord_bucket=_clamp_suf_ord(dist),
            )
        )

    if not morphs:
        return DerivPeelResult(stem=clean_lemma, root_upos=upos_norm, morphs=())

    return DerivPeelResult(stem=cur_stem, root_upos=cur_upos, morphs=tuple(morphs))
