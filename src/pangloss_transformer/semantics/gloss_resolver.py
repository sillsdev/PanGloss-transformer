"""Resolve and clean sense glosses with ``en-x-unique`` precedence.

Precedence rule per sense:
1. Read ``en-x-unique`` when non-empty and free of raw UUID/GUID strings.
2. Otherwise fall back to ``en``.

Cleaning strips balanced parenthetical grammatical/dictionary notes, splits
semicolon-separated multi-senses, rejects any raw UUID/GUID string via
:func:`pangloss_transformer.schema.has_guid`, and flags bare echoes of the
target surface/citation form so they do not poison semantic seeding.

This module is pure Python (zero ``torch`` dependency).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pangloss_transformer.schema import has_guid

GlossSource = Literal["en-x-unique", "en", "none"]

_WS_RE = re.compile(r"\s+")
_FORM_KEYS = ("form", "citation_form", "surface_form")


@dataclass(frozen=True)
class ResolvedGloss:
    """Cleaned gloss resolution result for a single lexical sense."""

    primary: str
    alternatives: tuple[str, ...] = ()
    source: GlossSource = "none"
    is_echo: bool = False
    skipped_guid: bool = False

    @property
    def is_unglossed(self) -> bool:
        """Return True when the sense has no usable gloss or only echoes the form."""
        return (not self.primary) or self.is_echo

    @property
    def all_glosses(self) -> tuple[str, ...]:
        """Return all cleaned non-empty gloss segments, primary first."""
        if not self.primary:
            return ()
        return (self.primary, *self.alternatives)


def _strip_parentheticals(text: str) -> str:
    """Remove only matched ``(...)`` note groups, leaving unmatched parens intact."""
    stack: list[int] = []
    spans: list[tuple[int, int]] = []
    for idx, ch in enumerate(text):
        if ch == "(":
            stack.append(idx)
        elif ch == ")" and stack:
            start = stack.pop()
            end = idx + 1
            while spans and spans[-1][0] >= start:
                spans.pop()
            spans.append((start, end))
    if not spans:
        return text
    out: list[str] = []
    pos = 0
    for start, end in spans:
        if start > pos:
            out.append(text[pos:start])
        pos = end
    if pos < len(text):
        out.append(text[pos:])
    return "".join(out)


def _collapse_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def clean_gloss(text: str | None) -> str:
    """Clean a single gloss string, rejecting raw GUIDs and parenthetical notes.

    Preserves internal qualification dots (for example ``bank.river`` or
    ``walk.slow.confident``). Returns ``""`` for ``None``, empty strings, or
    any string containing a raw UUID/GUID substring.
    """
    if not isinstance(text, str) or not text:
        return ""
    if has_guid(text):
        return ""
    return _collapse_ws(_strip_parentheticals(text))


def split_gloss_senses(text: str | None) -> tuple[str, ...]:
    """Split a raw gloss string on ``;`` and return unique cleaned segments.

    Returns an empty tuple when ``text`` is missing, empty, or contains a raw
    UUID/GUID substring.
    """
    if not isinstance(text, str) or not text:
        return ()
    if has_guid(text):
        return ()

    seen: set[str] = set()
    segments: list[str] = []
    for raw_part in _strip_parentheticals(text).split(";"):
        part = _collapse_ws(raw_part)
        if not part or part in seen:
            continue
        seen.add(part)
        segments.append(part)
    return tuple(segments)


def _strip_edge_punct(text: str) -> str:
    """Strip leading and trailing Unicode punctuation characters."""
    start = 0
    end = len(text)
    while start < end and unicodedata.category(text[start]).startswith("P"):
        start += 1
    while end > start and unicodedata.category(text[end - 1]).startswith("P"):
        end -= 1
    return text[start:end]


def normalize_for_echo(text: str) -> str:
    """Normalize text for case-, diacritic-, and edge-punctuation-insensitive echo checks."""
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return _strip_edge_punct(_collapse_ws(stripped)).strip().casefold()


def is_form_echo(gloss: str, form: str | None) -> bool:
    """Return True if ``gloss`` is a bare copy of ``form``."""
    if not gloss or not isinstance(form, str) or not form:
        return False
    norm_gloss = normalize_for_echo(gloss)
    norm_form = normalize_for_echo(form)
    return bool(norm_gloss) and norm_gloss == norm_form


def resolve_gloss(
    en_x_unique: str | None = None,
    en: str | None = None,
    form: str | None = None,
) -> ResolvedGloss:
    """Resolve a sense gloss preferring ``en-x-unique`` over ``en``."""
    skipped_guid = False

    candidates: tuple[tuple[GlossSource, str | None], ...] = (
        ("en-x-unique", en_x_unique),
        ("en", en),
    )
    for source, raw in candidates:
        if not isinstance(raw, str) or not raw:
            continue
        if has_guid(raw):
            skipped_guid = True
            continue
        segments = split_gloss_senses(raw)
        if not segments:
            continue
        non_echo = [seg for seg in segments if not is_form_echo(seg, form)]
        if non_echo:
            return ResolvedGloss(
                primary=non_echo[0],
                alternatives=tuple(non_echo[1:]),
                source=source,
                is_echo=False,
                skipped_guid=skipped_guid,
            )
        return ResolvedGloss(
            primary=segments[0],
            alternatives=segments[1:],
            source=source,
            is_echo=True,
            skipped_guid=skipped_guid,
        )

    return ResolvedGloss(
        primary="",
        alternatives=(),
        source="none",
        is_echo=False,
        skipped_guid=skipped_guid,
    )


def _extract_str_field(mapping: Mapping[str, Any], key: str) -> str | None:
    value = mapping.get(key)
    return value if isinstance(value, str) else None


def resolve_sense_gloss(
    sense: Mapping[str, Any],
    form: str | None = None,
) -> ResolvedGloss:
    """Resolve a gloss from a dict/JSON sense record.

    Supported shapes:
    - ``{"glosses": {"en-x-unique": ..., "en": ...}}``
    - ``{"gloss_en_x_unique": ..., "gloss_en": ...}``
    - ``{"en-x-unique": ..., "en": ...}``

    When ``form`` is omitted, falls back to ``form``, ``citation_form``, or
    ``surface_form`` keys on ``sense`` if present.
    """
    en_x_unique: str | None = None
    en: str | None = None

    glosses = sense.get("glosses")
    if isinstance(glosses, Mapping):
        en_x_unique = _extract_str_field(glosses, "en-x-unique")
        en = _extract_str_field(glosses, "en")

    if en_x_unique is None:
        en_x_unique = _extract_str_field(sense, "gloss_en_x_unique")
    if en is None:
        en = _extract_str_field(sense, "gloss_en")

    if en_x_unique is None:
        en_x_unique = _extract_str_field(sense, "en-x-unique")
    if en is None:
        en = _extract_str_field(sense, "en")

    resolved_form = form
    if resolved_form is None:
        for key in _FORM_KEYS:
            candidate = _extract_str_field(sense, key)
            if candidate:
                resolved_form = candidate
                break

    return resolve_gloss(en_x_unique=en_x_unique, en=en, form=resolved_form)


__all__ = [
    "GlossSource",
    "ResolvedGloss",
    "clean_gloss",
    "is_form_echo",
    "normalize_for_echo",
    "resolve_gloss",
    "resolve_sense_gloss",
    "split_gloss_senses",
]
