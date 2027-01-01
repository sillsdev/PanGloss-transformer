"""Pure-Python/NumPy root embedding seeding from resolved and qualified glosses.

Bridges :mod:`pangloss_transformer.semantics.gloss_resolver` (``en-x-unique``
precedence, parenthetical stripping, GUID rejection, echo detection) and
:mod:`pangloss_transformer.semantics.qualifier_codec` (ordered ``head.q1.q2...``
Gram-Schmidt geometric decay) for target-language fine-tuning initialization.

Zero ``torch`` dependency.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from pangloss_transformer.models.vocab import SPECIAL_TOKS
from pangloss_transformer.semantics.gloss_resolver import resolve_gloss, resolve_sense_gloss
from pangloss_transformer.semantics.qualifier_codec import (
    DEFAULT_EPS,
    DEFAULT_LAMBDA_DECAY,
    DEFAULT_W0,
    GlossVectorLookup,
    StaticGlossTable,
    encode_qualified_gloss,
)

_SPECIAL_SET = frozenset(SPECIAL_TOKS)


def _resolve_raw_root_gloss(raw: Any):
    if isinstance(raw, Mapping):
        return resolve_sense_gloss(raw)
    if isinstance(raw, str):
        return resolve_gloss(en=raw)
    return None


def seed_root_embeddings_from_glosses(
    vocab: Any,
    root_glosses: Mapping[str, Any] | None,
    gloss_lookup: GlossVectorLookup | Mapping[str, np.ndarray] | None,
    *,
    base_vecs: np.ndarray | None = None,
    w_0: float = DEFAULT_W0,
    lambda_decay: float = DEFAULT_LAMBDA_DECAY,
    eps: float = DEFAULT_EPS,
    overwrite_existing: bool = False,
) -> tuple[np.ndarray | None, dict[str, int]]:
    """Seed root vectors from raw grammar glosses using ``en-x-unique`` precedence.

    When ``root_glosses`` or ``gloss_lookup`` is ``None``, returns ``base_vecs``
    unchanged (copied to ``float32`` when provided) with zero-seeded telemetry so
    callers can fall back cleanly when gloss packs are unavailable.

    Parameters
    ----------
    vocab:
        Object or mapping exposing ``root_to_id`` (``dict[str, int]``).
    root_glosses:
        Mapping from root vocab key to either a sense dict (supporting
        ``{"glosses": {"en-x-unique": ..., "en": ...}}``,
        ``{"gloss_en_x_unique": ..., "gloss_en": ...}``, or
        ``{"en-x-unique": ..., "en": ...}``) or a raw English gloss string.
    gloss_lookup:
        Static gloss lookup implementing :class:`GlossVectorLookup` or a raw
        mapping from English term to 1-D vector.
    base_vecs:
        Optional existing ``(n_roots, dim)`` array (for example LaBSE vectors).
        Non-zero rows are preserved unless ``overwrite_existing=True``.
    """
    root_to_id: Mapping[str, int] = (
        vocab["root_to_id"] if isinstance(vocab, Mapping) else vocab.root_to_id
    )
    stats = {
        "n_seeded": 0,
        "n_from_en_x_unique": 0,
        "n_from_en": 0,
        "n_fallback_base": 0,
        "n_missing": 0,
        "n_echo": 0,
        "n_skipped_guid": 0,
    }

    if base_vecs is not None:
        out = np.asarray(base_vecs, dtype=np.float32).copy()
        if out.ndim != 2:
            raise ValueError(f"base_vecs must be 2-D, got shape {out.shape}")
        if out.shape[0] != len(root_to_id):
            raise ValueError(
                f"base_vecs row count {out.shape[0]} does not match "
                f"len(root_to_id)={len(root_to_id)}"
            )
    else:
        out = None

    if root_glosses is None or gloss_lookup is None:
        for root_key, rid in root_to_id.items():
            if root_key in _SPECIAL_SET:
                continue
            if out is not None and float(np.linalg.norm(out[rid])) > eps:
                stats["n_fallback_base"] += 1
            else:
                stats["n_missing"] += 1
        return out, stats

    lookup: GlossVectorLookup = (
        StaticGlossTable(gloss_lookup, normalize=True, eps=eps)
        if isinstance(gloss_lookup, Mapping)
        else gloss_lookup
    )
    dim = int(lookup.dim)
    if out is None:
        out = np.zeros((len(root_to_id), dim), dtype=np.float32)
    elif out.shape[1] != dim:
        raise ValueError(
            f"base_vecs dimension {out.shape[1]} does not match gloss_lookup.dim={dim}"
        )

    for root_key, rid in root_to_id.items():
        if root_key in _SPECIAL_SET:
            continue
        has_existing = float(np.linalg.norm(out[rid])) > eps
        if has_existing and not overwrite_existing:
            stats["n_fallback_base"] += 1
            continue

        raw = root_glosses.get(root_key)
        resolved = _resolve_raw_root_gloss(raw) if raw is not None else None
        if resolved is None:
            if has_existing:
                stats["n_fallback_base"] += 1
            else:
                stats["n_missing"] += 1
            continue

        if resolved.skipped_guid:
            stats["n_skipped_guid"] += 1
        if resolved.is_echo:
            stats["n_echo"] += 1
        if resolved.is_unglossed:
            if has_existing:
                stats["n_fallback_base"] += 1
            elif not resolved.is_echo:
                stats["n_missing"] += 1
            continue

        seeded_vec: np.ndarray | None = None
        for candidate in resolved.all_glosses:
            vec = encode_qualified_gloss(
                candidate,
                lookup,
                w_0=w_0,
                lambda_decay=lambda_decay,
                eps=eps,
            )
            if float(np.linalg.norm(vec)) > eps:
                seeded_vec = vec
                break

        if seeded_vec is None:
            if has_existing:
                stats["n_fallback_base"] += 1
            else:
                stats["n_missing"] += 1
            continue

        out[rid] = seeded_vec
        stats["n_seeded"] += 1
        if resolved.source == "en-x-unique":
            stats["n_from_en_x_unique"] += 1
        elif resolved.source == "en":
            stats["n_from_en"] += 1

    return out, stats


__all__ = ["seed_root_embeddings_from_glosses"]
