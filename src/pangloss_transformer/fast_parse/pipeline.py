"""End-to-end fast PanGloss-U v2 ``.safetensors`` shard builder.

Combines:
1. Hard language-exclusion validation via ``ExcludePolicy`` so held-out target
   families cannot enter universal pretraining shards.
2. Tokenization and hash-feature extraction via ``pg-fast-shard`` (with a pure
   Python/NumPy fallback when the Rust binary is not built).
3. Lazy-imported ``FastSpacyExactGPU`` annotation (GPU ``bf16`` or CPU ``fp32``),
   or an injected mock annotator for CI tests.
4. Vectorized ``UV2MorphLookupTable`` mapping from morph class IDs to canonical
   ``PanGloss-U v2`` integer tensors (``upos_ids``, CSR ``ufeat_ids``).
5. Deterministic ``root_vocab.json`` construction with 6 reserved special tokens
   and strict GUID rejection.
6. Deterministic temperature-balanced interleaving (``alpha``, ``seed``) across
   languages into ``N`` equal ``.safetensors`` shards plus ``manifest.json``
   with SHA-256 checksums.

``torch`` and ``spacy`` are never imported at module top level so pure-Python
and NumPy sharding, interleaving, and manifest helpers run in lightweight CI.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pangloss_transformer.corpus.manifest import compute_file_sha256, utc_now_iso
from pangloss_transformer.corpus.registry import (
    CorpusConfigError,
    ExcludePolicy,
    is_license_allowed,
    load_exclude_policy,
    merge_exclude_policies,
)
from pangloss_transformer.fast_parse._constants import (
    DEFAULT_HASH_COLUMNS,
    DEFAULT_HASH_SEEDS,
    DEFAULT_TABLE_ROWS,
)
from pangloss_transformer.fast_parse.mit_deriv import peel_derivation
from pangloss_transformer.fast_parse.rust_frontend import (
    decode_token_strings,
    export_feature_overrides,
    find_pg_fast_shard,
    read_safetensors,
)
from pangloss_transformer.fast_parse.rust_frontend import (
    write_safetensors_pure as _write_safetensors_pure,
)
from pangloss_transformer.fast_parse.spacy_license import (
    check_spacy_license,
    normalize_license_profile,
)
from pangloss_transformer.models.vocab import (
    ID_BOS,
    ID_EOS,
    ID_MASK,
    ID_PAD,
    ID_UNK,
    ID_UNPARSED,
    SPECIAL_TOKS,
)
from pangloss_transformer.schema.pangloss_u_v2 import (
    SCHEMA_DIGEST,
    SCHEMA_VERSION,
    UFEAT_V2,
    UFEAT_V2_DIM,
    UORD_VOCAB_SIZE,
    UPOS_17_SET,
    UPOS_TO_ID,
    UPOS_VOCAB,
    UPOS_VOCAB_SIZE,
    USLOT_VOCAB_SIZE,
    has_guid,
    map_ud_to_uv2,
    ud_feats_to_ufeat_ids,
)

# 6 reserved root vocabulary special tokens unified with pangloss_transformer.models.vocab.
ROOT_SPECIAL_TOKENS: tuple[str, ...] = SPECIAL_TOKS
ROOT_PAD_ID = ID_PAD
ROOT_UNK_ID = ID_UNK
ROOT_MASK_ID = ID_MASK
ROOT_UNPARSED_ID = ID_UNPARSED
ROOT_BOS_ID = ID_BOS
ROOT_EOS_ID = ID_EOS
_ROOT_SPECIAL_SET: frozenset[str] = frozenset(ROOT_SPECIAL_TOKENS)

DEFAULT_SPACY_MODELS: dict[str, str] = {
    "en": "en_core_web_sm",
    "de": "de_core_news_sm",
    "fi": "fi_core_news_sm",
    "pl": "pl_core_news_sm",
    "el": "el_core_news_sm",
    "es": "es_core_news_sm",
}

DEFAULT_EXCLUDE_FILE = Path("configs/corpora/exclude-families.yaml")

_FALLBACK_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_UFEAT_PAD_SENTINEL = -1
_MAP_CHUNK_TOKENS = 262_144


def _normalize_lang(code: str) -> str:
    return code.strip().lower().replace("_", "-")


def resolve_default_exclude_policy(exclude_path: str | Path | None = None) -> ExcludePolicy:
    """Load the default ``ExcludePolicy``, merging any additive ``exclude_path``."""
    cwd_cand = DEFAULT_EXCLUDE_FILE
    base_path = (
        cwd_cand
        if cwd_cand.is_file()
        else Path(__file__).resolve().parents[3] / DEFAULT_EXCLUDE_FILE
    )
    base_policy = load_exclude_policy(base_path)
    if exclude_path is None:
        return base_policy
    extra_policy = load_exclude_policy(Path(exclude_path))
    return merge_exclude_policies(base_policy, extra_policy)


def _resolve_license_settings(
    *,
    license_profile: str | None,
    allow_share_alike: bool | None,
) -> tuple[str, bool]:
    """Keep ``license_profile`` (``"A"``/``"B"``) and ``allow_share_alike`` consistent."""
    if license_profile is None:
        if allow_share_alike is True:
            return "B", True
        return "A", False
    eff_profile = normalize_license_profile(license_profile)
    if allow_share_alike is None:
        return eff_profile, eff_profile == "B"
    if eff_profile == "A" and allow_share_alike:
        raise ValueError(
            "allow_share_alike=True conflicts with license_profile='A'; "
            "pass license_profile='B' to opt into ShareAlike sources"
        )
    if eff_profile == "B" and not allow_share_alike:
        raise ValueError(
            "allow_share_alike=False conflicts with license_profile='B'; "
            "pass license_profile='A' for non-ShareAlike defaults"
        )
    return eff_profile, allow_share_alike


def _validate_shard_licenses(
    sorted_langs: Sequence[str],
    policy: ExcludePolicy,
    *,
    default_license: str | None,
    licenses: Mapping[str, str] | None,
    allow_share_alike: bool,
) -> dict[str, str]:
    """Validate optional per-language or default corpus licenses against ``policy``."""
    norm_licenses: dict[str, str] = {}
    if licenses:
        lang_set = set(sorted_langs)
        for raw_lang, lic in licenses.items():
            lang = _normalize_lang(str(raw_lang))
            if lang not in lang_set:
                raise ValueError(f"licenses mapping contains unknown language {raw_lang!r}.")
            norm_licenses[lang] = str(lic).strip()

    resolved: dict[str, str] = {}
    for lang in sorted_langs:
        lic_id = norm_licenses.get(lang)
        if lic_id is None and default_license is not None:
            lic_id = default_license.strip()
        if lic_id is None:
            continue
        ok, reason = is_license_allowed(
            lic_id,
            policy,
            allow_share_alike=allow_share_alike,
        )
        if not ok:
            raise CorpusConfigError(f"Language {lang!r}: {reason}")
        resolved[lang] = lic_id
    return resolved


def validate_shard_languages(
    languages: Iterable[str],
    policy: ExcludePolicy,
) -> tuple[str, ...]:
    """Validate that candidate shard languages are non-empty and not excluded.

    Raises:
        CorpusConfigError: If no languages are supplied, duplicate normalized
            codes appear, or any language belongs to an excluded family.
    """
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in languages:
        lang = _normalize_lang(str(raw))
        if not lang:
            raise CorpusConfigError("Shard language code must not be empty.")
        if lang in seen:
            raise CorpusConfigError(f"Duplicate language code in shard inputs: {lang!r}.")
        if policy.is_language_excluded(lang):
            raise CorpusConfigError(
                f"Excluded target language {lang!r} is forbidden in universal pretraining shards."
            )
        seen.add(lang)
        normalized.append(lang)
    if not normalized:
        raise CorpusConfigError("At least one input language is required.")
    return tuple(normalized)


# ---------------------------------------------------------------------------
# Vectorized UPOS and UD-morph -> PanGloss-U v2 lookup tables
# ---------------------------------------------------------------------------


def build_upos_lookup(upos_labels: Sequence[str]) -> np.ndarray:
    """Build an ``int32`` lookup table mapping tag indices to ``UPOS_TO_ID`` values.

    Only the 17 canonical UD UPOS tags in ``UPOS_17_SET`` map to their tag IDs;
    special tokens (``PAD``, ``BOS``, ``EOS``), unknown tags, and GUID strings
    all map to ``UPOS_TO_ID["UNK"]``.
    """
    unk_id = UPOS_TO_ID["UNK"]
    out = np.empty(len(upos_labels), dtype=np.int32)
    for i, label in enumerate(upos_labels):
        tag = (label or "").strip().upper()
        if not tag or has_guid(tag) or tag not in UPOS_17_SET:
            out[i] = unk_id
        else:
            out[i] = UPOS_TO_ID[tag]
    return out


@dataclass(frozen=True)
class UV2MorphLookupTable:
    """Precomputed vectorized tables mapping morph class IDs to PanGloss-U v2 IDs."""

    upos_ids: np.ndarray
    ufeat_padded: np.ndarray
    ufeat_counts: np.ndarray
    ufeat_lists: tuple[tuple[int, ...], ...]
    max_feats: int
    skipped_guids: int = 0
    aff_counts: np.ndarray | None = None
    aff_slot_padded: np.ndarray | None = None
    aff_ord_padded: np.ndarray | None = None
    aff_feat_counts: np.ndarray | None = None
    aff_feat_padded: np.ndarray | None = None
    max_aff: int = 0
    max_aff_feats: int = 0

    def map_classes_padded(self, morph_cls_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map ``int32`` class IDs to ``(upos_ids [N], ufeat_padded [N, max_feats])``."""
        cls = np.asarray(morph_cls_ids, dtype=np.int64)
        if cls.size == 0:
            return (
                np.empty(0, dtype=np.int32),
                np.empty((0, self.max_feats), dtype=np.int8),
            )
        if int(cls.min()) < 0 or int(cls.max()) >= self.upos_ids.shape[0]:
            raise IndexError(
                f"morph_cls_ids out of bounds [0, {self.upos_ids.shape[0]}): "
                f"min={int(cls.min())}, max={int(cls.max())}"
            )
        return self.upos_ids[cls].copy(), self.ufeat_padded[cls].copy()

    def map_classes(
        self,
        morph_cls_ids: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized map of class IDs to ``(upos_ids, ufeat_ids, ufeat_offsets)``.

        Returns:
            upos_ids: ``int32`` array of shape ``[N_tok]``.
            ufeat_ids: ``uint8`` CSR feature IDs of shape ``[N_ufeat]``.
            ufeat_offsets: ``int64`` CSR offsets of shape ``[N_tok + 1]``.
        """
        cls = np.asarray(morph_cls_ids, dtype=np.int64)
        n_tok = int(cls.shape[0])
        if n_tok == 0:
            return (
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.uint8),
                np.zeros(1, dtype=np.int64),
            )
        if int(cls.min()) < 0 or int(cls.max()) >= self.upos_ids.shape[0]:
            raise IndexError(
                f"morph_cls_ids out of bounds [0, {self.upos_ids.shape[0]}): "
                f"min={int(cls.min())}, max={int(cls.max())}"
            )

        upos_out = self.upos_ids[cls]
        counts = self.ufeat_counts[cls]
        offsets = np.empty(n_tok + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(counts, out=offsets[1:])
        total_feats = int(offsets[-1])
        if total_feats == 0 or self.max_feats == 0:
            return upos_out, np.empty(0, dtype=np.uint8), offsets

        flat_out = np.empty(total_feats, dtype=np.uint8)
        for start in range(0, n_tok, _MAP_CHUNK_TOKENS):
            end = min(start + _MAP_CHUNK_TOKENS, n_tok)
            padded = self.ufeat_padded[cls[start:end]]
            vals = padded[padded >= 0].astype(np.uint8, copy=False)
            f0 = int(offsets[start])
            f1 = int(offsets[end])
            flat_out[f0:f1] = vals

        return upos_out, flat_out, offsets

    def map_classes_v2(
        self,
        morph_cls_ids: np.ndarray,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """Vectorized map of class IDs to ``pg-uv2-shard-v2`` slot-grouped CSR arrays.

        Returns ``(upos_ids, ufeat_ids, ufeat_offsets, aff_offsets, aff_slot_ids,
        aff_ord_ids, aff_feat_offsets)`` where ``ufeat_ids`` is stored in exact
        ``(token, affix, feat)`` order so ``aff_feat_offsets`` slices directly into
        ``ufeat_ids`` and ``ufeat_offsets[t] == aff_feat_offsets[aff_offsets[t]]``.
        """
        cls = np.asarray(morph_cls_ids, dtype=np.int64)
        n_tok = int(cls.shape[0])
        if n_tok == 0:
            return (
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.uint8),
                np.zeros(1, dtype=np.int64),
                np.zeros(1, dtype=np.int64),
                np.empty(0, dtype=np.uint8),
                np.empty(0, dtype=np.uint8),
                np.zeros(1, dtype=np.int64),
            )
        if int(cls.min()) < 0 or int(cls.max()) >= self.upos_ids.shape[0]:
            raise IndexError(
                f"morph_cls_ids out of bounds [0, {self.upos_ids.shape[0]}): "
                f"min={int(cls.min())}, max={int(cls.max())}"
            )
        if (
            self.aff_counts is None
            or self.aff_slot_padded is None
            or self.aff_ord_padded is None
            or self.aff_feat_counts is None
            or self.aff_feat_padded is None
        ):
            raise ValueError("UV2MorphLookupTable was constructed without v2 affix slot tables")

        upos_out = self.upos_ids[cls]
        aff_counts_tok = self.aff_counts[cls]
        aff_offsets = np.empty(n_tok + 1, dtype=np.int64)
        aff_offsets[0] = 0
        np.cumsum(aff_counts_tok, out=aff_offsets[1:])
        total_aff = int(aff_offsets[-1])

        aff_feat_tok_counts = self.aff_feat_counts.sum(axis=1, dtype=np.int32)[cls]
        ufeat_offsets = np.empty(n_tok + 1, dtype=np.int64)
        ufeat_offsets[0] = 0
        np.cumsum(aff_feat_tok_counts, out=ufeat_offsets[1:])
        total_feats = int(ufeat_offsets[-1])

        if total_aff == 0 or self.max_aff == 0:
            return (
                upos_out,
                np.empty(0, dtype=np.uint8),
                ufeat_offsets,
                aff_offsets,
                np.empty(0, dtype=np.uint8),
                np.empty(0, dtype=np.uint8),
                np.zeros(1, dtype=np.int64),
            )

        aff_slot_out = np.empty(total_aff, dtype=np.uint8)
        aff_ord_out = np.empty(total_aff, dtype=np.uint8)
        aff_f_counts = np.empty(total_aff, dtype=np.int32)
        flat_f_out = np.empty(total_feats, dtype=np.uint8)

        for start in range(0, n_tok, _MAP_CHUNK_TOKENS):
            end = min(start + _MAP_CHUNK_TOKENS, n_tok)
            chunk_cls = cls[start:end]
            slot_pad = self.aff_slot_padded[chunk_cls]
            valid = slot_pad > 0
            a0 = int(aff_offsets[start])
            a1 = int(aff_offsets[end])
            aff_slot_out[a0:a1] = slot_pad[valid].astype(np.uint8, copy=False)
            aff_ord_out[a0:a1] = self.aff_ord_padded[chunk_cls][valid].astype(
                np.uint8, copy=False
            )
            aff_f_counts[a0:a1] = self.aff_feat_counts[chunk_cls][valid]
            if total_feats > 0 and self.max_aff_feats > 0:
                f_pad = self.aff_feat_padded[chunk_cls]
                f0 = int(ufeat_offsets[start])
                f1 = int(ufeat_offsets[end])
                flat_f_out[f0:f1] = f_pad[f_pad >= 0].astype(np.uint8, copy=False)

        aff_feat_offsets = np.empty(total_aff + 1, dtype=np.int64)
        aff_feat_offsets[0] = 0
        np.cumsum(aff_f_counts, out=aff_feat_offsets[1:])
        return (
            upos_out,
            flat_f_out,
            ufeat_offsets,
            aff_offsets,
            aff_slot_out,
            aff_ord_out,
            aff_feat_offsets,
        )


def build_morph_lookup(
    morph_pos: Sequence[str],
    morph_feats: Sequence[str],
) -> UV2MorphLookupTable:
    """Precompute a ``UV2MorphLookupTable`` from parallel ``(upos, feats)`` sequences."""
    if len(morph_pos) != len(morph_feats):
        raise ValueError(
            f"morph_pos length ({len(morph_pos)}) must match morph_feats ({len(morph_feats)})"
        )
    if UFEAT_V2_DIM > 127:
        raise ValueError(f"UFEAT_V2_DIM ({UFEAT_V2_DIM}) exceeds signed int8 capacity")

    n_cls = len(morph_pos)
    upos_ids = build_upos_lookup(morph_pos)
    ufeat_lists: list[tuple[int, ...]] = []
    counts = np.empty(n_cls, dtype=np.int32)
    aff_counts = np.empty(n_cls, dtype=np.int32)
    morphs_by_cls: list[tuple[tuple[int, int, tuple[int, ...]], ...]] = []
    max_feats = 0
    max_aff = 0
    max_aff_feats = 0
    skipped = 0

    for i, (upos_s, feats_s) in enumerate(zip(morph_pos, morph_feats, strict=True)):
        tok = map_ud_to_uv2(upos_s, feats_s)
        skipped += tok.skipped_guids
        ids = ud_feats_to_ufeat_ids(feats_s, upos=upos_s)
        ufeat_lists.append(ids)
        c = len(ids)
        counts[i] = c
        if c > max_feats:
            max_feats = c

        elems: list[tuple[int, int, tuple[int, ...]]] = []
        for elem in tok.morphs:
            fids = elem.feat_ids()
            elems.append((elem.slot_id(), elem.ord_bucket, fids))
            if len(fids) > max_aff_feats:
                max_aff_feats = len(fids)
        morphs_by_cls.append(tuple(elems))
        ac = len(elems)
        aff_counts[i] = ac
        if ac > max_aff:
            max_aff = ac

    ufeat_padded = np.full((n_cls, max_feats), _UFEAT_PAD_SENTINEL, dtype=np.int8)
    for i, ids in enumerate(ufeat_lists):
        if ids:
            ufeat_padded[i, : len(ids)] = np.asarray(ids, dtype=np.int8)

    aff_slot_padded = np.zeros((n_cls, max_aff), dtype=np.int8)
    aff_ord_padded = np.zeros((n_cls, max_aff), dtype=np.int8)
    aff_feat_counts = np.zeros((n_cls, max_aff), dtype=np.int32)
    aff_feat_padded = np.full(
        (n_cls, max_aff, max_aff_feats), _UFEAT_PAD_SENTINEL, dtype=np.int8
    )
    for i, elems in enumerate(morphs_by_cls):
        for j, (sid, oid, fids) in enumerate(elems):
            aff_slot_padded[i, j] = sid
            aff_ord_padded[i, j] = oid
            aff_feat_counts[i, j] = len(fids)
            if fids:
                aff_feat_padded[i, j, : len(fids)] = np.asarray(fids, dtype=np.int8)

    return UV2MorphLookupTable(
        upos_ids=upos_ids,
        ufeat_padded=ufeat_padded,
        ufeat_counts=counts,
        ufeat_lists=tuple(ufeat_lists),
        max_feats=max_feats,
        skipped_guids=skipped,
        aff_counts=aff_counts,
        aff_slot_padded=aff_slot_padded,
        aff_ord_padded=aff_ord_padded,
        aff_feat_counts=aff_feat_counts,
        aff_feat_padded=aff_feat_padded,
        max_aff=max_aff,
        max_aff_feats=max_aff_feats,
    )


# ---------------------------------------------------------------------------
# Deterministic temperature-balanced interleaving
# ---------------------------------------------------------------------------


def compute_temperature_probs(
    counts: Mapping[str, int],
    alpha: float = 0.5,
) -> dict[str, float]:
    """Compute temperature-balanced language probabilities ``q_i ~ n_i ** alpha``."""
    if not math.isfinite(alpha) or alpha < 0.0 or alpha > 1.0:
        raise ValueError(f"alpha must be finite and in [0.0, 1.0], got {alpha}")
    if not counts:
        raise ValueError("counts must not be empty")
    for lang, n in counts.items():
        if n < 0:
            raise ValueError(f"negative sentence count for language {lang!r}: {n}")

    sorted_keys = sorted(counts.keys())
    non_empty = [(lang, counts[lang]) for lang in sorted_keys if counts[lang] > 0]
    if not non_empty:
        return {lang: 0.0 for lang in sorted_keys}

    weights = {lang: (1.0 if alpha == 0.0 else float(n) ** alpha) for lang, n in non_empty}
    denom = sum(weights.values())
    probs = {lang: 0.0 for lang in sorted_keys}
    for lang, w in weights.items():
        probs[lang] = w / denom
    return probs


def _largest_remainder_counts(total: int, probs: Mapping[str, float]) -> dict[str, int]:
    keys = sorted(probs.keys())
    if total == 0 or not keys:
        return {k: 0 for k in keys}
    quotas = {k: probs[k] * total for k in keys}
    base = {k: math.floor(quotas[k]) for k in keys}
    remainder = total - sum(base.values())
    order = sorted(keys, key=lambda k: (-(quotas[k] - base[k]), k))
    for k in order[:remainder]:
        base[k] += 1
    return base


def _sample_epoch_indices(n_avail: int, n_needed: int, rng: np.random.Generator) -> np.ndarray:
    """Draw ``n_needed`` indices from ``[0, n_avail)`` via shuffled full epochs."""
    if n_needed == 0:
        return np.empty(0, dtype=np.int64)
    if n_avail <= 0:
        raise ValueError("cannot sample from an empty language corpus")
    chunks: list[np.ndarray] = []
    remaining = n_needed
    while remaining > 0:
        perm = rng.permutation(n_avail).astype(np.int64, copy=False)
        if remaining >= n_avail:
            chunks.append(perm)
            remaining -= n_avail
        else:
            chunks.append(perm[:remaining])
            remaining = 0
    return np.concatenate(chunks, axis=0)


def interleave_language_sentences(
    lang_counts: Mapping[str, int],
    *,
    n_shards: int,
    alpha: float = 0.5,
    seed: int = 42,
    total_sents: int | None = None,
) -> list[list[tuple[str, int]]]:
    """Deterministically interleave ``(lang, sent_idx)`` pairs into ``n_shards`` equal shards.

    Each shard receives balanced per-language counts matching ``q_i ~ n_i ** alpha``,
    and shard lengths differ by at most 1 sentence.
    """
    if n_shards < 1:
        raise ValueError(f"n_shards must be >= 1, got {n_shards}")
    if total_sents is not None and total_sents < 0:
        raise ValueError(f"total_sents must be >= 0, got {total_sents}")

    probs = compute_temperature_probs(lang_counts, alpha=alpha)
    effective_total = sum(lang_counts.values()) if total_sents is None else total_sents
    if effective_total == 0 or sum(probs.values()) == 0.0:
        return [[] for _ in range(n_shards)]

    targets = _largest_remainder_counts(effective_total, probs)
    rng = np.random.default_rng(int(seed))

    shards: list[list[tuple[str, int]]] = [[] for _ in range(n_shards)]
    shard_sizes = [0] * n_shards

    for lang in sorted(lang_counts.keys()):
        needed = targets.get(lang, 0)
        if needed == 0:
            continue
        drawn = _sample_epoch_indices(lang_counts[lang], needed, rng)
        base_q, rem = divmod(needed, n_shards)
        # Place remainder items on the currently smallest shards (ties by index).
        rem_order = sorted(range(n_shards), key=lambda s: (shard_sizes[s], s))
        extra = set(rem_order[:rem])
        cursor = 0
        for s in range(n_shards):
            take = base_q + (1 if s in extra else 0)
            if take:
                end = cursor + take
                shards[s].extend((lang, int(idx)) for idx in drawn[cursor:end])
                shard_sizes[s] += take
                cursor = end

    for s in range(n_shards):
        items = shards[s]
        if len(items) > 1:
            perm = rng.permutation(len(items))
            shards[s] = [items[int(i)] for i in perm]

    return shards


# ---------------------------------------------------------------------------
# Annotation data structure & root vocabulary builder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AnnotatedLangData:
    """Packed token-level PanGloss-U v2 annotations for a single language."""

    lang: str
    lang_id: int
    lemmas: list[str]
    upos_ids: np.ndarray
    ufeat_ids: np.ndarray
    ufeat_offsets: np.ndarray
    sent_offsets: np.ndarray
    skipped_guids: int = 0
    root_upos_ids: np.ndarray | None = None
    aff_offsets: np.ndarray | None = None
    aff_slot_ids: np.ndarray | None = None
    aff_ord_ids: np.ndarray | None = None
    aff_feat_offsets: np.ndarray | None = None

    @property
    def n_sents(self) -> int:
        return max(0, int(self.sent_offsets.shape[0]) - 1)

    @property
    def n_tokens(self) -> int:
        return int(self.upos_ids.shape[0])


def build_root_vocab(
    lang_data: Sequence[AnnotatedLangData],
    *,
    min_root_freq: int = 2,
) -> tuple[dict[str, int], int]:
    """Build a deterministic ``token_to_id`` root vocabulary with 6 special tokens.

    Rejects any lemma containing a raw UUID/GUID substring.

    Returns:
        ``(token_to_id, skipped_guids)``.
    """
    if min_root_freq < 1:
        raise ValueError(f"min_root_freq must be >= 1, got {min_root_freq}")

    counts: Counter[str] = Counter()
    skipped_guids = 0
    for item in lang_data:
        for lemma in item.lemmas:
            s = lemma.strip()
            if not s:
                continue
            if has_guid(s):
                skipped_guids += 1
                continue
            counts[s] += 1

    token_to_id: dict[str, int] = {tok: i for i, tok in enumerate(ROOT_SPECIAL_TOKENS)}
    special_set = set(ROOT_SPECIAL_TOKENS)
    kept = [
        (tok, freq)
        for tok, freq in counts.items()
        if freq >= min_root_freq and tok not in special_set
    ]
    kept.sort(key=lambda kv: (-kv[1], kv[0]))
    for tok, _ in kept:
        token_to_id[tok] = len(token_to_id)
    return token_to_id, skipped_guids


def compute_root_freqs(
    lang_data: Sequence[AnnotatedLangData],
    token_to_id: Mapping[str, int],
) -> list[int]:
    """Compute per-root token counts in vocab ID order (0 for reserved special tokens)."""
    freqs = [0] * len(token_to_id)
    special_set = set(ROOT_SPECIAL_TOKENS)
    for item in lang_data:
        for lemma in item.lemmas:
            s = lemma.strip()
            if not s or has_guid(s) or s in special_set:
                continue
            rid = token_to_id.get(s)
            if rid is not None and 0 <= rid < len(freqs):
                freqs[rid] += 1
    return freqs


def _pack_sentence_dicts(
    lang: str,
    lang_id: int,
    annotations: Sequence[Mapping[str, Sequence[str]]],
) -> AnnotatedLangData:
    """Convert per-sentence ``{upos, morph, lemma}`` dicts to ``AnnotatedLangData``."""
    cache: dict[
        tuple[str, str, str],
        tuple[int, int, tuple[tuple[int, int, tuple[int, ...]], ...], int],
    ] = {}
    lemmas: list[str] = []
    upos_list: list[int] = []
    root_upos_list: list[int] = []
    ufeat_vals: list[int] = []
    ufeat_offsets: list[int] = [0]
    aff_slot_vals: list[int] = []
    aff_ord_vals: list[int] = []
    aff_feat_offsets: list[int] = [0]
    aff_offsets: list[int] = [0]
    sent_offsets: list[int] = [0]
    skipped = 0

    for sent in annotations:
        upos_seq = sent["upos"]
        morph_seq = sent["morph"]
        lemma_seq = sent["lemma"]
        root_upos_seq = sent.get("root_upos")
        n = len(upos_seq)
        if len(morph_seq) != n or len(lemma_seq) != n:
            raise ValueError(
                f"annotation field lengths differ in {lang!r}: "
                f"upos={n}, morph={len(morph_seq)}, lemma={len(lemma_seq)}"
            )
        if root_upos_seq is not None and len(root_upos_seq) != n:
            raise ValueError(
                f"annotation field lengths differ in {lang!r}: "
                f"upos={n}, root_upos={len(root_upos_seq)}"
            )
        for idx, (u_s, m_s, l_s) in enumerate(zip(upos_seq, morph_seq, lemma_seq, strict=True)):
            ru_s = "" if root_upos_seq is None else root_upos_seq[idx]
            key = (u_s, m_s, ru_s)
            cached = cache.get(key)
            if cached is None:
                tok = map_ud_to_uv2(u_s, m_s, root_upos=(ru_s or None))
                elems = tuple((el.slot_id(), el.ord_bucket, el.feat_ids()) for el in tok.morphs)
                cached = (tok.upos_id(), tok.root_upos_id(), elems, tok.skipped_guids)
                cache[key] = cached
            u_id, ru_id, elems, skip_n = cached
            skipped += skip_n
            upos_list.append(u_id)
            root_upos_list.append(ru_id)
            for sid, oid, fids in elems:
                aff_slot_vals.append(sid)
                aff_ord_vals.append(oid)
                ufeat_vals.extend(fids)
                aff_feat_offsets.append(len(ufeat_vals))
            aff_offsets.append(len(aff_slot_vals))
            ufeat_offsets.append(len(ufeat_vals))
            if l_s and has_guid(l_s):
                lemmas.append("")
                skipped += 1
            else:
                lemmas.append(l_s.strip())
        sent_offsets.append(len(upos_list))

    return AnnotatedLangData(
        lang=lang,
        lang_id=lang_id,
        lemmas=lemmas,
        upos_ids=np.asarray(upos_list, dtype=np.int32),
        ufeat_ids=np.asarray(ufeat_vals, dtype=np.uint8),
        ufeat_offsets=np.asarray(ufeat_offsets, dtype=np.int64),
        sent_offsets=np.asarray(sent_offsets, dtype=np.int64),
        skipped_guids=skipped,
        root_upos_ids=np.asarray(root_upos_list, dtype=np.int32),
        aff_offsets=np.asarray(aff_offsets, dtype=np.int64),
        aff_slot_ids=np.asarray(aff_slot_vals, dtype=np.uint8),
        aff_ord_ids=np.asarray(aff_ord_vals, dtype=np.uint8),
        aff_feat_offsets=np.asarray(aff_feat_offsets, dtype=np.int64),
    )


# ---------------------------------------------------------------------------
# Tokenization (Rust pg-fast-shard with pure-Python fallback)
# ---------------------------------------------------------------------------


def _tokenize_file_python(path: Path) -> tuple[list[list[str]], list[list[bool]]]:
    sentences: list[list[str]] = []
    ws_after_all: list[list[bool]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            toks: list[str] = []
            ws_flags: list[bool] = []
            matches = list(_FALLBACK_TOKEN_RE.finditer(stripped))
            for idx, match in enumerate(matches):
                toks.append(match.group(0))
                if idx + 1 < len(matches):
                    ws_flags.append(matches[idx + 1].start() > match.end())
                else:
                    ws_flags.append(False)
            if toks:
                sentences.append(toks)
                ws_after_all.append(ws_flags)
    return sentences, ws_after_all


def _tokenize_file_rust(
    path: Path,
    *,
    lang: str,
    exe: Path,
    seeds: Sequence[int] = DEFAULT_HASH_SEEDS,
    table_rows: Sequence[int] = DEFAULT_TABLE_ROWS,
    symbol_ids: Mapping[str, int] | None = None,
    lexeme_norm: Mapping[int, int] | None = None,
) -> tuple[list[list[str]], list[np.ndarray]]:
    """Invoke ``pg-fast-shard hash-tokens`` directly on ``path``."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        out_path = tmp_dir / "tokens.safetensors"
        cmd = [
            str(exe),
            "hash-tokens",
            "--input",
            str(path),
            "--output",
            str(out_path),
            "--lang",
            str(lang),
            "--seeds",
            ",".join(str(int(s)) for s in seeds),
            "--rows",
            ",".join(str(int(r)) for r in table_rows),
            "--combined-offsets",
            "--drop-empty",
        ]
        if symbol_ids or lexeme_norm:
            ov_path = tmp_dir / "overrides.tsv"
            export_feature_overrides(ov_path, symbol_ids=symbol_ids, lexeme_norm=lexeme_norm)
            cmd.extend(["--overrides", str(ov_path)])

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"pg-fast-shard failed (exit {proc.returncode}): {proc.stderr.strip()}"
            )
        batch = read_safetensors(out_path)
    sentences = decode_token_strings(batch)
    feat_ids = batch["feat_ids"]
    sent_offsets = batch["sent_offsets"]
    precomputed = [
        feat_ids[int(sent_offsets[s]) : int(sent_offsets[s + 1])]
        for s in range(len(sent_offsets) - 1)
    ]
    return sentences, precomputed


# ---------------------------------------------------------------------------
# Lazy-imported FastSpacyExactGPU annotator
# ---------------------------------------------------------------------------


def _annotate_with_spacy_gpu(
    lang: str,
    lang_id: int,
    sentences: Sequence[Sequence[str]],
    *,
    precomputed_indices: Sequence[np.ndarray] | None,
    whitespace_after: Sequence[Sequence[bool]] | None,
    model: Any,
    batch_size: int = 1024,
) -> AnnotatedLangData:
    """Run ``FastSpacyExactGPU`` and map class IDs to ``PanGloss-U v2`` via lookup tables."""
    import torch  # lazy import: keep pipeline importable without PyTorch

    from pangloss_transformer.fast_parse.spacy_exact_gpu import (
        _apply_attr_rules,
        _extract_features_from_tokens,
        hash_features_to_indices,
    )

    n_sents = len(sentences)
    sent_offsets = np.empty(n_sents + 1, dtype=np.int64)
    sent_offsets[0] = 0
    for s, toks in enumerate(sentences):
        sent_offsets[s + 1] = sent_offsets[s] + len(toks)
    total_tokens = int(sent_offsets[-1])
    if total_tokens == 0:
        return AnnotatedLangData(
            lang=lang,
            lang_id=lang_id,
            lemmas=[],
            upos_ids=np.empty(0, dtype=np.int32),
            ufeat_ids=np.empty(0, dtype=np.uint8),
            ufeat_offsets=np.zeros(1, dtype=np.int64),
            sent_offsets=sent_offsets,
            skipped_guids=0,
            root_upos_ids=np.empty(0, dtype=np.int32),
            aff_offsets=np.zeros(1, dtype=np.int64),
            aff_slot_ids=np.empty(0, dtype=np.uint8),
            aff_ord_ids=np.empty(0, dtype=np.uint8),
            aff_feat_offsets=np.zeros(1, dtype=np.int64),
        )

    meta = model.weights_meta
    base_pos = list(meta.morph_pos)
    base_feats = list(meta.morph_feats)
    if not base_pos:
        # Reserve slot 0 for un-overridden tokens when a pipeline has no morph head
        # so attr_rules overrides never collide with the default class index 0.
        base_pos = [""]
        base_feats = [""]
    base_n_cls = len(base_pos)
    has_attr_rules = bool(
        meta.attr_rule_entries
        or meta.tag_attr_rules
        or meta.tag_lower_attr_rules
        or meta.lower_attr_rules
    )

    device = model.embed_table.device
    use_combined = precomputed_indices is not None
    order = sorted(range(n_sents), key=lambda idx: len(sentences[idx]))

    morph_cls_all = np.zeros(total_tokens, dtype=np.int32)
    lemmas_all: list[str] = [""] * total_tokens
    extra_pos: list[str] = []
    extra_feats: list[str] = []
    override_cls_map: dict[tuple[str, str], int] = {}
    lemma_skipped_guids = 0

    with torch.inference_mode():
        for start in range(0, n_sents, batch_size):
            batch_ids = order[start : start + batch_size]
            lengths = [len(sentences[i]) for i in batch_ids]
            max_len = max(lengths)
            if max_len == 0:
                continue

            bsz = len(batch_ids)
            idx_buf = np.zeros((bsz, max_len, model.n_cols, 4), dtype=np.int32)
            mask_buf = np.zeros((bsz, max_len), dtype=np.bool_)

            for b, sidx in enumerate(batch_ids):
                slen = lengths[b]
                if slen == 0:
                    continue
                mask_buf[b, :slen] = True
                if precomputed_indices is not None:
                    idx_buf[b, :slen] = precomputed_indices[sidx]
                else:
                    ws = None if whitespace_after is None else whitespace_after[sidx]
                    feats = _extract_features_from_tokens(
                        sentences[sidx],
                        lexeme_norm=meta.lexeme_norm,
                        symbol_ids=meta.symbol_ids,
                        whitespace_after=ws,
                        columns=model.hash_columns,
                    )
                    idx_buf[b, :slen] = hash_features_to_indices(
                        feats,
                        seeds=model.hash_seeds,
                        table_rows=model.table_rows,
                        combined_offsets=False,
                    )

            idx_t = torch.from_numpy(idx_buf).to(device=device, non_blocking=False)
            mask_t = torch.from_numpy(mask_buf).to(device=device, non_blocking=False)
            preds = model.predict_ids(idx_t, mask_t, indices_are_offset=use_combined)

            morph_np = preds["morph"].cpu().numpy() if "morph" in preds else None
            tag_np = preds["tag"].cpu().numpy() if "tag" in preds else None
            lem_np = preds["lem"].cpu().numpy() if "lem" in preds else None

            for b, sidx in enumerate(batch_ids):
                toks = sentences[sidx]
                base = int(sent_offsets[sidx])
                slen = lengths[b]
                for t in range(slen):
                    gidx = base + t
                    text = toks[t]
                    tag_s = meta.tag_labels[int(tag_np[b, t])] if tag_np is not None else ""
                    if morph_np is not None:
                        mid = int(morph_np[b, t])
                        morph_cls_all[gidx] = mid
                        orig_upos = meta.morph_pos[mid]
                        orig_morph = meta.morph_feats[mid]
                    else:
                        orig_upos = ""
                        orig_morph = ""

                    upos_s, morph_s = orig_upos, orig_morph
                    lemma_override: str | None = None
                    if has_attr_rules:
                        upos_s, morph_s, lemma_override = _apply_attr_rules(
                            meta, tag_s, text.lower(), orig_upos, orig_morph
                        )
                        if upos_s != orig_upos or morph_s != orig_morph:
                            # Append unique override pairs as synthetic class IDs so mapping
                            # stays a single vectorized lookup call over all tokens.
                            key = (upos_s, morph_s)
                            ov_cls = override_cls_map.get(key)
                            if ov_cls is None:
                                ov_cls = base_n_cls + len(extra_pos)
                                override_cls_map[key] = ov_cls
                                extra_pos.append(upos_s)
                                extra_feats.append(morph_s)
                            morph_cls_all[gidx] = ov_cls

                    lem_cls = int(lem_np[b, t]) if lem_np is not None else None
                    lemma_s = model._decode_lemma(
                        text,
                        upos_s,
                        morph_s,
                        lem_cls,
                        lemma_override,
                        is_sent_start=(t == 0),
                    )
                    if lemma_s and has_guid(lemma_s):
                        lemmas_all[gidx] = ""
                        lemma_skipped_guids += 1
                    else:
                        lemmas_all[gidx] = lemma_s.strip()

    if meta.morph_pos or extra_pos:
        all_pos = [*base_pos, *extra_pos]
        all_feats = [*base_feats, *extra_feats]
        morph_table = build_morph_lookup(all_pos, all_feats)
        (
            upos_ids,
            ufeat_ids,
            ufeat_offsets,
            aff_offsets,
            aff_slot_ids,
            aff_ord_ids,
            aff_feat_offsets,
        ) = morph_table.map_classes_v2(morph_cls_all)
        skipped_guids = morph_table.skipped_guids + lemma_skipped_guids
    else:
        upos_ids = np.full(total_tokens, UPOS_TO_ID["UNK"], dtype=np.int32)
        ufeat_ids = np.empty(0, dtype=np.uint8)
        ufeat_offsets = np.zeros(total_tokens + 1, dtype=np.int64)
        aff_offsets = np.zeros(total_tokens + 1, dtype=np.int64)
        aff_slot_ids = np.empty(0, dtype=np.uint8)
        aff_ord_ids = np.empty(0, dtype=np.uint8)
        aff_feat_offsets = np.zeros(1, dtype=np.int64)
        skipped_guids = lemma_skipped_guids

    return AnnotatedLangData(
        lang=lang,
        lang_id=lang_id,
        lemmas=lemmas_all,
        upos_ids=upos_ids,
        ufeat_ids=ufeat_ids,
        ufeat_offsets=ufeat_offsets,
        sent_offsets=sent_offsets,
        skipped_guids=skipped_guids,
        root_upos_ids=upos_ids.copy(),
        aff_offsets=aff_offsets,
        aff_slot_ids=aff_slot_ids,
        aff_ord_ids=aff_ord_ids,
        aff_feat_offsets=aff_feat_offsets,
    )


def _load_spacy_gpu_model(
    model_name: str,
    device: str,
    *,
    license_profile: str = "A",
) -> Any:
    check_spacy_license(model_name, profile=license_profile)

    import torch  # lazy import

    from pangloss_transformer.fast_parse.spacy_exact_gpu import FastSpacyExactGPU

    if device == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        resolved_device = device
    dtype = "bf16" if resolved_device.startswith("cuda") else "fp32"
    return FastSpacyExactGPU.from_spacy(model_name, device=resolved_device, dtype=dtype)


# ---------------------------------------------------------------------------
# Shard packing and end-to-end builder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShardBuildResult:
    """Result summary returned by ``build_uv2_shards``."""

    out_dir: Path
    manifest_path: Path | None
    root_vocab_path: Path | None
    shard_paths: tuple[Path, ...]
    manifest: dict[str, Any]
    dry_run: bool = False


def _pack_shard_tensors(
    assignments: Sequence[tuple[str, int]],
    data_by_lang: Mapping[str, AnnotatedLangData],
    root_vocab: Mapping[str, int],
) -> tuple[dict[str, np.ndarray], dict[str, int], dict[str, int]]:
    n_sents = len(assignments)
    if n_sents == 0:
        tensors = {
            "root_ids": np.empty(0, dtype=np.int32),
            "upos_ids": np.empty(0, dtype=np.int32),
            "root_upos_ids": np.empty(0, dtype=np.int32),
            "ufeat_ids": np.empty(0, dtype=np.uint8),
            "ufeat_offsets": np.zeros(1, dtype=np.int64),
            "aff_offsets": np.zeros(1, dtype=np.int64),
            "aff_slot_ids": np.empty(0, dtype=np.uint8),
            "aff_ord_ids": np.empty(0, dtype=np.uint8),
            "aff_feat_offsets": np.zeros(1, dtype=np.int64),
            "sent_offsets": np.zeros(1, dtype=np.int64),
            "lang_ids": np.empty(0, dtype=np.int32),
        }
        return tensors, {}, {}

    total_toks = 0
    total_ufeat = 0
    total_aff = 0
    lang_sent_counts: dict[str, int] = {}
    lang_tok_counts: dict[str, int] = {}

    for lang, sidx in assignments:
        d = data_by_lang[lang]
        aff_fields = (d.aff_offsets, d.aff_slot_ids, d.aff_ord_ids, d.aff_feat_offsets)
        n_set = sum(x is not None for x in aff_fields)
        if n_set not in (0, 4):
            raise ValueError(
                f"AnnotatedLangData for {d.lang!r} has partial v2 affix fields; "
                "all four of aff_offsets/aff_slot_ids/aff_ord_ids/aff_feat_offsets "
                "must be provided together or all None"
            )
        t0 = int(d.sent_offsets[sidx])
        t1 = int(d.sent_offsets[sidx + 1])
        nt = t1 - t0
        nf_sent = int(d.ufeat_offsets[t1]) - int(d.ufeat_offsets[t0])
        if n_set == 0 and nf_sent > 0:
            raise ValueError(
                f"AnnotatedLangData for {d.lang!r} has ufeat_ids without v2 affix slot fields; "
                "cannot pack non-empty features into pg-uv2-shard-v2 without losing CSR invariants"
            )
        total_toks += nt
        total_ufeat += nf_sent
        if d.aff_offsets is not None:
            total_aff += int(d.aff_offsets[t1]) - int(d.aff_offsets[t0])
        lang_sent_counts[lang] = lang_sent_counts.get(lang, 0) + 1
        lang_tok_counts[lang] = lang_tok_counts.get(lang, 0) + nt

    root_ids = np.empty(total_toks, dtype=np.int32)
    upos_ids = np.empty(total_toks, dtype=np.int32)
    root_upos_ids = np.empty(total_toks, dtype=np.int32)
    ufeat_ids = np.empty(total_ufeat, dtype=np.uint8)
    ufeat_offsets = np.empty(total_toks + 1, dtype=np.int64)
    aff_offsets = np.empty(total_toks + 1, dtype=np.int64)
    aff_slot_ids = np.empty(total_aff, dtype=np.uint8)
    aff_ord_ids = np.empty(total_aff, dtype=np.uint8)
    aff_feat_offsets = np.empty(total_aff + 1, dtype=np.int64)
    sent_offsets = np.empty(n_sents + 1, dtype=np.int64)
    lang_ids = np.empty(n_sents, dtype=np.int32)

    ufeat_offsets[0] = 0
    aff_offsets[0] = 0
    aff_feat_offsets[0] = 0
    sent_offsets[0] = 0
    tok_cursor = 0
    feat_cursor = 0
    aff_cursor = 0

    for s_out, (lang, sidx) in enumerate(assignments):
        d = data_by_lang[lang]
        t0 = int(d.sent_offsets[sidx])
        t1 = int(d.sent_offsets[sidx + 1])
        nt = t1 - t0
        lang_ids[s_out] = d.lang_id
        if nt > 0:
            next_tok = tok_cursor + nt
            upos_ids[tok_cursor:next_tok] = d.upos_ids[t0:t1]
            if d.root_upos_ids is not None:
                root_upos_ids[tok_cursor:next_tok] = d.root_upos_ids[t0:t1]
            else:
                root_upos_ids[tok_cursor:next_tok] = d.upos_ids[t0:t1]
            for i in range(nt):
                lemma = d.lemmas[t0 + i]
                if not lemma or lemma in _ROOT_SPECIAL_SET:
                    root_ids[tok_cursor + i] = ROOT_UNK_ID
                else:
                    root_ids[tok_cursor + i] = root_vocab.get(lemma, ROOT_UNK_ID)
            f0 = int(d.ufeat_offsets[t0])
            f1 = int(d.ufeat_offsets[t1])
            nf = f1 - f0
            if nf > 0:
                ufeat_ids[feat_cursor : feat_cursor + nf] = d.ufeat_ids[f0:f1]
            delta_f = feat_cursor - f0
            ufeat_offsets[tok_cursor + 1 : next_tok + 1] = (
                d.ufeat_offsets[t0 + 1 : t1 + 1] + delta_f
            )

            if (
                d.aff_offsets is not None
                and d.aff_slot_ids is not None
                and d.aff_ord_ids is not None
                and d.aff_feat_offsets is not None
            ):
                a0 = int(d.aff_offsets[t0])
                a1 = int(d.aff_offsets[t1])
                na = a1 - a0
                if na > 0:
                    aff_slot_ids[aff_cursor : aff_cursor + na] = d.aff_slot_ids[a0:a1]
                    aff_ord_ids[aff_cursor : aff_cursor + na] = d.aff_ord_ids[a0:a1]
                    aff_feat_offsets[aff_cursor + 1 : aff_cursor + na + 1] = (
                        d.aff_feat_offsets[a0 + 1 : a1 + 1] + delta_f
                    )
                delta_a = aff_cursor - a0
                aff_offsets[tok_cursor + 1 : next_tok + 1] = (
                    d.aff_offsets[t0 + 1 : t1 + 1] + delta_a
                )
                aff_cursor += na
            else:
                aff_offsets[tok_cursor + 1 : next_tok + 1] = aff_cursor

            tok_cursor = next_tok
            feat_cursor += nf
        sent_offsets[s_out + 1] = tok_cursor

    tensors = {
        "root_ids": root_ids,
        "upos_ids": upos_ids,
        "root_upos_ids": root_upos_ids,
        "ufeat_ids": ufeat_ids,
        "ufeat_offsets": ufeat_offsets,
        "aff_offsets": aff_offsets,
        "aff_slot_ids": aff_slot_ids,
        "aff_ord_ids": aff_ord_ids,
        "aff_feat_offsets": aff_feat_offsets,
        "sent_offsets": sent_offsets,
        "lang_ids": lang_ids,
    }
    return tensors, dict(sorted(lang_sent_counts.items())), dict(sorted(lang_tok_counts.items()))


def _apply_mit_deriv(
    lang: str,
    data: AnnotatedLangData,
) -> tuple[AnnotatedLangData, int, int]:
    """Augment ``AnnotatedLangData`` with in-repo MIT derivational ``MorphElem`` entries.

    Preserves ``data.lemmas`` unchanged so ``root_vocab.json`` and ``root_ids``
    stay identical across controlled ``enable_mit_deriv`` ablations.
    """
    n_tok = data.n_tokens
    if n_tok == 0:
        return data, 0, 0
    if (
        data.aff_offsets is None
        or data.aff_slot_ids is None
        or data.aff_ord_ids is None
        or data.aff_feat_offsets is None
    ):
        raise ValueError(
            f"AnnotatedLangData for {lang!r} is missing v2 affix slot fields; "
            "cannot apply mit_deriv without preserving pg-uv2-shard-v2 CSR invariants"
        )

    cache: dict[
        tuple[int, str, tuple[int, ...]],
        tuple[int, tuple[tuple[int, int, tuple[int, ...]], ...]],
    ] = {}
    root_upos_out = (
        data.root_upos_ids.copy()
        if data.root_upos_ids is not None
        else data.upos_ids.copy()
    )
    new_ufeat: list[int] = []
    new_ufeat_offsets: list[int] = [0]
    new_aff_slot: list[int] = []
    new_aff_ord: list[int] = []
    new_aff_feat_offsets: list[int] = [0]
    new_aff_offsets: list[int] = [0]
    peeled_tokens = 0
    peeled_elems = 0

    for t in range(n_tok):
        a0 = int(data.aff_offsets[t])
        a1 = int(data.aff_offsets[t + 1])
        existing_fids: list[int] = []
        for a in range(a0, a1):
            sid = int(data.aff_slot_ids[a])
            oid = int(data.aff_ord_ids[a])
            f0 = int(data.aff_feat_offsets[a])
            f1 = int(data.aff_feat_offsets[a + 1])
            fslice = data.ufeat_ids[f0:f1].tolist()
            new_aff_slot.append(sid)
            new_aff_ord.append(oid)
            new_ufeat.extend(fslice)
            new_aff_feat_offsets.append(len(new_ufeat))
            existing_fids.extend(fslice)

        lemma = data.lemmas[t]
        u_id = int(data.upos_ids[t])
        if lemma:
            f_key = tuple(sorted(set(existing_fids)))
            c_key = (u_id, lemma.lower(), f_key)
            cached = cache.get(c_key)
            if cached is None:
                upos_str = UPOS_VOCAB[u_id] if 0 <= u_id < len(UPOS_VOCAB) else "UNK"
                existing_names = tuple(UFEAT_V2[fid] for fid in f_key)
                res = peel_derivation(
                    lang,
                    upos_str,
                    lemma,
                    existing_feats=existing_names,
                )
                extra_elems = tuple(
                    (el.slot_id(), el.ord_bucket, el.feat_ids()) for el in res.morphs
                )
                r_id = UPOS_TO_ID.get(res.root_upos, u_id)
                cached = (r_id, extra_elems)
                cache[c_key] = cached
            r_id, extra_elems = cached
            if extra_elems:
                peeled_tokens += 1
                peeled_elems += len(extra_elems)
                root_upos_out[t] = r_id
                for sid, oid, fids in extra_elems:
                    new_aff_slot.append(sid)
                    new_aff_ord.append(oid)
                    new_ufeat.extend(fids)
                    new_aff_feat_offsets.append(len(new_ufeat))

        new_aff_offsets.append(len(new_aff_slot))
        new_ufeat_offsets.append(len(new_ufeat))

    updated = AnnotatedLangData(
        lang=data.lang,
        lang_id=data.lang_id,
        lemmas=data.lemmas,
        upos_ids=data.upos_ids,
        ufeat_ids=np.asarray(new_ufeat, dtype=np.uint8),
        ufeat_offsets=np.asarray(new_ufeat_offsets, dtype=np.int64),
        sent_offsets=data.sent_offsets,
        skipped_guids=data.skipped_guids,
        root_upos_ids=root_upos_out,
        aff_offsets=np.asarray(new_aff_offsets, dtype=np.int64),
        aff_slot_ids=np.asarray(new_aff_slot, dtype=np.uint8),
        aff_ord_ids=np.asarray(new_aff_ord, dtype=np.uint8),
        aff_feat_offsets=np.asarray(new_aff_feat_offsets, dtype=np.int64),
    )
    return updated, peeled_tokens, peeled_elems


def build_uv2_shards(
    inputs: Mapping[str, str | Path],
    out_dir: str | Path,
    *,
    n_shards: int = 4,
    alpha: float = 0.5,
    seed: int = 42,
    device: str = "auto",
    min_root_freq: int = 2,
    batch_size: int = 1024,
    total_sents: int | None = None,
    dry_run: bool = False,
    exclude_policy: ExcludePolicy | None = None,
    exclude_path: str | Path | None = None,
    license: str | None = None,
    licenses: Mapping[str, str] | None = None,
    allow_share_alike: bool | None = None,
    license_profile: str | None = None,
    enable_mit_deriv: bool = False,
    spacy_models: Mapping[str, str] | None = None,
    rust_binary: str | Path | None = None,
    use_rust: bool = True,
    annotator: Callable[[str, Sequence[Sequence[str]]], Sequence[Mapping[str, Sequence[str]]]]
    | None = None,
    command: Sequence[str] | None = None,
) -> ShardBuildResult:
    """Build deterministic temperature-balanced PanGloss-U v2 ``.safetensors`` shards.

    Writes shards, ``root_vocab.json``, and ``manifest.json`` into an atomic
    sibling staging directory before swapping into ``out_dir`` so failed runs
    never leave partial output and re-runs never leave stale shard files.

    Args:
        inputs: Mapping of ``{lang_code: raw_text_path}``.
        out_dir: Output directory for ``shard_*.safetensors``, ``root_vocab.json``,
            and ``manifest.json``.
        n_shards: Number of output shards.
        alpha: Temperature exponent in ``[0.0, 1.0]`` (``q_i ~ n_i ** alpha``).
        seed: Deterministic RNG seed for epoch shuffling and shard interleaving.
        device: Inference device for ``FastSpacyExactGPU`` (``"auto"``, ``"cpu"``,
            or ``"cuda"``).
        min_root_freq: Minimum corpus frequency for inclusion in ``root_vocab.json``.
        batch_size: Sentence batch size for ``FastSpacyExactGPU``.
        total_sents: Optional override for total interleaved sentences across shards.
        dry_run: Validate guardrails/inputs and return a plan manifest without writing files.
        exclude_policy: Optional additive ``ExcludePolicy`` merged with the default policy.
        exclude_path: Optional path to an additive ``exclude-families.yaml`` file.
        license: Optional default SPDX/license identifier validated for all languages.
        licenses: Optional per-language license identifiers validated against ``policy``.
        allow_share_alike: Optional override for whether ShareAlike licenses are
            permitted. When omitted, derived from ``license_profile`` (``True``
            for ``"B"``, ``False`` for ``"A"``). Passing a conflicting value
            with an explicit ``license_profile`` raises ``ValueError``.
        license_profile: License profile (``"A"`` MIT-safe non-ShareAlike default,
            or ``"B"`` opt-in ShareAlike research). When omitted and
            ``allow_share_alike=True``, resolves to ``"B"``.
        enable_mit_deriv: Apply the in-repo MIT derivational affix peeler
            (``mit_deriv.py``) to emit derivational ``MorphElem`` entries and
            inferred ``root_upos_ids`` while keeping ``root_vocab.json`` intact.
        spacy_models: Optional mapping overriding default ``_sm`` model names per language.
        rust_binary: Optional explicit path to ``pg-fast-shard``.
        use_rust: Prefer ``pg-fast-shard`` when available; fall back to pure Python otherwise.
        annotator: Optional callable ``(lang, tokenized_sentences) -> list[dict]`` used
            instead of ``FastSpacyExactGPU`` (enables GPU-free CI tests).
        command: Optional CLI argument list recorded in ``manifest.json``.
    """
    if not str(out_dir).strip():
        raise ValueError("out_dir must not be empty.")
    if n_shards < 1:
        raise ValueError(f"n_shards must be >= 1, got {n_shards}")
    if not math.isfinite(alpha) or alpha < 0.0 or alpha > 1.0:
        raise ValueError(f"alpha must be finite and in [0.0, 1.0], got {alpha}")
    if min_root_freq < 1:
        raise ValueError(f"min_root_freq must be >= 1, got {min_root_freq}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if total_sents is not None and total_sents < 0:
        raise ValueError(f"total_sents must be >= 0, got {total_sents}")
    eff_license_profile, eff_allow_share_alike = _resolve_license_settings(
        license_profile=license_profile,
        allow_share_alike=allow_share_alike,
    )

    base_policy = resolve_default_exclude_policy(exclude_path)
    policy = (
        base_policy
        if exclude_policy is None
        else merge_exclude_policies(base_policy, exclude_policy)
    )
    validated_langs = validate_shard_languages(inputs.keys(), policy)

    norm_inputs: dict[str, Path] = {}
    for raw_lang, raw_path in inputs.items():
        lang = _normalize_lang(raw_lang)
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Input corpus file not found for {lang!r}: {path}")
        norm_inputs[lang] = path

    sorted_langs = sorted(validated_langs)
    resolved_licenses = _validate_shard_licenses(
        sorted_langs,
        policy,
        default_license=license,
        licenses=licenses,
        allow_share_alike=eff_allow_share_alike,
    )
    lang_to_id = {lang: i for i, lang in enumerate(sorted_langs)}
    model_map = dict(DEFAULT_SPACY_MODELS)
    if spacy_models:
        for k, v in spacy_models.items():
            model_map[_normalize_lang(k)] = v

    out_path = Path(out_dir)
    rust_exe = find_pg_fast_shard(rust_binary) if use_rust else None
    frontend_name = "pg-fast-shard" if rust_exe is not None else "python-fallback"

    if dry_run:
        plan_inputs: dict[str, dict[str, Any]] = {}
        for lang in sorted_langs:
            entry: dict[str, Any] = {
                "filename": norm_inputs[lang].name,
                "sha256": compute_file_sha256(norm_inputs[lang]),
            }
            if lang in resolved_licenses:
                entry["license"] = resolved_licenses[lang]
            plan_inputs[lang] = entry
        manifest: dict[str, Any] = {
            "format": "pg-uv2-shard-manifest-v1",
            "shard_format": "pg-uv2-shard-v2",
            "schema_version": SCHEMA_VERSION,
            "schema_digest": SCHEMA_DIGEST,
            "dry_run": True,
            "created_utc": utc_now_iso(),
            "schema": {
                "version": SCHEMA_VERSION,
                "digest": SCHEMA_DIGEST,
                "upos_vocab_size": UPOS_VOCAB_SIZE,
                "ufeat_dim": UFEAT_V2_DIM,
                "uslot_vocab_size": USLOT_VOCAB_SIZE,
                "uord_vocab_size": UORD_VOCAB_SIZE,
                "root_special_tokens": list(ROOT_SPECIAL_TOKENS),
            },
            "config": {
                "n_shards": n_shards,
                "alpha": alpha,
                "seed": seed,
                "device": device,
                "min_root_freq": min_root_freq,
                "batch_size": batch_size,
                "total_sents": total_sents,
                "allow_share_alike": eff_allow_share_alike,
                "license_profile": eff_license_profile,
                "enable_mit_deriv": bool(enable_mit_deriv),
                "frontend": frontend_name,
            },
            "command": list(command) if command is not None else [],
            "excluded_families": list(policy.excluded_families),
            "languages": sorted_langs,
            "lang_to_id": lang_to_id,
            "licenses": resolved_licenses,
            "inputs": plan_inputs,
            "shards": [],
        }
        return ShardBuildResult(
            out_dir=out_path,
            manifest_path=None,
            root_vocab_path=None,
            shard_paths=(),
            manifest=manifest,
            dry_run=True,
        )

    data_by_lang: dict[str, AnnotatedLangData] = {}
    input_meta: dict[str, dict[str, Any]] = {}
    mit_deriv_stats: dict[str, tuple[int, int]] = {}

    for lang in sorted_langs:
        in_file = norm_inputs[lang]
        in_sha = compute_file_sha256(in_file)
        lang_id = lang_to_id[lang]

        if annotator is not None:
            if rust_exe is not None:
                sentences, _ = _tokenize_file_rust(in_file, lang=lang, exe=rust_exe)
            else:
                sentences, _ = _tokenize_file_python(in_file)
            raw_ann = annotator(lang, sentences)
            if len(raw_ann) != len(sentences):
                raise ValueError(
                    f"annotator returned {len(raw_ann)} sentences for {lang!r}, "
                    f"expected {len(sentences)}"
                )
            ann_data = _pack_sentence_dicts(lang, lang_id, raw_ann)
        else:
            model_name = model_map.get(lang)
            if model_name is None:
                raise ValueError(
                    f"No spaCy _sm model configured for language {lang!r}; "
                    "pass spacy_models={lang: model_name} or an annotator."
                )
            gpu_model = _load_spacy_gpu_model(
                model_name,
                device,
                license_profile=eff_license_profile,
            )
            wmeta = gpu_model.weights_meta
            if rust_exe is not None and wmeta.hash_columns == DEFAULT_HASH_COLUMNS:
                sentences, precomputed = _tokenize_file_rust(
                    in_file,
                    lang=lang,
                    exe=rust_exe,
                    seeds=wmeta.hash_seeds,
                    table_rows=wmeta.table_rows,
                    symbol_ids=wmeta.symbol_ids,
                    lexeme_norm=wmeta.lexeme_norm,
                )
                ws_after = None
            else:
                sentences, ws_after = _tokenize_file_python(in_file)
                precomputed = None
                if wmeta.hash_columns == DEFAULT_HASH_COLUMNS:
                    from pangloss_transformer.fast_parse.spacy_exact_gpu import (
                        extract_token_features,
                    )

                    # Compute bucket indices via the shared NumPy path when Rust is absent.
                    precomputed = [
                        extract_token_features(
                            toks,
                            lexeme_norm=wmeta.lexeme_norm,
                            symbol_ids=wmeta.symbol_ids,
                            whitespace_after=ws,
                            columns=wmeta.hash_columns,
                            return_hash_indices=True,
                            seeds=wmeta.hash_seeds,
                            table_rows=wmeta.table_rows,
                            combined_offsets=True,
                        )
                        for toks, ws in zip(sentences, ws_after, strict=True)
                    ]
                    ws_after = None
            ann_data = _annotate_with_spacy_gpu(
                lang,
                lang_id,
                sentences,
                precomputed_indices=precomputed,
                whitespace_after=ws_after,
                model=gpu_model,
                batch_size=batch_size,
            )

        if enable_mit_deriv:
            ann_data, peeled_toks, peeled_elems = _apply_mit_deriv(lang, ann_data)
            mit_deriv_stats[lang] = (peeled_toks, peeled_elems)

        data_by_lang[lang] = ann_data
        lang_input_meta: dict[str, Any] = {
            "filename": in_file.name,
            "sha256": in_sha,
            "raw_sents": ann_data.n_sents,
            "raw_tokens": ann_data.n_tokens,
            "skipped_guids": ann_data.skipped_guids,
        }
        if lang in resolved_licenses:
            lang_input_meta["license"] = resolved_licenses[lang]
        input_meta[lang] = lang_input_meta

    root_vocab, vocab_skipped_guids = build_root_vocab(
        [data_by_lang[lang] for lang in sorted_langs],
        min_root_freq=min_root_freq,
    )
    root_freqs = compute_root_freqs(
        [data_by_lang[lang] for lang in sorted_langs],
        root_vocab,
    )
    vocab_payload = {
        "format": "pg-uv2-root-vocab-v1",
        "schema_version": SCHEMA_VERSION,
        "schema_digest": SCHEMA_DIGEST,
        "special_tokens": list(ROOT_SPECIAL_TOKENS),
        "min_root_freq": min_root_freq,
        "vocab_size": len(root_vocab),
        "token_to_id": root_vocab,
        "freqs": root_freqs,
    }

    raw_lang_counts = {lang: data_by_lang[lang].n_sents for lang in sorted_langs}
    probs = compute_temperature_probs(raw_lang_counts, alpha=alpha)
    shard_assignments = interleave_language_sentences(
        raw_lang_counts,
        n_shards=n_shards,
        alpha=alpha,
        seed=seed,
        total_sents=total_sents,
    )

    resolved_out = out_path.resolve()
    if resolved_out.exists() and not resolved_out.is_dir():
        raise NotADirectoryError(f"Output path exists and is not a directory: {out_path}")
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = resolved_out.parent / f".{resolved_out.name}.tmp.{os.getpid()}"
    backup_dir = resolved_out.parent / f".{resolved_out.name}.bak.{os.getpid()}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=False)

    shard_names: list[str] = []
    shard_manifests: list[dict[str, Any]] = []
    emitted_sents_by_lang: dict[str, int] = {lang: 0 for lang in sorted_langs}
    emitted_toks_by_lang: dict[str, int] = {lang: 0 for lang in sorted_langs}
    total_emitted_sents = 0
    total_emitted_toks = 0
    total_emitted_ufeat = 0
    total_emitted_aff = 0
    total_oov_tokens = 0

    try:
        stage_vocab_path = stage_dir / "root_vocab.json"
        stage_vocab_path.write_text(
            json.dumps(vocab_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        root_vocab_sha = compute_file_sha256(stage_vocab_path)

        for s_idx, assignments in enumerate(shard_assignments):
            tensors, lang_sent_counts, lang_tok_counts = _pack_shard_tensors(
                assignments,
                data_by_lang,
                root_vocab,
            )
            n_sents = int(tensors["lang_ids"].shape[0])
            n_toks = int(tensors["root_ids"].shape[0])
            n_ufeat = int(tensors["ufeat_ids"].shape[0])
            n_aff = int(tensors["aff_slot_ids"].shape[0])
            total_emitted_sents += n_sents
            total_emitted_toks += n_toks
            total_emitted_ufeat += n_ufeat
            total_emitted_aff += n_aff
            total_oov_tokens += int(np.sum(tensors["root_ids"] == ROOT_UNK_ID))
            for lang, cnt in lang_sent_counts.items():
                emitted_sents_by_lang[lang] = emitted_sents_by_lang.get(lang, 0) + cnt
            for lang, cnt in lang_tok_counts.items():
                emitted_toks_by_lang[lang] = emitted_toks_by_lang.get(lang, 0) + cnt

            shard_name = f"shard_{s_idx:04d}.safetensors"
            stage_shard_path = stage_dir / shard_name
            _write_safetensors_pure(
                stage_shard_path,
                tensors,
                metadata={
                    "format": "pg-uv2-shard-v2",
                    "schema_version": SCHEMA_VERSION,
                    "schema_digest": SCHEMA_DIGEST,
                    "shard_index": str(s_idx),
                    "n_shards": str(n_shards),
                    "n_sents": str(n_sents),
                    "n_tokens": str(n_toks),
                    "n_ufeat": str(n_ufeat),
                    "n_aff": str(n_aff),
                    "alpha": f"{alpha:.6f}",
                    "seed": str(seed),
                },
            )
            shard_names.append(shard_name)
            shard_manifests.append(
                {
                    "index": s_idx,
                    "filename": shard_name,
                    "sha256": compute_file_sha256(stage_shard_path),
                    "n_sents": n_sents,
                    "n_tokens": n_toks,
                    "n_ufeat": n_ufeat,
                    "n_aff": n_aff,
                    "lang_sent_counts": lang_sent_counts,
                    "lang_token_counts": lang_tok_counts,
                }
            )

        per_language = {
            lang: {
                "raw_sents": data_by_lang[lang].n_sents,
                "raw_tokens": data_by_lang[lang].n_tokens,
                "emitted_sents": emitted_sents_by_lang[lang],
                "emitted_tokens": emitted_toks_by_lang[lang],
                "skipped_guids": data_by_lang[lang].skipped_guids,
                **(
                    {
                        "mit_deriv_tokens": mit_deriv_stats[lang][0],
                        "mit_deriv_elems": mit_deriv_stats[lang][1],
                    }
                    if enable_mit_deriv
                    else {}
                ),
            }
            for lang in sorted_langs
        }
        total_skipped_guids = sum(
            data_by_lang[lang].skipped_guids for lang in sorted_langs
        ) + vocab_skipped_guids
        totals_dict: dict[str, int] = {
            "n_sents": total_emitted_sents,
            "n_tokens": total_emitted_toks,
            "n_ufeat": total_emitted_ufeat,
            "n_aff": total_emitted_aff,
            "skipped_guids": total_skipped_guids,
        }
        if enable_mit_deriv:
            totals_dict["mit_deriv_tokens"] = sum(v[0] for v in mit_deriv_stats.values())
            totals_dict["mit_deriv_elems"] = sum(v[1] for v in mit_deriv_stats.values())

        manifest = {
            "format": "pg-uv2-shard-manifest-v1",
            "shard_format": "pg-uv2-shard-v2",
            "schema_version": SCHEMA_VERSION,
            "schema_digest": SCHEMA_DIGEST,
            "dry_run": False,
            "created_utc": utc_now_iso(),
            "schema": {
                "version": SCHEMA_VERSION,
                "digest": SCHEMA_DIGEST,
                "upos_vocab_size": UPOS_VOCAB_SIZE,
                "ufeat_dim": UFEAT_V2_DIM,
                "uslot_vocab_size": USLOT_VOCAB_SIZE,
                "uord_vocab_size": UORD_VOCAB_SIZE,
                "root_special_tokens": list(ROOT_SPECIAL_TOKENS),
            },
            "config": {
                "n_shards": n_shards,
                "alpha": alpha,
                "seed": seed,
                "device": device,
                "min_root_freq": min_root_freq,
                "batch_size": batch_size,
                "total_sents": total_sents,
                "allow_share_alike": eff_allow_share_alike,
                "license_profile": eff_license_profile,
                "enable_mit_deriv": bool(enable_mit_deriv),
                "frontend": frontend_name,
            },
            "command": list(command) if command is not None else [],
            "excluded_families": list(policy.excluded_families),
            "languages": sorted_langs,
            "lang_to_id": lang_to_id,
            "licenses": resolved_licenses,
            "sampling_probs": probs,
            "inputs": input_meta,
            "per_language": per_language,
            "root_vocab": {
                "filename": "root_vocab.json",
                "sha256": root_vocab_sha,
                "vocab_size": len(root_vocab),
                "oov_tokens": total_oov_tokens,
                "total_tokens": total_emitted_toks,
            },
            "shards": shard_manifests,
            "totals": totals_dict,
        }
        stage_manifest_path = stage_dir / "manifest.json"
        stage_manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        # Clean directory swap into out_dir (removes stale shards from earlier runs).
        if resolved_out.exists():
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            resolved_out.rename(backup_dir)
            try:
                stage_dir.rename(resolved_out)
            except BaseException:
                backup_dir.rename(resolved_out)
                raise
            shutil.rmtree(backup_dir, ignore_errors=True)
        else:
            stage_dir.rename(resolved_out)
    except BaseException:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    return ShardBuildResult(
        out_dir=out_path,
        manifest_path=out_path / "manifest.json",
        root_vocab_path=out_path / "root_vocab.json",
        shard_paths=tuple(out_path / name for name in shard_names),
        manifest=manifest,
        dry_run=False,
    )
