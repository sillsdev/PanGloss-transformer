"""Exact PyTorch ``bf16``/``fp32`` GPU implementation of spaCy ``_sm`` HashEmbedCNN pipelines.

Supports extracting weights and label tables directly from MIT-licensed spaCy ``_sm`` pipelines
(such as ``en_core_web_sm``, ``de_core_news_sm``, ``fi_core_news_sm``, ``pl_core_news_sm``,
``el_core_news_sm``, and ``es_core_news_sm``) and running batched GPU inference without spaCy's
Python ``Doc`` loop.

Both ``torch`` and ``spacy`` are optional dependencies so lightweight environments and CI can
import feature extraction, hashing, and edit-tree utilities without CUDA wheels.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

DEFAULT_HASH_COLUMNS: tuple[str, ...] = ("NORM", "PREFIX", "SUFFIX", "SHAPE", "SPACY", "IS_SPACE")
DEFAULT_HASH_SEEDS: tuple[int, ...] = (8, 9, 10, 11, 12, 13)
DEFAULT_TABLE_ROWS: tuple[int, ...] = (5000, 1000, 2500, 2500, 50, 50)
DEFAULT_WIDTH: int = 96
DEFAULT_MAXOUT_PIECES: int = 3
DEFAULT_WINDOW_SIZE: int = 1
DEFAULT_LAYERNORM_EPS: float = 1e-8

_MASK64 = (1 << 64) - 1
_NO_NODE = 0xFFFFFFFF

_M64A = 0xC6A4A7935BD1E995
_M64A_R = 47

_MURMUR3_C1 = np.uint64(0x87C37B91114253D5)
_MURMUR3_C2 = np.uint64(0x4CF5AD432745937F)
_FMIX64_C1 = np.uint64(0xFF51AFD7ED558CCD)
_FMIX64_C2 = np.uint64(0xC4CEB9FE1A85EC53)
_U64_8 = np.uint64(8)
_U64_31 = np.uint64(31)
_U64_33 = np.uint64(33)
_U64_MASK32 = np.uint64(0xFFFFFFFF)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised in lightweight CI environments
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False


# ---------------------------------------------------------------------------
# Pure-Python and NumPy exact spaCy / Thinc hashing & feature extraction
# ---------------------------------------------------------------------------


def murmurhash64a(data: bytes, seed: int = 1) -> int:
    """Compute MurmurHash64A matching ``spacy.strings.hash_string`` (default ``seed=1``)."""
    length = len(data)
    h = (seed ^ ((length * _M64A) & _MASK64)) & _MASK64
    nblocks = length // 8
    for i in range(nblocks):
        k = int.from_bytes(data[i * 8 : (i + 1) * 8], "little")
        k = (k * _M64A) & _MASK64
        k ^= k >> _M64A_R
        k = (k * _M64A) & _MASK64
        h ^= k
        h = (h * _M64A) & _MASK64
    tail = data[nblocks * 8 :]
    tlen = len(tail)
    for idx in range(tlen - 1, -1, -1):
        h ^= tail[idx] << (8 * idx)
    if tlen:
        h = (h * _M64A) & _MASK64
    h ^= h >> _M64A_R
    h = (h * _M64A) & _MASK64
    h ^= h >> _M64A_R
    return h


def hash_string(text: str) -> int:
    """Hash a Unicode string with spaCy's exact UTF-8 MurmurHash64A (seed=1)."""
    return murmurhash64a(text.encode("utf-8"), 1)


def word_shape(text: str) -> str:
    """Compute spaCy's exact ``lex_attrs.word_shape`` orthographic shape string."""
    if len(text) >= 100:
        return "LONG"
    shape: list[str] = []
    last = ""
    seq = 0
    for char in text:
        if char.isalpha():
            shape_char = "X" if char.isupper() else "x"
        elif char.isdigit():
            shape_char = "d"
        else:
            shape_char = char
        if shape_char == last:
            seq += 1
        else:
            seq = 0
            last = shape_char
        if seq < 4:
            shape.append(shape_char)
    return "".join(shape)


def murmur3_x64_128_u64(ids: np.ndarray, seed: int) -> np.ndarray:
    """Vectorized 64-bit key hash matching ``thinc.backends.numpy_ops.NumpyOps.hash``.

    Thinc hashes each ``uint64`` key with MurmurHash3_x64_128 (``len=8``), returning four
    ``uint32`` words per key. (Note: key ``0`` with ``seed=8`` naturally evaluates to
    ``(0, 0, 0, 0)`` because ``seed ^ len == 0`` and ``fmix64(0) == 0``.)
    """
    arr = np.asarray(ids, dtype=np.uint64)
    flat = np.ascontiguousarray(arr.reshape(-1))
    out = np.empty((flat.shape[0], 4), dtype=np.uint32)
    if flat.size == 0:
        return out.reshape(*arr.shape, 4)

    k1 = flat
    seed_u64 = np.uint64(int(seed) & _MASK64)
    with np.errstate(over="ignore"):
        k1 = k1 * _MURMUR3_C1
        k1 = (k1 << _U64_31) | (k1 >> _U64_33)
        k1 = k1 * _MURMUR3_C2

        h1 = (seed_u64 ^ k1) ^ _U64_8
        h2 = seed_u64 ^ _U64_8

        h1 = h1 + h2
        h2 = h2 + h1

        h1 ^= h1 >> _U64_33
        h1 = h1 * _FMIX64_C1
        h1 ^= h1 >> _U64_33
        h1 = h1 * _FMIX64_C2
        h1 ^= h1 >> _U64_33

        h2 ^= h2 >> _U64_33
        h2 = h2 * _FMIX64_C1
        h2 ^= h2 >> _U64_33
        h2 = h2 * _FMIX64_C2
        h2 ^= h2 >> _U64_33

        h1 = h1 + h2
        h2 = h2 + h1

    out[:, 0] = (h1 & _U64_MASK32).astype(np.uint32)
    out[:, 1] = (h1 >> np.uint64(32)).astype(np.uint32)
    out[:, 2] = (h2 & _U64_MASK32).astype(np.uint32)
    out[:, 3] = (h2 >> np.uint64(32)).astype(np.uint32)
    return out.reshape(*arr.shape, 4)


def hash_features_to_indices(
    features: np.ndarray,
    seeds: Sequence[int] = DEFAULT_HASH_SEEDS,
    table_rows: Sequence[int] = DEFAULT_TABLE_ROWS,
    *,
    combined_offsets: bool = False,
) -> np.ndarray:
    """Convert ``(..., C)`` ``uint64`` feature IDs into ``(..., C, 4)`` ``int32`` bucket indices.

    When ``combined_offsets=True``, adds the cumulative row offset of each feature table so the
    indices can be passed straight into a single concatenated embedding matrix.
    """
    feats = np.asarray(features, dtype=np.uint64)
    n_cols = len(seeds)
    if feats.ndim < 1 or feats.shape[-1] != n_cols:
        raise ValueError(f"expected features shape (..., {n_cols}), got {feats.shape}")
    if len(table_rows) != n_cols:
        raise ValueError(f"table_rows length ({len(table_rows)}) must match seeds ({n_cols})")

    out = np.empty((*feats.shape, 4), dtype=np.int32)
    offset = 0
    for col, (seed, n_rows) in enumerate(zip(seeds, table_rows, strict=True)):
        if n_rows <= 0:
            raise ValueError(f"table_rows[{col}] must be positive, got {n_rows}")
        buckets = (murmur3_x64_128_u64(feats[..., col], seed) % np.uint32(n_rows)).astype(np.int32)
        if combined_offsets:
            buckets += offset
            offset += n_rows
        out[..., col, :] = buckets
    return out


def _lookup_symbol_or_hash(text: str, symbol_ids: Mapping[str, int] | None) -> int:
    if symbol_ids is not None:
        hit = symbol_ids.get(text)
        if hit is not None:
            return hit
    return hash_string(text)


def _extract_features_from_tokens(
    tokens: Sequence[str],
    *,
    lexeme_norm: Mapping[int, int] | None = None,
    symbol_ids: Mapping[str, int] | None = None,
    whitespace_after: Sequence[bool] | None = None,
    columns: Sequence[str] = DEFAULT_HASH_COLUMNS,
) -> np.ndarray:
    n = len(tokens)
    n_cols = len(columns)
    arr = np.empty((n, n_cols), dtype=np.uint64)
    if n == 0:
        return arr

    if whitespace_after is not None and len(whitespace_after) != n:
        raise ValueError(
            f"whitespace_after length ({len(whitespace_after)}) must match tokens ({n})"
        )

    for i, text in enumerate(tokens):
        has_ws = (i < n - 1) if whitespace_after is None else bool(whitespace_after[i])
        for c, col in enumerate(columns):
            if col == "NORM":
                if not text:
                    arr[i, c] = 0
                else:
                    lower = text.lower()
                    h = _lookup_symbol_or_hash(lower, symbol_ids)
                    if lexeme_norm is not None:
                        h = lexeme_norm.get(h, h)
                    arr[i, c] = h
            elif col == "PREFIX":
                arr[i, c] = _lookup_symbol_or_hash(text[:1], symbol_ids) if text else 0
            elif col == "SUFFIX":
                arr[i, c] = _lookup_symbol_or_hash(text[-3:], symbol_ids) if text else 0
            elif col == "SHAPE":
                arr[i, c] = _lookup_symbol_or_hash(word_shape(text), symbol_ids) if text else 0
            elif col == "SPACY":
                arr[i, c] = 1 if has_ws else 0
            elif col == "IS_SPACE":
                arr[i, c] = 1 if (text and text.isspace()) else 0
            else:
                raise ValueError(f"unsupported feature column: {col!r}")
    return arr


def extract_token_features(
    doc_or_tokens: Any,
    *,
    lexeme_norm: Mapping[int, int] | None = None,
    symbol_ids: Mapping[str, int] | None = None,
    whitespace_after: Sequence[bool] | None = None,
    columns: Sequence[str] = DEFAULT_HASH_COLUMNS,
    return_hash_indices: bool = False,
    seeds: Sequence[int] = DEFAULT_HASH_SEEDS,
    table_rows: Sequence[int] = DEFAULT_TABLE_ROWS,
    combined_offsets: bool = False,
) -> np.ndarray:
    """Extract exact spaCy 64-bit feature hashes (or ``MultiHashEmbed`` bucket indices).

    Accepts either a spaCy ``Doc`` (uses ``doc.to_array`` directly when available) or a sequence
    of token strings (pure Python, no spaCy dependency).
    """
    if hasattr(doc_or_tokens, "to_array") and hasattr(doc_or_tokens, "vocab"):
        feats = np.asarray(doc_or_tokens.to_array(list(columns)), dtype=np.uint64)
        if feats.ndim == 1:
            feats = feats.reshape(len(doc_or_tokens), len(columns))
    else:
        if isinstance(doc_or_tokens, str | bytes):
            raise TypeError("doc_or_tokens must be a spaCy Doc or sequence of token strings")
        tokens = list(doc_or_tokens)
        feats = _extract_features_from_tokens(
            tokens,
            lexeme_norm=lexeme_norm,
            symbol_ids=symbol_ids,
            whitespace_after=whitespace_after,
            columns=columns,
        )

    if return_hash_indices:
        return hash_features_to_indices(
            feats,
            seeds=seeds,
            table_rows=table_rows,
            combined_offsets=combined_offsets,
        )
    return feats


# ---------------------------------------------------------------------------
# Pure-Python EditTree and rule lemmatizer helpers
# ---------------------------------------------------------------------------


EditTreeNode = tuple[str, str, str] | tuple[str, int, int, int, int]


def apply_edit_tree(
    trees: Sequence[EditTreeNode],
    tree_id: int,
    text: str,
) -> str | None:
    """Apply a spaCy ``EditTrees`` node to ``text``, returning ``None`` if inapplicable."""
    if tree_id < 0 or tree_id >= len(trees):
        return None
    node = trees[tree_id]
    if node[0] == "s":
        orig, subst = node[1], node[2]
        return subst if text == orig else None
    _, pre_len, suf_len, pre_id, suf_id = node
    if len(text) < pre_len + suf_len:
        return None
    mid_end = len(text) - suf_len
    pre_text = text[:pre_len]
    mid_text = text[pre_len:mid_end]
    suf_text = text[mid_end:]

    if pre_id >= 0:
        pre_out = apply_edit_tree(trees, pre_id, pre_text)
        if pre_out is None:
            return None
    else:
        pre_out = pre_text

    if suf_id >= 0:
        suf_out = apply_edit_tree(trees, suf_id, suf_text)
        if suf_out is None:
            return None
    else:
        suf_out = suf_text

    return pre_out + mid_text + suf_out


def _parse_morph_dict(morph_str: str) -> dict[str, str]:
    if not morph_str or morph_str == "_":
        return {}
    out: dict[str, str] = {}
    for item in morph_str.split("|"):
        if "=" in item:
            k, v = item.split("=", 1)
            out[k] = v
    return out


def _english_is_base_form(univ_pos: str, morph: Mapping[str, str]) -> bool:
    if univ_pos == "noun" and morph.get("Number") == "Sing":
        return True
    if univ_pos == "verb" and morph.get("VerbForm") == "Inf":
        return True
    if (
        univ_pos == "verb"
        and morph.get("VerbForm") == "Fin"
        and morph.get("Tense") == "Pres"
        and morph.get("Number") is None
    ):
        return True
    if univ_pos == "adj" and morph.get("Degree") == "Pos":
        return True
    if morph.get("VerbForm") in ("Inf", "None"):
        return True
    if morph.get("Degree") == "Pos":
        return True
    return False


def apply_english_rule_lemmatizer(
    tables: Mapping[str, Any],
    text: str,
    upos: str,
    morph_str: str,
) -> str:
    """Apply spaCy's English rule-based lemmatizer without a spaCy ``Doc``."""
    univ_pos = upos.lower()
    if univ_pos in ("", "eol", "space"):
        return text.lower()
    morph = _parse_morph_dict(morph_str)
    if _english_is_base_form(univ_pos, morph):
        return text.lower()

    index_table = tables.get("lemma_index", {})
    exc_table = tables.get("lemma_exc", {})
    rules_table = tables.get("lemma_rules", {})
    if not any(
        (
            index_table.get(univ_pos),
            exc_table.get(univ_pos),
            rules_table.get(univ_pos),
        )
    ):
        return text if univ_pos == "propn" else text.lower()

    index = index_table.get(univ_pos, ())
    exceptions = exc_table.get(univ_pos, {})
    rules = rules_table.get(univ_pos, ())
    orig = text
    lower = text.lower()

    index_forms: list[str] = []
    non_alpha_forms: list[str] = []
    oov_forms: list[str] = []
    for old, new in rules:
        if lower.endswith(old):
            form = lower[: len(lower) - len(old)] + new
            if not form:
                continue
            if form in index:
                index_forms.append(form)
            elif not form.isalpha():
                non_alpha_forms.append(form)
            else:
                oov_forms.append(form)

    forms = list(dict.fromkeys(index_forms + non_alpha_forms))
    for form in exceptions.get(lower, ()):
        if form not in forms:
            forms.insert(0, form)
    if not forms:
        forms.extend(oov_forms)
    if not forms:
        forms.append(orig)
    return forms[0]


# ---------------------------------------------------------------------------
# Weight extraction from spaCy _sm pipelines
# ---------------------------------------------------------------------------


@dataclass
class SpacySmWeights:
    """Extracted weights, hash config, label tables, and lemmatizer data from a spaCy ``_sm``."""

    model_name: str
    lang: str
    width: int
    maxout_pieces: int
    window_size: int
    depth: int
    hash_columns: tuple[str, ...]
    hash_seeds: tuple[int, ...]
    table_rows: tuple[int, ...]
    embed_tables: tuple[np.ndarray, ...]
    embed_proj_w: np.ndarray
    embed_proj_b: np.ndarray
    embed_ln_g: np.ndarray
    embed_ln_b: np.ndarray
    conv_layers: tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...]
    morph_w: np.ndarray | None = None
    morph_b: np.ndarray | None = None
    morph_labels: tuple[str, ...] = ()
    morph_pos: tuple[str, ...] = ()
    morph_feats: tuple[str, ...] = ()
    tag_w: np.ndarray | None = None
    tag_b: np.ndarray | None = None
    tag_labels: tuple[str, ...] = ()
    lem_w: np.ndarray | None = None
    lem_b: np.ndarray | None = None
    lem_labels: tuple[int, ...] = ()
    edit_trees: tuple[EditTreeNode, ...] | None = None
    lem_backoff: str | None = None
    seq_pad: int = 0
    lexeme_norm: dict[int, int] = field(default_factory=dict)
    symbol_ids: dict[str, int] = field(default_factory=dict)
    tag_attr_rules: dict[str, tuple[str | None, str | None, str | None]] = field(
        default_factory=dict
    )
    tag_lower_attr_rules: dict[tuple[str, str], tuple[str | None, str | None, str | None]] = field(
        default_factory=dict
    )
    lower_attr_rules: dict[str, tuple[str | None, str | None, str | None]] = field(
        default_factory=dict
    )
    attr_rule_entries: dict[
        tuple[str | None, str | None], tuple[tuple[int, str | None, str | None, str | None], ...]
    ] = field(default_factory=dict)
    rule_lemmatizer_tables: dict[str, Any] | None = None
    rule_lemma_fn: Callable[[str, str, str, bool], str] | None = field(default=None, repr=False)


def _walk_layers(node: Any) -> list[Any]:
    out = [node]
    if hasattr(node, "layers"):
        for child in node.layers:
            out.extend(_walk_layers(child))
    return out


def _as_f32_np(arr: Any) -> np.ndarray:
    if hasattr(arr, "get"):
        arr = arr.get()
    return np.ascontiguousarray(np.asarray(arr, dtype=np.float32))


def _extract_edit_trees(trees: Any, strings: Any) -> tuple[EditTreeNode, ...]:
    nodes: list[EditTreeNode] = []
    for i in range(len(trees)):
        raw = trees[i]
        if "orig" in raw:
            orig_h = int(raw["orig"])
            subst_h = int(raw["subst"])
            orig_s = "" if orig_h == 0 else str(strings[orig_h])
            subst_s = "" if subst_h == 0 else str(strings[subst_h])
            nodes.append(("s", orig_s, subst_s))
        else:
            pre_id = int(raw["prefix_tree"])
            suf_id = int(raw["suffix_tree"])
            nodes.append(
                (
                    "m",
                    int(raw["prefix_len"]),
                    int(raw["suffix_len"]),
                    -1 if pre_id == _NO_NODE else pre_id,
                    -1 if suf_id == _NO_NODE else suf_id,
                )
            )
    return tuple(nodes)


def _expand_str_matcher_values(spec: Any) -> list[str] | None:
    if isinstance(spec, str):
        return [spec]
    if isinstance(spec, dict) and set(spec.keys()) == {"IN"}:
        vals = spec["IN"]
        if isinstance(vals, list | tuple | set) and all(isinstance(v, str) for v in vals):
            return [str(v) for v in vals]
    return None


def _extract_single_token_attr_rules(
    ar: Any,
) -> tuple[
    dict[str, tuple[str | None, str | None, str | None]],
    dict[tuple[str, str], tuple[str | None, str | None, str | None]],
    dict[str, tuple[str | None, str | None, str | None]],
    dict[
        tuple[str | None, str | None], tuple[tuple[int, str | None, str | None, str | None], ...]
    ],
]:
    tag_rules: dict[str, tuple[str | None, str | None, str | None]] = {}
    tag_lower_rules: dict[tuple[str, str], tuple[str | None, str | None, str | None]] = {}
    lower_rules: dict[str, tuple[str | None, str | None, str | None]] = {}
    raw_entries: dict[
        tuple[str | None, str | None], list[tuple[int, str | None, str | None, str | None]]
    ] = {}

    def _unpack(attrs: Mapping[str, Any]) -> tuple[str | None, str | None, str | None]:
        pos = str(attrs["POS"]) if "POS" in attrs else None
        if "MORPH" in attrs:
            m_val = attrs["MORPH"]
            morph: str | None = "" if m_val in ("_", None) else str(m_val)
        else:
            morph = None
        lemma = str(attrs["LEMMA"]) if "LEMMA" in attrs else None
        return (pos, morph, lemma)

    def _merge(
        prev: tuple[str | None, str | None, str | None] | None,
        update: tuple[str | None, str | None, str | None],
    ) -> tuple[str | None, str | None, str | None]:
        pos, morph, lemma = prev if prev is not None else (None, None, None)
        u_pos, u_morph, u_lemma = update
        if u_pos is not None:
            pos = u_pos
        if u_morph is not None:
            morph = u_morph
        if u_lemma is not None:
            lemma = u_lemma
        return (pos, morph, lemma)

    seq = 0
    for entry in getattr(ar, "patterns", ()):
        attrs = entry.get("attrs", {})
        if not any(k in attrs for k in ("POS", "MORPH", "LEMMA")):
            continue
        update = _unpack(attrs)
        for pat in entry.get("patterns", ()):
            if len(pat) != 1:
                continue
            tok_pat = pat[0]
            if not set(tok_pat.keys()).issubset({"TAG", "LOWER"}):
                continue
            has_tag_key = "TAG" in tok_pat
            has_lower_key = "LOWER" in tok_pat
            if has_tag_key and has_lower_key:
                tag_vals = _expand_str_matcher_values(tok_pat["TAG"])
                low_vals = _expand_str_matcher_values(tok_pat["LOWER"])
                if tag_vals is None or low_vals is None:
                    continue
                for tv in tag_vals:
                    for lv in low_vals:
                        key = (tv, lv)
                        tag_lower_rules[key] = _merge(tag_lower_rules.get(key), update)
                        raw_entries.setdefault((tv, lv), []).append((seq, *update))
                seq += 1
            elif has_tag_key:
                tag_vals = _expand_str_matcher_values(tok_pat["TAG"])
                if tag_vals is None:
                    continue
                for tv in tag_vals:
                    tag_rules[tv] = _merge(tag_rules.get(tv), update)
                    raw_entries.setdefault((tv, None), []).append((seq, *update))
                seq += 1
            elif has_lower_key:
                low_vals = _expand_str_matcher_values(tok_pat["LOWER"])
                if low_vals is None:
                    continue
                for lv in low_vals:
                    lower_rules[lv] = _merge(lower_rules.get(lv), update)
                    raw_entries.setdefault((None, lv), []).append((seq, *update))
                seq += 1
    attr_rule_entries = {k: tuple(v) for k, v in raw_entries.items()}
    return tag_rules, tag_lower_rules, lower_rules, attr_rule_entries


def _apply_attr_rules(
    meta: SpacySmWeights,
    tag_s: str,
    lower: str,
    upos_s: str,
    morph_s: str,
) -> tuple[str, str, str | None]:
    lemma_override: str | None = None
    if meta.attr_rule_entries:
        matched: list[tuple[int, str | None, str | None, str | None]] = []
        if tag_s:
            matched.extend(meta.attr_rule_entries.get((tag_s, None), ()))
            matched.extend(meta.attr_rule_entries.get((tag_s, lower), ()))
        matched.extend(meta.attr_rule_entries.get((None, lower), ()))
        if not matched:
            return upos_s, morph_s, None
        matched.sort(key=lambda item: item[0])
        for _, rp, rm, rl in matched:
            if rp is not None:
                upos_s = rp
            if rm is not None:
                morph_s = rm
            if rl is not None:
                lemma_override = rl
        return upos_s, morph_s, lemma_override

    if tag_s and tag_s in meta.tag_attr_rules:
        rp, rm, rl = meta.tag_attr_rules[tag_s]
        upos_s = rp if rp is not None else upos_s
        morph_s = rm if rm is not None else morph_s
        lemma_override = rl if rl is not None else lemma_override
    if tag_s and (tag_s, lower) in meta.tag_lower_attr_rules:
        rp, rm, rl = meta.tag_lower_attr_rules[(tag_s, lower)]
        upos_s = rp if rp is not None else upos_s
        morph_s = rm if rm is not None else morph_s
        lemma_override = rl if rl is not None else lemma_override
    if lower in meta.lower_attr_rules:
        rp, rm, rl = meta.lower_attr_rules[lower]
        upos_s = rp if rp is not None else upos_s
        morph_s = rm if rm is not None else morph_s
        lemma_override = rl if rl is not None else lemma_override
    return upos_s, morph_s, lemma_override


def _build_spanish_rule_lemma_fn(lem: Any) -> Callable[[str, str, str, bool], str]:
    passthrough = frozenset(
        {"adp", "cconj", "intj", "part", "propn", "punct", "sconj", "sym", "x"}
    )
    exc_table = lem.lookups.get_table("lemma_exc", {})
    index_table = lem.lookups.get_table("lemma_index", {})

    @functools.lru_cache(maxsize=65536)
    def _fn(text: str, upos: str, morph_str: str, is_sent_start: bool) -> str:
        pos = upos.lower()
        if pos in ("", "eol", "space"):
            return text.lower()
        if pos in passthrough:
            return text.lower() if (is_sent_start and pos != "propn") else text
        lower = text.lower()
        exc = exc_table.get(pos, {}).get(lower)
        if exc is not None:
            return exc[0] if exc else lower
        rule_pos = "verb" if pos == "aux" else pos
        features = set(morph_str.split("|")) if morph_str else set()
        rule = lem.select_rule(rule_pos, list(features))
        index = index_table.get(rule_pos, [])
        method = getattr(lem, "lemmatize_" + rule_pos, None)
        if method is None:
            return lower
        lemmas = method(lower, features, rule, index)
        return lemmas[0] if lemmas else lower

    return _fn


def _extract_linear_head(pipe: Any, *, require_listener: bool) -> tuple[np.ndarray, np.ndarray]:
    layers = _walk_layers(pipe.model)
    has_listener = any(layer.name == "tok2vec-listener" for layer in layers)
    if require_listener and not has_listener:
        raise ValueError(f"pipe {pipe.name!r} does not share tok2vec via tok2vec-listener")
    softmax_layers = [
        layer
        for layer in layers
        if layer.name == "softmax" and layer.has_param("W") and layer.has_param("b")
    ]
    if not softmax_layers:
        raise ValueError(f"could not locate softmax linear head in pipe {pipe.name!r}")
    head = softmax_layers[-1]
    return _as_f32_np(head.get_param("W")), _as_f32_np(head.get_param("b"))


def extract_spacy_sm_weights(
    nlp_or_name: Any,
    *,
    include_unshared_tagger: bool = False,
) -> SpacySmWeights:
    """Extract exact backbone weights, heads, labels, and lemmatizer tables from a spaCy ``_sm``.

    Args:
        nlp_or_name: Loaded spaCy ``Language`` object or installed model package name.
        include_unshared_tagger: Include ``tagger`` weights even when it owns a separate
            ``tok2vec`` (not recommended; skipped by default because it is ignored by
            ``morphologizer``).
    """
    if isinstance(nlp_or_name, str):
        try:
            import spacy
        except ImportError as exc:
            raise ImportError(
                "Loading a spaCy model by name requires spaCy ('pip install spacy')."
            ) from exc
        nlp = spacy.load(nlp_or_name)
    else:
        nlp = nlp_or_name

    if "tok2vec" not in nlp.pipe_names:
        raise ValueError(f"pipeline {nlp.meta.get('name', '?')!r} has no 'tok2vec' component")

    t2v = nlp.get_pipe("tok2vec")
    all_nodes = _walk_layers(t2v.model)

    feat_nodes = [n for n in all_nodes if n.name == "extract_features"]
    if not feat_nodes:
        raise ValueError("tok2vec does not contain an extract_features layer")
    hash_columns = tuple(str(c) for c in feat_nodes[0].attrs["columns"])

    embed_nodes = [n for n in all_nodes if n.name == "hashembed"]
    if len(embed_nodes) != len(hash_columns):
        raise ValueError(
            f"expected {len(hash_columns)} hashembed layers, found {len(embed_nodes)}"
        )
    embed_nodes.sort(key=lambda n: int(n.attrs["column"]))
    hash_seeds = tuple(int(n.attrs["seed"]) for n in embed_nodes)
    embed_tables = tuple(_as_f32_np(n.get_param("E")) for n in embed_nodes)
    table_rows = tuple(int(t.shape[0]) for t in embed_tables)
    width = int(embed_tables[0].shape[1])

    maxout_nodes = [n for n in all_nodes if n.name == "maxout"]
    ln_nodes = [n for n in all_nodes if n.name == "layernorm"]
    win_nodes = [n for n in all_nodes if n.name == "expand_window"]
    if len(maxout_nodes) < 1 or len(ln_nodes) != len(maxout_nodes):
        raise ValueError("unexpected HashEmbedCNN maxout/layernorm structure")
    if len(win_nodes) != len(maxout_nodes) - 1:
        raise ValueError("unexpected HashEmbedCNN expand_window layer count")

    maxout_pieces = int(maxout_nodes[0].get_dim("nP"))
    window_size = int(win_nodes[0].attrs["window_size"]) if win_nodes else DEFAULT_WINDOW_SIZE

    embed_proj_w = _as_f32_np(maxout_nodes[0].get_param("W"))
    embed_proj_b = _as_f32_np(maxout_nodes[0].get_param("b"))
    embed_ln_g = _as_f32_np(ln_nodes[0].get_param("G"))
    embed_ln_b = _as_f32_np(ln_nodes[0].get_param("b"))

    conv_layers: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for mo, ln in zip(maxout_nodes[1:], ln_nodes[1:], strict=True):
        conv_layers.append(
            (
                _as_f32_np(mo.get_param("W")),
                _as_f32_np(mo.get_param("b")),
                _as_f32_np(ln.get_param("G")),
                _as_f32_np(ln.get_param("b")),
            )
        )

    # Thinc wraps the residual encoder in ``with_array(..., pad=4)``, running the
    # residual blocks unmasked over the outer zero-padded boundary slots before slicing.
    seq_pad = 0
    if hasattr(t2v.model, "layers") and len(t2v.model.layers) >= 2:
        enc_wrapper = t2v.model.layers[1]
        if hasattr(enc_wrapper, "attrs") and "pad" in enc_wrapper.attrs:
            seq_pad = int(enc_wrapper.attrs["pad"])

    lang = str(nlp.meta.get("lang", nlp.lang))
    model_name = str(nlp.meta.get("name", lang))

    # Extract built-in spaCy symbol IDs that differ from MurmurHash64A (e.g. 'X' -> 101).
    symbol_ids: dict[str, int] = {}
    try:
        import spacy.symbols as sp_syms

        for sym_str, sym_id in sp_syms.IDS.items():
            if sym_str and hash_string(sym_str) != sym_id:
                symbol_ids[sym_str] = int(sym_id)
    except ImportError:
        pass

    # Extract lexeme_norm overrides (lowercase hash -> norm hash) plus BASE_NORMS.
    lexeme_norm: dict[int, int] = {}
    try:
        from spacy.lang import norm_exceptions as sp_norm_exc

        for k, v in sp_norm_exc.BASE_NORMS.items():
            lexeme_norm[hash_string(str(k).lower())] = _lookup_symbol_or_hash(str(v), symbol_ids)
    except ImportError:
        pass
    if hasattr(nlp.vocab, "lookups") and nlp.vocab.lookups.has_table("lexeme_norm"):
        raw_norm = nlp.vocab.lookups.get_table("lexeme_norm")
        for k, v in raw_norm.items():
            key_h = int(k) if isinstance(k, int) else hash_string(str(k).lower())
            val_h = (
                int(v) if isinstance(v, int) else _lookup_symbol_or_hash(str(v), symbol_ids)
            )
            lexeme_norm[key_h] = val_h

    # Optional heads
    morph_w = morph_b = None
    morph_labels: tuple[str, ...] = ()
    morph_pos: tuple[str, ...] = ()
    morph_feats: tuple[str, ...] = ()
    if "morphologizer" in nlp.pipe_names:
        mp = nlp.get_pipe("morphologizer")
        morph_w, morph_b = _extract_linear_head(mp, require_listener=True)
        morph_labels = tuple(str(lb) for lb in mp.labels)
        labels_pos = mp.cfg.get("labels_pos", {})
        labels_morph = mp.cfg.get("labels_morph", {})
        morph_pos = tuple(str(nlp.vocab.strings[labels_pos[lb]]) for lb in morph_labels)
        morph_feats = tuple(str(labels_morph.get(lb, "")) for lb in morph_labels)

    tag_w = tag_b = None
    tag_labels: tuple[str, ...] = ()
    if "tagger" in nlp.pipe_names:
        tp = nlp.get_pipe("tagger")
        has_listener = any(layer.name == "tok2vec-listener" for layer in _walk_layers(tp.model))
        if has_listener or include_unshared_tagger:
            tag_w, tag_b = _extract_linear_head(tp, require_listener=False)
            tag_labels = tuple(str(lb) for lb in tp.labels)

    lem_w = lem_b = None
    lem_labels: tuple[int, ...] = ()
    edit_trees: tuple[EditTreeNode, ...] | None = None
    lem_backoff: str | None = None
    rule_lemmatizer_tables: dict[str, Any] | None = None
    rule_lemma_fn: Callable[[str, str, str, bool], str] | None = None

    if "lemmatizer" in nlp.pipe_names:
        lem = nlp.get_pipe("lemmatizer")
        lem_backoff = getattr(lem, "backoff", None)
        if hasattr(lem, "trees") and getattr(lem, "model", None) is not None:
            lem_w, lem_b = _extract_linear_head(lem, require_listener=True)
            lem_labels = tuple(int(x) for x in lem.cfg["labels"])
            edit_trees = _extract_edit_trees(lem.trees, nlp.vocab.strings)
        elif getattr(lem, "mode", None) == "rule" and hasattr(lem, "lookups"):
            tbl_dict: dict[str, Any] = {"lang": lang}
            for tname in ("lemma_rules", "lemma_exc", "lemma_index", "lemma_rules_groups"):
                if lem.lookups.has_table(tname):
                    tbl_dict[tname] = lem.lookups.get_table(tname)
            rule_lemmatizer_tables = tbl_dict
            if lang == "es":
                rule_lemma_fn = _build_spanish_rule_lemma_fn(lem)

    tag_attr_rules: dict[str, tuple[str | None, str | None, str | None]] = {}
    tag_lower_attr_rules: dict[tuple[str, str], tuple[str | None, str | None, str | None]] = {}
    lower_attr_rules: dict[str, tuple[str | None, str | None, str | None]] = {}
    attr_rule_entries: dict[
        tuple[str | None, str | None], tuple[tuple[int, str | None, str | None, str | None], ...]
    ] = {}
    if "attribute_ruler" in nlp.pipe_names:
        ar = nlp.get_pipe("attribute_ruler")
        (
            tag_attr_rules,
            tag_lower_attr_rules,
            lower_attr_rules,
            attr_rule_entries,
        ) = _extract_single_token_attr_rules(ar)

    return SpacySmWeights(
        model_name=model_name,
        lang=lang,
        width=width,
        maxout_pieces=maxout_pieces,
        window_size=window_size,
        depth=len(conv_layers),
        hash_columns=hash_columns,
        hash_seeds=hash_seeds,
        table_rows=table_rows,
        embed_tables=embed_tables,
        embed_proj_w=embed_proj_w,
        embed_proj_b=embed_proj_b,
        embed_ln_g=embed_ln_g,
        embed_ln_b=embed_ln_b,
        conv_layers=tuple(conv_layers),
        morph_w=morph_w,
        morph_b=morph_b,
        morph_labels=morph_labels,
        morph_pos=morph_pos,
        morph_feats=morph_feats,
        tag_w=tag_w,
        tag_b=tag_b,
        tag_labels=tag_labels,
        lem_w=lem_w,
        lem_b=lem_b,
        lem_labels=lem_labels,
        edit_trees=edit_trees,
        lem_backoff=lem_backoff,
        seq_pad=seq_pad,
        lexeme_norm=lexeme_norm,
        symbol_ids=symbol_ids,
        tag_attr_rules=tag_attr_rules,
        tag_lower_attr_rules=tag_lower_attr_rules,
        lower_attr_rules=lower_attr_rules,
        attr_rule_entries=attr_rule_entries,
        rule_lemmatizer_tables=rule_lemmatizer_tables,
        rule_lemma_fn=rule_lemma_fn,
    )


# ---------------------------------------------------------------------------
# PyTorch FastSpacyExactGPU module (optional dependency)
# ---------------------------------------------------------------------------


def _resolve_dtype(dtype: Any) -> Any:
    if isinstance(dtype, torch.dtype):
        return dtype
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    key = str(dtype).lower()
    if key not in mapping:
        raise ValueError(f"unsupported dtype {dtype!r}; expected one of {sorted(mapping)}")
    return mapping[key]


if _TORCH_AVAILABLE:

    class _MaxoutLayerNormBlock(nn.Module):
        """Thinc ``expand_window >> maxout >> layernorm`` residual block as ``Conv1d``."""

        def __init__(
            self,
            width: int,
            maxout_pieces: int,
            window_size: int,
            eps: float = DEFAULT_LAYERNORM_EPS,
        ) -> None:
            super().__init__()
            self.width = width
            self.maxout_pieces = maxout_pieces
            self.kernel_size = 2 * window_size + 1
            self.conv = nn.Conv1d(
                width,
                width * maxout_pieces,
                kernel_size=self.kernel_size,
                padding=window_size,
                bias=True,
            )
            self.ln = nn.LayerNorm(width, eps=eps)

        def forward(self, h: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
            # h: (B, T, W)
            x = h.transpose(1, 2)  # (B, W, T)
            if mask is not None:
                x = x * mask.unsqueeze(1)
            y = self.conv(x).transpose(1, 2)  # (B, T, W * P)
            y = y.view(y.shape[0], y.shape[1], self.width, self.maxout_pieces).amax(dim=-1)
            y = self.ln(y)
            out = h + y
            if mask is not None:
                out = out * mask.unsqueeze(-1)
            return out

    class FastSpacyExactGPU(nn.Module):
        """Exact PyTorch ``bf16``/``fp32`` GPU port of spaCy ``_sm`` HashEmbedCNN pipelines."""

        def __init__(
            self,
            weights: SpacySmWeights,
            *,
            device: str | torch.device | None = None,
            dtype: str | torch.dtype | None = None,
            head_dtype: str | torch.dtype | None = None,
        ) -> None:
            super().__init__()
            self.weights_meta = weights
            self.width = weights.width
            self.maxout_pieces = weights.maxout_pieces
            self.window_size = weights.window_size
            self.seq_pad = weights.seq_pad
            self.hash_columns = weights.hash_columns
            self.hash_seeds = weights.hash_seeds
            self.table_rows = weights.table_rows
            self.n_cols = len(weights.table_rows)

            if device is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"
            dev = torch.device(device)
            if dtype is None:
                backbone_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
            else:
                backbone_dtype = _resolve_dtype(dtype)
            resolved_head_dtype = (
                backbone_dtype if head_dtype is None else _resolve_dtype(head_dtype)
            )
            self.backbone_dtype = backbone_dtype
            self.head_dtype = resolved_head_dtype

            if len(weights.embed_tables) != self.n_cols:
                raise ValueError(
                    f"embed_tables length ({len(weights.embed_tables)}) must match "
                    f"table_rows ({self.n_cols})"
                )
            for col, (tbl, n_rows) in enumerate(
                zip(weights.embed_tables, weights.table_rows, strict=True)
            ):
                if tbl.shape[0] != n_rows:
                    raise ValueError(
                        f"embed_tables[{col}] rows ({tbl.shape[0]}) != table_rows[{col}] ({n_rows})"
                    )

            # Single concatenated embedding matrix for one-kernel gather.
            offsets: list[int] = []
            running = 0
            for n_rows in weights.table_rows:
                offsets.append(running)
                running += n_rows
            self.register_buffer(
                "table_offsets",
                torch.tensor(offsets, dtype=torch.long).view(1, 1, self.n_cols, 1),
                persistent=False,
            )
            self.embed_table = nn.Parameter(
                torch.from_numpy(np.concatenate(weights.embed_tables, axis=0)).to(backbone_dtype),
                requires_grad=False,
            )

            # MultiHashEmbed projection: (W, P, C*W) -> Linear(C*W, W*P)
            proj_w = weights.embed_proj_w.reshape(
                self.width * self.maxout_pieces, self.n_cols * self.width
            )
            proj_b = weights.embed_proj_b.reshape(self.width * self.maxout_pieces)
            self.embed_proj = nn.Linear(
                self.n_cols * self.width, self.width * self.maxout_pieces, bias=True
            )
            with torch.no_grad():
                self.embed_proj.weight.copy_(torch.from_numpy(proj_w))
                self.embed_proj.bias.copy_(torch.from_numpy(proj_b))
            self.embed_ln = nn.LayerNorm(self.width, eps=DEFAULT_LAYERNORM_EPS)
            with torch.no_grad():
                self.embed_ln.weight.copy_(torch.from_numpy(weights.embed_ln_g))
                self.embed_ln.bias.copy_(torch.from_numpy(weights.embed_ln_b))

            ksize = 2 * self.window_size + 1
            blocks: list[_MaxoutLayerNormBlock] = []
            for cw, cb, lg, lb in weights.conv_layers:
                blk = _MaxoutLayerNormBlock(
                    self.width, self.maxout_pieces, self.window_size, eps=DEFAULT_LAYERNORM_EPS
                )
                # Thinc W: (W, P, ksize * W) ordered [t-1, t, t+1] -> Conv1d: (W*P, W, ksize)
                w_conv = (
                    cw.reshape(self.width * self.maxout_pieces, ksize, self.width)
                    .transpose(0, 2, 1)
                    .copy()
                )
                b_conv = cb.reshape(self.width * self.maxout_pieces)
                with torch.no_grad():
                    blk.conv.weight.copy_(torch.from_numpy(w_conv))
                    blk.conv.bias.copy_(torch.from_numpy(b_conv))
                    blk.ln.weight.copy_(torch.from_numpy(lg))
                    blk.ln.bias.copy_(torch.from_numpy(lb))
                blocks.append(blk)
            self.blocks = nn.ModuleList(blocks)

            self.embed_proj.to(device=dev, dtype=backbone_dtype)
            self.embed_ln.to(device=dev, dtype=backbone_dtype)
            self.blocks.to(device=dev, dtype=backbone_dtype)
            self.embed_table.data = self.embed_table.data.to(device=dev, dtype=backbone_dtype)
            self.table_offsets = self.table_offsets.to(device=dev)

            self.morph_head: nn.Linear | None = None
            if weights.morph_w is not None and weights.morph_b is not None:
                n_morph = int(weights.morph_w.shape[0])
                if len(weights.morph_pos) != n_morph or len(weights.morph_feats) != n_morph:
                    raise ValueError(
                        f"morph label lengths ({len(weights.morph_pos)}, "
                        f"{len(weights.morph_feats)}) must match head rows ({n_morph})"
                    )
                self.morph_head = nn.Linear(self.width, n_morph, bias=True)
                with torch.no_grad():
                    self.morph_head.weight.copy_(torch.from_numpy(weights.morph_w))
                    self.morph_head.bias.copy_(torch.from_numpy(weights.morph_b))
                self.morph_head.to(device=dev, dtype=resolved_head_dtype)

            self.tag_head: nn.Linear | None = None
            if weights.tag_w is not None and weights.tag_b is not None:
                n_tag = int(weights.tag_w.shape[0])
                if len(weights.tag_labels) != n_tag:
                    raise ValueError(
                        f"tag_labels length ({len(weights.tag_labels)}) must match "
                        f"head rows ({n_tag})"
                    )
                self.tag_head = nn.Linear(self.width, n_tag, bias=True)
                with torch.no_grad():
                    self.tag_head.weight.copy_(torch.from_numpy(weights.tag_w))
                    self.tag_head.bias.copy_(torch.from_numpy(weights.tag_b))
                self.tag_head.to(device=dev, dtype=resolved_head_dtype)

            self.lem_head: nn.Linear | None = None
            if weights.lem_w is not None and weights.lem_b is not None:
                n_lem = int(weights.lem_w.shape[0])
                if len(weights.lem_labels) != n_lem:
                    raise ValueError(
                        f"lem_labels length ({len(weights.lem_labels)}) must match "
                        f"head rows ({n_lem})"
                    )
                self.lem_head = nn.Linear(self.width, n_lem, bias=True)
                with torch.no_grad():
                    self.lem_head.weight.copy_(torch.from_numpy(weights.lem_w))
                    self.lem_head.bias.copy_(torch.from_numpy(weights.lem_b))
                self.lem_head.to(device=dev, dtype=resolved_head_dtype)

            self.eval()
            self.requires_grad_(False)

        @classmethod
        def from_spacy(
            cls,
            nlp_or_name: Any,
            *,
            device: str | torch.device | None = None,
            dtype: str | torch.dtype | None = None,
            head_dtype: str | torch.dtype | None = None,
            include_unshared_tagger: bool = False,
        ) -> FastSpacyExactGPU:
            """Extract weights from a spaCy ``_sm`` pipeline and construct the GPU module."""
            weights = extract_spacy_sm_weights(
                nlp_or_name, include_unshared_tagger=include_unshared_tagger
            )
            return cls(weights, device=device, dtype=dtype, head_dtype=head_dtype)

        def encode(
            self,
            bucket_indices: torch.Tensor,
            mask: torch.Tensor | None = None,
            *,
            indices_are_offset: bool = False,
        ) -> torch.Tensor:
            """Run ``MultiHashEmbed`` + 4x residual ``MaxoutWindowEncoder`` on ``[B, T, C, 4]``."""
            if bucket_indices.ndim != 4 or bucket_indices.shape[2] != self.n_cols:
                raise ValueError(
                    f"expected bucket_indices shape (B, T, {self.n_cols}, 4), "
                    f"got {tuple(bucket_indices.shape)}"
                )
            bsz, seqlen, _, n_hashes = bucket_indices.shape
            if n_hashes != 4:
                raise ValueError(f"expected 4 hashes per feature, got {n_hashes}")
            if seqlen == 0:
                return torch.empty(
                    (bsz, 0, self.width),
                    device=self.embed_table.device,
                    dtype=self.embed_table.dtype,
                )

            idx = bucket_indices.to(dtype=torch.long)
            if not indices_are_offset:
                idx = idx + self.table_offsets

            emb = F.embedding(idx, self.embed_table)  # (B, T, C, 4, W)
            # Sum the 4 hash buckets per attribute and concatenate across attributes.
            emb = emb.sum(dim=3).reshape(bsz, seqlen, self.n_cols * self.width)
            h = self.embed_proj(emb)
            h = h.view(bsz, seqlen, self.width, self.maxout_pieces).amax(dim=-1)
            h = self.embed_ln(h)

            mask_t: torch.Tensor | None = None
            if mask is not None:
                mask_t = mask.to(device=h.device, dtype=h.dtype)
                h = h * mask_t.unsqueeze(-1)

            if self.seq_pad > 0:
                # Match Thinc's ``with_array(..., pad=P)``: pad each sequence with P zero
                # slots on both sides before the residual stack, run all residual blocks
                # unmasked so learned LayerNorm boundary biases propagate identically, then
                # slice the inner tokens back out. Right-side padding slots already hold
                # zeros for padded sequences because ``h`` was masked above.
                h = F.pad(h, (0, 0, self.seq_pad, self.seq_pad))
                for blk in self.blocks:
                    h = blk(h, None)
                h = h[:, self.seq_pad : self.seq_pad + seqlen, :]
                if mask_t is not None:
                    h = h * mask_t.unsqueeze(-1)
            else:
                for blk in self.blocks:
                    h = blk(h, mask_t)
            return h

        def forward(
            self,
            bucket_indices: torch.Tensor,
            mask: torch.Tensor | None = None,
            *,
            indices_are_offset: bool = False,
            return_hidden: bool = False,
        ) -> dict[str, torch.Tensor]:
            """Return head logit tensors for ``morph``, ``tag``, and ``lem`` when present."""
            h = self.encode(bucket_indices, mask, indices_are_offset=indices_are_offset)
            out: dict[str, torch.Tensor] = {}
            if return_hidden:
                out["hidden"] = h
            if self.morph_head is not None:
                m_dt = self.morph_head.weight.dtype
                out["morph"] = self.morph_head(h if h.dtype == m_dt else h.to(m_dt))
            if self.tag_head is not None:
                t_dt = self.tag_head.weight.dtype
                out["tag"] = self.tag_head(h if h.dtype == t_dt else h.to(t_dt))
            if self.lem_head is not None:
                l_dt = self.lem_head.weight.dtype
                out["lem"] = self.lem_head(h if h.dtype == l_dt else h.to(l_dt))
            return out

        @torch.inference_mode()
        def predict_ids(
            self,
            bucket_indices: torch.Tensor,
            mask: torch.Tensor | None = None,
            *,
            indices_are_offset: bool = False,
        ) -> dict[str, torch.Tensor]:
            """Run inference and return ``int32`` argmax class indices (minimal D2H traffic)."""
            h = self.encode(bucket_indices, mask, indices_are_offset=indices_are_offset)
            out: dict[str, torch.Tensor] = {}
            if self.morph_head is not None:
                m_dt = self.morph_head.weight.dtype
                out["morph"] = (
                    self.morph_head(h if h.dtype == m_dt else h.to(m_dt))
                    .argmax(dim=-1)
                    .to(torch.int32)
                )
            if self.tag_head is not None:
                t_dt = self.tag_head.weight.dtype
                out["tag"] = (
                    self.tag_head(h if h.dtype == t_dt else h.to(t_dt))
                    .argmax(dim=-1)
                    .to(torch.int32)
                )
            if self.lem_head is not None:
                l_dt = self.lem_head.weight.dtype
                out["lem"] = (
                    self.lem_head(h if h.dtype == l_dt else h.to(l_dt))
                    .argmax(dim=-1)
                    .to(torch.int32)
                )
            return out

        def _decode_lemma(
            self,
            text: str,
            upos: str,
            morph_str: str,
            lem_cls_id: int | None,
            lemma_override: str | None,
            is_sent_start: bool,
        ) -> str:
            if lemma_override is not None:
                return lemma_override
            meta = self.weights_meta
            if lem_cls_id is not None and meta.edit_trees is not None:
                tree_id = meta.lem_labels[lem_cls_id]
                applied = apply_edit_tree(meta.edit_trees, tree_id, text)
                if applied is not None:
                    return applied
                if (meta.lem_backoff or "").lower() == "lower":
                    return text.lower()
                return text
            if meta.rule_lemma_fn is not None:
                return meta.rule_lemma_fn(text, upos, morph_str, is_sent_start)
            if meta.rule_lemmatizer_tables is not None:
                if meta.lang == "en":
                    return apply_english_rule_lemmatizer(
                        meta.rule_lemmatizer_tables, text, upos, morph_str
                    )
                raise NotImplementedError(
                    f"Rule-based lemmatizer for language {meta.lang!r} is not supported; "
                    "attach rule_lemma_fn or use an EditTreeLemmatizer pipeline."
                )
            return text.lower()

        @torch.inference_mode()
        def annotate_tokens_batch(
            self,
            sentences: Sequence[Sequence[str]],
            *,
            batch_size: int = 1024,
            whitespace_after: Sequence[Sequence[bool]] | None = None,
            precomputed_indices: Sequence[np.ndarray] | None = None,
            sort_by_length: bool = True,
        ) -> list[dict[str, list[str]]]:
            """Annotate tokenized sentences with ``upos``, ``morph``, and ``lemma`` on GPU.

            Args:
                sentences: List of tokenized sentences (sequences of token strings).
                batch_size: Maximum number of sentences per GPU forward pass.
                whitespace_after: Optional per-token trailing-space flags matching each sentence.
                precomputed_indices: Optional per-sentence ``(T, C, 4)`` ``int32`` bucket indices
                    (already computed via ``hash_features_to_indices(..., combined_offsets=True)``
                    or a fast native extractor).
                sort_by_length: Sort sentences by length before batching to minimize padding,
                    then restore original order.
            """
            if batch_size <= 0:
                raise ValueError(f"batch_size must be positive, got {batch_size}")
            n_sents = len(sentences)
            if n_sents == 0:
                return []
            if whitespace_after is not None and len(whitespace_after) != n_sents:
                raise ValueError("whitespace_after length must match sentences length")
            if precomputed_indices is not None and len(precomputed_indices) != n_sents:
                raise ValueError("precomputed_indices length must match sentences length")

            meta = self.weights_meta
            device = self.embed_table.device
            order = list(range(n_sents))
            if sort_by_length:
                order.sort(key=lambda idx: len(sentences[idx]))

            results: list[dict[str, list[str]]] = [{} for _ in range(n_sents)]
            use_combined = precomputed_indices is not None

            for start in range(0, n_sents, batch_size):
                batch_ids = order[start : start + batch_size]
                lengths = [len(sentences[i]) for i in batch_ids]
                max_len = max(lengths)
                if max_len == 0:
                    for i in batch_ids:
                        empty: dict[str, list[str]] = {"upos": [], "morph": [], "lemma": []}
                        if self.tag_head is not None:
                            empty["tag"] = []
                        results[i] = empty
                    continue

                bsz = len(batch_ids)
                idx_buf = np.zeros((bsz, max_len, self.n_cols, 4), dtype=np.int32)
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
                            columns=self.hash_columns,
                        )
                        idx_buf[b, :slen] = hash_features_to_indices(
                            feats,
                            seeds=self.hash_seeds,
                            table_rows=self.table_rows,
                            combined_offsets=False,
                        )

                idx_t = torch.from_numpy(idx_buf).to(device=device, non_blocking=False)
                mask_t = torch.from_numpy(mask_buf).to(device=device, non_blocking=False)
                preds = self.predict_ids(idx_t, mask_t, indices_are_offset=use_combined)

                morph_np = preds["morph"].cpu().numpy() if "morph" in preds else None
                tag_np = preds["tag"].cpu().numpy() if "tag" in preds else None
                lem_np = preds["lem"].cpu().numpy() if "lem" in preds else None

                for b, sidx in enumerate(batch_ids):
                    toks = sentences[sidx]
                    slen = lengths[b]
                    upos_out: list[str] = []
                    morph_out: list[str] = []
                    lemma_out: list[str] = []
                    tag_out: list[str] = []

                    for t in range(slen):
                        text = toks[t]
                        tag_s = meta.tag_labels[int(tag_np[b, t])] if tag_np is not None else ""
                        if tag_np is not None:
                            tag_out.append(tag_s)

                        if morph_np is not None:
                            mid = int(morph_np[b, t])
                            upos_s = meta.morph_pos[mid]
                            morph_s = meta.morph_feats[mid]
                        else:
                            upos_s = ""
                            morph_s = ""

                        upos_s, morph_s, lemma_override = _apply_attr_rules(
                            meta, tag_s, text.lower(), upos_s, morph_s
                        )

                        lem_cls = int(lem_np[b, t]) if lem_np is not None else None
                        lemma_s = self._decode_lemma(
                            text,
                            upos_s,
                            morph_s,
                            lem_cls,
                            lemma_override,
                            is_sent_start=(t == 0),
                        )
                        upos_out.append(upos_s)
                        morph_out.append(morph_s)
                        lemma_out.append(lemma_s)

                    entry: dict[str, list[str]] = {
                        "upos": upos_out,
                        "morph": morph_out,
                        "lemma": lemma_out,
                    }
                    if tag_np is not None:
                        entry["tag"] = tag_out
                    results[sidx] = entry

            return results

else:  # pragma: no cover - exercised in lightweight CI environments

    class FastSpacyExactGPU:  # type: ignore[no-redef]
        """Stub raised when PyTorch is not installed."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError("FastSpacyExactGPU requires PyTorch ('pip install torch').")

        @classmethod
        def from_spacy(cls, *args: Any, **kwargs: Any) -> FastSpacyExactGPU:
            raise ImportError("FastSpacyExactGPU requires PyTorch ('pip install torch').")
