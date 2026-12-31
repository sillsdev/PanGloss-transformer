"""Ordered ``head.q1.q2...`` qualifier parsing and vector encoding.

Implements Gram-Schmidt orthogonalized geometric decay in pure NumPy (no
``torch`` dependency) so both Python pretraining collapse and offline static
English gloss-pack lookup (cross-link ``sillsdev/PanGloss`` ADR 0040) share the
exact same deterministic encoding math:

    u_k = L2(v(q_k) - proj_{span(e_head, u_1..u_{k-1})}(v(q_k)))
    e   = L2(e_head + sum_{k=1..N} w_0 * lambda_decay^(k - 1) * u_k)

At defaults ``w_0 = 0.5`` and ``lambda_decay = 0.5``, the head outweighs all
qualifiers combined and each qualifier outweighs all following qualifiers for
any chain length ``N``.

Also provides an optional polarity/privative FiLM modulation helper for
non-commutative modifier ablations:

    (1 + 2 * tanh(U_gamma @ v(q))) * e_head + U_beta @ v(q)
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

import numpy as np

from pangloss_transformer.schema import has_guid

DEFAULT_W0 = 0.5
DEFAULT_LAMBDA_DECAY = 0.5
DEFAULT_EPS = 1e-6

_WS_RE = re.compile(r"\s+")


def _collapse_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def parse_qualified_gloss(gloss: str | None) -> tuple[str, tuple[str, ...]]:
    """Parse ``head.q1.q2...`` into ``(head, (q1, q2, ...))``.

    Preserves multi-word heads and qualifiers, strips surrounding whitespace,
    ignores leading/trailing/repeated dots, and rejects raw UUID/GUID strings.
    Returns ``("", ())`` for empty, dot-only, or GUID-bearing inputs.
    """
    if not isinstance(gloss, str) or not gloss:
        return ("", ())
    if has_guid(gloss):
        return ("", ())

    parts = [p for p in (_collapse_ws(raw) for raw in gloss.split(".")) if p]
    if not parts:
        return ("", ())
    return (parts[0], tuple(parts[1:]))


def _l2_normalize(vec: np.ndarray, eps: float = DEFAULT_EPS) -> tuple[np.ndarray, float]:
    """Return ``(unit_vector, norm)`` in ``float64``, or zeros when degenerate."""
    if not np.all(np.isfinite(vec)):
        return np.zeros_like(vec, dtype=np.float64), 0.0
    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm <= eps:
        return np.zeros_like(vec, dtype=np.float64), 0.0
    return vec / norm, norm


def _validate_decay_params(w_0: float, lambda_decay: float, eps: float) -> None:
    if not math.isfinite(w_0) or w_0 < 0.0:
        raise ValueError(f"w_0 must be finite and >= 0, got {w_0!r}")
    if not math.isfinite(lambda_decay) or lambda_decay < 0.0:
        raise ValueError(f"lambda_decay must be finite and >= 0, got {lambda_decay!r}")
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps!r}")


@runtime_checkable
class GlossVectorLookup(Protocol):
    """Minimal vector-lookup protocol for static gloss packs or LaBSE caches."""

    @property
    def dim(self) -> int: ...

    def get(self, term: str) -> np.ndarray | None: ...


class StaticGlossTable:
    """Compact contiguous lookup table backed by a ``(V, D)`` float32 matrix."""

    def __init__(
        self,
        vectors: Mapping[str, np.ndarray],
        *,
        normalize: bool = True,
        eps: float = DEFAULT_EPS,
    ) -> None:
        if not vectors:
            raise ValueError("vectors mapping must be non-empty")

        keys: list[str] = []
        rows: list[np.ndarray] = []
        dim: int | None = None

        for raw_key, raw_vec in vectors.items():
            if not isinstance(raw_key, str) or has_guid(raw_key):
                continue
            key = _collapse_ws(raw_key)
            if not key:
                continue
            arr = np.asarray(raw_vec, dtype=np.float64)
            if arr.ndim != 1 or arr.size == 0:
                raise ValueError(f"Expected 1-D non-empty vector for {key!r}, got {arr.shape}")
            if dim is None:
                dim = int(arr.size)
            elif arr.size != dim:
                raise ValueError(f"Inconsistent vector dimension for {key!r}: {arr.size} != {dim}")
            if normalize:
                arr, _ = _l2_normalize(arr, eps=eps)
            keys.append(key)
            rows.append(arr.astype(np.float32, copy=False))

        if not rows or dim is None:
            raise ValueError("vectors mapping contained no valid GUID-free entries")

        self._dim = dim
        self._eps = eps
        self._matrix = np.stack(rows, axis=0)
        self._exact_index: dict[str, int] = {}
        self._lower_index: dict[str, int] = {}
        for idx, key in enumerate(keys):
            self._exact_index[key] = idx
            self._lower_index.setdefault(key.casefold(), idx)

    @property
    def dim(self) -> int:
        return self._dim

    def __len__(self) -> int:
        return len(self._exact_index)

    def _lookup_row(self, term: str) -> np.ndarray | None:
        idx = self._exact_index.get(term)
        if idx is None:
            idx = self._lower_index.get(term.casefold())
        if idx is None:
            return None
        return self._matrix[idx]

    def get(self, term: str) -> np.ndarray | None:
        """Look up a unit vector for ``term`` (case-insensitive, GUID-free).

        If a multi-word phrase has no direct entry, falls back to the L2-normalized
        mean of its known whitespace-delimited words.
        """
        if not isinstance(term, str) or not term or has_guid(term):
            return None
        cleaned = _collapse_ws(term)
        if not cleaned:
            return None

        row = self._lookup_row(cleaned)
        if row is not None:
            return row

        if " " not in cleaned:
            return None

        acc = np.zeros(self._dim, dtype=np.float64)
        found = 0
        for tok in cleaned.split(" "):
            tok_row = self._lookup_row(tok)
            if tok_row is not None:
                acc += tok_row
                found += 1
        if found == 0:
            return None
        unit, norm = _l2_normalize(acc, eps=self._eps)
        if norm == 0.0:
            return None
        return unit.astype(np.float32, copy=False)


def _lookup_vector(
    lookup: GlossVectorLookup | Mapping[str, np.ndarray],
    term: str,
) -> np.ndarray | None:
    if not term or has_guid(term):
        return None
    if isinstance(lookup, Mapping):
        vec = lookup.get(term)
        if vec is None:
            vec = lookup.get(term.casefold())
        return None if vec is None else np.asarray(vec)
    return lookup.get(term)


def _infer_dim(lookup: GlossVectorLookup | Mapping[str, np.ndarray]) -> int:
    if isinstance(lookup, Mapping):
        for val in lookup.values():
            arr = np.asarray(val)
            if arr.ndim == 1 and arr.size > 0:
                return int(arr.size)
        raise ValueError("Cannot infer vector dimension from empty mapping")
    return lookup.dim


def combine_head_and_qualifiers(
    head_vec: np.ndarray | None,
    qualifier_vecs: Sequence[np.ndarray | None],
    *,
    w_0: float = DEFAULT_W0,
    lambda_decay: float = DEFAULT_LAMBDA_DECAY,
    eps: float = DEFAULT_EPS,
    dim: int | None = None,
    dtype: np.dtype[np.floating] | type[np.floating] | None = None,
) -> np.ndarray:
    """Combine a head vector and ordered qualifier vectors via Gram-Schmidt decay.

    Degenerate, non-finite, or collinear qualifier vectors whose orthogonal
    residual norm falls at or below ``eps`` are skipped without producing NaNs.
    """
    _validate_decay_params(w_0, lambda_decay, eps)

    resolved_dim = dim
    inferred_dtype: np.dtype[np.floating] | None = None
    for candidate in (head_vec, *qualifier_vecs):
        if candidate is not None:
            arr = np.asarray(candidate)
            if arr.ndim != 1 or arr.size == 0:
                raise ValueError(f"Expected 1-D non-empty vector, got shape {arr.shape}")
            if resolved_dim is None:
                resolved_dim = int(arr.size)
            elif arr.size != resolved_dim:
                raise ValueError(f"Vector dimension mismatch: {arr.size} != {resolved_dim}")
            if inferred_dtype is None and np.issubdtype(arr.dtype, np.floating):
                inferred_dtype = arr.dtype

    if resolved_dim is None:
        raise ValueError("Cannot determine output dimension when all vectors are None")

    out_dtype = (
        np.dtype(dtype)
        if dtype is not None
        else (inferred_dtype if inferred_dtype is not None else np.dtype(np.float32))
    )

    basis: list[np.ndarray] = []
    combined = np.zeros(resolved_dim, dtype=np.float64)

    if head_vec is not None:
        h_arr = np.asarray(head_vec, dtype=np.float64)
        e_head, h_norm = _l2_normalize(h_arr, eps=eps)
        if h_norm > 0.0:
            basis.append(e_head)
            combined = e_head.copy()

    for idx, q_vec in enumerate(qualifier_vecs, start=1):
        if q_vec is None:
            continue
        q_arr = np.asarray(q_vec, dtype=np.float64)
        if not np.all(np.isfinite(q_arr)):
            continue
        q_norm = float(np.linalg.norm(q_arr))
        if not math.isfinite(q_norm) or q_norm <= eps:
            continue

        # Modified Gram-Schmidt orthogonalization against head and prior qualifiers.
        residual = q_arr / q_norm
        for b in basis:
            residual = residual - float(np.dot(residual, b)) * b

        u_k, r_norm = _l2_normalize(residual, eps=eps)
        if r_norm == 0.0:
            continue

        basis.append(u_k)
        weight = w_0 * (lambda_decay ** (idx - 1))
        combined = combined + weight * u_k

    result, _ = _l2_normalize(combined, eps=eps)
    return result.astype(out_dtype, copy=False)


def encode_qualified_gloss(
    gloss: str,
    lookup: GlossVectorLookup | Mapping[str, np.ndarray],
    *,
    w_0: float = DEFAULT_W0,
    lambda_decay: float = DEFAULT_LAMBDA_DECAY,
    eps: float = DEFAULT_EPS,
) -> np.ndarray:
    """Parse ``gloss`` and encode it using ``lookup`` with Gram-Schmidt decay."""
    _validate_decay_params(w_0, lambda_decay, eps)
    dim = _infer_dim(lookup)
    head, qualifiers = parse_qualified_gloss(gloss)
    if not head:
        return np.zeros(dim, dtype=np.float32)

    head_vec = _lookup_vector(lookup, head)
    qual_vecs = [_lookup_vector(lookup, q) for q in qualifiers]
    return combine_head_and_qualifiers(
        head_vec,
        qual_vecs,
        w_0=w_0,
        lambda_decay=lambda_decay,
        eps=eps,
        dim=dim,
    )


class QualifierCodec:
    """Reusable encoder for qualified glosses over a static vector lookup table."""

    def __init__(
        self,
        lookup: GlossVectorLookup | Mapping[str, np.ndarray],
        *,
        w_0: float = DEFAULT_W0,
        lambda_decay: float = DEFAULT_LAMBDA_DECAY,
        eps: float = DEFAULT_EPS,
    ) -> None:
        _validate_decay_params(w_0, lambda_decay, eps)
        if isinstance(lookup, Mapping):
            self._lookup: GlossVectorLookup = StaticGlossTable(lookup, normalize=True, eps=eps)
        else:
            self._lookup = lookup
        self._dim = self._lookup.dim
        self._w_0 = float(w_0)
        self._lambda_decay = float(lambda_decay)
        self._eps = float(eps)

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def w_0(self) -> float:
        return self._w_0

    @property
    def lambda_decay(self) -> float:
        return self._lambda_decay

    def encode_parsed(self, head: str, qualifiers: Sequence[str] = ()) -> np.ndarray:
        """Encode an already-parsed ``(head, qualifiers)`` pair."""
        if not head or has_guid(head):
            return np.zeros(self._dim, dtype=np.float32)
        head_vec = self._lookup.get(head)
        qual_vecs = [self._lookup.get(q) for q in qualifiers]
        return combine_head_and_qualifiers(
            head_vec,
            qual_vecs,
            w_0=self._w_0,
            lambda_decay=self._lambda_decay,
            eps=self._eps,
            dim=self._dim,
            dtype=np.float32,
        )

    def encode(self, gloss: str) -> np.ndarray:
        """Parse and encode a single ``head.q1.q2...`` gloss string."""
        head, qualifiers = parse_qualified_gloss(gloss)
        return self.encode_parsed(head, qualifiers)

    def encode_batch(self, glosses: Sequence[str]) -> np.ndarray:
        """Encode a sequence of gloss strings into a ``(N, D)`` float32 array."""
        n = len(glosses)
        out = np.zeros((n, self._dim), dtype=np.float32)
        for i, gloss in enumerate(glosses):
            out[i] = self.encode(gloss)
        return out


def film_modulate(
    e_head: np.ndarray,
    v_qual: np.ndarray,
    u_gamma: np.ndarray,
    u_beta: np.ndarray,
    *,
    normalize: bool = False,
    eps: float = DEFAULT_EPS,
) -> np.ndarray:
    """Apply polarity/privative FiLM modulation to a head vector.

    Computes::

        (1 + 2 * tanh(U_gamma @ v_qual)) * e_head + U_beta @ v_qual

    When ``normalize=True``, L2-normalizes the resulting vector (returning zeros
    if degenerate). Defaults to ``normalize=False`` to match the exact formula.
    """
    h_arr = np.asarray(e_head)
    q_arr = np.asarray(v_qual)
    g_arr = np.asarray(u_gamma)
    b_arr = np.asarray(u_beta)

    if h_arr.ndim != 1 or q_arr.ndim != 1:
        raise ValueError(
            f"e_head and v_qual must be 1-D, got {h_arr.shape} and {q_arr.shape}"
        )
    d_head = h_arr.size
    d_qual = q_arr.size
    if g_arr.shape != (d_head, d_qual):
        raise ValueError(f"u_gamma must have shape {(d_head, d_qual)}, got {g_arr.shape}")
    if b_arr.shape != (d_head, d_qual):
        raise ValueError(f"u_beta must have shape {(d_head, d_qual)}, got {b_arr.shape}")

    out_dtype = np.result_type(h_arr, q_arr, g_arr, b_arr, np.float32)
    h64 = h_arr.astype(np.float64, copy=False)
    q64 = q_arr.astype(np.float64, copy=False)
    g64 = g_arr.astype(np.float64, copy=False)
    b64 = b_arr.astype(np.float64, copy=False)

    gamma = 1.0 + 2.0 * np.tanh(g64 @ q64)
    beta = b64 @ q64
    modulated = gamma * h64 + beta
    if normalize:
        modulated, _ = _l2_normalize(modulated, eps=eps)
    return modulated.astype(out_dtype, copy=False)


__all__ = [
    "DEFAULT_EPS",
    "DEFAULT_LAMBDA_DECAY",
    "DEFAULT_W0",
    "GlossVectorLookup",
    "QualifierCodec",
    "StaticGlossTable",
    "combine_head_and_qualifiers",
    "encode_qualified_gloss",
    "film_modulate",
    "parse_qualified_gloss",
]
