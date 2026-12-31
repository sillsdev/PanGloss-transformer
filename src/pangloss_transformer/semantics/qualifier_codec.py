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
        self._matrix.setflags(write=False)
        self._exact_index: dict[str, int] = {}
        self._lower_index: dict[str, int] = {}
        for idx, key in enumerate(keys):
            self._exact_index[key] = idx
            self._lower_index[key.casefold()] = idx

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
        out = unit.astype(np.float32, copy=False)
        out.setflags(write=False)
        return out


def _combine_unchecked(
    head_vec: np.ndarray | None,
    qualifier_vecs: Sequence[np.ndarray | None],
    *,
    w_0: float,
    lambda_decay: float,
    eps: float,
    dim: int,
    out_dtype: np.dtype[np.floating],
) -> np.ndarray:
    """Fast internal Gram-Schmidt geometric-decay combiner (assumes validated params).

    Returns a zero vector (ungrounded) whenever ``head_vec`` is missing, zero,
    or non-finite rather than silently promoting a qualifier to act as the head.
    Computes dot products and orthogonalization in ``float64`` (both faster and
    more accurate than ``float32`` on CPU for collinear cancellation) and casts
    once to ``out_dtype`` on return.
    """
    if head_vec is None:
        return np.zeros(dim, dtype=out_dtype)

    h64 = np.asarray(head_vec, dtype=np.float64)
    eps2 = eps * eps
    hn2 = float(np.dot(h64, h64))
    if not math.isfinite(hn2) or hn2 <= eps2:
        return np.zeros(dim, dtype=out_dtype)

    e_head = h64 * (1.0 / math.sqrt(hn2))
    basis: list[np.ndarray] = [e_head]
    combined = e_head.copy()
    weight = w_0

    for q_vec in qualifier_vecs:
        if q_vec is not None:
            q64 = np.asarray(q_vec, dtype=np.float64)
            qn2 = float(np.dot(q64, q64))
            if math.isfinite(qn2) and qn2 > eps2:
                # Modified Gram-Schmidt orthogonalization against head and prior qualifiers.
                residual = q64 * (1.0 / math.sqrt(qn2))
                for b in basis:
                    residual = residual - float(np.dot(residual, b)) * b
                rn2 = float(np.dot(residual, residual))
                if math.isfinite(rn2) and rn2 > eps2:
                    u_k = residual * (1.0 / math.sqrt(rn2))
                    basis.append(u_k)
                    combined += weight * u_k
        weight *= lambda_decay

    cn2 = float(np.dot(combined, combined))
    if not math.isfinite(cn2) or cn2 <= eps2:
        return np.zeros(dim, dtype=out_dtype)
    combined *= 1.0 / math.sqrt(cn2)
    return combined.astype(out_dtype, copy=False)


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

    Returns a zero vector (ungrounded) when ``head_vec`` is missing, zero, or
    non-finite so a qualifier is never silently promoted to act as the head.
    Degenerate, non-finite, or collinear qualifier vectors whose orthogonal
    residual norm falls at or below ``eps`` are skipped without producing NaNs
    while preserving positional decay indices for subsequent qualifiers.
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

    return _combine_unchecked(
        head_vec,
        qualifier_vecs,
        w_0=float(w_0),
        lambda_decay=float(lambda_decay),
        eps=float(eps),
        dim=resolved_dim,
        out_dtype=out_dtype,
    )


def encode_qualified_gloss(
    gloss: str,
    lookup: GlossVectorLookup | Mapping[str, np.ndarray],
    *,
    w_0: float = DEFAULT_W0,
    lambda_decay: float = DEFAULT_LAMBDA_DECAY,
    eps: float = DEFAULT_EPS,
) -> np.ndarray:
    """Parse ``gloss`` and encode it as ``float32`` using ``lookup``."""
    _validate_decay_params(w_0, lambda_decay, eps)
    resolved_lookup: GlossVectorLookup = (
        StaticGlossTable(lookup, normalize=True, eps=eps)
        if isinstance(lookup, Mapping)
        else lookup
    )
    dim = resolved_lookup.dim
    head, qualifiers = parse_qualified_gloss(gloss)
    if not head:
        return np.zeros(dim, dtype=np.float32)

    head_vec = resolved_lookup.get(head)
    if head_vec is None:
        return np.zeros(dim, dtype=np.float32)
    qual_vecs = [resolved_lookup.get(q) for q in qualifiers]
    return combine_head_and_qualifiers(
        head_vec,
        qual_vecs,
        w_0=w_0,
        lambda_decay=lambda_decay,
        eps=eps,
        dim=dim,
        dtype=np.float32,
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
        self._out_dtype = np.dtype(np.float32)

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
            return np.zeros(self._dim, dtype=self._out_dtype)
        head_vec = self._lookup.get(head)
        if head_vec is None:
            return np.zeros(self._dim, dtype=self._out_dtype)
        if not qualifiers:
            return _combine_unchecked(
                head_vec,
                (),
                w_0=self._w_0,
                lambda_decay=self._lambda_decay,
                eps=self._eps,
                dim=self._dim,
                out_dtype=self._out_dtype,
            )
        qual_vecs = [self._lookup.get(q) for q in qualifiers]
        return _combine_unchecked(
            head_vec,
            qual_vecs,
            w_0=self._w_0,
            lambda_decay=self._lambda_decay,
            eps=self._eps,
            dim=self._dim,
            out_dtype=self._out_dtype,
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
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps!r}")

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

    for name, arr in (
        ("e_head", h_arr),
        ("v_qual", q_arr),
        ("u_gamma", g_arr),
        ("u_beta", b_arr),
    ):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must contain only finite values")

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
