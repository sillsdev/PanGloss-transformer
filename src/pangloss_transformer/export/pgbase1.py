"""Frozen ``PGBASE1`` v1 binary wire format exporter, parser, and validator.

Bundles everything pure-Rust ``pg-train`` needs to collapse and fine-tune a
universal masked-morpheme transformer locally without Python, PyTorch, or LaBSE:
  - Fixed little-endian header (92 bytes): magic ``b"PGBASE1\\x00"``,
    ``version = 1`` (``u32``), ``flags`` (``u32`` including ``FLAG_QK_NORM``),
    32-byte ``schema_digest`` (raw SHA-256 of ``SCHEMA_DIGEST``), dimensions
    (``d_model``, ``n_layers``, ``n_heads``, ``d_ff``, ``n_upos``, ``n_ufeat``,
    ``n_uslot``, ``n_uord``, ``sem_dim``), ``dtype`` (``0 = fp32``, ``1 = fp16``),
    and ``n_tensors`` (``u32``).
  - Canonical UTF-8 JSON metadata chunk (``meta_len: u32`` + payload):
    ``schema_version``, ``schema_digest``, ``rope_base``, ``norm_eps``,
    ``ufeat_counts``, ``uslot_counts``, ``uord_counts``, and the
    ``leipzig-uv2-v1`` affix mapping table.
  - Universal tensor table (stripped of ``delta_root`` and LaBSE-only
    ``W_sem_64``), using the same tightly packed per-tensor record layout as
    ``PGMLM1`` v1 (``name_len: u16``, ``name``, ``dtype: u8``, ``ndim: u8``,
    ``rows: u32``, ``cols: u32``, raw little-endian payload). 1D tensors
    (norms, biases, ``emb.mask``) are always stored as ``F32`` to preserve
    numerical precision even when 2D matrices use ``F16``.
  - Trailing 32-byte SHA-256 integrity digest over all preceding bytes.

This module is strictly torch-free at import time. PyTorch is imported lazily
only when reading a ``.pt`` checkpoint or running
:func:`generate_pgbase1_parity_fixture`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..schema.leipzig_uv2 import (
    _FUSION_TOKEN_MAP,
    _MUTEX_AXES,
    _ROLE_CLITIC_TAGS,
    _ROLE_NC_PREFIXES,
    _ROLE_OBJ_TAGS,
    _ROLE_SUBJ_TAGS,
    LEIPZIG_ATOMS_V1,
    LEIPZIG_BRIDGE_VERSION,
)
from ..schema.pangloss_u_v2 import (
    SCHEMA_DIGEST,
    SCHEMA_VERSION,
    UFEAT_V2,
    UFEAT_V2_DIM,
    UORD_11,
    UORD_VOCAB_SIZE,
    UPOS_VOCAB,
    UPOS_VOCAB_SIZE,
    USLOT_12,
    USLOT_VOCAB_SIZE,
    validate_schema_identity,
)
from .base_bundle import (
    ALLOWED_BUNDLE_DTYPES,
    _is_delta_root_key,
    _load_ckpt_or_state,
    _normalize_config,
    _normalize_counts,
    load_base_bundle,
)
from .pgmlm1 import (
    DEFAULT_NORM_EPS,
    FLAG_QK_NORM,
    MAX_FF_DIM,
    MAX_LAYERS,
    MAX_MODEL_DIM,
    MAX_POS,
    MAX_TENSORS,
    MAX_WEIGHT_BYTES,
    _ByteReader,
    decode_hex_32,
)

PGBASE1_MAGIC = b"PGBASE1\x00"
PGBASE1_VERSION = 1

PGBASE1_DTYPE_F32 = 0
PGBASE1_DTYPE_F16 = 1

PGBASE1_KNOWN_FLAGS = FLAG_QK_NORM
PGBASE1_DEFAULT_SEM_DIM = 64

MAX_UPOS = MAX_POS
MAX_UFEAT = 4096
MAX_USLOT = 4096
MAX_UORD = 256
MAX_SEM_DIM = 4096
MAX_META_BYTES = 16 * 1024 * 1024

_HEADER_FMT = "<8sII32s11I"
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)
_TRAILER_SHA256_LEN = 32

_DTYPE_NAME_TO_CODE = {"fp32": PGBASE1_DTYPE_F32, "fp16": PGBASE1_DTYPE_F16}
_DTYPE_CODE_TO_NAME = {v: k for k, v in _DTYPE_NAME_TO_CODE.items()}

SCHEMA_DIGEST_BYTES: bytes = decode_hex_32(SCHEMA_DIGEST) or b""
if len(SCHEMA_DIGEST_BYTES) != 32:
    raise RuntimeError(f"SCHEMA_DIGEST is not a valid SHA-256 hex digest: {SCHEMA_DIGEST!r}")


@dataclass(frozen=True)
class PGBASE1Config:
    """Validated ``PGBASE1`` v1 header configuration."""

    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int
    n_upos: int = UPOS_VOCAB_SIZE
    n_ufeat: int = UFEAT_V2_DIM
    n_uslot: int = USLOT_VOCAB_SIZE
    n_uord: int = UORD_VOCAB_SIZE
    sem_dim: int = PGBASE1_DEFAULT_SEM_DIM
    dtype: str = "fp16"
    qk_norm: bool = False
    rope_base: float = 10000.0
    norm_eps: float = DEFAULT_NORM_EPS

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads if self.n_heads else 0

    @property
    def flags(self) -> int:
        return FLAG_QK_NORM if self.qk_norm else 0

    @property
    def dtype_code(self) -> int:
        if self.dtype not in _DTYPE_NAME_TO_CODE:
            raise ValueError(
                f"unsupported PGBASE1 dtype {self.dtype!r}; expected one of {ALLOWED_BUNDLE_DTYPES}"
            )
        return _DTYPE_NAME_TO_CODE[self.dtype]

    def validate(self) -> None:
        if not (1 <= self.d_model <= MAX_MODEL_DIM):
            raise ValueError(f"d_model={self.d_model} out of range 1..={MAX_MODEL_DIM}")
        if self.n_heads <= 0 or self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} not divisible by n_heads={self.n_heads}")
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim={self.head_dim} must be even for RoPE")
        if not (1 <= self.n_layers <= MAX_LAYERS):
            raise ValueError(f"n_layers={self.n_layers} out of range 1..={MAX_LAYERS}")
        if not (1 <= self.d_ff <= MAX_FF_DIM):
            raise ValueError(f"d_ff={self.d_ff} out of range 1..={MAX_FF_DIM}")
        if not (1 <= self.n_upos <= MAX_UPOS):
            raise ValueError(f"n_upos={self.n_upos} out of range 1..={MAX_UPOS}")
        if not (1 <= self.n_ufeat <= MAX_UFEAT):
            raise ValueError(f"n_ufeat={self.n_ufeat} out of range 1..={MAX_UFEAT}")
        if not (1 <= self.n_uslot <= MAX_USLOT):
            raise ValueError(f"n_uslot={self.n_uslot} out of range 1..={MAX_USLOT}")
        if not (1 <= self.n_uord <= MAX_UORD):
            raise ValueError(f"n_uord={self.n_uord} out of range 1..={MAX_UORD}")
        if not (1 <= self.sem_dim <= MAX_SEM_DIM):
            raise ValueError(f"sem_dim={self.sem_dim} out of range 1..={MAX_SEM_DIM}")
        if self.dtype not in _DTYPE_NAME_TO_CODE:
            raise ValueError(
                f"unsupported PGBASE1 dtype {self.dtype!r}; expected one of {ALLOWED_BUNDLE_DTYPES}"
            )
        if not math.isfinite(self.rope_base) or self.rope_base < 1.0:
            raise ValueError(f"rope_base={self.rope_base} must be finite and >= 1.0")
        if not math.isfinite(self.norm_eps) or self.norm_eps <= 0.0:
            raise ValueError(f"norm_eps={self.norm_eps} must be finite and > 0")


@dataclass(frozen=True)
class PGBASE1TensorRecord:
    """Decoded ``PGBASE1`` tensor record."""

    name: str
    dtype: int
    ndim: int
    rows: int
    cols: int
    data: np.ndarray

    def to_f32(self) -> np.ndarray:
        """Return a float32 copy of the tensor payload."""
        return self.data.astype(np.float32, copy=True)


@dataclass(frozen=True)
class PGBASE1Archive:
    """Parsed ``PGBASE1`` v1 archive."""

    version: int
    flags: int
    schema_digest: bytes
    config: PGBASE1Config
    metadata: dict[str, Any]
    tensors: dict[str, PGBASE1TensorRecord]

    def total_weight_bytes(self) -> int:
        total = 0
        for rec in self.tensors.values():
            elem_bytes = 4 if rec.dtype == PGBASE1_DTYPE_F32 else 2
            total += rec.rows * rec.cols * elem_bytes
        return total


def build_leipzig_uv2_table() -> dict[str, Any]:
    """Return the deterministic, GUID-free ``leipzig-uv2-v1`` table for ``PGBASE1`` metadata."""
    return {
        "version": LEIPZIG_BRIDGE_VERSION,
        "upos_vocab": list(UPOS_VOCAB),
        "ufeat_vocab": list(UFEAT_V2),
        "uslot_vocab": list(USLOT_12),
        "uord_vocab": list(UORD_11),
        "atoms": {k: list(v) for k, v in sorted(LEIPZIG_ATOMS_V1.items())},
        "mutex_axes": [sorted(ax) for ax in _MUTEX_AXES],
        "role_subj_tags": sorted(_ROLE_SUBJ_TAGS),
        "role_obj_tags": sorted(_ROLE_OBJ_TAGS),
        "role_nc_prefixes": sorted(_ROLE_NC_PREFIXES),
        "role_clitic_tags": sorted(_ROLE_CLITIC_TAGS),
        "fusion_token_map": {k: list(v) for k, v in sorted(_FUSION_TOKEN_MAP.items())},
    }


def _to_f32_array(tensor: Any, name: str) -> np.ndarray:
    if isinstance(tensor, np.ndarray):
        arr = tensor.astype(np.float32, copy=True)
    elif hasattr(tensor, "detach") and hasattr(tensor, "cpu"):
        t = tensor.detach().cpu()
        if hasattr(t, "float"):
            t = t.float()
        arr = np.asarray(t.numpy(), dtype=np.float32).copy()
    else:
        raise TypeError(
            f"tensor {name!r}: expected torch.Tensor or np.ndarray, got {type(tensor)}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"tensor {name!r} contains non-finite values (NaN/Inf)")
    return arr


def _cast_fp16_checked(arr: np.ndarray, name: str) -> np.ndarray:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"tensor {name!r} contains non-finite values (NaN/Inf)")
    with np.errstate(over="ignore"):
        out = arr.astype("<f2", copy=True)
    if not np.all(np.isfinite(out)):
        raise ValueError(
            f"tensor {name!r}: fp16 cast overflowed finite float values to inf (|x| > 65504)"
        )
    return out


def _infer_qk_norm(state_dict: Mapping[str, Any], cfg: Mapping[str, Any]) -> bool:
    if "qk_norm" in cfg:
        return bool(cfg["qk_norm"])
    return (
        "blocks.0.self_attn.q_norm.weight" in state_dict
        or "layer.0.q_norm" in state_dict
    )


def _extract_from_pgbase1_named(
    sd: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    n_layers = int(cfg["n_layers"])
    qk_norm = _infer_qk_norm(sd, cfg)
    out: dict[str, np.ndarray] = {}
    for raw_k, v in sd.items():
        k = str(raw_k)
        if _is_delta_root_key(k) or k == "emb.w_sem_64" or k.startswith("W_sem_64"):
            continue
        if not qk_norm and (k.endswith(".q_norm") or k.endswith(".k_norm")):
            continue
        out[k] = _to_f32_array(v, k)
    for layer_idx in range(n_layers):
        p = f"layer.{layer_idx}"
        gu_key = f"{p}.w_gate_up"
        w1_key, w3_key = f"{p}.w1", f"{p}.w3"
        if gu_key not in out and w1_key in out and w3_key in out:
            out[gu_key] = np.concatenate([out.pop(w1_key), out.pop(w3_key)], axis=0)
    return out


def extract_pgbase1_tensors(
    state_dict: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Map a ``UniversalMorphEnhancer`` or ``PGBASE1``-named state dict to wire tensors.

    Strips ``delta_root`` parameters and LaBSE-only ``W_sem_64`` weights.
    """
    if "emb.upos" in state_dict and "E_upos.weight" not in state_dict:
        return _extract_from_pgbase1_named(state_dict, cfg)

    if "E_upos.weight" not in state_dict:
        raise ValueError(
            "unrecognized universal checkpoint state_dict: expected 'E_upos.weight' "
            "(UniversalMorphEnhancer) or 'emb.upos'"
        )

    def req(key: str) -> np.ndarray:
        if key not in state_dict:
            raise KeyError(f"missing required universal checkpoint tensor: {key!r}")
        return _to_f32_array(state_dict[key], key)

    n_layers = int(cfg["n_layers"])
    qk_norm = _infer_qk_norm(state_dict, cfg)

    tensors: dict[str, np.ndarray] = {
        "emb.w_sem_out": req("W_sem_out.weight"),
        "emb.upos": req("E_upos.weight"),
        "emb.root_upos": req("E_root_upos.weight"),
        "emb.ufeat": req("E_ufeat.weight"),
        "emb.uslot": req("E_uslot.weight"),
        "emb.uord": req("E_uord.weight"),
        "emb.mask": req("E_mask"),
        "emb.norm": req("emb_norm.weight"),
    }

    for layer_idx in range(n_layers):
        pin = f"blocks.{layer_idx}"
        pout = f"layer.{layer_idx}"
        tensors[f"{pout}.norm1"] = req(f"{pin}.norm1.weight")
        tensors[f"{pout}.qkv"] = req(f"{pin}.self_attn.qkv.weight")
        if qk_norm:
            tensors[f"{pout}.q_norm"] = req(f"{pin}.self_attn.q_norm.weight")
            tensors[f"{pout}.k_norm"] = req(f"{pin}.self_attn.k_norm.weight")
        tensors[f"{pout}.o_proj"] = req(f"{pin}.self_attn.out.weight")
        tensors[f"{pout}.norm2"] = req(f"{pin}.norm2.weight")
        w1 = req(f"{pin}.ffn.w1.weight")
        w3 = req(f"{pin}.ffn.w3.weight")
        tensors[f"{pout}.w_gate_up"] = np.concatenate([w1, w3], axis=0)
        tensors[f"{pout}.w_down"] = req(f"{pin}.ffn.w2.weight")

    tensors["final_norm"] = req("final_norm.weight")
    tensors["head.root_proj_w"] = req("root_proj.weight")
    tensors["head.upos_w"] = req("upos_head.weight")
    tensors["head.upos_b"] = req("upos_head.bias")
    tensors["head.ufeat_w"] = req("ufeat_head.weight")
    tensors["head.ufeat_b"] = req("ufeat_head.bias")
    return tensors


def build_pgbase1_config(
    cfg: Mapping[str, Any],
    tensors: Mapping[str, np.ndarray],
    *,
    dtype: str = "fp16",
    norm_eps: float = DEFAULT_NORM_EPS,
) -> PGBASE1Config:
    """Derive a validated :class:`PGBASE1Config` from model config and extracted tensors."""
    if "emb.w_sem_out" not in tensors:
        raise ValueError("missing required tensor 'emb.w_sem_out' to infer sem_dim")
    w_sem = tensors["emb.w_sem_out"]
    if w_sem.ndim != 2:
        raise ValueError(f"emb.w_sem_out must be 2D, got shape {w_sem.shape}")

    d_model = int(cfg.get("d_model", w_sem.shape[0]))
    sem_dim = int(w_sem.shape[1])
    n_upos = int(tensors["emb.upos"].shape[0])
    n_ufeat = int(tensors["emb.ufeat"].shape[0])
    n_uslot = int(tensors["emb.uslot"].shape[0])
    n_uord = int(tensors["emb.uord"].shape[0])
    qk_norm = _infer_qk_norm(tensors, cfg)

    config = PGBASE1Config(
        d_model=d_model,
        n_layers=int(cfg["n_layers"]),
        n_heads=int(cfg["n_heads"]),
        d_ff=int(cfg["d_ff"]),
        n_upos=n_upos,
        n_ufeat=n_ufeat,
        n_uslot=n_uslot,
        n_uord=n_uord,
        sem_dim=sem_dim,
        dtype=dtype,
        qk_norm=qk_norm,
        rope_base=float(np.float32(cfg.get("rope_base", 10000.0))),
        norm_eps=float(np.float32(cfg.get("norm_eps", norm_eps))),
    )
    config.validate()
    return config


def _check_shape(
    tensors: Mapping[str, PGBASE1TensorRecord],
    name: str,
    rows: int,
    cols: int,
) -> None:
    if name not in tensors:
        raise ValueError(f"missing required PGBASE1 tensor: {name}")
    rec = tensors[name]
    if rec.rows != rows or rec.cols != cols:
        raise ValueError(
            f"PGBASE1 tensor {name}: expected shape ({rows}, {cols}), "
            f"got ({rec.rows}, {rec.cols})"
        )


def _validate_pgbase1_tensors(
    config: PGBASE1Config,
    tensors: Mapping[str, PGBASE1TensorRecord],
) -> None:
    for name in tensors:
        if _is_delta_root_key(name):
            raise ValueError(f"PGBASE1 archive must not contain delta_root tensor {name!r}")

    d = config.d_model
    hd = config.head_dim

    _check_shape(tensors, "emb.w_sem_out", d, config.sem_dim)
    _check_shape(tensors, "emb.upos", config.n_upos, d)
    _check_shape(tensors, "emb.root_upos", config.n_upos, d)
    _check_shape(tensors, "emb.ufeat", config.n_ufeat, d)
    _check_shape(tensors, "emb.uslot", config.n_uslot, d)
    _check_shape(tensors, "emb.uord", config.n_uord, d)
    _check_shape(tensors, "emb.mask", d, 1)
    _check_shape(tensors, "emb.norm", d, 1)

    for layer_idx in range(config.n_layers):
        p = f"layer.{layer_idx}"
        _check_shape(tensors, f"{p}.norm1", d, 1)
        _check_shape(tensors, f"{p}.qkv", 3 * d, d)
        if config.qk_norm:
            _check_shape(tensors, f"{p}.q_norm", hd, 1)
            _check_shape(tensors, f"{p}.k_norm", hd, 1)
        else:
            if f"{p}.q_norm" in tensors or f"{p}.k_norm" in tensors:
                raise ValueError(
                    f"PGBASE1 layer {layer_idx} contains q_norm/k_norm without FLAG_QK_NORM"
                )
        _check_shape(tensors, f"{p}.o_proj", d, d)
        _check_shape(tensors, f"{p}.norm2", d, 1)
        _check_shape(tensors, f"{p}.w_gate_up", 2 * config.d_ff, d)
        _check_shape(tensors, f"{p}.w_down", d, config.d_ff)

    _check_shape(tensors, "final_norm", d, 1)
    _check_shape(tensors, "head.root_proj_w", d, d)
    _check_shape(tensors, "head.upos_w", config.n_upos, d)
    _check_shape(tensors, "head.upos_b", config.n_upos, 1)
    _check_shape(tensors, "head.ufeat_w", config.n_ufeat, d)
    _check_shape(tensors, "head.ufeat_b", config.n_ufeat, 1)


def _require_positive_finite_float(
    metadata: Mapping[str, Any],
    key: str,
    *,
    min_value: float = 0.0,
    inclusive: bool = False,
) -> float:
    if key not in metadata:
        raise ValueError(f"PGBASE1 metadata missing required {key!r}")
    val = metadata[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(
            f"PGBASE1 metadata {key!r} must be a finite number, got {type(val).__name__}"
        )
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"PGBASE1 metadata {key!r} must be finite, got {val!r}")
    if inclusive and fval < min_value:
        raise ValueError(f"PGBASE1 metadata {key!r}={fval} must be >= {min_value}")
    if not inclusive and fval <= min_value:
        raise ValueError(f"PGBASE1 metadata {key!r}={fval} must be > {min_value}")
    return fval


def _validate_metadata(metadata: Mapping[str, Any], config: PGBASE1Config) -> None:
    validate_schema_identity(
        metadata.get("schema_version"),
        metadata.get("schema_digest"),
        context="PGBASE1 metadata",
    )
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"PGBASE1 metadata missing required schema_version={SCHEMA_VERSION!r}"
        )
    if metadata.get("schema_digest") != SCHEMA_DIGEST:
        raise ValueError(
            f"PGBASE1 metadata missing required schema_digest={SCHEMA_DIGEST!r}"
        )
    _require_positive_finite_float(metadata, "rope_base", min_value=1.0, inclusive=True)
    _require_positive_finite_float(metadata, "norm_eps", min_value=0.0, inclusive=False)
    _normalize_counts(
        metadata.get("ufeat_counts"),
        expected_len=config.n_ufeat,
        field_name="ufeat_counts",
    )
    _normalize_counts(
        metadata.get("uslot_counts"),
        expected_len=config.n_uslot,
        field_name="uslot_counts",
    )
    _normalize_counts(
        metadata.get("uord_counts"),
        expected_len=config.n_uord,
        field_name="uord_counts",
    )
    leipzig = metadata.get("leipzig_uv2")
    if not isinstance(leipzig, Mapping):
        raise ValueError("PGBASE1 metadata missing 'leipzig_uv2' mapping table")
    if leipzig.get("version") != LEIPZIG_BRIDGE_VERSION:
        raise ValueError(
            f"PGBASE1 metadata leipzig_uv2.version={leipzig.get('version')!r}, "
            f"expected {LEIPZIG_BRIDGE_VERSION!r}"
        )
    if not isinstance(leipzig.get("atoms"), Mapping) or not leipzig["atoms"]:
        raise ValueError("PGBASE1 metadata leipzig_uv2.atoms must be a non-empty mapping")


def serialize_pgbase1(
    config: PGBASE1Config,
    tensors: Mapping[str, np.ndarray],
    *,
    ufeat_counts: Sequence[int] | np.ndarray | Any = None,
    uslot_counts: Sequence[int] | np.ndarray | Any = None,
    uord_counts: Sequence[int] | np.ndarray | Any = None,
    schema_digest: bytes = SCHEMA_DIGEST_BYTES,
) -> bytes:
    """Serialize universal tensors and metadata into the ``PGBASE1`` v1 binary format."""
    config.validate()
    if len(schema_digest) != 32:
        raise ValueError(f"schema_digest must be 32 bytes, got {len(schema_digest)}")
    if len(tensors) > MAX_TENSORS:
        raise ValueError(f"n_tensors={len(tensors)} exceeds {MAX_TENSORS}")

    metadata: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "schema_digest": SCHEMA_DIGEST,
        "rope_base": float(config.rope_base),
        "norm_eps": float(config.norm_eps),
        "ufeat_counts": _normalize_counts(
            ufeat_counts, expected_len=config.n_ufeat, field_name="ufeat_counts"
        ),
        "uslot_counts": _normalize_counts(
            uslot_counts, expected_len=config.n_uslot, field_name="uslot_counts"
        ),
        "uord_counts": _normalize_counts(
            uord_counts, expected_len=config.n_uord, field_name="uord_counts"
        ),
        "leipzig_uv2": build_leipzig_uv2_table(),
    }
    meta_bytes = json.dumps(
        metadata, separators=(",", ":"), sort_keys=True, ensure_ascii=True
    ).encode("utf-8")
    if len(meta_bytes) > MAX_META_BYTES:
        raise ValueError(f"metadata JSON ({len(meta_bytes)} bytes) exceeds {MAX_META_BYTES}")

    use_fp16 = config.dtype == "fp16"

    buf = bytearray()
    buf.extend(
        struct.pack(
            _HEADER_FMT,
            PGBASE1_MAGIC,
            PGBASE1_VERSION,
            config.flags,
            schema_digest,
            config.d_model,
            config.n_layers,
            config.n_heads,
            config.d_ff,
            config.n_upos,
            config.n_ufeat,
            config.n_uslot,
            config.n_uord,
            config.sem_dim,
            config.dtype_code,
            len(tensors),
        )
    )
    buf.extend(struct.pack("<I", len(meta_bytes)))
    buf.extend(meta_bytes)

    total_weight_bytes = 0
    for name in sorted(tensors.keys()):
        if _is_delta_root_key(name):
            raise ValueError(f"refusing to serialize delta_root tensor {name!r} into PGBASE1")
        arr = np.asarray(tensors[name], dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"tensor {name!r} contains non-finite values (NaN/Inf)")
        nb = name.encode("utf-8")
        if len(nb) > 65535:
            raise ValueError(f"tensor name {name!r} exceeds u16 length")
        buf.extend(struct.pack("<H", len(nb)))
        buf.extend(nb)
        if arr.ndim == 1:
            rows = int(arr.shape[0])
            total_weight_bytes += rows * 4
            buf.extend(struct.pack("<BBII", PGBASE1_DTYPE_F32, 1, rows, 1))
            buf.extend(np.ascontiguousarray(arr, dtype="<f4").tobytes())
        elif arr.ndim == 2:
            rows, cols = int(arr.shape[0]), int(arr.shape[1])
            if use_fp16:
                arr16 = _cast_fp16_checked(arr, name)
                total_weight_bytes += rows * cols * 2
                buf.extend(struct.pack("<BBII", PGBASE1_DTYPE_F16, 2, rows, cols))
                buf.extend(np.ascontiguousarray(arr16, dtype="<f2").tobytes())
            else:
                total_weight_bytes += rows * cols * 4
                buf.extend(struct.pack("<BBII", PGBASE1_DTYPE_F32, 2, rows, cols))
                buf.extend(np.ascontiguousarray(arr, dtype="<f4").tobytes())
        else:
            raise ValueError(f"tensor {name!r}: unsupported ndim={arr.ndim} (expected 1 or 2)")
        if total_weight_bytes > MAX_WEIGHT_BYTES:
            raise ValueError(
                f"weight payload {total_weight_bytes} bytes exceeds {MAX_WEIGHT_BYTES}"
            )

    digest = hashlib.sha256(buf).digest()
    buf.extend(digest)
    return bytes(buf)


def parse_pgbase1(source: Path | str | bytes | bytearray | memoryview) -> PGBASE1Archive:
    """Pure-Python parser for the ``PGBASE1`` v1 binary format."""
    raw = Path(source).read_bytes() if isinstance(source, (str, Path)) else bytes(source)
    if len(raw) < _HEADER_SIZE + 4 + _TRAILER_SHA256_LEN:
        raise ValueError(f"truncated PGBASE1 input ({len(raw)} bytes)")

    payload_end = len(raw) - _TRAILER_SHA256_LEN
    expected_sha = raw[payload_end:]
    computed_sha = hashlib.sha256(raw[:payload_end]).digest()
    if computed_sha != expected_sha:
        raise ValueError("PGBASE1 SHA-256 integrity digest mismatch")

    r = _ByteReader(raw[:payload_end])
    hdr = r.unpack(_HEADER_FMT, "header")
    (
        magic,
        version,
        flags,
        schema_digest,
        d_model,
        n_layers,
        n_heads,
        d_ff,
        n_upos,
        n_ufeat,
        n_uslot,
        n_uord,
        sem_dim,
        dtype_code,
        n_tensors,
    ) = hdr

    if magic != PGBASE1_MAGIC:
        raise ValueError(f"invalid PGBASE1 magic header: {magic!r}")
    if version != PGBASE1_VERSION:
        raise ValueError(f"unsupported PGBASE1 version: {version}")
    if flags & ~PGBASE1_KNOWN_FLAGS:
        raise ValueError(f"unknown PGBASE1 flag bits: {flags & ~PGBASE1_KNOWN_FLAGS:#x}")
    if dtype_code not in _DTYPE_CODE_TO_NAME:
        raise ValueError(f"unsupported PGBASE1 header dtype code: {dtype_code}")
    if n_tensors > MAX_TENSORS:
        raise ValueError(f"n_tensors={n_tensors} exceeds {MAX_TENSORS}")

    (meta_len,) = r.unpack("<I", "meta_len")
    if meta_len > MAX_META_BYTES:
        raise ValueError(f"PGBASE1 metadata length {meta_len} exceeds {MAX_META_BYTES}")
    meta_raw = r.take(meta_len, "metadata_json")
    try:
        metadata = json.loads(meta_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid UTF-8 JSON in PGBASE1 metadata chunk: {exc}") from exc
    if not isinstance(metadata, dict):
        raise ValueError("PGBASE1 metadata JSON chunk must be an object")

    rope_base = _require_positive_finite_float(
        metadata, "rope_base", min_value=1.0, inclusive=True
    )
    norm_eps = _require_positive_finite_float(
        metadata, "norm_eps", min_value=0.0, inclusive=False
    )

    config = PGBASE1Config(
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        n_upos=n_upos,
        n_ufeat=n_ufeat,
        n_uslot=n_uslot,
        n_uord=n_uord,
        sem_dim=sem_dim,
        dtype=_DTYPE_CODE_TO_NAME[dtype_code],
        qk_norm=bool(flags & FLAG_QK_NORM),
        rope_base=rope_base,
        norm_eps=norm_eps,
    )
    config.validate()

    tensors: dict[str, PGBASE1TensorRecord] = {}
    total_weight_bytes = 0
    for _ in range(n_tensors):
        (name_len,) = r.unpack("<H", "name_len")
        name_bytes = r.take(name_len, "name")
        try:
            name = name_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("invalid UTF-8 PGBASE1 tensor name") from exc
        if name in tensors:
            raise ValueError(f"duplicate PGBASE1 tensor name: {name}")
        t_dtype, ndim, rows, cols = r.unpack("<BBII", "tensor_header")
        if ndim not in (1, 2):
            raise ValueError(f"invalid tensor ndim: {ndim} for {name}")
        if ndim == 1 and cols != 1:
            raise ValueError(f"{name}: 1D tensor has cols={cols}")
        total = rows * cols
        if t_dtype == PGBASE1_DTYPE_F32:
            payload_bytes = total * 4
        elif t_dtype == PGBASE1_DTYPE_F16:
            if ndim != 2:
                raise ValueError(f"{name}: 1D tensor must be stored as F32 in PGBASE1")
            payload_bytes = total * 2
        else:
            raise ValueError(f"unknown PGBASE1 tensor dtype: {t_dtype} for {name}")
        total_weight_bytes += payload_bytes
        if total_weight_bytes > MAX_WEIGHT_BYTES:
            raise ValueError(
                f"weight payload {total_weight_bytes} bytes exceeds {MAX_WEIGHT_BYTES}"
            )

        raw_t = r.take(payload_bytes, f"tensor_data({name})")
        if t_dtype == PGBASE1_DTYPE_F32:
            arr = np.frombuffer(raw_t, dtype="<f4").astype(np.float32, copy=True)
        else:
            arr = np.frombuffer(raw_t, dtype="<f2").astype(np.float16, copy=True)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"non-finite float in PGBASE1 tensor {name!r}")
        if ndim == 2:
            arr = arr.reshape(rows, cols)
        tensors[name] = PGBASE1TensorRecord(
            name=name, dtype=t_dtype, ndim=ndim, rows=rows, cols=cols, data=arr
        )

    if r.pos != len(r.buf):
        raise ValueError(f"{len(r.buf) - r.pos} unexpected trailing bytes before SHA-256")

    return PGBASE1Archive(
        version=version,
        flags=flags,
        schema_digest=schema_digest,
        config=config,
        metadata=metadata,
        tensors=tensors,
    )


def validate_pgbase1(
    source: Path | str | bytes | bytearray | memoryview,
    *,
    expected_schema_digest: bytes | None = SCHEMA_DIGEST_BYTES,
) -> PGBASE1Archive:
    """Parse and strictly validate a ``PGBASE1`` v1 file or byte buffer."""
    arch = parse_pgbase1(source)
    if expected_schema_digest is not None and arch.schema_digest != expected_schema_digest:
        raise ValueError(
            f"PGBASE1 schema_digest mismatch: expected {expected_schema_digest.hex()}, "
            f"got {arch.schema_digest.hex()}"
        )
    for field_name, got, expected in (
        ("n_upos", arch.config.n_upos, UPOS_VOCAB_SIZE),
        ("n_ufeat", arch.config.n_ufeat, UFEAT_V2_DIM),
        ("n_uslot", arch.config.n_uslot, USLOT_VOCAB_SIZE),
        ("n_uord", arch.config.n_uord, UORD_VOCAB_SIZE),
    ):
        if got != expected:
            raise ValueError(
                f"PGBASE1 {field_name}={got} disagrees with canonical schema size {expected}"
            )
    _validate_metadata(arch.metadata, arch.config)
    _validate_pgbase1_tensors(arch.config, arch.tensors)
    return arch


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def export_pgbase1(
    ckpt_or_bundle: str | Path | Mapping[str, Any],
    out_path: str | Path,
    *,
    dtype: str = "fp16",
    config: Any = None,
    ufeat_counts: Any = None,
    uslot_counts: Any = None,
    uord_counts: Any = None,
    validate: bool = True,
) -> Path:
    """Export a checkpoint, state dict, or canonical base-bundle dir to ``PGBASE1`` v1."""
    if dtype not in ALLOWED_BUNDLE_DTYPES:
        raise ValueError(
            f"unsupported dtype {dtype!r}; expected one of {ALLOWED_BUNDLE_DTYPES}"
        )

    if isinstance(ckpt_or_bundle, (str, Path)) and Path(ckpt_or_bundle).is_dir():
        b_cfg, b_state, b_counts = load_base_bundle(ckpt_or_bundle)
        raw_state: Mapping[str, Any] = b_state
        raw_cfg: Any = config if config is not None else b_cfg
        raw_ufeat = ufeat_counts if ufeat_counts is not None else b_counts.get("ufeat_counts")
        raw_uslot = uslot_counts if uslot_counts is not None else b_counts.get("uslot_counts")
        raw_uord = uord_counts if uord_counts is not None else b_counts.get("uord_counts")
    else:
        raw_state, raw_cfg, raw_ufeat, raw_uslot, raw_uord = _load_ckpt_or_state(
            ckpt_or_bundle,
            config=config,
            ufeat_counts=ufeat_counts,
            uslot_counts=uslot_counts,
            uord_counts=uord_counts,
        )

    cfg_dict = _normalize_config(raw_cfg)
    tensors = extract_pgbase1_tensors(raw_state, cfg_dict)
    pb_cfg = build_pgbase1_config(cfg_dict, tensors, dtype=dtype)
    blob = serialize_pgbase1(
        pb_cfg,
        tensors,
        ufeat_counts=raw_ufeat,
        uslot_counts=raw_uslot,
        uord_counts=raw_uord,
        schema_digest=SCHEMA_DIGEST_BYTES,
    )
    if validate:
        validate_pgbase1(blob)

    dest = Path(out_path)
    _write_atomic(dest, blob)
    return dest


def generate_pgbase1_parity_fixture(
    out_dir: str | Path,
    *,
    qk_norm: bool = True,
    seed: int = 20260401,
    dtype: str = "fp32",
) -> tuple[Path, Path]:
    """Generate a tiny deterministic ``PGBASE1`` parity fixture for pure-Rust tests.

    Builds a seeded ``UniversalMorphEnhancer`` (``d=32, L=1, H=2, d_ff=64,
    sem_dim=64, sem_bottleneck=64``), exports ``tiny_base.pgbase1``, runs a
    deterministic forward pass using only the exported ``PGBASE1`` weights
    (taking 64-d ``sem_vecs`` straight into ``W_sem_out`` with no LaBSE), and
    writes ``parity_expected.json``.
    """
    import torch
    import torch.nn.functional as F

    from ..models.universal_enhancer import UniversalEnhancerConfig, UniversalMorphEnhancer

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    cfg = UniversalEnhancerConfig(
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        sem_dim=PGBASE1_DEFAULT_SEM_DIM,
        sem_bottleneck=PGBASE1_DEFAULT_SEM_DIM,
        delta_dropout=0.0,
        bundle_flatten_p=0.0,
        dropout=0.0,
        max_seq_len=16,
        qk_norm=qk_norm,
        n_roots=0,
    )
    model = UniversalMorphEnhancer(cfg)
    model.eval()

    ufeat_counts = [int(i % 7) * 50 for i in range(UFEAT_V2_DIM)]
    uslot_counts = [int(i + 1) * 10 for i in range(USLOT_VOCAB_SIZE)]
    uord_counts = [int(i + 1) * 8 for i in range(UORD_VOCAB_SIZE)]

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    pgbase_path = out_path / "tiny_base.pgbase1"
    export_pgbase1(
        {
            "schema_version": SCHEMA_VERSION,
            "schema_digest": SCHEMA_DIGEST,
            "cfg": cfg,
            "model_state": model.state_dict(),
            "ufeat_counts": ufeat_counts,
            "uslot_counts": uslot_counts,
            "uord_counts": uord_counts,
        },
        pgbase_path,
        dtype=dtype,
        validate=True,
    )

    # Reload weights directly from the exported archive so parity_expected.json
    # matches the exact stored (e.g. dequantized fp16) PGBASE1 weights.
    exported = validate_pgbase1(pgbase_path)
    with torch.no_grad():
        ex_t = {k: torch.from_numpy(v.to_f32()) for k, v in exported.tensors.items()}
        model.W_sem_out.weight.copy_(ex_t["emb.w_sem_out"])
        model.E_upos.weight.copy_(ex_t["emb.upos"])
        model.E_root_upos.weight.copy_(ex_t["emb.root_upos"])
        model.E_ufeat.weight.copy_(ex_t["emb.ufeat"])
        model.E_uslot.weight.copy_(ex_t["emb.uslot"])
        model.E_uord.weight.copy_(ex_t["emb.uord"])
        model.E_mask.copy_(ex_t["emb.mask"])
        model.emb_norm.weight.copy_(ex_t["emb.norm"])
        for i in range(cfg.n_layers):
            p = f"layer.{i}"
            blk = model.blocks[i]
            blk.norm1.weight.copy_(ex_t[f"{p}.norm1"])
            blk.self_attn.qkv.weight.copy_(ex_t[f"{p}.qkv"])
            if (
                cfg.qk_norm
                and blk.self_attn.q_norm is not None
                and blk.self_attn.k_norm is not None
            ):
                blk.self_attn.q_norm.weight.copy_(ex_t[f"{p}.q_norm"])
                blk.self_attn.k_norm.weight.copy_(ex_t[f"{p}.k_norm"])
            blk.self_attn.out.weight.copy_(ex_t[f"{p}.o_proj"])
            blk.norm2.weight.copy_(ex_t[f"{p}.norm2"])
            w1, w3 = ex_t[f"{p}.w_gate_up"].chunk(2, dim=0)
            blk.ffn.w1.weight.copy_(w1)
            blk.ffn.w3.weight.copy_(w3)
            blk.ffn.w2.weight.copy_(ex_t[f"{p}.w_down"])
        model.final_norm.weight.copy_(ex_t["final_norm"])
        model.root_proj.weight.copy_(ex_t["head.root_proj_w"])
        model.upos_head.weight.copy_(ex_t["head.upos_w"])
        model.upos_head.bias.copy_(ex_t["head.upos_b"])
        model.ufeat_head.weight.copy_(ex_t["head.ufeat_w"])
        model.ufeat_head.bias.copy_(ex_t["head.ufeat_b"])

    # Deterministic inputs: batch=2, seq_len=4, k_aff=2, max_feats=2.
    upos_id = np.array([[2, 11, 19, 3], [2, 11, 0, 0]], dtype=np.int64)
    root_upos_id = np.array([[2, 11, 19, 3], [2, 11, 0, 0]], dtype=np.int64)
    aff_feat_ids = np.array(
        [
            [
                [[-1, -1], [-1, -1]],
                [[0, -1], [2, 12]],
                [[29, 3], [-1, -1]],
                [[-1, -1], [-1, -1]],
            ],
            [
                [[-1, -1], [-1, -1]],
                [[1, -1], [-1, -1]],
                [[-1, -1], [-1, -1]],
                [[-1, -1], [-1, -1]],
            ],
        ],
        dtype=np.int64,
    )
    aff_slot = np.array(
        [
            [[0, 0], [5, 4], [3, 0], [0, 0]],
            [[0, 0], [5, 0], [0, 0], [0, 0]],
        ],
        dtype=np.int64,
    )
    aff_ord = np.array(
        [
            [[0, 0], [5, 6], [1, 0], [0, 0]],
            [[0, 0], [0, 0], [0, 0], [0, 0]],
        ],
        dtype=np.int64,
    )
    aff_mask = np.array(
        [
            [[False, False], [True, True], [True, False], [False, False]],
            [[False, False], [True, False], [False, False], [False, False]],
        ],
        dtype=bool,
    )
    valid_mask = np.array(
        [[True, True, True, True], [True, True, False, False]],
        dtype=bool,
    )
    masked_pos = np.array(
        [[False, False, True, False], [False, False, False, False]],
        dtype=bool,
    )
    sem_vecs = rng.standard_normal((2, 4, PGBASE1_DEFAULT_SEM_DIM)).astype(np.float32)
    sem_vecs *= valid_mask[:, :, None]

    with torch.no_grad():
        upos_t = torch.from_numpy(upos_id)
        rupos_t = torch.from_numpy(root_upos_id)
        af_t = torch.from_numpy(aff_feat_ids)
        as_t = torch.from_numpy(aff_slot)
        ao_t = torch.from_numpy(aff_ord)
        am_t = torch.from_numpy(aff_mask)
        vm_t = torch.from_numpy(valid_mask)
        mp_t = torch.from_numpy(masked_pos)
        sv_t = torch.from_numpy(sem_vecs)

        e_root = F.linear(sv_t, model.W_sem_out.weight)
        e = e_root + model.E_upos(upos_t) + model.E_root_upos(rupos_t)
        valid_f = (af_t >= 0).unsqueeze(-1).float()
        e_feat = (model.E_ufeat(af_t.clamp(min=0)) * valid_f).sum(dim=-2)
        am_f = am_t.unsqueeze(-1).float()
        aff_e = (e_feat + model.E_uslot(as_t) + model.E_uord(ao_t)) * am_f
        aff_sum = aff_e.sum(dim=-2)
        aff_cnt = am_f.sum(dim=-2).clamp(min=1.0).sqrt()
        x = model.emb_norm(e + aff_sum / aff_cnt)
        x = torch.where(mp_t.unsqueeze(-1), model.E_mask.view(1, 1, cfg.d_model), x)
        h = model.encode(x, valid_mask=vm_t)
        upos_logits = model.upos_head(h)
        ufeat_logits = model.ufeat_head(h)
        root_h = model.root_proj(h)

    parity_payload = {
        "format": "pgbase1-parity-v1",
        "seed": seed,
        "dtype": dtype,
        "qk_norm": bool(qk_norm),
        "pgbase1_file": pgbase_path.name,
        "schema_version": SCHEMA_VERSION,
        "schema_digest": SCHEMA_DIGEST,
        "config": {
            "d_model": cfg.d_model,
            "n_layers": cfg.n_layers,
            "n_heads": cfg.n_heads,
            "d_ff": cfg.d_ff,
            "n_upos": cfg.n_upos,
            "n_ufeat": cfg.n_ufeat,
            "n_uslot": cfg.n_uslot,
            "n_uord": cfg.n_uord,
            "sem_dim": cfg.sem_bottleneck,
            "max_seq_len": cfg.max_seq_len,
            "rope_base": float(cfg.rope_base),
            "norm_eps": float(cfg.norm_eps),
        },
        "inputs": {
            "batch_size": 2,
            "seq_len": 4,
            "upos_id": upos_id.tolist(),
            "root_upos_id": root_upos_id.tolist(),
            "aff_feat_ids": aff_feat_ids.tolist(),
            "aff_slot": aff_slot.tolist(),
            "aff_ord": aff_ord.tolist(),
            "aff_mask": aff_mask.tolist(),
            "valid_mask": valid_mask.tolist(),
            "masked_pos": masked_pos.tolist(),
            "sem_vecs": sem_vecs.tolist(),
        },
        "expected": {
            "hidden": h.numpy().tolist(),
            "upos_logits": upos_logits.numpy().tolist(),
            "ufeat_logits": ufeat_logits.numpy().tolist(),
            "root_h": root_h.numpy().tolist(),
        },
    }
    parity_path = out_path / "parity_expected.json"
    parity_path.write_text(
        json.dumps(parity_payload, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return pgbase_path, parity_path


__all__ = [
    "MAX_META_BYTES",
    "MAX_SEM_DIM",
    "MAX_UFEAT",
    "MAX_UORD",
    "MAX_UPOS",
    "MAX_USLOT",
    "PGBASE1_DEFAULT_SEM_DIM",
    "PGBASE1_DTYPE_F16",
    "PGBASE1_DTYPE_F32",
    "PGBASE1_KNOWN_FLAGS",
    "PGBASE1_MAGIC",
    "PGBASE1_VERSION",
    "PGBASE1Archive",
    "PGBASE1Config",
    "PGBASE1TensorRecord",
    "SCHEMA_DIGEST_BYTES",
    "build_leipzig_uv2_table",
    "build_pgbase1_config",
    "export_pgbase1",
    "extract_pgbase1_tensors",
    "generate_pgbase1_parity_fixture",
    "parse_pgbase1",
    "serialize_pgbase1",
    "validate_pgbase1",
]
