"""Official PyTorch to ``PGMLM1`` v1 binary exporter and validator.

Implements the zero-dependency little-endian wire format read by pure-Rust
``pg-morphlm`` in ``sillsdev/PanGloss``:
  - Header with magic ``PGMLM1``, version ``1``, grammar hash, vocab hash,
    model dimensions, flag bits, ``rope_base``, ``norm_eps``, and tensor count.
  - Per-tensor records stored as ``F32`` (1D norms/biases or unquantized 2D) or
    symmetric per-row ``I8PerRow`` (clamped to ``[-127, 127]`` with IEEE-754
    round-half-to-even quantization).

CLI example::

    CUDA_VISIBLE_DEVICES="" python -m pangloss_transformer.export.pgmlm1 \\
        --ckpt path/to/model.pt \\
        --out path/to/model.i8.pgmlm1 \\
        --dtype i8 \\
        --grammar-hash <64-hex-or-stamp> \\
        --vocab-hash <64-hex-inventory-digest>
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import struct
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

MAGIC = b"PGMLM1"
VERSION = 1

DTYPE_F32 = 0
DTYPE_I8_PER_ROW = 1

FLAG_QK_NORM = 1 << 0
FLAG_ATTN_GATE = 1 << 1
FLAG_DIFF_ATTN = 1 << 2
FLAG_TIE_ROOT_OUT = 1 << 3
KNOWN_FLAGS = FLAG_QK_NORM | FLAG_ATTN_GATE | FLAG_DIFF_ATTN | FLAG_TIE_ROOT_OUT

# Bounds matching the Rust pg-morphlm loader
MAX_SEQ_LEN = 8192
MAX_LAYERS = 64
MAX_MODEL_DIM = 8192
MAX_FF_DIM = 32768
MAX_ROOTS = 500_000
MAX_POS = 4096
MAX_MORPH = 65_536
MAX_SLOT = 16_384
MAX_ORD = 256
MAX_AFFIX_DIM = 65_536
MAX_TENSORS = 4096
MAX_WEIGHT_BYTES = 128 * 1024 * 1024
MAX_WORKSPACE_BYTES = 128 * 1024 * 1024

DEFAULT_NORM_EPS = 1e-6
ZERO_HASH = b"\x00" * 32

# .pgpack container v2 framing constants (matching pg-pack/src/format/v2.rs).
_PGPACK_MAGIC = b"PGLOPACK"
_PGPACK_VERSION_V2 = 2
_PGPACK_MAX_SECTIONS_V2 = 16
_PGPACK_HEADER_PREFIX_LEN = 16  # magic[8] + version u32 + section_count u32
_PGPACK_DIR_ENTRY_LEN = 24  # tag[4] + flags u32 + offset u64 + len u64
_PGPACK_DIGEST_LEN = 32
_PGPACK_FLAG_GZIP = 1 << 0
_PGPACK_TAG_MNFT = b"MNFT"
_PGPACK_TAG_RUNT = b"RUNT"
_PGPACK_TAG_META = b"META"
_PGPACK_MAX_META_UNPACKED_BYTES = 64 * 1024 * 1024
_PGPACK_MAX_RUNT_TABLE_GUIDS = 1 << 21
_PGPACK_GUID_LEN = 16
_PGPACK_GUID_TEXT_LEN = 36
_PGPACK_PGGT_MAGIC = b"PGGT"
_PGPACK_PGGR_MAGIC = b"PGGR"
_PGPACK_GUID_FORMAT_VERSION = 2
_PGPACK_GUID_MARK = 0x01
_PGPACK_GUID_REF_LEN = 4

# Byte offset of grammar_hash within PGMLM1 v1 header: magic[6] + version u16.
_PGMLM1_GRAMMAR_HASH_OFFSET = 8
_PGMLM1_HASH_LEN = 32


@dataclass(frozen=True)
class PGMLM1Config:
    """Validated ``PGMLM1`` v1 header configuration."""

    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int
    max_seq_len: int
    n_roots: int
    n_pos: int
    n_root_pos: int
    n_morph: int
    n_slot: int
    n_ord: int
    n_excl_logits: int
    n_rep: int
    qk_norm: bool = False
    attn_gate: bool = False
    diff_attn: bool = False
    tie_root_out: bool = True
    rope_base: float = 10000.0
    norm_eps: float = DEFAULT_NORM_EPS

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads if self.n_heads else 0

    @property
    def q_heads(self) -> int:
        return 2 * self.n_heads if self.diff_attn else self.n_heads

    @property
    def qkv_dim(self) -> int:
        return (self.q_heads + 2 * self.n_heads) * self.head_dim

    @property
    def flags(self) -> int:
        f = 0
        if self.qk_norm:
            f |= FLAG_QK_NORM
        if self.attn_gate:
            f |= FLAG_ATTN_GATE
        if self.diff_attn:
            f |= FLAG_DIFF_ATTN
        if self.tie_root_out:
            f |= FLAG_TIE_ROOT_OUT
        return f

    def workspace_bytes(self) -> int:
        t = self.max_seq_len
        d = self.d_model
        d_ff = self.d_ff
        qkv_dim = self.qkv_dim

        def _pad32(n: int) -> int:
            return (n + 31) & ~31

        max_stride = max(_pad32(2 * d), _pad32(d_ff))
        f32_sz = 4
        usize_sz = 8
        return (
            t * d * f32_sz
            + t * d * f32_sz
            + t * max_stride
            + t * f32_sz
            + t * qkv_dim * f32_sz
            + t * d * f32_sz
            + t * d * f32_sz
            + t * self.n_heads * f32_sz
            + t * self.n_heads * f32_sz
            + t * f32_sz
            + t * f32_sz
            + t * 2 * d_ff * f32_sz
            + t * d_ff * f32_sz
            + t * self.n_pos * f32_sz
            + t * usize_sz
            + t * self.n_roots * f32_sz
            + t * usize_sz
            + t * self.n_excl_logits * f32_sz
            + t * self.n_rep * f32_sz
            + t * d * f32_sz
            + t * d * f32_sz
            + t * d * f32_sz
            + t * 2 * d * f32_sz
            + d * f32_sz
            + d * f32_sz
        )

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
        if not (1 <= self.max_seq_len <= MAX_SEQ_LEN):
            raise ValueError(f"max_seq_len={self.max_seq_len} out of range 1..={MAX_SEQ_LEN}")
        if not (1 <= self.n_roots <= MAX_ROOTS):
            raise ValueError(f"n_roots={self.n_roots} out of range 1..={MAX_ROOTS}")
        if not (1 <= self.n_pos <= MAX_POS):
            raise ValueError(f"n_pos={self.n_pos} out of range 1..={MAX_POS}")
        if not (0 <= self.n_root_pos <= MAX_POS):
            raise ValueError(f"n_root_pos={self.n_root_pos} out of range 0..={MAX_POS}")
        if not (0 <= self.n_morph <= MAX_MORPH):
            raise ValueError(f"n_morph={self.n_morph} out of range 0..={MAX_MORPH}")
        if not (0 <= self.n_slot <= MAX_SLOT):
            raise ValueError(f"n_slot={self.n_slot} out of range 0..={MAX_SLOT}")
        if not (0 <= self.n_ord <= MAX_ORD):
            raise ValueError(f"n_ord={self.n_ord} out of range 0..={MAX_ORD}")
        has_aff = self.n_morph > 0
        if has_aff != (self.n_slot > 0) or has_aff != (self.n_ord > 0):
            raise ValueError(
                f"affix embedding dims (n_morph={self.n_morph}, n_slot={self.n_slot}, "
                f"n_ord={self.n_ord}) must be all zero or all non-zero"
            )
        if not (0 <= self.n_excl_logits <= MAX_AFFIX_DIM) or not (0 <= self.n_rep <= MAX_AFFIX_DIM):
            raise ValueError(
                f"affix head dims ({self.n_excl_logits}, {self.n_rep}) exceed {MAX_AFFIX_DIM}"
            )
        if not math.isfinite(self.rope_base) or self.rope_base < 1.0:
            raise ValueError(f"rope_base={self.rope_base} must be finite and >= 1.0")
        if not math.isfinite(self.norm_eps) or self.norm_eps <= 0.0:
            raise ValueError(f"norm_eps={self.norm_eps} must be finite and > 0")
        ws_bytes = self.workspace_bytes()
        if ws_bytes > MAX_WORKSPACE_BYTES:
            raise ValueError(f"workspace size {ws_bytes} bytes exceeds {MAX_WORKSPACE_BYTES}")


@dataclass(frozen=True)
class TensorRecord:
    """Decoded ``PGMLM1`` tensor record."""

    name: str
    dtype: int
    ndim: int
    rows: int
    cols: int
    data: np.ndarray
    scales: np.ndarray | None = None

    def to_f32(self) -> np.ndarray:
        """Return float32 array (dequantizing ``I8PerRow`` with ``-128 -> -127`` clamp)."""
        if self.dtype == DTYPE_F32:
            return self.data.astype(np.float32, copy=True)
        assert self.scales is not None
        return dequantize_per_row_i8(self.scales, self.data)


@dataclass(frozen=True)
class PGMLM1Archive:
    """Parsed ``PGMLM1`` v1 archive."""

    version: int
    grammar_hash: bytes
    vocab_hash: bytes
    config: PGMLM1Config
    tensors: dict[str, TensorRecord]

    def total_weight_bytes(self) -> int:
        total = 0
        for rec in self.tensors.values():
            n = rec.rows * rec.cols
            total += n * 4 if rec.dtype == DTYPE_F32 else rec.rows * 4 + n
        return total


def decode_hex_32(text: str) -> bytes | None:
    """Decode a 64-char hex SHA-256 string (optional ``sha256:`` prefix) into 32 bytes."""
    raw = text.strip()
    if raw.startswith("sha256:"):
        raw = raw[7:]
    if len(raw) != 64:
        return None
    try:
        return bytes.fromhex(raw)
    except ValueError:
        return None


def resolve_grammar_hash(semantic_hash: str) -> bytes:
    """Resolve a grammar semantic hash to 32 bytes (hex decode or SHA-256 UTF-8)."""
    decoded = decode_hex_32(semantic_hash)
    if decoded is not None:
        return decoded
    return hashlib.sha256(semantic_hash.encode("utf-8")).digest()


def resolve_vocab_hash(digest: str) -> bytes:
    """Parse a strict 64-hex SHA-256 inventory digest into 32 bytes."""
    decoded = decode_hex_32(digest)
    if decoded is None:
        raise ValueError(
            "vocab_hash must be a valid 64-hex SHA-256 string (with optional 'sha256:' prefix), "
            f"got {digest!r}"
        )
    return decoded


def _decompress_gzip_bounded(raw: bytes, max_bytes: int, label: str) -> bytes:
    """Decompress gzip bytes enforcing an upper bound on unpacked length."""
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as gz:
            data = gz.read(max_bytes + 1)
    except OSError as exc:
        raise ValueError(f"corrupt gzip {label} section: {exc}") from exc
    if len(data) > max_bytes:
        raise ValueError(f"unpacked {label} section exceeds {max_bytes} bytes")
    return data


def _read_pggt_table(raw_runt: bytes, flags: int) -> bytes:
    """Read the raw 16-byte-per-entry GUID table from a ``PGGT`` v2 ``RUNT`` section."""
    if flags & ~_PGPACK_FLAG_GZIP:
        raise ValueError(f"unsupported RUNT section flags: {flags:#x}")
    if flags & _PGPACK_FLAG_GZIP:
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(raw_runt), mode="rb") as gz:
                header = gz.read(12)
                if len(header) < 4 or header[:4] != _PGPACK_PGGT_MAGIC:
                    raise ValueError("META refers to a GUID table RUNT lacks")
                if len(header) < 12:
                    raise ValueError("truncated PGGT header in RUNT section")
                version, count = struct.unpack_from("<II", header, 4)
                if version != _PGPACK_GUID_FORMAT_VERSION:
                    raise ValueError(
                        f"unsupported PGGT version {version}: "
                        f"expected {_PGPACK_GUID_FORMAT_VERSION}"
                    )
                if count > _PGPACK_MAX_RUNT_TABLE_GUIDS:
                    raise ValueError(
                        f"PGGT GUID table holds {count} entries, "
                        f"more than {_PGPACK_MAX_RUNT_TABLE_GUIDS}"
                    )
                table_len = count * _PGPACK_GUID_LEN
                table = gz.read(table_len)
                if len(table) != table_len:
                    raise ValueError("truncated PGGT GUID table in RUNT section")
                return table
        except OSError as exc:
            raise ValueError(f"corrupt gzip RUNT section: {exc}") from exc

    if len(raw_runt) < 4 or raw_runt[:4] != _PGPACK_PGGT_MAGIC:
        raise ValueError("META refers to a GUID table RUNT lacks")
    if len(raw_runt) < 12:
        raise ValueError("truncated PGGT header in RUNT section")
    version, count = struct.unpack_from("<II", raw_runt, 4)
    if version != _PGPACK_GUID_FORMAT_VERSION:
        raise ValueError(
            f"unsupported PGGT version {version}: expected {_PGPACK_GUID_FORMAT_VERSION}"
        )
    if count > _PGPACK_MAX_RUNT_TABLE_GUIDS:
        raise ValueError(
            f"PGGT GUID table holds {count} entries, more than {_PGPACK_MAX_RUNT_TABLE_GUIDS}"
        )
    table_len = count * _PGPACK_GUID_LEN
    if 12 + table_len > len(raw_runt):
        raise ValueError("truncated PGGT GUID table in RUNT section")
    return raw_runt[12 : 12 + table_len]


def _format_guid_bytes(guid: bytes) -> bytes:
    h = guid.hex()
    return f"{h[0:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}".encode("ascii")


def _expand_pggr_metadata(raw_meta: bytes, table: bytes, max_bytes: int) -> bytes:
    """Expand ``PGGR`` v2 ``[0x01, high, mid, lo]`` GUID references into lowercase UUID text."""
    if len(raw_meta) < 8:
        raise ValueError("truncated PGGR header in META section")
    (version,) = struct.unpack_from("<I", raw_meta, 4)
    if version != _PGPACK_GUID_FORMAT_VERSION:
        raise ValueError(
            f"unsupported PGGR version {version}: expected {_PGPACK_GUID_FORMAT_VERSION}"
        )
    body = raw_meta[8:]
    n_guids = len(table) // _PGPACK_GUID_LEN
    out = bytearray()
    at = 0
    body_len = len(body)
    while at < body_len:
        mark = body.find(_PGPACK_GUID_MARK, at)
        if mark < 0:
            chunk_len = body_len - at
            if len(out) + chunk_len > max_bytes:
                raise ValueError(f"expanded META payload exceeds {max_bytes} bytes")
            out.extend(body[at:])
            break
        if mark > at:
            chunk_len = mark - at
            if len(out) + chunk_len > max_bytes:
                raise ValueError(f"expanded META payload exceeds {max_bytes} bytes")
            out.extend(body[at:mark])
        if mark + _PGPACK_GUID_REF_LEN > body_len:
            raise ValueError("truncated GUID reference in META section")
        high = body[mark + 1]
        mid = body[mark + 2]
        low = body[mark + 3]
        if (high | mid | low) & 0x80:
            raise ValueError("malformed GUID reference in META section")
        slot = (high << 14) | (mid << 7) | low
        if slot >= n_guids:
            raise ValueError(f"GUID reference {slot} is outside the RUNT GUID table")
        if len(out) + _PGPACK_GUID_TEXT_LEN > max_bytes:
            raise ValueError(f"expanded META payload exceeds {max_bytes} bytes")
        start = slot * _PGPACK_GUID_LEN
        out.extend(_format_guid_bytes(table[start : start + _PGPACK_GUID_LEN]))
        at = mark + _PGPACK_GUID_REF_LEN
    return bytes(out)


def read_pgpack_grammar_hash(pgpack_path: Path | str) -> bytes:
    """Read the 32-byte ``META.semanticHash`` directly from a ``.pgpack`` v2 file.

    Uses pure Python with zero Rust or PyTorch dependencies and matches the
    container v2 layout in ``sillsdev/PanGloss`` (``pg-pack/src/format/v2.rs``).
    Supports both direct UTF-8 JSON ``META`` sections and ``PGGR``/``PGGT`` v2
    interned-GUID sections (plain or gzip-compressed).
    """
    data = Path(pgpack_path).read_bytes()
    if len(data) < _PGPACK_HEADER_PREFIX_LEN + _PGPACK_DIGEST_LEN:
        raise ValueError(f"truncated .pgpack file ({len(data)} bytes)")
    magic = data[:8]
    if magic != _PGPACK_MAGIC:
        raise ValueError(f"invalid .pgpack magic: expected {_PGPACK_MAGIC!r}, got {magic!r}")
    version, section_count = struct.unpack_from("<II", data, 8)
    if version != _PGPACK_VERSION_V2:
        raise ValueError(f"unsupported .pgpack version {version}: expected {_PGPACK_VERSION_V2}")
    if section_count == 0 or section_count > _PGPACK_MAX_SECTIONS_V2:
        raise ValueError(
            f"invalid .pgpack section_count {section_count} "
            f"(expected 1..={_PGPACK_MAX_SECTIONS_V2})"
        )

    header_end = _PGPACK_HEADER_PREFIX_LEN + section_count * _PGPACK_DIR_ENTRY_LEN
    if len(data) < header_end + _PGPACK_DIGEST_LEN:
        raise ValueError(
            f"truncated .pgpack directory (need {header_end + _PGPACK_DIGEST_LEN}, "
            f"got {len(data)})"
        )
    payload_end = len(data) - _PGPACK_DIGEST_LEN
    expected_digest = data[payload_end:]
    computed_digest = hashlib.sha256(data[:payload_end]).digest()
    if computed_digest != expected_digest:
        raise ValueError(".pgpack SHA-256 integrity digest mismatch")

    seen_tags: set[bytes] = set()
    sections: dict[bytes, tuple[int, int, int]] = {}
    expected_offset = header_end
    for i in range(section_count):
        pos = _PGPACK_HEADER_PREFIX_LEN + i * _PGPACK_DIR_ENTRY_LEN
        tag = data[pos : pos + 4]
        flags, offset, length = struct.unpack_from("<IQQ", data, pos + 4)
        if i == 0 and tag != _PGPACK_TAG_MNFT:
            raise ValueError(f"MNFT must be the first .pgpack section, got {tag!r}")
        if tag in seen_tags:
            raise ValueError(f"duplicate {tag.decode('latin-1')} section in .pgpack")
        seen_tags.add(tag)
        if offset != expected_offset:
            raise ValueError(
                f"non-contiguous .pgpack section {tag!r}: expected offset {expected_offset}, "
                f"got {offset}"
            )
        end = offset + length
        if end > payload_end:
            raise ValueError(f"truncated .pgpack section {tag!r}")
        sections[tag] = (flags, offset, end)
        expected_offset = end

    if expected_offset != payload_end:
        raise ValueError(
            f"unexpected trailing bytes in .pgpack ({payload_end - expected_offset} bytes)"
        )
    meta_entry = sections.get(_PGPACK_TAG_META)
    if meta_entry is None:
        raise ValueError(".pgpack is missing required META section")

    flags, start, end = meta_entry
    if flags & ~_PGPACK_FLAG_GZIP:
        raise ValueError(f"unsupported META section flags: {flags:#x}")
    raw_meta = data[start:end]
    if flags & _PGPACK_FLAG_GZIP:
        raw_meta = _decompress_gzip_bounded(raw_meta, _PGPACK_MAX_META_UNPACKED_BYTES, "META")
    elif len(raw_meta) > _PGPACK_MAX_META_UNPACKED_BYTES:
        raise ValueError(f"META section exceeds {_PGPACK_MAX_META_UNPACKED_BYTES} bytes")

    if raw_meta.startswith(_PGPACK_PGGR_MAGIC):
        runt_entry = sections.get(_PGPACK_TAG_RUNT)
        if runt_entry is None:
            raise ValueError("META refers to a GUID table RUNT lacks")
        r_flags, r_start, r_end = runt_entry
        table = _read_pggt_table(data[r_start:r_end], r_flags)
        raw_meta = _expand_pggr_metadata(raw_meta, table, _PGPACK_MAX_META_UNPACKED_BYTES)

    try:
        meta_obj = json.loads(raw_meta.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid UTF-8 JSON in META section: {exc}") from exc
    if not isinstance(meta_obj, Mapping):
        raise ValueError("META section JSON must be an object")

    raw_hash = meta_obj.get("semanticHash")
    if not isinstance(raw_hash, str) or not raw_hash.strip():
        raise ValueError("META section is missing required 'semanticHash' string")
    decoded = decode_hex_32(raw_hash)
    if decoded is None:
        raise ValueError(
            "META 'semanticHash' must be a valid 64-hex SHA-256 string "
            f"(optional 'sha256:' prefix), got {raw_hash!r}"
        )
    return decoded


def restamp_pgmlm1_grammar_hash(
    src_path: Path | str,
    dst_path: Path | str,
    grammar_hash: bytes | str,
) -> None:
    """Replace the 32-byte ``grammar_hash`` header field of a ``PGMLM1`` v1 file.

    Validates magic, version, header, and required tensor records with
    :func:`validate_pgmlm1` both before and after patching, and writes the
    destination atomically via a temporary file and :func:`os.replace`.
    """
    if isinstance(grammar_hash, (bytes, bytearray, memoryview)):
        new_hash = bytes(grammar_hash)
        if len(new_hash) != _PGMLM1_HASH_LEN:
            raise ValueError(
                f"grammar_hash must be {_PGMLM1_HASH_LEN} bytes, got {len(new_hash)}"
            )
    elif isinstance(grammar_hash, str):
        decoded = decode_hex_32(grammar_hash)
        if decoded is None:
            raise ValueError(
                "grammar_hash must be a valid 64-hex SHA-256 string "
                f"(optional 'sha256:' prefix), got {grammar_hash!r}"
            )
        new_hash = decoded
    else:
        raise TypeError(
            f"grammar_hash must be bytes or str, got {type(grammar_hash).__name__}"
        )

    raw = Path(src_path).read_bytes()
    before = validate_pgmlm1(raw)

    patched = bytearray(raw)
    patched[
        _PGMLM1_GRAMMAR_HASH_OFFSET : _PGMLM1_GRAMMAR_HASH_OFFSET + _PGMLM1_HASH_LEN
    ] = new_hash
    out_bytes = bytes(patched)

    after = validate_pgmlm1(out_bytes, expected_grammar_hash=new_hash)
    if after.vocab_hash != before.vocab_hash:
        raise ValueError("restamp unexpectedly altered PGMLM1 vocab_hash")

    dest = Path(dst_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(out_bytes)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, dest)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def quantize_per_row_i8(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row ``f32 -> i8`` quantization clamped to ``[-127, 127]``.

    Uses IEEE-754 round-half-to-even (``np.rint``), matching Rust ``round_ties_even()``.
    Rows with ``max_abs < 1e-30`` emit scale ``0.0`` and all-zero ``i8`` entries.
    """
    if arr.ndim != 2:
        raise ValueError(f"quantize_per_row_i8 expects a 2D array, got shape {arr.shape}")
    a = np.asarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(a)):
        raise ValueError("cannot quantize tensor containing NaN or Inf")
    if a.shape[1] == 0:
        return np.zeros((a.shape[0],), dtype=np.float32), np.zeros_like(a, dtype=np.int8)
    max_abs = np.max(np.abs(a), axis=1)
    active = max_abs >= np.float32(1e-30)
    scales = np.zeros((a.shape[0],), dtype=np.float32)
    inv = np.zeros((a.shape[0],), dtype=np.float32)
    scales[active] = max_abs[active] / np.float32(127.0)
    inv[active] = np.float32(127.0) / max_abs[active]
    q = np.rint(a * inv[:, None])
    q = np.clip(q, np.float32(-127.0), np.float32(127.0)).astype(np.int8)
    q[~active] = 0
    return scales, q


def dequantize_per_row_i8(scales: np.ndarray, data: np.ndarray) -> np.ndarray:
    """Dequantize ``I8PerRow`` tensor weights (clamping ``-128 -> -127``)."""
    clamped = np.maximum(np.asarray(data, dtype=np.int8), np.int8(-127)).astype(np.float32)
    sc = np.asarray(scales, dtype=np.float32)
    if clamped.ndim == 1:
        return clamped * sc
    return clamped * sc[:, None]


def _to_f32_np(tensor: Any, name: str) -> np.ndarray:
    if isinstance(tensor, np.ndarray):
        arr = tensor.astype(np.float32, copy=True)
    else:
        import torch

        if isinstance(tensor, torch.Tensor):
            arr = tensor.detach().cpu().to(torch.float32).numpy().copy()
        else:
            raise TypeError(
                f"tensor {name!r}: expected torch.Tensor or np.ndarray, got {type(tensor)}"
            )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"tensor {name!r} contains non-finite values (NaN/Inf)")
    return arr


def _validate_cfg_supported(cfg: Mapping[str, Any]) -> None:
    """Reject configuration options that ``PGMLM1`` v1 cannot represent."""
    checks = [
        ("residual_mode", "standard"),
        ("ffn_type", "swiglu"),
        ("norm_type", "rmsnorm"),
        ("recur_mode", "none"),
        ("canon_mode", "none"),
        ("hybrid_mode", "none"),
    ]
    for key, expected in checks:
        val = cfg.get(key, expected)
        if val != expected:
            raise ValueError(f"unsupported PGMLM1 v1 option: {key}={val!r} (expected {expected!r})")
    for flag in ("resformer", "rnope", "ngpt", "tree_rel_bias"):
        if cfg.get(flag, False):
            raise ValueError(f"unsupported PGMLM1 v1 option: {flag}=True")
    if int(cfg.get("n_meta_tokens", 0)) != 0:
        raise ValueError(f"unsupported PGMLM1 v1 option: n_meta_tokens={cfg['n_meta_tokens']}")
    qwen_gate = cfg.get("qwen_gate", "none")
    if qwen_gate not in ("none", "headwise"):
        raise ValueError(
            f"unsupported PGMLM1 v1 option: qwen_gate={qwen_gate!r} (only 'none' or 'headwise')"
        )
    diff_v2 = cfg.get("diff_v2", "none")
    if diff_v2 not in ("none", "self", "both"):
        raise ValueError(
            f"unsupported PGMLM1 v1 option: diff_v2={diff_v2!r} (only 'none', 'self', or 'both')"
        )
    if not cfg.get("factored_cond", True):
        raise ValueError("PGMLM1 v1 requires factored_cond=True")


def _extract_from_pgmlm_named(
    sd: Mapping[str, Any], cfg: Mapping[str, Any]
) -> dict[str, np.ndarray]:
    """Normalize an already-``PGMLM1``-named state dict."""
    out: dict[str, np.ndarray] = {}
    n_layers = int(cfg["n_layers"])
    skip_prefixes = ("en_proj", "en_norm", "align_", "gloss_aux_", "nbr_pos_")
    for k, v in sd.items():
        if k.startswith(skip_prefixes) or ".cross_attn." in k:
            continue
        out[k] = _to_f32_np(v, k)
    for layer_idx in range(n_layers):
        p = f"layer.{layer_idx}"
        gu_key = f"{p}.w_gate_up"
        w1_key, w3_key = f"{p}.w1", f"{p}.w3"
        if gu_key not in out and w1_key in out and w3_key in out:
            out[gu_key] = np.concatenate([out.pop(w1_key), out.pop(w3_key)], axis=0)
    return out


def extract_pgmlm1_tensors(
    state_dict: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Map a ``TargetMorphEnhancer`` or ``PGMLM1``-named state dict into wire tensors."""
    _validate_cfg_supported(cfg)

    if "emb.root" in state_dict and "E_root.weight" not in state_dict:
        return _extract_from_pgmlm_named(state_dict, cfg)

    if "E_root.weight" not in state_dict:
        raise ValueError(
            "unrecognized checkpoint state_dict: expected 'E_root.weight' "
            "(TargetMorphEnhancer) or 'emb.root'"
        )

    def req(key: str) -> np.ndarray:
        if key not in state_dict:
            raise KeyError(f"missing required checkpoint tensor: {key!r}")
        return _to_f32_np(state_dict[key], key)

    n_layers = int(cfg["n_layers"])
    n_heads = int(cfg["n_heads"])
    qk_norm = bool(cfg.get("qk_norm", False))
    attn_gate = cfg.get("qwen_gate", "none") == "headwise"
    diff_attn = cfg.get("diff_v2", "none") in ("self", "both")
    tie_root_out = bool(cfg.get("tie_root_out", True))

    tensors: dict[str, np.ndarray] = {
        "emb.root": req("E_root.weight"),
        "emb.pos": req("E_pos.weight"),
        "emb.mask": req("E_mask"),
        "emb.norm": req("emb_norm.weight"),
    }
    if "E_root_pos.weight" in state_dict:
        tensors["emb.root_pos"] = req("E_root_pos.weight")
    if "E_morph.weight" in state_dict:
        tensors["emb.morph"] = req("E_morph.weight")
        tensors["emb.slot"] = req("E_slot.weight")
        tensors["emb.ord"] = req("E_ord.weight")

    for layer_idx in range(n_layers):
        pin = f"blocks.{layer_idx}"
        pout = f"layer.{layer_idx}"
        tensors[f"{pout}.norm1"] = req(f"{pin}.norm1.weight")
        if diff_attn:
            q_w = req(f"{pin}.self_attn.q_proj.weight")
            k_w = req(f"{pin}.self_attn.k_proj.weight")
            v_w = req(f"{pin}.self_attn.v_proj.weight")
            tensors[f"{pout}.qkv"] = np.concatenate([q_w, k_w, v_w], axis=0)
            tensors[f"{pout}.w_lambda"] = req(f"{pin}.self_attn.lam_proj.weight")
            tensors[f"{pout}.b_lambda"] = req(f"{pin}.self_attn.lam_proj.bias")
        else:
            tensors[f"{pout}.qkv"] = req(f"{pin}.self_attn.qkv.weight")

        if qk_norm:
            tensors[f"{pout}.q_norm"] = req(f"{pin}.self_attn.q_norm.weight")
            tensors[f"{pout}.k_norm"] = req(f"{pin}.self_attn.k_norm.weight")

        if attn_gate:
            tensors[f"{pout}.w_gate"] = req(f"{pin}.self_attn.gate_proj.weight")
            bg_key = f"{pin}.self_attn.gate_proj.bias"
            if bg_key in state_dict:
                tensors[f"{pout}.b_gate"] = req(bg_key)
            else:
                tensors[f"{pout}.b_gate"] = np.zeros((n_heads,), dtype=np.float32)

        tensors[f"{pout}.o_proj"] = req(f"{pin}.self_attn.out.weight")
        tensors[f"{pout}.norm2"] = req(f"{pin}.norm2.weight")
        w1 = req(f"{pin}.ffn.w1.weight")
        w3 = req(f"{pin}.ffn.w3.weight")
        tensors[f"{pout}.w_gate_up"] = np.concatenate([w1, w3], axis=0)
        tensors[f"{pout}.w_down"] = req(f"{pin}.ffn.w2.weight")

    tensors["final_norm"] = req("final_norm.weight")
    tensors["head.pos_w"] = req("pos_head.weight")
    tensors["head.pos_b"] = req("pos_head.bias")

    if "cond_pos.0.weight" in state_dict:
        tensors["cond_pos.0.weight"] = req("cond_pos.0.weight")
        if "cond_pos.0.bias" in state_dict:
            tensors["cond_pos.0.bias"] = req("cond_pos.0.bias")
        tensors["cond_pos.2.weight"] = req("cond_pos.2.weight")
        if "cond_pos.2.bias" in state_dict:
            tensors["cond_pos.2.bias"] = req("cond_pos.2.bias")
    elif "cond_pos.weight" in state_dict:
        tensors["cond_pos.weight"] = req("cond_pos.weight")
        if "cond_pos.bias" in state_dict:
            tensors["cond_pos.bias"] = req("cond_pos.bias")
    else:
        raise KeyError("missing cond_pos weights (expected cond_pos.0.weight or cond_pos.weight)")

    tensors["head.root_proj_w"] = req("root_proj.weight")
    tensors["head.root_b"] = req("root_bias")
    if not tie_root_out:
        if "root_out" in state_dict:
            tensors["head.root_out_w"] = req("root_out")
        else:
            tensors["head.root_out_w"] = req("root_out.weight")

    d_model = int(cfg["d_model"])
    tensors["head.cond_aff_w1"] = req("cond_pr.0.weight")
    tensors["head.cond_aff_w2"] = req("cond_pr.2.weight")
    if "excl_head.weight" in state_dict:
        tensors["head.excl_w"] = req("excl_head.weight")
        tensors["head.excl_b"] = req("excl_head.bias")
    else:
        tensors["head.excl_w"] = np.zeros((0, d_model), dtype=np.float32)
        tensors["head.excl_b"] = np.zeros((0,), dtype=np.float32)
    if "rep_head.weight" in state_dict:
        tensors["head.rep_w"] = req("rep_head.weight")
        tensors["head.rep_b"] = req("rep_head.bias")
    else:
        tensors["head.rep_w"] = np.zeros((0, d_model), dtype=np.float32)
        tensors["head.rep_b"] = np.zeros((0,), dtype=np.float32)
    return tensors


def _vocab_dim(
    vocab: Any,
    attr_name: str,
    map_key: str | None,
    fallback: int,
) -> int:
    if vocab is None:
        return fallback
    if isinstance(vocab, Mapping):
        if attr_name in vocab:
            return int(vocab[attr_name])
        if map_key is not None and map_key in vocab:
            return len(vocab[map_key])
        return fallback
    return int(getattr(vocab, attr_name))


def build_pgmlm1_config(
    cfg: Mapping[str, Any],
    tensors: Mapping[str, np.ndarray],
    vocab: Any | None = None,
    *,
    norm_eps: float = DEFAULT_NORM_EPS,
) -> PGMLM1Config:
    """Derive a validated ``PGMLM1Config`` from checkpoint config, vocab, and tensors."""
    n_roots = _vocab_dim(vocab, "n_roots", "root_to_id", int(tensors["emb.root"].shape[0]))
    n_pos = _vocab_dim(vocab, "n_pos", "pos_to_id", int(tensors["emb.pos"].shape[0]))
    n_root_pos = int(tensors["emb.root_pos"].shape[0]) if "emb.root_pos" in tensors else 0
    if "emb.morph" in tensors:
        n_morph = _vocab_dim(vocab, "n_morphs", "morph_to_id", int(tensors["emb.morph"].shape[0]))
        n_slot = _vocab_dim(vocab, "n_slots", "slot_to_id", int(tensors["emb.slot"].shape[0]))
        n_ord = int(tensors["emb.ord"].shape[0])
    else:
        n_morph = n_slot = n_ord = 0
    n_excl_logits = _vocab_dim(
        vocab, "n_excl_logits", None, int(tensors["head.excl_w"].shape[0])
    )
    n_rep = _vocab_dim(vocab, "n_rep", None, int(tensors["head.rep_w"].shape[0]))

    config = PGMLM1Config(
        d_model=int(cfg["d_model"]),
        n_layers=int(cfg["n_layers"]),
        n_heads=int(cfg["n_heads"]),
        d_ff=int(cfg["d_ff"]),
        max_seq_len=int(cfg.get("max_seq_len", 128)),
        n_roots=n_roots,
        n_pos=n_pos,
        n_root_pos=n_root_pos,
        n_morph=n_morph,
        n_slot=n_slot,
        n_ord=n_ord,
        n_excl_logits=n_excl_logits,
        n_rep=n_rep,
        qk_norm=bool(cfg.get("qk_norm", False)),
        attn_gate=cfg.get("qwen_gate", "none") == "headwise" or bool(cfg.get("attn_gate", False)),
        diff_attn=(
            cfg.get("diff_v2", "none") in ("self", "both") or bool(cfg.get("diff_attn", False))
        ),
        tie_root_out=bool(cfg.get("tie_root_out", True)),
        rope_base=float(np.float32(cfg.get("rope_base", 10000.0))),
        norm_eps=float(np.float32(cfg.get("norm_eps", norm_eps))),
    )
    config.validate()
    return config


def serialize_pgmlm1(
    config: PGMLM1Config,
    tensors: Mapping[str, np.ndarray],
    *,
    dtype: str = "i8",
    grammar_hash: bytes = ZERO_HASH,
    vocab_hash: bytes = ZERO_HASH,
) -> bytes:
    """Serialize tensors into the little-endian ``PGMLM1`` v1 binary wire format."""
    if dtype not in ("f32", "i8"):
        raise ValueError(f"dtype must be 'f32' or 'i8', got {dtype!r}")
    if len(grammar_hash) != 32:
        raise ValueError(f"grammar_hash must be 32 bytes, got {len(grammar_hash)}")
    if len(vocab_hash) != 32:
        raise ValueError(f"vocab_hash must be 32 bytes, got {len(vocab_hash)}")
    config.validate()
    if len(tensors) > MAX_TENSORS:
        raise ValueError(f"n_tensors={len(tensors)} exceeds {MAX_TENSORS}")

    quantize = dtype == "i8"
    buf = bytearray()
    buf.extend(MAGIC)
    buf.extend(struct.pack("<H", VERSION))
    buf.extend(grammar_hash)
    buf.extend(vocab_hash)
    buf.extend(
        struct.pack(
            "<14I",
            config.d_model,
            config.n_layers,
            config.n_heads,
            config.d_ff,
            config.max_seq_len,
            config.n_roots,
            config.n_pos,
            config.n_root_pos,
            config.n_morph,
            config.n_slot,
            config.n_ord,
            config.n_excl_logits,
            config.n_rep,
            config.flags,
        )
    )
    buf.extend(struct.pack("<ffI", float(config.rope_base), float(config.norm_eps), len(tensors)))

    total_weight_bytes = 0
    for name in sorted(tensors.keys()):
        arr = np.asarray(tensors[name], dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"tensor {name!r} contains non-finite values")
        nb = name.encode("utf-8")
        if len(nb) > 65535:
            raise ValueError(f"tensor name {name!r} exceeds u16 length")
        buf.extend(struct.pack("<H", len(nb)))
        buf.extend(nb)
        if arr.ndim == 1:
            rows = int(arr.shape[0])
            total_weight_bytes += rows * 4
            buf.extend(struct.pack("<BBII", DTYPE_F32, 1, rows, 1))
            buf.extend(arr.astype("<f4", copy=False).tobytes())
        elif arr.ndim == 2:
            rows, cols = int(arr.shape[0]), int(arr.shape[1])
            if quantize:
                scales, q = quantize_per_row_i8(arr)
                total_weight_bytes += rows * 4 + rows * cols
                buf.extend(struct.pack("<BBII", DTYPE_I8_PER_ROW, 2, rows, cols))
                buf.extend(scales.astype("<f4", copy=False).tobytes())
                buf.extend(q.tobytes())
            else:
                total_weight_bytes += rows * cols * 4
                buf.extend(struct.pack("<BBII", DTYPE_F32, 2, rows, cols))
                buf.extend(arr.astype("<f4", copy=False).tobytes())
        else:
            raise ValueError(f"tensor {name!r}: unsupported ndim={arr.ndim} (expected 1 or 2)")
        if total_weight_bytes > MAX_WEIGHT_BYTES:
            raise ValueError(
                f"weight payload {total_weight_bytes} bytes exceeds {MAX_WEIGHT_BYTES}"
            )

    return bytes(buf)


class _ByteReader:
    def __init__(self, buf: bytes | bytearray | memoryview) -> None:
        self.buf = memoryview(buf)
        self.pos = 0

    def take(self, n: int, field: str) -> bytes:
        end = self.pos + n
        if end > len(self.buf):
            raise ValueError(f"truncated input reading {field}")
        out = self.buf[self.pos : end].tobytes()
        self.pos = end
        return out

    def unpack(self, fmt: str, field: str) -> tuple[Any, ...]:
        sz = struct.calcsize(fmt)
        return struct.unpack(fmt, self.take(sz, field))


def _check_shape(tensors: Mapping[str, TensorRecord], name: str, rows: int, cols: int) -> None:
    if name not in tensors:
        raise ValueError(f"missing required tensor: {name}")
    rec = tensors[name]
    if rec.rows != rows or rec.cols != cols:
        raise ValueError(
            f"tensor {name}: expected shape ({rows}, {cols}), got ({rec.rows}, {rec.cols})"
        )


def _validate_archive_tensors(config: PGMLM1Config, tensors: Mapping[str, TensorRecord]) -> None:
    d = config.d_model
    hd = config.head_dim
    qkv_dim = config.qkv_dim

    _check_shape(tensors, "emb.root", config.n_roots, d)
    _check_shape(tensors, "emb.pos", config.n_pos, d)
    if config.n_root_pos > 0:
        _check_shape(tensors, "emb.root_pos", config.n_root_pos, d)
    if config.n_morph > 0:
        _check_shape(tensors, "emb.morph", config.n_morph, d)
        _check_shape(tensors, "emb.slot", config.n_slot, d)
        _check_shape(tensors, "emb.ord", config.n_ord, d)
    _check_shape(tensors, "emb.mask", d, 1)
    _check_shape(tensors, "emb.norm", d, 1)

    for layer_idx in range(config.n_layers):
        p = f"layer.{layer_idx}"
        _check_shape(tensors, f"{p}.norm1", d, 1)
        _check_shape(tensors, f"{p}.qkv", qkv_dim, d)
        if config.qk_norm:
            _check_shape(tensors, f"{p}.q_norm", hd, 1)
            _check_shape(tensors, f"{p}.k_norm", hd, 1)
        if config.attn_gate:
            _check_shape(tensors, f"{p}.w_gate", config.n_heads, d)
            _check_shape(tensors, f"{p}.b_gate", config.n_heads, 1)
        if config.diff_attn:
            _check_shape(tensors, f"{p}.w_lambda", config.n_heads, d)
            _check_shape(tensors, f"{p}.b_lambda", config.n_heads, 1)
        _check_shape(tensors, f"{p}.o_proj", d, d)
        _check_shape(tensors, f"{p}.norm2", d, 1)
        _check_shape(tensors, f"{p}.w_gate_up", 2 * config.d_ff, d)
        _check_shape(tensors, f"{p}.w_down", d, config.d_ff)

    _check_shape(tensors, "final_norm", d, 1)
    _check_shape(tensors, "head.pos_w", config.n_pos, d)
    _check_shape(tensors, "head.pos_b", config.n_pos, 1)

    found_cond = False
    for prefix in ("cond_pos", "head.cond_pos"):
        if f"{prefix}.0.weight" in tensors:
            _check_shape(tensors, f"{prefix}.0.weight", d, d)
            if f"{prefix}.0.bias" in tensors:
                _check_shape(tensors, f"{prefix}.0.bias", d, 1)
            _check_shape(tensors, f"{prefix}.2.weight", d, d)
            if f"{prefix}.2.bias" in tensors:
                _check_shape(tensors, f"{prefix}.2.bias", d, 1)
            found_cond = True
            break
    if not found_cond:
        for prefix in ("cond_pos", "head.cond_pos"):
            if f"{prefix}.weight" in tensors:
                _check_shape(tensors, f"{prefix}.weight", d, d)
                if f"{prefix}.bias" in tensors:
                    _check_shape(tensors, f"{prefix}.bias", d, 1)
                found_cond = True
                break
    if not found_cond:
        _check_shape(tensors, "head.cond_pos_w", d, d)

    _check_shape(tensors, "head.root_proj_w", d, d)
    _check_shape(tensors, "head.root_b", config.n_roots, 1)
    if not config.tie_root_out:
        _check_shape(tensors, "head.root_out_w", config.n_roots, d)
    _check_shape(tensors, "head.cond_aff_w1", d, 2 * d)
    _check_shape(tensors, "head.cond_aff_w2", d, d)
    _check_shape(tensors, "head.excl_w", config.n_excl_logits, d)
    _check_shape(tensors, "head.excl_b", config.n_excl_logits, 1)
    _check_shape(tensors, "head.rep_w", config.n_rep, d)
    _check_shape(tensors, "head.rep_b", config.n_rep, 1)


def parse_pgmlm1(data: bytes | bytearray | memoryview) -> PGMLM1Archive:
    """Pure-Python parser for the ``PGMLM1`` v1 binary format."""
    r = _ByteReader(data)
    magic = r.take(6, "magic")
    if magic != MAGIC:
        raise ValueError(f"invalid PGMLM1 magic header: {magic!r}")
    (version,) = r.unpack("<H", "version")
    if version != VERSION:
        raise ValueError(f"unsupported PGMLM1 version: {version}")
    grammar_hash = r.take(32, "grammar_hash")
    vocab_hash = r.take(32, "vocab_hash")
    hdr = r.unpack("<14I", "header")
    (
        d_model,
        n_layers,
        n_heads,
        d_ff,
        max_seq_len,
        n_roots,
        n_pos,
        n_root_pos,
        n_morph,
        n_slot,
        n_ord,
        n_excl_logits,
        n_rep,
        flags,
    ) = hdr
    if flags & ~KNOWN_FLAGS:
        raise ValueError(f"unknown flag bits: {flags & ~KNOWN_FLAGS:#x}")
    rope_base, norm_eps, n_tensors = r.unpack("<ffI", "header_floats")
    if n_tensors > MAX_TENSORS:
        raise ValueError(f"n_tensors={n_tensors} exceeds {MAX_TENSORS}")

    config = PGMLM1Config(
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        max_seq_len=max_seq_len,
        n_roots=n_roots,
        n_pos=n_pos,
        n_root_pos=n_root_pos,
        n_morph=n_morph,
        n_slot=n_slot,
        n_ord=n_ord,
        n_excl_logits=n_excl_logits,
        n_rep=n_rep,
        qk_norm=bool(flags & FLAG_QK_NORM),
        attn_gate=bool(flags & FLAG_ATTN_GATE),
        diff_attn=bool(flags & FLAG_DIFF_ATTN),
        tie_root_out=bool(flags & FLAG_TIE_ROOT_OUT),
        rope_base=rope_base,
        norm_eps=norm_eps,
    )
    config.validate()

    tensors: dict[str, TensorRecord] = {}
    total_weight_bytes = 0
    for _ in range(n_tensors):
        (name_len,) = r.unpack("<H", "name_len")
        name_bytes = r.take(name_len, "name")
        try:
            name = name_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("invalid UTF-8 tensor name") from exc
        if name in tensors:
            raise ValueError(f"duplicate tensor name: {name}")
        dtype, ndim, rows, cols = r.unpack("<BBII", "tensor_header")
        if ndim not in (1, 2):
            raise ValueError(f"invalid tensor ndim: {ndim} for {name}")
        if ndim == 1 and cols != 1:
            raise ValueError(f"{name}: 1D tensor has cols={cols}")
        total = rows * cols
        if dtype == DTYPE_F32:
            payload_bytes = total * 4
        elif dtype == DTYPE_I8_PER_ROW:
            payload_bytes = rows * 4 + total
        else:
            raise ValueError(f"unknown tensor dtype: {dtype} for {name}")
        total_weight_bytes += payload_bytes
        if total_weight_bytes > MAX_WEIGHT_BYTES:
            raise ValueError(
                f"weight payload {total_weight_bytes} bytes exceeds {MAX_WEIGHT_BYTES}"
            )

        if dtype == DTYPE_F32:
            raw = r.take(total * 4, "f32_data")
            arr = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"non-finite float in {name} (f32_data)")
            if ndim == 2:
                arr = arr.reshape(rows, cols)
            tensors[name] = TensorRecord(
                name=name, dtype=dtype, ndim=ndim, rows=rows, cols=cols, data=arr
            )
        else:
            raw_scales = r.take(rows * 4, "i8_scales")
            scales = np.frombuffer(raw_scales, dtype="<f4").astype(np.float32, copy=True)
            if not np.all(np.isfinite(scales)):
                raise ValueError(f"non-finite float in {name} (i8_scales)")
            raw_q = r.take(total, "i8_data")
            q = np.frombuffer(raw_q, dtype=np.int8).copy()
            if ndim == 2:
                q = q.reshape(rows, cols)
            tensors[name] = TensorRecord(
                name=name, dtype=dtype, ndim=ndim, rows=rows, cols=cols, data=q, scales=scales
            )

    if r.pos != len(r.buf):
        raise ValueError(f"{len(r.buf) - r.pos} unexpected trailing bytes")

    return PGMLM1Archive(
        version=version,
        grammar_hash=grammar_hash,
        vocab_hash=vocab_hash,
        config=config,
        tensors=tensors,
    )


def validate_pgmlm1(
    source: Path | str | bytes | bytearray | memoryview,
    *,
    expected_grammar_hash: bytes | None = None,
    expected_vocab_hash: bytes | None = None,
) -> PGMLM1Archive:
    """Parse and validate a ``PGMLM1`` v1 file or byte buffer."""
    raw = Path(source).read_bytes() if isinstance(source, (str, Path)) else source
    arch = parse_pgmlm1(raw)
    if expected_grammar_hash is not None and arch.grammar_hash != expected_grammar_hash:
        raise ValueError(
            f"grammar_hash mismatch: expected {expected_grammar_hash.hex()}, "
            f"got {arch.grammar_hash.hex()}"
        )
    if expected_vocab_hash is not None and arch.vocab_hash != expected_vocab_hash:
        raise ValueError(
            f"vocab_hash mismatch: expected {expected_vocab_hash.hex()}, "
            f"got {arch.vocab_hash.hex()}"
        )
    _validate_archive_tensors(arch.config, arch.tensors)
    return arch


def _apply_ema_shadow(
    state_dict: Mapping[str, Any], ema_shadow: Mapping[str, Any]
) -> dict[str, Any]:
    merged = dict(state_dict)
    for k, v in ema_shadow.items():
        if k in merged:
            merged[k] = v
    return merged


def export_checkpoint(
    ckpt_path: Path | str,
    out_path: Path | str,
    *,
    dtype: str = "i8",
    grammar_hash: bytes = ZERO_HASH,
    vocab_hash: bytes = ZERO_HASH,
    use_ema: bool = False,
    validate: bool = True,
) -> dict[str, Any]:
    """Load a PyTorch checkpoint and export it as a validated ``PGMLM1`` v1 binary file."""
    import torch

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    if hasattr(cfg, "__dict__") and not isinstance(cfg, Mapping):
        cfg = vars(cfg)
    vocab = ckpt.get("vocab")
    sd = ckpt["state_dict"]
    if use_ema and ckpt.get("ema_shadow"):
        sd = _apply_ema_shadow(sd, ckpt["ema_shadow"])

    tensors = extract_pgmlm1_tensors(sd, cfg)
    config = build_pgmlm1_config(cfg, tensors, vocab)
    blob = serialize_pgmlm1(
        config,
        tensors,
        dtype=dtype,
        grammar_hash=grammar_hash,
        vocab_hash=vocab_hash,
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(blob)

    if validate:
        validate_pgmlm1(
            blob,
            expected_grammar_hash=grammar_hash,
            expected_vocab_hash=vocab_hash,
        )

    return {
        "bytes": len(blob),
        "dtype": dtype,
        "n_tensors": len(tensors),
        "mono_params": int(sum(int(v.size) for v in tensors.values())),
        "d_model": config.d_model,
        "n_layers": config.n_layers,
        "n_heads": config.n_heads,
        "d_ff": config.d_ff,
        "n_roots": config.n_roots,
        "n_pos": config.n_pos,
        "flags": config.flags,
        "grammar_hash": grammar_hash.hex(),
        "vocab_hash": vocab_hash.hex(),
        "out": str(out),
    }


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    ap = argparse.ArgumentParser(
        prog="python -m pangloss_transformer.export.pgmlm1",
        description=(
            "Export a trained compact masked-morpheme transformer checkpoint "
            "to PGMLM1 v1 (F32 or symmetric per-row INT8)."
        ),
    )
    ap.add_argument("--ckpt", required=True, help="Path to PyTorch .pt checkpoint.")
    ap.add_argument("--out", required=True, help="Destination .pgmlm1 file path.")
    ap.add_argument("--dtype", choices=("f32", "i8"), default="i8", help="Weight dtype.")
    ap.add_argument(
        "--grammar-hash",
        default=None,
        help="Grammar semantic hash (64-hex SHA-256, optional 'sha256:' prefix, or raw string).",
    )
    ap.add_argument(
        "--vocab-hash",
        default=None,
        help="Inventory digest (64-hex SHA-256, optional 'sha256:' prefix).",
    )
    ap.add_argument("--use-ema", action="store_true", help="Export ema_shadow weights if present.")
    ap.add_argument("--no-validate", action="store_true", help="Skip round-trip validation.")
    args = ap.parse_args(argv)

    g_hash = resolve_grammar_hash(args.grammar_hash) if args.grammar_hash else ZERO_HASH
    v_hash = resolve_vocab_hash(args.vocab_hash) if args.vocab_hash else ZERO_HASH

    summary = export_checkpoint(
        args.ckpt,
        args.out,
        dtype=args.dtype,
        grammar_hash=g_hash,
        vocab_hash=v_hash,
        use_ema=args.use_ema,
        validate=not args.no_validate,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
