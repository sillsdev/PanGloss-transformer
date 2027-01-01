"""Python bridge and pure-Python ``.safetensors`` reader for ``pg-fast-shard``.

Provides:
- ``find_pg_fast_shard``: locate a built ``pg-fast-shard`` binary (env, PATH, or cargo target).
- ``read_safetensors`` / ``write_safetensors``: zero-dependency NumPy/Python ``.safetensors`` I/O
  with an optional fast path using the ``safetensors`` package when installed.
- ``export_feature_overrides``: serialize spaCy ``symbol_ids`` and ``lexeme_norm`` tables for
  100% bit-exact parity with ``spacy.Doc.to_array``.
- ``hash_tokens_rust``: invoke ``pg-fast-shard hash-tokens`` and load packed tensor arrays.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pangloss_transformer.fast_parse._constants import (
    DEFAULT_HASH_SEEDS,
    DEFAULT_TABLE_ROWS,
)

_ST_DTYPE_TO_NP: dict[str, np.dtype[Any]] = {
    "BOOL": np.dtype("bool"),
    "U8": np.dtype("<u1"),
    "I8": np.dtype("<i1"),
    "I16": np.dtype("<i2"),
    "U16": np.dtype("<u2"),
    "I32": np.dtype("<i4"),
    "U32": np.dtype("<u4"),
    "I64": np.dtype("<i8"),
    "U64": np.dtype("<u8"),
    "F16": np.dtype("<f2"),
    "F32": np.dtype("<f4"),
    "F64": np.dtype("<f8"),
}
_NP_DTYPE_TO_ST: dict[str, str] = {
    np.dtype(dt).str: code for code, dt in _ST_DTYPE_TO_NP.items()
}
_NP_DTYPE_TO_ST["|b1"] = "BOOL"
_NP_DTYPE_TO_ST["|u1"] = "U8"
_NP_DTYPE_TO_ST["|i1"] = "I8"

_MAX_HEADER_BYTES = 100 * 1024 * 1024

try:
    from safetensors import numpy as _st_numpy  # type: ignore[import-not-found]
    from safetensors import safe_open as _st_safe_open  # type: ignore[import-not-found]

    _HAS_SAFETENSORS_PKG = True
except ImportError:  # pragma: no cover - exercised in core CI without safetensors
    _st_numpy = None
    _st_safe_open = None
    _HAS_SAFETENSORS_PKG = False


def _is_int_not_bool(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def read_safetensors_pure(
    path: str | Path,
    *,
    return_metadata: bool = False,
) -> dict[str, np.ndarray] | tuple[dict[str, np.ndarray], dict[str, str]]:
    """Read a ``.safetensors`` file into NumPy arrays using only stdlib + NumPy."""
    file_path = Path(path)
    raw = file_path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"safetensors file too short ({len(raw)} bytes): {file_path}")

    (header_len,) = struct.unpack_from("<Q", raw, 0)
    if header_len > _MAX_HEADER_BYTES or 8 + header_len > len(raw):
        raise ValueError(f"invalid safetensors header length {header_len} in {file_path}")

    header_bytes = raw[8 : 8 + header_len]
    header = json.loads(header_bytes.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("safetensors header must be a JSON object")

    payload = memoryview(raw)[8 + header_len :]
    payload_len = len(payload)
    metadata: dict[str, str] = {}
    tensors: dict[str, np.ndarray] = {}

    for name, entry in header.items():
        if name == "__metadata__":
            if isinstance(entry, dict):
                metadata = {str(k): str(v) for k, v in entry.items()}
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"invalid tensor header entry for {name!r}")
        dtype_code = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if dtype_code not in _ST_DTYPE_TO_NP:
            raise ValueError(f"unsupported safetensors dtype {dtype_code!r} for {name!r}")
        if not isinstance(shape, list) or not all(
            _is_int_not_bool(d) and d >= 0 for d in shape
        ):
            raise ValueError(f"invalid shape {shape!r} for {name!r}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(_is_int_not_bool(o) and o >= 0 for o in offsets)
        ):
            raise ValueError(f"invalid data_offsets {offsets!r} for {name!r}")
        start, end = offsets
        if start > end or end > payload_len:
            raise ValueError(
                f"data_offsets [{start}, {end}] out of range (payload={payload_len}) for {name!r}"
            )

        np_dtype = _ST_DTYPE_TO_NP[dtype_code]
        n_elems = 1
        for dim in shape:
            n_elems *= dim
        expected_bytes = n_elems * np_dtype.itemsize
        if end - start != expected_bytes:
            raise ValueError(
                f"byte length mismatch for {name!r}: header says {end - start}, "
                f"shape {shape} * {np_dtype.itemsize} = {expected_bytes}"
            )
        if n_elems == 0:
            tensors[name] = np.empty(shape, dtype=np_dtype)
        else:
            arr = np.frombuffer(payload[start:end], dtype=np_dtype).reshape(shape)
            tensors[name] = arr.copy()

    if return_metadata:
        return tensors, metadata
    return tensors


def read_safetensors(
    path: str | Path,
    *,
    use_safetensors_pkg: bool = True,
    return_metadata: bool = False,
) -> dict[str, np.ndarray] | tuple[dict[str, np.ndarray], dict[str, str]]:
    """Load a ``.safetensors`` file, preferring the ``safetensors`` package when installed."""
    if use_safetensors_pkg and _HAS_SAFETENSORS_PKG:
        if return_metadata and _st_safe_open is not None:
            with _st_safe_open(str(path), framework="numpy") as fh:
                raw_meta = fh.metadata() or {}
                meta = {str(k): str(v) for k, v in raw_meta.items()}
                tensors = {k: fh.get_tensor(k) for k in fh.keys()}
            return tensors, meta
        loaded = dict(_st_numpy.load_file(str(path)))
        if return_metadata:
            return loaded, {}
        return loaded
    return read_safetensors_pure(path, return_metadata=return_metadata)


def write_safetensors_pure(
    path: str | Path,
    tensors: Mapping[str, np.ndarray],
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Write NumPy arrays to a spec-compliant, 8-byte-aligned ``.safetensors`` file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    chunks: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        name_str = str(name)
        if name_str == "__metadata__":
            raise ValueError("tensor name '__metadata__' is reserved by the safetensors format")
        contig = np.ascontiguousarray(arr)
        dt_key = (
            contig.dtype.newbyteorder("<").str
            if contig.dtype.itemsize > 1
            else contig.dtype.str
        )
        if dt_key not in _NP_DTYPE_TO_ST:
            raise ValueError(f"unsupported numpy dtype {contig.dtype} for tensor {name!r}")
        st_dtype = _NP_DTYPE_TO_ST[dt_key]
        raw_bytes = contig.astype(contig.dtype.newbyteorder("<"), copy=False).tobytes()
        end = offset + len(raw_bytes)
        header[name_str] = {
            "dtype": st_dtype,
            "shape": [int(d) for d in contig.shape],
            "data_offsets": [offset, end],
        }
        chunks.append(raw_bytes)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    if pad:
        header_bytes += b" " * pad

    with out_path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for chunk in chunks:
            fh.write(chunk)
    return out_path


def find_pg_fast_shard(binary_path: str | Path | None = None) -> Path | None:
    """Locate the ``pg-fast-shard`` executable, returning ``None`` if not built/installed."""
    if binary_path is not None:
        p = Path(binary_path)
        return p if p.is_file() and os.access(p, os.X_OK) else None

    env_path = os.environ.get("PG_FAST_SHARD_BIN")
    if env_path:
        p = Path(env_path)
        if p.is_file() and os.access(p, os.X_OK):
            return p

    which = shutil.which("pg-fast-shard")
    if which:
        return Path(which)

    exe_names = ("pg-fast-shard.exe", "pg-fast-shard") if sys.platform == "win32" else (
        "pg-fast-shard",
    )
    repo_root = Path(__file__).resolve().parents[3]
    for profile in ("release", "debug"):
        for exe_name in exe_names:
            cand = repo_root / "rust" / "pg-fast-shard" / "target" / profile / exe_name
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand
    return None


def _escape_tsv_field(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("\t", "\\t")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )


def export_feature_overrides(
    path: str | Path,
    symbol_ids: Mapping[str, int] | None = None,
    lexeme_norm: Mapping[int, int] | None = None,
) -> Path:
    """Write ``symbol_ids`` and ``lexeme_norm`` overrides in ``pg-fast-shard`` TSV format."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    if symbol_ids:
        for text, sym_id in symbol_ids.items():
            lines.append(f"S\t{_escape_tsv_field(text)}\t{int(sym_id)}")
    if lexeme_norm:
        for k, v in lexeme_norm.items():
            lines.append(f"N\t{int(k)}\t{int(v)}")
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out_path


def decode_token_strings(batch: Mapping[str, np.ndarray]) -> list[list[str]]:
    """Decode per-sentence token lists from ``tok_bytes``, ``tok_offsets``, ``sent_offsets``."""
    tok_bytes = batch["tok_bytes"].tobytes()
    tok_offsets = batch["tok_offsets"]
    sent_offsets = batch["sent_offsets"]
    sentences: list[list[str]] = []
    for s in range(len(sent_offsets) - 1):
        t0 = int(sent_offsets[s])
        t1 = int(sent_offsets[s + 1])
        toks = [
            tok_bytes[int(tok_offsets[t]) : int(tok_offsets[t + 1])].decode("utf-8")
            for t in range(t0, t1)
        ]
        sentences.append(toks)
    return sentences


def split_batch_by_sentence(
    batch: Mapping[str, np.ndarray],
    key: str = "feat_ids",
) -> list[np.ndarray]:
    """Slice a packed CSR tensor (default ``feat_ids``) into per-sentence arrays."""
    arr = batch[key]
    sent_offsets = batch["sent_offsets"]
    return [
        arr[int(sent_offsets[s]) : int(sent_offsets[s + 1])]
        for s in range(len(sent_offsets) - 1)
    ]


def hash_tokens_rust(
    lines: Sequence[str] | Sequence[Sequence[str]],
    *,
    lang: str = "en",
    pretokenized: bool = False,
    dedup: bool = False,
    combined_offsets: bool = False,
    include_raw: bool = False,
    min_tokens: int = 0,
    max_tokens: int = 0,
    drop_empty: bool = False,
    seeds: Sequence[int] = DEFAULT_HASH_SEEDS,
    table_rows: Sequence[int] = DEFAULT_TABLE_ROWS,
    symbol_ids: Mapping[str, int] | None = None,
    lexeme_norm: Mapping[int, int] | None = None,
    binary_path: str | Path | None = None,
    use_safetensors_pkg: bool = True,
) -> dict[str, np.ndarray]:
    """Run ``pg-fast-shard hash-tokens`` and return the loaded NumPy tensor dictionary."""
    exe = find_pg_fast_shard(binary_path)
    if exe is None:
        raise FileNotFoundError(
            "pg-fast-shard binary not found; build rust/pg-fast-shard with "
            "'cargo build --release --offline' or pass binary_path."
        )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        in_path = tmp_dir / "input.txt"
        out_path = tmp_dir / "out.safetensors"

        sep_flag: str | None = None
        if pretokenized:
            formatted: list[str] = []
            for item in lines:
                if isinstance(item, str):
                    if "\n" in item or "\r" in item:
                        raise ValueError("pretokenized lines must not contain CR/LF characters")
                    formatted.append(item)
                else:
                    for tok in item:
                        if any(ch in tok for ch in ("\t", "\n", "\r")):
                            raise ValueError(
                                f"pretokenized token contains forbidden delimiter char: {tok!r}"
                            )
                    formatted.append("\t".join(item))
                    sep_flag = "\\t"
            in_path.write_text("\n".join(formatted) + ("\n" if formatted else ""), encoding="utf-8")
        else:
            raw_lines = [str(item) for item in lines]
            in_path.write_text("\n".join(raw_lines) + ("\n" if raw_lines else ""), encoding="utf-8")

        cmd = [
            str(exe),
            "hash-tokens",
            "--input",
            str(in_path),
            "--output",
            str(out_path),
            "--lang",
            str(lang),
            "--seeds",
            ",".join(str(int(s)) for s in seeds),
            "--rows",
            ",".join(str(int(r)) for r in table_rows),
        ]
        if pretokenized:
            cmd.append("--pretokenized")
            if sep_flag is not None:
                cmd.extend(["--sep", sep_flag])
        if dedup:
            cmd.append("--dedup")
        if combined_offsets:
            cmd.append("--combined-offsets")
        if include_raw:
            cmd.append("--include-raw")
        if min_tokens > 0:
            cmd.extend(["--min-tokens", str(int(min_tokens))])
        if max_tokens > 0:
            cmd.extend(["--max-tokens", str(int(max_tokens))])
        if drop_empty:
            cmd.append("--drop-empty")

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

        return read_safetensors(out_path, use_safetensors_pkg=use_safetensors_pkg)
