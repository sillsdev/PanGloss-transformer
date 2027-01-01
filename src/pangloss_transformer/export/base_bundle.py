"""Canonical universal base-model bundle exporter, loader, and registry client.

Bundle layout (zero pickle, safetensors + JSON)::

    <bundle_dir>/
      <name>.safetensors   # universal weights (delta_root stripped), fp16 or fp32
      config.json          # model architecture config dict
      schema.json          # schema identity + ufeat/uslot/uord counts
      manifest.json        # filenames, byte sizes, SHA-256 digests, schema identity

This module is strictly torch-free at import time so ``pg-transformer pull-base``
and bundle loading/verification run cleanly without PyTorch installed.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
from http.client import HTTPException
from pathlib import Path
from typing import Any

import numpy as np

from ..corpus.manifest import compute_file_sha256
from ..fast_parse.rust_frontend import read_safetensors_pure, write_safetensors_pure
from ..schema.pangloss_u_v2 import (
    SCHEMA_DIGEST,
    SCHEMA_VERSION,
    UFEAT_V2_DIM,
    UORD_VOCAB_SIZE,
    USLOT_VOCAB_SIZE,
    validate_schema_identity,
)

BASE_BUNDLE_FORMAT = "pg-base-bundle-v1"
REGISTRY_VERSION = 1
ALLOWED_BUNDLE_DTYPES: tuple[str, ...] = ("fp16", "fp32")
DEFAULT_REGISTRY_PATH = Path("models/registry.json")

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_HEX_64_RE = re.compile(r"^[0-9a-f]{64}$")
_DOWNLOAD_CHUNK_BYTES = 1024 * 1024
_DEFAULT_TIMEOUT_SECONDS = 60

URLOpener = Callable[[str], Any]


@dataclass(frozen=True)
class RegistryFileEntry:
    """One downloadable artifact inside a registry base-model entry."""

    filename: str
    sha256: str
    urls: tuple[str, ...]
    size_bytes: int | None = None


@dataclass(frozen=True)
class RegistryModelEntry:
    """One published Stage 2 universal base-model entry in ``registry.json``."""

    name: str
    schema_version: str
    schema_digest: str
    files: dict[str, RegistryFileEntry]
    version: str = ""
    dtype: str = "fp16"
    description: str = ""


@dataclass(frozen=True)
class BaseModelRegistry:
    """Parsed and validated ``models/registry.json`` catalog."""

    registry_version: int
    models: dict[str, RegistryModelEntry]


def default_cache_dir() -> Path:
    """Return the default local cache root ``~/.cache/pangloss-transformer/bases``."""
    return Path.home() / ".cache" / "pangloss-transformer" / "bases"


def resolve_default_registry_path(registry_path: str | Path | None = None) -> Path:
    """Resolve ``registry_path``, falling back to repo ``models/registry.json``."""
    if registry_path is not None:
        return Path(registry_path)
    cwd_candidate = DEFAULT_REGISTRY_PATH
    if cwd_candidate.is_file():
        return cwd_candidate
    return Path(__file__).resolve().parents[3] / DEFAULT_REGISTRY_PATH


def _validate_simple_name(name: str, *, label: str = "name") -> str:
    if not isinstance(name, str):
        raise ValueError(f"{label} must be a string, got {type(name).__name__}")
    clean = name.strip()
    if (
        not clean
        or clean in (".", "..")
        or "/" in clean
        or "\\" in clean
        or "\x00" in clean
        or not _SAFE_NAME_RE.match(clean)
    ):
        raise ValueError(
            f"{label} must be a simple identifier matching [A-Za-z0-9][A-Za-z0-9._-]*, "
            f"got {name!r}"
        )
    return clean


def _validate_filename(filename: str, *, context: str) -> str:
    if not isinstance(filename, str) or not filename or filename in (".", ".."):
        raise ValueError(f"{context}: invalid filename {filename!r}")
    if filename != filename.strip():
        raise ValueError(
            f"{context}: filename must not have leading or trailing whitespace: {filename!r}"
        )
    if (
        "/" in filename
        or "\\" in filename
        or ":" in filename
        or any(ord(ch) < 32 or 0x7F <= ord(ch) <= 0x9F for ch in filename)
    ):
        raise ValueError(
            f"{context}: filename must not contain path separators, ':', or control chars: "
            f"{filename!r}"
        )
    if Path(filename).name != filename:
        raise ValueError(f"{context}: invalid filename {filename!r}")
    return filename


def _normalize_sha256(raw: Any, *, context: str) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"{context}: sha256 must be a string, got {type(raw).__name__}")
    val = raw.strip().lower()
    if val.startswith("sha256:"):
        val = val[len("sha256:") :]
    if not _HEX_64_RE.match(val):
        raise ValueError(f"{context}: invalid SHA-256 hex digest {raw!r}")
    return val


def _validate_https_url(url: str, *, context: str) -> str:
    if not isinstance(url, str) or not url.strip():
        raise ValueError(f"{context}: URL must be a non-empty string")
    clean = url.strip()
    parsed = urllib.parse.urlsplit(clean)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise ValueError(f"{context}: only https:// URLs with a host are allowed, got {url!r}")
    return clean


def _is_delta_root_key(key: str) -> bool:
    return (
        key == "delta_root"
        or key.startswith("delta_root.")
        or key.endswith(".delta_root")
        or ".delta_root." in key
    )


def _normalize_config(raw_cfg: Any) -> dict[str, Any]:
    if raw_cfg is None:
        return {}
    if is_dataclass(raw_cfg) and not isinstance(raw_cfg, type):
        cfg_dict = asdict(raw_cfg)
    elif isinstance(raw_cfg, Mapping):
        cfg_dict = dict(raw_cfg)
    elif hasattr(raw_cfg, "__dict__"):
        cfg_dict = dict(vars(raw_cfg))
    else:
        raise TypeError(
            f"config must be a mapping, dataclass, or None, got {type(raw_cfg).__name__}"
        )
    # Fail fast if config contains non-JSON-serializable objects.
    json.dumps(cfg_dict, ensure_ascii=False)
    return cfg_dict


def _normalize_counts(
    raw: Any,
    *,
    expected_len: int,
    field_name: str,
) -> list[int] | None:
    if raw is None:
        return None
    if hasattr(raw, "detach") and hasattr(raw, "cpu") and hasattr(raw, "tolist"):
        arr_obj = raw.detach().cpu().tolist()
    elif isinstance(raw, np.ndarray):
        if raw.ndim != 1:
            raise ValueError(f"{field_name} must be 1D, got shape {raw.shape}")
        if raw.dtype.kind not in ("i", "u"):
            raise ValueError(f"{field_name} must have integer dtype, got {raw.dtype}")
        arr_obj = raw.tolist()
    elif isinstance(raw, Sequence) and not isinstance(raw, str | bytes | bytearray):
        arr_obj = list(raw)
    else:
        raise ValueError(
            f"{field_name} must be a 1D integer sequence/array/tensor or None, "
            f"got {type(raw).__name__}"
        )

    if len(arr_obj) != expected_len:
        raise ValueError(
            f"{field_name} length mismatch: got {len(arr_obj)}, expected {expected_len}"
        )
    out: list[int] = []
    for idx, val in enumerate(arr_obj):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(
                f"{field_name}[{idx}] must be a non-negative int, got {val!r}"
            )
        out.append(val)
    return out


def _tensor_to_numpy(value: Any, *, target_dtype: str) -> np.ndarray:
    if isinstance(value, np.ndarray):
        arr = value
    elif hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        tensor = value.detach().cpu()
        if hasattr(tensor, "is_floating_point") and bool(tensor.is_floating_point()):
            if target_dtype == "fp16":
                # Promote bfloat16 to float32 before numpy conversion so the overflow
                # check detects newly created infs without importing torch here.
                if "bfloat16" in str(getattr(tensor, "dtype", "")):
                    arr = tensor.float().numpy()
                else:
                    arr = tensor.numpy()
            else:
                arr = tensor.float().numpy()
        else:
            arr = tensor.numpy()
    else:
        arr = np.asarray(value)

    if np.issubdtype(arr.dtype, np.floating):
        if target_dtype == "fp16":
            already_inf = np.isinf(arr)
            with np.errstate(over="ignore"):
                casted = arr.astype(np.float16, copy=False)
            if np.any(np.isinf(casted) & ~already_inf):
                raise ValueError(
                    "fp16 cast overflowed finite float values to inf (|x| > 65504)"
                )
            arr = casted
        else:
            arr = arr.astype(np.float32, copy=False)
    return np.ascontiguousarray(arr)


def _atomic_replace_dir(stage_dir: Path, dst_dir: Path) -> None:
    backup_dir = dst_dir.parent / f".{dst_dir.name}.bak.{os.getpid()}"
    if dst_dir.exists():
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        dst_dir.rename(backup_dir)
        try:
            stage_dir.rename(dst_dir)
        except BaseException:
            backup_dir.rename(dst_dir)
            raise
        shutil.rmtree(backup_dir, ignore_errors=True)
    else:
        stage_dir.rename(dst_dir)


def _write_json(path: Path, payload: Mapping[str, Any], *, sort_keys: bool = False) -> None:
    text = json.dumps(payload, indent=2, sort_keys=sort_keys, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")


def _read_json_mapping(path: Path, *, context: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{context}: missing file {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{context}: invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{context}: expected JSON object in {path}")
    return data


def _require_schema_fields(
    mapping: Mapping[str, Any],
    *,
    context: str,
) -> tuple[str, str]:
    sv = mapping.get("schema_version")
    sd = mapping.get("schema_digest")
    if not isinstance(sv, str) or not sv.strip():
        raise ValueError(f"{context}: missing or invalid 'schema_version'")
    if not isinstance(sd, str) or not sd.strip():
        raise ValueError(f"{context}: missing or invalid 'schema_digest'")
    validate_schema_identity(sv, sd, context=context)
    return sv, sd


def _load_ckpt_or_state(
    ckpt_or_state: str | Path | Mapping[str, Any],
    *,
    config: Any = None,
    ufeat_counts: Any = None,
    uslot_counts: Any = None,
    uord_counts: Any = None,
) -> tuple[Mapping[str, Any], Any, Any, Any, Any]:
    if isinstance(ckpt_or_state, str | Path):
        ckpt_path = Path(ckpt_or_state)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"checkpoint file not found: {ckpt_path}")
        import torch  # lazy import: keep base_bundle torch-free unless reading a .pt file

        obj = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if not isinstance(obj, Mapping):
            raise ValueError(
                f"checkpoint {ckpt_path} must deserialize to a mapping, got {type(obj).__name__}"
            )
    elif isinstance(ckpt_or_state, Mapping):
        obj = ckpt_or_state
    else:
        raise TypeError(
            "ckpt_or_state must be a checkpoint path or mapping, "
            f"got {type(ckpt_or_state).__name__}"
        )

    is_envelope = "model_state" in obj or "state_dict" in obj
    if is_envelope:
        validate_schema_identity(
            obj.get("schema_version"),
            obj.get("schema_digest"),
            context="export_base_bundle",
        )
        raw_state = obj["model_state"] if "model_state" in obj else obj["state_dict"]
        raw_cfg = config if config is not None else obj.get("cfg")
        raw_ufeat = ufeat_counts if ufeat_counts is not None else obj.get("ufeat_counts")
        raw_uslot = uslot_counts if uslot_counts is not None else obj.get("uslot_counts")
        raw_uord = uord_counts if uord_counts is not None else obj.get("uord_counts")
    else:
        raw_state = obj
        raw_cfg = config
        raw_ufeat = ufeat_counts
        raw_uslot = uslot_counts
        raw_uord = uord_counts

    if not isinstance(raw_state, Mapping):
        raise ValueError(
            f"state dict must be a mapping, got {type(raw_state).__name__}"
        )
    return raw_state, raw_cfg, raw_ufeat, raw_uslot, raw_uord


def export_base_bundle(
    ckpt_or_state: str | Path | Mapping[str, Any],
    out_dir: str | Path,
    *,
    dtype: str = "fp16",
    name: str = "base",
    config: Any = None,
    ufeat_counts: Any = None,
    uslot_counts: Any = None,
    uord_counts: Any = None,
) -> Path:
    """Export a universal base-model bundle (safetensors + JSON, zero pickle).

    Strips pretraining-only ``delta_root`` parameters (exact ``delta_root`` and
    any ``delta_root.*`` / ``*.delta_root`` keys), casts floating universal
    tensors to ``dtype`` (``"fp16"`` or ``"fp32"``), and writes
    ``<name>.safetensors``, ``config.json``, ``schema.json``, and
    ``manifest.json`` atomically into ``out_dir``.
    """
    if dtype not in ALLOWED_BUNDLE_DTYPES:
        raise ValueError(
            f"unsupported dtype {dtype!r}; expected one of {ALLOWED_BUNDLE_DTYPES}"
        )
    clean_name = _validate_simple_name(name, label="name")
    raw_state, raw_cfg, raw_ufeat, raw_uslot, raw_uord = _load_ckpt_or_state(
        ckpt_or_state,
        config=config,
        ufeat_counts=ufeat_counts,
        uslot_counts=uslot_counts,
        uord_counts=uord_counts,
    )

    exported_tensors: dict[str, np.ndarray] = {}
    stripped_keys: list[str] = []
    for raw_key, raw_val in raw_state.items():
        key = str(raw_key)
        if _is_delta_root_key(key):
            stripped_keys.append(key)
            continue
        exported_tensors[key] = _tensor_to_numpy(raw_val, target_dtype=dtype)

    if not exported_tensors:
        raise ValueError("no universal tensors remained after stripping delta_root keys")

    config_dict = _normalize_config(raw_cfg)
    schema_dict: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "schema_digest": SCHEMA_DIGEST,
        "ufeat_counts": _normalize_counts(
            raw_ufeat, expected_len=UFEAT_V2_DIM, field_name="ufeat_counts"
        ),
        "uslot_counts": _normalize_counts(
            raw_uslot, expected_len=USLOT_VOCAB_SIZE, field_name="uslot_counts"
        ),
        "uord_counts": _normalize_counts(
            raw_uord, expected_len=UORD_VOCAB_SIZE, field_name="uord_counts"
        ),
    }

    out_path = Path(out_dir)
    if out_path.exists() and not out_path.is_dir():
        raise NotADirectoryError(f"output path exists and is not a directory: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{out_path.name}.tmp.", dir=out_path.parent))

    weights_filename = f"{clean_name}.safetensors"
    try:
        weights_path = stage_dir / weights_filename
        config_path = stage_dir / "config.json"
        schema_path = stage_dir / "schema.json"
        manifest_path = stage_dir / "manifest.json"

        write_safetensors_pure(
            weights_path,
            exported_tensors,
            metadata={
                "format": BASE_BUNDLE_FORMAT,
                "name": clean_name,
                "dtype": dtype,
                "schema_version": SCHEMA_VERSION,
                "schema_digest": SCHEMA_DIGEST,
            },
        )
        _write_json(config_path, config_dict, sort_keys=True)
        _write_json(schema_path, schema_dict)

        files_meta: dict[str, dict[str, Any]] = {}
        for fname in (weights_filename, "config.json", "schema.json"):
            fpath = stage_dir / fname
            files_meta[fname] = {
                "bytes": fpath.stat().st_size,
                "sha256": compute_file_sha256(fpath),
            }

        manifest: dict[str, Any] = {
            "format": BASE_BUNDLE_FORMAT,
            "name": clean_name,
            "dtype": dtype,
            "weights_file": weights_filename,
            "schema_version": SCHEMA_VERSION,
            "schema_digest": SCHEMA_DIGEST,
            "stripped_keys": sorted(stripped_keys),
            "files": files_meta,
        }
        _write_json(manifest_path, manifest)

        _atomic_replace_dir(stage_dir, out_path)
    except BaseException:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    return out_path


def load_base_bundle(
    bundle_dir: str | Path,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    """Verify and load a canonical base-model bundle (zero pickle).

    Validates ``manifest.json`` SHA-256 digests, byte sizes, and
    ``schema_version``/``schema_digest`` against the running build before
    returning ``(config_dict, state_dict, counts_dict)``.
    """
    bdir = Path(bundle_dir)
    if not bdir.is_dir():
        raise FileNotFoundError(f"base bundle directory not found: {bdir}")
    resolved_root = bdir.resolve()
    ctx = str(bdir)

    manifest = _read_json_mapping(bdir / "manifest.json", context=ctx)
    if manifest.get("format") != BASE_BUNDLE_FORMAT:
        raise ValueError(
            f"{ctx}: unsupported bundle format {manifest.get('format')!r}, "
            f"expected {BASE_BUNDLE_FORMAT!r}"
        )
    manifest_sv, manifest_sd = _require_schema_fields(manifest, context=f"{ctx}/manifest.json")

    weights_file = manifest.get("weights_file")
    if not isinstance(weights_file, str):
        raise ValueError(f"{ctx}/manifest.json: missing or invalid 'weights_file'")
    weights_name = _validate_filename(weights_file, context=f"{ctx}/manifest.json")

    files = manifest.get("files")
    if not isinstance(files, Mapping) or not files:
        raise ValueError(f"{ctx}/manifest.json: 'files' must be a non-empty mapping")

    for required in (weights_name, "config.json", "schema.json"):
        if required not in files:
            raise ValueError(f"{ctx}/manifest.json: missing required entry {required!r}")

    for raw_name, meta in files.items():
        fname = _validate_filename(str(raw_name), context=f"{ctx}/manifest.json")
        if not isinstance(meta, Mapping):
            raise ValueError(f"{ctx}/manifest.json: entry {fname!r} must be a mapping")
        expected_sha = _normalize_sha256(meta.get("sha256"), context=f"{ctx}/{fname}")
        expected_bytes = meta.get("bytes")
        if isinstance(expected_bytes, bool) or not isinstance(expected_bytes, int) or (
            expected_bytes < 0
        ):
            raise ValueError(
                f"{ctx}/manifest.json: entry {fname!r} has invalid byte size {expected_bytes!r}"
            )
        fpath = bdir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"{ctx}: missing bundle file {fname!r}")
        if resolved_root not in fpath.resolve().parents:
            raise ValueError(f"{ctx}: bundle file {fname!r} escapes bundle directory")
        actual_bytes = fpath.stat().st_size
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"{ctx}: byte size mismatch for {fname!r}: "
                f"got {actual_bytes}, expected {expected_bytes}"
            )
        actual_sha = compute_file_sha256(fpath)
        if actual_sha != expected_sha:
            raise ValueError(
                f"{ctx}: SHA-256 mismatch for {fname!r}: "
                f"got {actual_sha}, expected {expected_sha}"
            )

    schema_data = _read_json_mapping(bdir / "schema.json", context=ctx)
    schema_sv, schema_sd = _require_schema_fields(schema_data, context=f"{ctx}/schema.json")
    if schema_sv != manifest_sv or schema_sd != manifest_sd:
        raise ValueError(
            f"{ctx}: schema.json identity disagrees with manifest.json"
        )

    counts_dict: dict[str, list[int] | None] = {
        "ufeat_counts": _normalize_counts(
            schema_data.get("ufeat_counts"),
            expected_len=UFEAT_V2_DIM,
            field_name="ufeat_counts",
        ),
        "uslot_counts": _normalize_counts(
            schema_data.get("uslot_counts"),
            expected_len=USLOT_VOCAB_SIZE,
            field_name="uslot_counts",
        ),
        "uord_counts": _normalize_counts(
            schema_data.get("uord_counts"),
            expected_len=UORD_VOCAB_SIZE,
            field_name="uord_counts",
        ),
    }

    config_dict = _read_json_mapping(bdir / "config.json", context=ctx)
    state_dict, st_meta = read_safetensors_pure(bdir / weights_name, return_metadata=True)
    validate_schema_identity(
        st_meta.get("schema_version"),
        st_meta.get("schema_digest"),
        context=f"{ctx}/{weights_name}",
    )
    return config_dict, state_dict, counts_dict


def _parse_registry_file_entry(
    raw_name: str,
    raw_entry: Any,
    *,
    context: str,
) -> RegistryFileEntry:
    fname = _validate_filename(raw_name, context=context)
    if not isinstance(raw_entry, Mapping):
        raise ValueError(f"{context}/{fname}: entry must be a mapping")
    sha256 = _normalize_sha256(raw_entry.get("sha256"), context=f"{context}/{fname}")

    size_raw = raw_entry.get("bytes")
    if size_raw is None:
        size_bytes: int | None = None
    elif isinstance(size_raw, bool) or not isinstance(size_raw, int) or size_raw < 0:
        raise ValueError(f"{context}/{fname}: invalid 'bytes' value {size_raw!r}")
    else:
        size_bytes = size_raw

    raw_urls = raw_entry.get("urls")
    if raw_urls is None:
        primary = raw_entry.get("url")
        mirrors = raw_entry.get("mirrors") or ()
        if not isinstance(mirrors, Sequence) or isinstance(mirrors, str | bytes):
            raise ValueError(f"{context}/{fname}: 'mirrors' must be a list of URLs")
        url_candidates = ([primary] if primary is not None else []) + list(mirrors)
    elif isinstance(raw_urls, Sequence) and not isinstance(raw_urls, str | bytes):
        url_candidates = list(raw_urls)
    else:
        raise ValueError(f"{context}/{fname}: 'urls' must be a list of HTTPS URLs")

    if not url_candidates:
        raise ValueError(f"{context}/{fname}: must declare at least one HTTPS download URL")
    validated_urls = tuple(
        _validate_https_url(u, context=f"{context}/{fname}") for u in url_candidates
    )
    return RegistryFileEntry(
        filename=fname,
        sha256=sha256,
        urls=validated_urls,
        size_bytes=size_bytes,
    )


def load_registry(registry_path: str | Path | None = None) -> BaseModelRegistry:
    """Load and validate ``models/registry.json``."""
    path = resolve_default_registry_path(registry_path)
    data = _read_json_mapping(path, context=str(path))
    reg_ver = data.get("registry_version")
    if isinstance(reg_ver, bool) or reg_ver != REGISTRY_VERSION:
        raise ValueError(
            f"{path}: unsupported registry_version {reg_ver!r}, expected {REGISTRY_VERSION}"
        )
    raw_models = data.get("models")
    if not isinstance(raw_models, Mapping):
        raise ValueError(f"{path}: 'models' must be a mapping")

    models: dict[str, RegistryModelEntry] = {}
    for raw_name, raw_model in raw_models.items():
        name = _validate_simple_name(str(raw_name), label="model name")
        ctx = f"{path}:models.{name}"
        if not isinstance(raw_model, Mapping):
            raise ValueError(f"{ctx}: entry must be a mapping")
        sv = raw_model.get("schema_version")
        sd = raw_model.get("schema_digest")
        if not isinstance(sv, str) or not sv.strip():
            raise ValueError(f"{ctx}: missing or invalid 'schema_version'")
        if not isinstance(sd, str) or not sd.strip():
            raise ValueError(f"{ctx}: missing or invalid 'schema_digest'")
        raw_files = raw_model.get("files")
        if not isinstance(raw_files, Mapping) or not raw_files:
            raise ValueError(f"{ctx}: 'files' must be a non-empty mapping")
        files = {
            str(fn): _parse_registry_file_entry(str(fn), entry, context=ctx)
            for fn, entry in raw_files.items()
        }
        models[name] = RegistryModelEntry(
            name=name,
            schema_version=sv,
            schema_digest=sd,
            files=files,
            version=str(raw_model.get("version", "")),
            dtype=str(raw_model.get("dtype", "fp16")),
            description=str(raw_model.get("description", "")),
        )
    return BaseModelRegistry(registry_version=REGISTRY_VERSION, models=models)


def list_registry_models(
    registry_path: str | Path | None = None,
) -> list[RegistryModelEntry]:
    """Return registry model entries sorted by name."""
    registry = load_registry(registry_path)
    return [registry.models[k] for k in sorted(registry.models.keys())]


def _file_matches(path: Path, entry: RegistryFileEntry) -> bool:
    if not path.is_file():
        return False
    if entry.size_bytes is not None and path.stat().st_size != entry.size_bytes:
        return False
    return compute_file_sha256(path) == entry.sha256


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject redirects to non-HTTPS schemes (e.g. ``https://`` -> ``http://`` or ``ftp://``)."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        _validate_https_url(resolved, context="pull_base redirect")
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _open_url(url: str, *, opener: URLOpener | None, timeout: float) -> Any:
    if opener is not None:
        return opener(url)
    url_opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler())
    return url_opener.open(url, timeout=timeout)  # noqa: S310


def _download_file_verified(
    entry: RegistryFileEntry,
    dst_path: Path,
    *,
    opener: URLOpener | None = None,
    timeout: float = _DEFAULT_TIMEOUT_SECONDS,
) -> str:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    saw_checksum_error = False

    for url in entry.urls:
        safe_url = _validate_https_url(url, context=f"pull_base({entry.filename})")
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{entry.filename}.part.",
            dir=dst_path.parent,
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            digest = hashlib.sha256()
            total = 0
            with _open_url(safe_url, opener=opener, timeout=timeout) as resp:
                with tmp_path.open("wb") as out_fh:
                    while True:
                        chunk = resp.read(_DOWNLOAD_CHUNK_BYTES)
                        if not chunk:
                            break
                        out_fh.write(chunk)
                        digest.update(chunk)
                        total += len(chunk)

            if entry.size_bytes is not None and total != entry.size_bytes:
                saw_checksum_error = True
                raise ValueError(
                    f"byte size mismatch for {entry.filename!r}: "
                    f"got {total}, expected {entry.size_bytes}"
                )
            actual_sha = digest.hexdigest()
            if actual_sha != entry.sha256:
                saw_checksum_error = True
                raise ValueError(
                    f"SHA-256 mismatch for {entry.filename!r}: "
                    f"got {actual_sha}, expected {entry.sha256}"
                )
            os.replace(tmp_path, dst_path)
            return safe_url
        except (OSError, urllib.error.URLError, HTTPException, ValueError) as exc:
            errors.append(f"{safe_url}: {exc}")
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    summary = "; ".join(errors)
    if saw_checksum_error:
        raise ValueError(
            f"failed to verify download of {entry.filename!r} from all mirrors: {summary}"
        )
    raise RuntimeError(
        f"failed to download {entry.filename!r} from all mirrors: {summary}"
    )


def _validate_pulled_bundle(target_dir: Path, entry: RegistryModelEntry) -> None:
    resolved_root = target_dir.resolve()

    def _require_contained_file(fname: str) -> Path:
        fpath = target_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"{target_dir}: missing required bundle file {fname!r}")
        if resolved_root not in fpath.resolve().parents:
            raise ValueError(f"{target_dir}: bundle file {fname!r} escapes bundle directory")
        return fpath

    for required in ("manifest.json", "schema.json", "config.json"):
        if required not in entry.files:
            raise ValueError(
                f"registry model {entry.name!r}: missing required entry {required!r}"
            )
        _require_contained_file(required)

    manifest = _read_json_mapping(target_dir / "manifest.json", context=str(target_dir))
    if manifest.get("format") != BASE_BUNDLE_FORMAT:
        raise ValueError(
            f"{target_dir}/manifest.json: unsupported bundle format {manifest.get('format')!r}, "
            f"expected {BASE_BUNDLE_FORMAT!r}"
        )
    msv, msd = _require_schema_fields(manifest, context=f"{target_dir}/manifest.json")
    if msv != entry.schema_version or msd != entry.schema_digest:
        raise ValueError(
            f"{target_dir}/manifest.json: schema identity disagrees with registry "
            f"entry {entry.name!r}"
        )

    weights_file = manifest.get("weights_file")
    if not isinstance(weights_file, str):
        raise ValueError(f"{target_dir}/manifest.json: missing or invalid 'weights_file'")
    weights_name = _validate_filename(weights_file, context=f"{target_dir}/manifest.json")
    if weights_name not in entry.files:
        raise ValueError(
            f"registry model {entry.name!r}: missing required weights entry {weights_name!r}"
        )
    weights_path = _require_contained_file(weights_name)

    schema_data = _read_json_mapping(target_dir / "schema.json", context=str(target_dir))
    ssv, ssd = _require_schema_fields(schema_data, context=f"{target_dir}/schema.json")
    if ssv != entry.schema_version or ssd != entry.schema_digest:
        raise ValueError(
            f"{target_dir}/schema.json: schema identity disagrees with registry "
            f"entry {entry.name!r}"
        )
    _normalize_counts(
        schema_data.get("ufeat_counts"),
        expected_len=UFEAT_V2_DIM,
        field_name="ufeat_counts",
    )
    _normalize_counts(
        schema_data.get("uslot_counts"),
        expected_len=USLOT_VOCAB_SIZE,
        field_name="uslot_counts",
    )
    _normalize_counts(
        schema_data.get("uord_counts"),
        expected_len=UORD_VOCAB_SIZE,
        field_name="uord_counts",
    )

    _read_json_mapping(target_dir / "config.json", context=str(target_dir))

    manifest_files = manifest.get("files")
    if not isinstance(manifest_files, Mapping):
        raise ValueError(f"{target_dir}/manifest.json: 'files' must be a mapping")
    for required in (weights_name, "config.json", "schema.json"):
        if required not in manifest_files:
            raise ValueError(
                f"{target_dir}/manifest.json: missing required entry {required!r}"
            )
    for raw_name, meta in manifest_files.items():
        fname = _validate_filename(str(raw_name), context=f"{target_dir}/manifest.json")
        if not isinstance(meta, Mapping):
            raise ValueError(f"{target_dir}/manifest.json: entry {fname!r} must be a mapping")
        expected_sha = _normalize_sha256(meta.get("sha256"), context=f"{target_dir}/{fname}")
        expected_bytes = meta.get("bytes")
        if isinstance(expected_bytes, bool) or not isinstance(expected_bytes, int) or (
            expected_bytes < 0
        ):
            raise ValueError(
                f"{target_dir}/manifest.json: entry {fname!r} has invalid byte size "
                f"{expected_bytes!r}"
            )
        fpath = _require_contained_file(fname)
        if fpath.stat().st_size != expected_bytes:
            raise ValueError(
                f"{target_dir}: byte size mismatch for {fname!r}: "
                f"got {fpath.stat().st_size}, expected {expected_bytes}"
            )
        actual_sha = compute_file_sha256(fpath)
        if actual_sha != expected_sha:
            raise ValueError(
                f"{target_dir}: SHA-256 mismatch for {fname!r}: "
                f"got {actual_sha}, expected {expected_sha}"
            )

    _, st_meta = read_safetensors_pure(weights_path, return_metadata=True)
    wsv, wsd = _require_schema_fields(st_meta, context=f"{target_dir}/{weights_name}")
    if wsv != entry.schema_version or wsd != entry.schema_digest:
        raise ValueError(
            f"{target_dir}/{weights_name}: schema identity disagrees with registry "
            f"entry {entry.name!r}"
        )


def pull_base(
    name: str,
    *,
    registry_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    opener: URLOpener | None = None,
    timeout: float = _DEFAULT_TIMEOUT_SECONDS,
) -> Path:
    """Download, verify, and cache a registered universal base-model bundle.

    Uses only stdlib HTTPS downloads (zero torch). Downloads and validates all
    files inside a sibling staging directory, enforces HTTPS-only redirects,
    checks SHA-256 digests, byte counts, required files, and ``schema_digest``,
    and atomically swaps into ``target_dir`` only after every check passes.
    """
    clean_name = _validate_simple_name(name, label="model name")
    registry = load_registry(registry_path)
    if clean_name not in registry.models:
        available = sorted(registry.models.keys())
        avail_msg = ", ".join(available) if available else "(registry is empty)"
        raise KeyError(
            f"unknown base model {clean_name!r}; available models: {avail_msg}"
        )
    entry = registry.models[clean_name]
    validate_schema_identity(
        entry.schema_version,
        entry.schema_digest,
        context=f"registry model {clean_name!r}",
    )

    if out_dir is not None:
        target_dir = Path(out_dir)
    else:
        cache_root = Path(cache_dir) if cache_dir is not None else default_cache_dir()
        target_dir = cache_root / clean_name

    if target_dir.exists() and not target_dir.is_dir():
        raise NotADirectoryError(f"target path exists and is not a directory: {target_dir}")

    # Fast cache-hit path: all declared files exist and match SHA-256 + schema.
    if target_dir.is_dir() and all(
        _file_matches(target_dir / fname, fentry) for fname, fentry in entry.files.items()
    ):
        _validate_pulled_bundle(target_dir, entry)
        return target_dir

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{target_dir.name}.tmp.", dir=target_dir.parent))
    try:
        for fname, fentry in sorted(entry.files.items()):
            _download_file_verified(
                fentry,
                stage_dir / fname,
                opener=opener,
                timeout=timeout,
            )
        _validate_pulled_bundle(stage_dir, entry)
        _atomic_replace_dir(stage_dir, target_dir)
    except BaseException:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    return target_dir
