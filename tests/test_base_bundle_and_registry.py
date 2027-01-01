"""Unit tests for canonical base-model bundles, registry, and torch-free pull-base CLI."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pangloss_transformer import cli
from pangloss_transformer.export.base_bundle import (
    BASE_BUNDLE_FORMAT,
    REGISTRY_VERSION,
    _HttpsOnlyRedirectHandler,
    _validate_filename,
    export_base_bundle,
    list_registry_models,
    load_base_bundle,
    load_registry,
    pull_base,
)
from pangloss_transformer.fast_parse.rust_frontend import read_safetensors_pure
from pangloss_transformer.schema.pangloss_u_v2 import (
    SCHEMA_DIGEST,
    SCHEMA_VERSION,
    UFEAT_V2_DIM,
    UORD_VOCAB_SIZE,
    USLOT_VOCAB_SIZE,
)


def _sample_counts() -> dict[str, np.ndarray]:
    return {
        "ufeat_counts": np.arange(UFEAT_V2_DIM, dtype=np.int64),
        "uslot_counts": np.arange(USLOT_VOCAB_SIZE, dtype=np.int64) * 3,
        "uord_counts": np.arange(UORD_VOCAB_SIZE, dtype=np.int64) * 5,
    }


def _sample_ckpt_dict(*, with_torch: bool = False) -> dict[str, Any]:
    counts = _sample_counts()
    if with_torch:
        torch = pytest.importorskip("torch")
        state: dict[str, Any] = {
            "tok_emb.weight": torch.randn(8, 16, dtype=torch.bfloat16),
            "norm.scale": torch.ones(16, dtype=torch.float32),
            "step_counter": torch.tensor([7], dtype=torch.int64),
            "delta_root": torch.randn(12, 16, dtype=torch.float32),
            "delta_root.weight": torch.randn(12, 16, dtype=torch.float32),
            "encoder.delta_root": torch.randn(4, 16, dtype=torch.float32),
            "my_delta_root_proj.weight": torch.randn(4, 4, dtype=torch.float32),
        }
        return {
            "schema_version": SCHEMA_VERSION,
            "schema_digest": SCHEMA_DIGEST,
            "cfg": {"d_model": 16, "n_layers": 2, "qk_norm": True},
            "model_state": state,
            "ufeat_counts": torch.from_numpy(counts["ufeat_counts"]),
            "uslot_counts": torch.from_numpy(counts["uslot_counts"]),
            "uord_counts": torch.from_numpy(counts["uord_counts"]),
        }

    rng = np.random.default_rng(123)
    np_state: dict[str, np.ndarray] = {
        "tok_emb.weight": rng.standard_normal((8, 16)).astype(np.float32),
        "norm.scale": np.ones(16, dtype=np.float32),
        "step_counter": np.array([7], dtype=np.int64),
        "delta_root": rng.standard_normal((12, 16)).astype(np.float32),
        "delta_root.weight": rng.standard_normal((12, 16)).astype(np.float32),
        "encoder.delta_root": rng.standard_normal((4, 16)).astype(np.float32),
        "my_delta_root_proj.weight": rng.standard_normal((4, 4)).astype(np.float32),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "schema_digest": SCHEMA_DIGEST,
        "cfg": {"d_model": 16, "n_layers": 2, "qk_norm": True},
        "model_state": np_state,
        **counts,
    }


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _BytesResponse(io.BytesIO):
    def __enter__(self) -> _BytesResponse:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def _write_registry_for_bundle(
    registry_path: Path,
    bundle_dir: Path,
    *,
    model_name: str = "pg-uv2-base-v1",
    primary_base: str = "https://github.example.org/releases/download/v1",
    mirror_base: str = "https://hf.example.org/pangloss/v1",
    schema_digest: str = SCHEMA_DIGEST,
    schema_version: str = SCHEMA_VERSION,
    corrupt_sha_for: str | None = None,
) -> dict[str, bytes]:
    payloads: dict[str, bytes] = {}
    files_spec: dict[str, Any] = {}
    for fname in ("base.safetensors", "config.json", "schema.json", "manifest.json"):
        raw = (bundle_dir / fname).read_bytes()
        payloads[fname] = raw
        sha = _sha256_bytes(raw)
        if corrupt_sha_for == fname:
            sha = ("0" if sha[0] != "0" else "1") + sha[1:]
        files_spec[fname] = {
            "bytes": len(raw),
            "sha256": sha,
            "urls": [
                f"{primary_base}/{fname}",
                f"{mirror_base}/{fname}",
            ],
        }
    registry_data = {
        "registry_version": REGISTRY_VERSION,
        "models": {
            model_name: {
                "version": "1.0.0",
                "dtype": "fp16",
                "description": "Synthetic Stage 2 base bundle for unit tests",
                "schema_version": schema_version,
                "schema_digest": schema_digest,
                "files": files_spec,
            }
        },
    }
    registry_path.write_text(json.dumps(registry_data, indent=2) + "\n", encoding="utf-8")
    return payloads


def test_export_and_load_base_bundle_roundtrip_strips_delta_root(tmp_path: Path) -> None:
    ckpt = _sample_ckpt_dict(with_torch=False)
    out_dir = tmp_path / "bundle_fp16"

    returned = export_base_bundle(ckpt, out_dir, dtype="fp16", name="base")
    assert returned == out_dir
    assert (out_dir / "base.safetensors").is_file()
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "schema.json").is_file()
    assert (out_dir / "manifest.json").is_file()

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format"] == BASE_BUNDLE_FORMAT
    assert manifest["schema_version"] == SCHEMA_VERSION
    assert manifest["schema_digest"] == SCHEMA_DIGEST
    assert manifest["stripped_keys"] == [
        "delta_root",
        "delta_root.weight",
        "encoder.delta_root",
    ]

    cfg, state, counts = load_base_bundle(out_dir)
    assert cfg == {"d_model": 16, "n_layers": 2, "qk_norm": True}
    assert "delta_root" not in state
    assert "delta_root.weight" not in state
    assert "encoder.delta_root" not in state
    assert "my_delta_root_proj.weight" in state
    assert state["tok_emb.weight"].dtype == np.float16
    assert state["norm.scale"].dtype == np.float16
    assert state["step_counter"].dtype == np.int64
    assert np.array_equal(state["step_counter"], np.array([7], dtype=np.int64))
    assert np.allclose(
        state["tok_emb.weight"],
        ckpt["model_state"]["tok_emb.weight"].astype(np.float16),
    )

    assert counts["ufeat_counts"] == ckpt["ufeat_counts"].tolist()
    assert counts["uslot_counts"] == ckpt["uslot_counts"].tolist()
    assert counts["uord_counts"] == ckpt["uord_counts"].tolist()

    # fp32 round-trip preserves full precision.
    out_f32 = tmp_path / "bundle_fp32"
    export_base_bundle(ckpt, out_f32, dtype="fp32", name="univ_base")
    _, state_f32, _ = load_base_bundle(out_f32)
    assert (out_f32 / "univ_base.safetensors").is_file()
    assert state_f32["tok_emb.weight"].dtype == np.float32
    assert np.array_equal(state_f32["tok_emb.weight"], ckpt["model_state"]["tok_emb.weight"])


def test_export_base_bundle_from_pt_checkpoint_and_cli(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    ckpt_path = tmp_path / "stage2.pt"
    ckpt = _sample_ckpt_dict(with_torch=True)
    torch.save(ckpt, str(ckpt_path))

    out_dir = tmp_path / "exported_from_cli"
    rc = cli.main(
        [
            "export-base",
            "--ckpt",
            str(ckpt_path),
            "--out-dir",
            str(out_dir),
            "--dtype",
            "fp16",
            "--name",
            "stage2base",
        ]
    )
    assert rc == 0
    cfg, state, counts = load_base_bundle(out_dir)
    assert cfg["d_model"] == 16
    assert "delta_root" not in state
    assert "delta_root.weight" not in state
    assert state["tok_emb.weight"].dtype == np.float16
    assert len(counts["ufeat_counts"]) == UFEAT_V2_DIM
    assert len(counts["uslot_counts"]) == USLOT_VOCAB_SIZE
    assert len(counts["uord_counts"]) == UORD_VOCAB_SIZE


def test_load_base_bundle_fails_fast_on_corruption_and_schema_mismatch(
    tmp_path: Path,
) -> None:
    ckpt = _sample_ckpt_dict(with_torch=False)
    bundle_dir = tmp_path / "bundle"
    export_base_bundle(ckpt, bundle_dir, dtype="fp16", name="base")

    # Corrupted weights SHA-256 (same byte length).
    weights_path = bundle_dir / "base.safetensors"
    orig_weights = weights_path.read_bytes()
    tampered = bytearray(orig_weights)
    tampered[-1] ^= 0xFF
    weights_path.write_bytes(bytes(tampered))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_base_bundle(bundle_dir)
    weights_path.write_bytes(orig_weights)

    # Byte size mismatch.
    weights_path.write_bytes(orig_weights + b"\x00")
    with pytest.raises(ValueError, match="byte size mismatch"):
        load_base_bundle(bundle_dir)
    weights_path.write_bytes(orig_weights)

    # Mismatched schema_digest in manifest.json.
    manifest_path = bundle_dir / "manifest.json"
    orig_manifest = manifest_path.read_text(encoding="utf-8")
    bad_manifest = json.loads(orig_manifest)
    bad_manifest["schema_digest"] = "sha256:" + "0" * 64
    manifest_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_digest mismatch"):
        load_base_bundle(bundle_dir)
    manifest_path.write_text(orig_manifest, encoding="utf-8")

    # Mismatched schema_version in schema.json (with updated manifest hash).
    schema_path = bundle_dir / "schema.json"
    bad_schema = json.loads(schema_path.read_text(encoding="utf-8"))
    bad_schema["schema_version"] = "pangloss-u-v9.9"
    bad_schema_bytes = (json.dumps(bad_schema, indent=2) + "\n").encode("utf-8")
    schema_path.write_bytes(bad_schema_bytes)
    updated_manifest = json.loads(orig_manifest)
    updated_manifest["files"]["schema.json"] = {
        "bytes": len(bad_schema_bytes),
        "sha256": _sha256_bytes(bad_schema_bytes),
    }
    manifest_path.write_text(json.dumps(updated_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version mismatch"):
        load_base_bundle(bundle_dir)

    # Verify safetensors itself contains zero pickle (pure reader succeeds).
    tensors = read_safetensors_pure(weights_path)
    assert "tok_emb.weight" in tensors


def test_committed_registry_json_is_valid_and_empty() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    reg_path = repo_root / "models" / "registry.json"
    assert reg_path.is_file()
    reg = load_registry(reg_path)
    assert reg.registry_version == 1
    assert reg.models == {}
    assert list_registry_models(reg_path) == []


def test_pull_base_primary_mirror_fallback_cache_and_errors(tmp_path: Path) -> None:
    src_bundle = tmp_path / "src_bundle"
    export_base_bundle(_sample_ckpt_dict(with_torch=False), src_bundle, dtype="fp16", name="base")

    reg_path = tmp_path / "registry.json"
    primary = "https://github.example.org/releases/download/v1"
    mirror = "https://hf.example.org/pangloss/v1"
    payloads = _write_registry_for_bundle(
        reg_path, src_bundle, primary_base=primary, mirror_base=mirror
    )

    # 1. Primary download succeeds.
    calls: list[str] = []

    def primary_ok(url: str) -> _BytesResponse:
        calls.append(url)
        fname = url.rsplit("/", 1)[-1]
        return _BytesResponse(payloads[fname])

    cache_dir = tmp_path / "cache"
    pulled = pull_base(
        "pg-uv2-base-v1",
        registry_path=reg_path,
        cache_dir=cache_dir,
        opener=primary_ok,
    )
    assert pulled == cache_dir / "pg-uv2-base-v1"
    assert len(calls) == 4
    assert all(u.startswith(primary) for u in calls)
    _, state, _ = load_base_bundle(pulled)
    assert "delta_root" not in state

    # 2. Cache hit makes zero network calls.
    calls.clear()
    pulled_again = pull_base(
        "pg-uv2-base-v1",
        registry_path=reg_path,
        cache_dir=cache_dir,
        opener=primary_ok,
    )
    assert pulled_again == pulled
    assert calls == []

    # 3. Mirror fallback on primary failure AND on corrupted primary bytes.
    fallback_calls: list[str] = []

    def mirror_fallback(url: str) -> _BytesResponse:
        fallback_calls.append(url)
        fname = url.rsplit("/", 1)[-1]
        if url.startswith(primary):
            if fname == "base.safetensors":
                return _BytesResponse(b"corrupted" + payloads[fname][9:])
            raise urllib.error.URLError("primary unavailable")
        return _BytesResponse(payloads[fname])

    cache_dir_2 = tmp_path / "cache2"
    pulled_2 = pull_base(
        "pg-uv2-base-v1",
        registry_path=reg_path,
        cache_dir=cache_dir_2,
        opener=mirror_fallback,
    )
    assert pulled_2 == cache_dir_2 / "pg-uv2-base-v1"
    assert any(u.startswith(primary) for u in fallback_calls)
    assert any(u.startswith(mirror) for u in fallback_calls)
    load_base_bundle(pulled_2)

    # 4. SHA-256 mismatch (same byte length) across all mirrors fails fast with no temp file.
    def always_bad(url: str) -> _BytesResponse:
        fname = url.rsplit("/", 1)[-1]
        if fname == "config.json":
            raw = bytearray(payloads[fname])
            raw[0] ^= 0x01
            return _BytesResponse(bytes(raw))
        return _BytesResponse(payloads[fname])

    bad_cache = tmp_path / "bad_cache"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pull_base(
            "pg-uv2-base-v1",
            registry_path=reg_path,
            cache_dir=bad_cache,
            opener=always_bad,
        )
    assert not (bad_cache / "pg-uv2-base-v1").exists()
    assert [p.name for p in bad_cache.iterdir()] == []

    # 4b. Byte size mismatch across all mirrors also fails fast with no temp file.
    def always_short(url: str) -> _BytesResponse:
        fname = url.rsplit("/", 1)[-1]
        if fname == "config.json":
            return _BytesResponse(b'{"tampered": true}\n')
        return _BytesResponse(payloads[fname])

    short_cache = tmp_path / "short_cache"
    with pytest.raises(ValueError, match="byte size mismatch"):
        pull_base(
            "pg-uv2-base-v1",
            registry_path=reg_path,
            cache_dir=short_cache,
            opener=always_short,
        )
    assert not (short_cache / "pg-uv2-base-v1").exists()
    assert [p.name for p in short_cache.iterdir()] == []

    # 5. Mismatched schema_digest in registry rejects BEFORE calling opener.
    bad_reg = tmp_path / "bad_schema_registry.json"
    _write_registry_for_bundle(
        bad_reg,
        src_bundle,
        schema_digest="sha256:" + "f" * 64,
    )
    called = False

    def should_not_call(url: str) -> _BytesResponse:
        nonlocal called
        called = True
        raise AssertionError(f"opener should not be called: {url}")

    with pytest.raises(ValueError, match="schema_digest mismatch"):
        pull_base(
            "pg-uv2-base-v1",
            registry_path=bad_reg,
            cache_dir=tmp_path / "unused_cache",
            opener=should_not_call,
        )
    assert called is False

    # 6. Unknown model name raises KeyError.
    with pytest.raises(KeyError, match="unknown base model"):
        pull_base("nonexistent-model", registry_path=reg_path, cache_dir=cache_dir)

    # 7. Non-HTTPS URL rejected by registry loader.
    http_reg = tmp_path / "http_registry.json"
    _write_registry_for_bundle(
        http_reg,
        src_bundle,
        primary_base="http://insecure.example.org/v1",
    )
    with pytest.raises(ValueError, match="https://"):
        load_registry(http_reg)


def test_pull_base_cli_list_is_torch_free(tmp_path: Path) -> None:
    reg_path = Path(__file__).resolve().parent.parent / "models" / "registry.json"
    script = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "from pangloss_transformer import cli\n"
        f"rc = cli.main(['pull-base', '--list', '--registry', {str(reg_path)!r}])\n"
        "assert rc == 0, f'unexpected rc={rc}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "No base models registered." in proc.stdout

    # Also verify pull_base --list and full pull_base() download/verify run torch-free.
    src_bundle = tmp_path / "bundle"
    export_base_bundle(_sample_ckpt_dict(with_torch=False), src_bundle, dtype="fp16", name="base")
    local_reg = tmp_path / "reg.json"
    payloads = _write_registry_for_bundle(local_reg, src_bundle)
    payload_map = {k: v.hex() for k, v in payloads.items()}
    pulled_out = tmp_path / "torch_free_pulled"
    script_list = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "from pangloss_transformer import cli\n"
        f"rc = cli.main(['pull-base', '--list', '--registry', {str(local_reg)!r}])\n"
        "assert rc == 0, f'unexpected rc={rc}'\n"
    )
    proc2 = subprocess.run(
        [sys.executable, "-c", script_list],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr
    assert "pg-uv2-base-v1" in proc2.stdout

    script_pull = (
        "import io, sys\n"
        "sys.modules['torch'] = None\n"
        "from pangloss_transformer.export.base_bundle import pull_base, load_base_bundle\n"
        f"raw = {payload_map!r}\n"
        "class _Resp(io.BytesIO):\n"
        "    def __enter__(self): return self\n"
        "    def __exit__(self, *exc): self.close()\n"
        "def fake_open(url):\n"
        "    return _Resp(bytes.fromhex(raw[url.rsplit('/', 1)[-1]]))\n"
        f"out = pull_base('pg-uv2-base-v1', registry_path={str(local_reg)!r}, "
        f"out_dir={str(pulled_out)!r}, opener=fake_open)\n"
        "cfg, state, _ = load_base_bundle(out)\n"
        "assert cfg['d_model'] == 16 and 'tok_emb.weight' in state\n"
        "assert sys.modules['torch'] is None\n"
    )
    proc3 = subprocess.run(
        [sys.executable, "-c", script_pull],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc3.returncode == 0, proc3.stderr
    assert (pulled_out / "base.safetensors").is_file()


def test_https_only_redirect_handler_rejects_downgrades() -> None:
    handler = _HttpsOnlyRedirectHandler()
    req = urllib.request.Request("https://github.example.org/releases/base.safetensors")

    for bad_target in (
        "http://insecure.example.org/base.safetensors",
        "ftp://files.example.org/base.safetensors",
        "file:///etc/passwd",
        "//insecure.example.org/base.safetensors",
    ):
        if bad_target.startswith("//"):
            # Protocol-relative from https stays https -> allowed.
            redirected = handler.redirect_request(
                req, None, 302, "Found", {}, bad_target
            )
            assert redirected is not None
            assert redirected.full_url.startswith("https://")
        else:
            with pytest.raises(ValueError, match="https://"):
                handler.redirect_request(req, None, 302, "Found", {}, bad_target)

    ok_redirect = handler.redirect_request(
        req, None, 302, "Found", {}, "https://objects.example.org/base.safetensors"
    )
    assert ok_redirect is not None
    assert ok_redirect.full_url == "https://objects.example.org/base.safetensors"


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        ".",
        "..",
        "../base.safetensors",
        "sub/base.safetensors",
        "sub\\base.safetensors",
        "C:base.safetensors",
        "C:\\base.safetensors",
        "base:stream.safetensors",
        " base.safetensors",
        "base.safetensors ",
        "\tbase.safetensors",
        "base\n.safetensors",
        "base\x00.safetensors",
        "base\x7f.safetensors",
        "base\x80.safetensors",
        "base\x9f.safetensors",
    ],
)
def test_validate_filename_rejects_traversal_drive_and_whitespace(bad_name: str) -> None:
    with pytest.raises(ValueError):
        _validate_filename(bad_name, context="test")


def test_pull_base_atomic_staging_rollback_on_second_file_failure(tmp_path: Path) -> None:
    src_bundle = tmp_path / "src_bundle"
    export_base_bundle(_sample_ckpt_dict(with_torch=False), src_bundle, dtype="fp16", name="base")
    reg_path = tmp_path / "registry.json"
    payloads = _write_registry_for_bundle(reg_path, src_bundle)

    # First file (base.safetensors) succeeds; second file (config.json) fails SHA-256.
    seen_files: list[str] = []

    def fail_on_second(url: str) -> _BytesResponse:
        fname = url.rsplit("/", 1)[-1]
        seen_files.append(fname)
        if fname == "config.json":
            return _BytesResponse(b"corrupted-config")
        return _BytesResponse(payloads[fname])

    # Case 1: target directory does not exist beforehand -> stays absent, zero leftovers.
    fresh_out = tmp_path / "fresh_out"
    with pytest.raises(ValueError, match="byte size mismatch"):
        pull_base(
            "pg-uv2-base-v1",
            registry_path=reg_path,
            out_dir=fresh_out,
            opener=fail_on_second,
        )
    assert "base.safetensors" in seen_files
    assert "config.json" in seen_files
    assert not fresh_out.exists()
    assert not [p.name for p in tmp_path.iterdir() if ".tmp." in p.name or ".bak." in p.name]

    # Case 2: existing target directory with sentinel file -> preserved untouched.
    existing_out = tmp_path / "existing_out"
    existing_out.mkdir()
    sentinel = existing_out / "keep.txt"
    sentinel.write_text("original", encoding="utf-8")
    with pytest.raises(ValueError, match="byte size mismatch"):
        pull_base(
            "pg-uv2-base-v1",
            registry_path=reg_path,
            out_dir=existing_out,
            opener=fail_on_second,
        )
    assert sentinel.read_text(encoding="utf-8") == "original"
    assert not (existing_out / "base.safetensors").exists()
    assert not [p.name for p in tmp_path.iterdir() if ".tmp." in p.name or ".bak." in p.name]

    # Case 3: missing required manifest.json in registry fails before swap.
    incomplete_reg = tmp_path / "incomplete_reg.json"
    reg_data = json.loads(reg_path.read_text(encoding="utf-8"))
    del reg_data["models"]["pg-uv2-base-v1"]["files"]["manifest.json"]
    incomplete_reg.write_text(json.dumps(reg_data), encoding="utf-8")

    def all_ok(url: str) -> _BytesResponse:
        return _BytesResponse(payloads[url.rsplit("/", 1)[-1]])

    incomplete_out = tmp_path / "incomplete_out"
    with pytest.raises(ValueError, match="missing required entry 'manifest.json'"):
        pull_base(
            "pg-uv2-base-v1",
            registry_path=incomplete_reg,
            out_dir=incomplete_out,
            opener=all_ok,
        )
    assert not incomplete_out.exists()
    assert not [p.name for p in tmp_path.iterdir() if ".tmp." in p.name or ".bak." in p.name]


def test_export_base_bundle_rejects_fp16_overflow(tmp_path: Path) -> None:
    # NumPy float32 overflow.
    np_ckpt = _sample_ckpt_dict(with_torch=False)
    np_ckpt["model_state"]["tok_emb.weight"][0, 0] = 70000.0
    with pytest.raises(ValueError, match="fp16 cast overflowed"):
        export_base_bundle(np_ckpt, tmp_path / "np_ovf", dtype="fp16")
    assert not (tmp_path / "np_ovf").exists()

    # Negative overflow also rejected.
    np_ckpt_neg = _sample_ckpt_dict(with_torch=False)
    np_ckpt_neg["model_state"]["tok_emb.weight"][0, 0] = -70000.0
    with pytest.raises(ValueError, match="fp16 cast overflowed"):
        export_base_bundle(np_ckpt_neg, tmp_path / "np_neg_ovf", dtype="fp16")

    # fp32 export accepts 70000.0 cleanly.
    export_base_bundle(np_ckpt, tmp_path / "np_f32_ok", dtype="fp32")
    _, state_f32, _ = load_base_bundle(tmp_path / "np_f32_ok")
    assert float(state_f32["tok_emb.weight"][0, 0]) == 70000.0

    # Pre-existing inf is not misreported as a newly created overflow.
    inf_ckpt = _sample_ckpt_dict(with_torch=False)
    inf_ckpt["model_state"]["norm.scale"][0] = np.inf
    export_base_bundle(inf_ckpt, tmp_path / "np_existing_inf", dtype="fp16")
    _, inf_state, _ = load_base_bundle(tmp_path / "np_existing_inf")
    assert np.isinf(inf_state["norm.scale"][0])


def test_fp16_overflow_rejected_torch(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    # PyTorch float32 and bfloat16 overflow rejected.
    t_ckpt = _sample_ckpt_dict(with_torch=True)
    t_ckpt["model_state"]["norm.scale"][0] = 70000.0
    with pytest.raises(ValueError, match="fp16 cast overflowed"):
        export_base_bundle(t_ckpt, tmp_path / "t_f32_ovf", dtype="fp16")

    bf16_ckpt = _sample_ckpt_dict(with_torch=True)
    bf16_ckpt["model_state"]["tok_emb.weight"][0, 0] = 70000.0
    with pytest.raises(ValueError, match="fp16 cast overflowed"):
        export_base_bundle(bf16_ckpt, tmp_path / "t_bf16_ovf", dtype="fp16")


def test_validate_pulled_bundle_checks_safetensors_counts_and_symlink_containment(
    tmp_path: Path,
) -> None:
    from pangloss_transformer.export.base_bundle import _validate_pulled_bundle

    ckpt = _sample_ckpt_dict(with_torch=False)
    bundle_dir = tmp_path / "bundle"
    export_base_bundle(ckpt, bundle_dir, dtype="fp16", name="base")
    reg_path = tmp_path / "registry.json"
    _write_registry_for_bundle(reg_path, bundle_dir)
    entry = load_registry(reg_path).models["pg-uv2-base-v1"]

    # Valid bundle passes cleanly.
    _validate_pulled_bundle(bundle_dir, entry)

    # 1. Invalid ufeat_counts length in schema.json fails validation.
    bad_counts_dir = tmp_path / "bad_counts"
    export_base_bundle(ckpt, bad_counts_dir, dtype="fp16", name="base")
    schema_path = bad_counts_dir / "schema.json"
    bad_schema = json.loads(schema_path.read_text(encoding="utf-8"))
    bad_schema["ufeat_counts"] = [1, 2, 3]
    schema_path.write_text(json.dumps(bad_schema, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ufeat_counts length mismatch"):
        _validate_pulled_bundle(bad_counts_dir, entry)

    # 2. Corrupt safetensors header (matching manifest SHA/size) fails header validation.
    bad_st_dir = tmp_path / "bad_st"
    export_base_bundle(ckpt, bad_st_dir, dtype="fp16", name="base")
    weights_path = bad_st_dir / "base.safetensors"
    corrupt_bytes = b"not-a-valid-safetensors-file"
    weights_path.write_bytes(corrupt_bytes)
    manifest_path = bad_st_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["base.safetensors"] = {
        "bytes": len(corrupt_bytes),
        "sha256": _sha256_bytes(corrupt_bytes),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="safetensors"):
        _validate_pulled_bundle(bad_st_dir, entry)

    # 3. Escaping symlink inside bundle directory fails containment check.
    outside_file = tmp_path / "outside_config.json"
    outside_file.write_bytes((bundle_dir / "config.json").read_bytes())
    symlink_dir = tmp_path / "symlink_bundle"
    export_base_bundle(ckpt, symlink_dir, dtype="fp16", name="base")
    (symlink_dir / "config.json").unlink()
    (symlink_dir / "config.json").symlink_to(outside_file)
    with pytest.raises(ValueError, match="escapes bundle directory"):
        _validate_pulled_bundle(symlink_dir, entry)
