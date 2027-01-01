"""Unit tests for the frozen PGBASE1 v1 binary format, CLI wiring, and parity fixture."""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pangloss_transformer.export.base_bundle import export_base_bundle
from pangloss_transformer.export.pgbase1 import (
    PGBASE1_DEFAULT_SEM_DIM,
    PGBASE1_DTYPE_F16,
    PGBASE1_DTYPE_F32,
    PGBASE1_MAGIC,
    PGBASE1_VERSION,
    SCHEMA_DIGEST_BYTES,
    PGBASE1Config,
    build_leipzig_uv2_table,
    export_pgbase1,
    extract_pgbase1_tensors,
    generate_pgbase1_parity_fixture,
    parse_pgbase1,
    serialize_pgbase1,
    validate_pgbase1,
)
from pangloss_transformer.export.pgmlm1 import FLAG_QK_NORM
from pangloss_transformer.schema.leipzig_uv2 import LEIPZIG_BRIDGE_VERSION
from pangloss_transformer.schema.pangloss_u_v2 import (
    SCHEMA_DIGEST,
    SCHEMA_VERSION,
    UFEAT_V2_DIM,
    UORD_VOCAB_SIZE,
    UPOS_VOCAB_SIZE,
    USLOT_VOCAB_SIZE,
    has_guid,
)


def _synthetic_universal_state(
    *,
    d_model: int = 32,
    n_layers: int = 1,
    n_heads: int = 2,
    d_ff: int = 64,
    sem_dim: int = PGBASE1_DEFAULT_SEM_DIM,
    qk_norm: bool = True,
    seed: int = 7,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    cfg = {
        "d_model": d_model,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "d_ff": d_ff,
        "qk_norm": qk_norm,
        "rope_base": 10000.0,
        "norm_eps": 1e-6,
    }
    hd = d_model // n_heads

    def rn(*shape: int) -> np.ndarray:
        return (rng.standard_normal(shape) * 0.05).astype(np.float32)

    sd: dict[str, np.ndarray] = {
        "W_sem_64.weight": rn(sem_dim, 768),
        "W_sem_out.weight": rn(d_model, sem_dim),
        "delta_root": rn(10, d_model),
        "E_upos.weight": rn(UPOS_VOCAB_SIZE, d_model),
        "E_root_upos.weight": rn(UPOS_VOCAB_SIZE, d_model),
        "E_ufeat.weight": rn(UFEAT_V2_DIM, d_model),
        "E_uslot.weight": rn(USLOT_VOCAB_SIZE, d_model),
        "E_uord.weight": rn(UORD_VOCAB_SIZE, d_model),
        "E_mask": rn(d_model),
        "emb_norm.weight": np.ones(d_model, dtype=np.float32),
        "final_norm.weight": np.ones(d_model, dtype=np.float32),
        "root_proj.weight": rn(d_model, d_model),
        "upos_head.weight": rn(UPOS_VOCAB_SIZE, d_model),
        "upos_head.bias": np.zeros(UPOS_VOCAB_SIZE, dtype=np.float32),
        "ufeat_head.weight": rn(UFEAT_V2_DIM, d_model),
        "ufeat_head.bias": np.zeros(UFEAT_V2_DIM, dtype=np.float32),
    }
    for i in range(n_layers):
        p = f"blocks.{i}"
        sd[f"{p}.norm1.weight"] = np.ones(d_model, dtype=np.float32)
        sd[f"{p}.self_attn.qkv.weight"] = rn(3 * d_model, d_model)
        if qk_norm:
            sd[f"{p}.self_attn.q_norm.weight"] = np.ones(hd, dtype=np.float32)
            sd[f"{p}.self_attn.k_norm.weight"] = np.ones(hd, dtype=np.float32)
        sd[f"{p}.self_attn.out.weight"] = rn(d_model, d_model)
        sd[f"{p}.norm2.weight"] = np.ones(d_model, dtype=np.float32)
        sd[f"{p}.ffn.w1.weight"] = rn(d_ff, d_model)
        sd[f"{p}.ffn.w3.weight"] = rn(d_ff, d_model)
        sd[f"{p}.ffn.w2.weight"] = rn(d_model, d_ff)
    return cfg, sd


def _sample_counts() -> dict[str, list[int]]:
    return {
        "ufeat_counts": [i * 3 for i in range(UFEAT_V2_DIM)],
        "uslot_counts": [i * 5 for i in range(USLOT_VOCAB_SIZE)],
        "uord_counts": [i * 7 for i in range(UORD_VOCAB_SIZE)],
    }


def _re_sign_sha256(buf: bytes) -> bytes:
    payload = buf[:-32]
    return payload + hashlib.sha256(payload).digest()


def _numpy_forward_from_pgbase1(
    arch: Any,
    inputs: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Independent pure-NumPy forward pass consuming ONLY PGBASE1 archive weights."""
    cfg = arch.config
    t = {k: v.to_f32() for k, v in arch.tensors.items()}
    d = cfg.d_model
    n_heads = cfg.n_heads
    hd = cfg.head_dim
    eps = cfg.norm_eps

    def rms_norm(x: np.ndarray, w: np.ndarray) -> np.ndarray:
        ms = np.mean(x * x, axis=-1, keepdims=True)
        return (x / np.sqrt(ms + eps)) * w

    def rope_apply(x: np.ndarray, base: float) -> np.ndarray:
        # x: (B, H, T, hd)
        seq_len = x.shape[2]
        inv_freq = 1.0 / (base ** (np.arange(0, hd, 2, dtype=np.float32) / hd))
        pos = np.arange(seq_len, dtype=np.float32)
        freqs = np.outer(pos, inv_freq)
        cos = np.cos(freqs)[None, None, :, :]
        sin = np.sin(freqs)[None, None, :, :]
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        out = np.empty_like(x)
        out[..., ::2] = x1 * cos - x2 * sin
        out[..., 1::2] = x1 * sin + x2 * cos
        return out

    def silu(x: np.ndarray) -> np.ndarray:
        return x / (1.0 + np.exp(-x))

    upos_id = np.asarray(inputs["upos_id"], dtype=np.int64)
    rupos_id = np.asarray(inputs["root_upos_id"], dtype=np.int64)
    af = np.asarray(inputs["aff_feat_ids"], dtype=np.int64)
    aslot = np.asarray(inputs["aff_slot"], dtype=np.int64)
    aord = np.asarray(inputs["aff_ord"], dtype=np.int64)
    amask = np.asarray(inputs["aff_mask"], dtype=bool)
    vmask = np.asarray(inputs["valid_mask"], dtype=bool)
    mpos = np.asarray(inputs["masked_pos"], dtype=bool)
    sem_vecs = np.asarray(inputs["sem_vecs"], dtype=np.float32)

    e_root = sem_vecs @ t["emb.w_sem_out"].T
    e = e_root + t["emb.upos"][upos_id] + t["emb.root_upos"][rupos_id]
    valid_f = (af >= 0)[..., None].astype(np.float32)
    e_feat = (t["emb.ufeat"][np.maximum(af, 0)] * valid_f).sum(axis=-2)
    am_f = amask[..., None].astype(np.float32)
    aff_e = (e_feat + t["emb.uslot"][aslot] + t["emb.uord"][aord]) * am_f
    aff_sum = aff_e.sum(axis=-2)
    aff_cnt = np.sqrt(np.maximum(am_f.sum(axis=-2), 1.0))
    x = rms_norm(e + aff_sum / aff_cnt, t["emb.norm"])
    x = np.where(mpos[..., None], t["emb.mask"][None, None, :], x)

    bsz, seq_len, _ = x.shape
    for i in range(cfg.n_layers):
        p = f"layer.{i}"
        h1 = rms_norm(x, t[f"{p}.norm1"])
        qkv = h1 @ t[f"{p}.qkv"].T
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(bsz, seq_len, n_heads, hd).transpose(0, 2, 1, 3)
        k = k.reshape(bsz, seq_len, n_heads, hd).transpose(0, 2, 1, 3)
        v = v.reshape(bsz, seq_len, n_heads, hd).transpose(0, 2, 1, 3)
        if cfg.qk_norm:
            q = rms_norm(q, t[f"{p}.q_norm"])
            k = rms_norm(k, t[f"{p}.k_norm"])
        q = rope_apply(q, cfg.rope_base)
        k = rope_apply(k, cfg.rope_base)
        scores = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(float(hd))
        scores = np.where(vmask[:, None, None, :], scores, -1e9)
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        y = (probs @ v).transpose(0, 2, 1, 3).reshape(bsz, seq_len, d)
        x = x + (y @ t[f"{p}.o_proj"].T)

        h2 = rms_norm(x, t[f"{p}.norm2"])
        gu = h2 @ t[f"{p}.w_gate_up"].T
        gate, up = np.split(gu, 2, axis=-1)
        x = x + ((silu(gate) * up) @ t[f"{p}.w_down"].T)

    h = rms_norm(x, t["final_norm"])
    return {
        "hidden": h,
        "upos_logits": h @ t["head.upos_w"].T + t["head.upos_b"],
        "ufeat_logits": h @ t["head.ufeat_w"].T + t["head.ufeat_b"],
        "root_h": h @ t["head.root_proj_w"].T,
    }


@pytest.mark.parametrize("qk_norm", [True, False])
@pytest.mark.parametrize("dtype", ["fp16", "fp32"])
def test_pgbase1_roundtrip_header_and_metadata(
    tmp_path: Path, qk_norm: bool, dtype: str
) -> None:
    cfg, sd = _synthetic_universal_state(qk_norm=qk_norm)
    counts = _sample_counts()
    out_path = tmp_path / f"univ_{dtype}_{qk_norm}.pgbase1"

    export_pgbase1(
        {
            "schema_version": SCHEMA_VERSION,
            "schema_digest": SCHEMA_DIGEST,
            "cfg": cfg,
            "model_state": sd,
            **counts,
        },
        out_path,
        dtype=dtype,
    )

    raw = out_path.read_bytes()
    magic, version, flags, digest_bytes = struct.unpack_from("<8sII32s", raw, 0)
    assert magic == PGBASE1_MAGIC
    assert version == PGBASE1_VERSION
    assert bool(flags & FLAG_QK_NORM) is qk_norm
    assert digest_bytes == SCHEMA_DIGEST_BYTES

    (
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
    ) = struct.unpack_from("<11I", raw, 48)
    assert (d_model, n_layers, n_heads, d_ff) == (32, 1, 2, 64)
    assert (n_upos, n_ufeat, n_uslot, n_uord) == (
        UPOS_VOCAB_SIZE,
        UFEAT_V2_DIM,
        USLOT_VOCAB_SIZE,
        UORD_VOCAB_SIZE,
    )
    assert sem_dim == 64
    assert dtype_code == (PGBASE1_DTYPE_F16 if dtype == "fp16" else PGBASE1_DTYPE_F32)

    arch = validate_pgbase1(out_path)
    assert len(arch.tensors) == n_tensors
    assert "delta_root" not in arch.tensors
    assert "W_sem_64.weight" not in arch.tensors
    assert "emb.w_sem_out" in arch.tensors
    assert arch.tensors["emb.w_sem_out"].rows == 32
    assert arch.tensors["emb.w_sem_out"].cols == 64
    assert ("layer.0.q_norm" in arch.tensors) is qk_norm
    assert ("layer.0.k_norm" in arch.tensors) is qk_norm

    # 1D norms/biases remain F32 even for fp16 archives.
    assert arch.tensors["emb.norm"].dtype == PGBASE1_DTYPE_F32
    assert arch.tensors["head.upos_b"].dtype == PGBASE1_DTYPE_F32
    expected_2d_dtype = PGBASE1_DTYPE_F16 if dtype == "fp16" else PGBASE1_DTYPE_F32
    assert arch.tensors["layer.0.qkv"].dtype == expected_2d_dtype
    assert arch.tensors["emb.w_sem_out"].dtype == expected_2d_dtype

    meta = arch.metadata
    assert meta["schema_version"] == SCHEMA_VERSION
    assert meta["schema_digest"] == SCHEMA_DIGEST
    assert meta["ufeat_counts"] == counts["ufeat_counts"]
    assert meta["uslot_counts"] == counts["uslot_counts"]
    assert meta["uord_counts"] == counts["uord_counts"]
    leipzig_json = json.dumps(meta["leipzig_uv2"])
    assert meta["leipzig_uv2"]["version"] == LEIPZIG_BRIDGE_VERSION
    assert not has_guid(leipzig_json)
    assert meta["leipzig_uv2"] == build_leipzig_uv2_table()


def test_pgbase1_validation_rejects_corruption_and_invalid_inputs() -> None:
    cfg, sd = _synthetic_universal_state(qk_norm=True)
    tensors = extract_pgbase1_tensors(sd, cfg)
    pb_cfg = PGBASE1Config(
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        qk_norm=True,
        dtype="fp32",
    )
    good = serialize_pgbase1(pb_cfg, tensors, **_sample_counts())
    validate_pgbase1(good)

    # Corrupted SHA-256 trailer.
    bad_sha = good[:-1] + bytes([good[-1] ^ 0xFF])
    with pytest.raises(ValueError, match="SHA-256 integrity digest mismatch"):
        parse_pgbase1(bad_sha)

    # Bad magic.
    bad_magic = _re_sign_sha256(b"PGXXXX1\x00" + good[8:])
    with pytest.raises(ValueError, match="invalid PGBASE1 magic"):
        parse_pgbase1(bad_magic)

    # Unsupported version.
    bad_ver = _re_sign_sha256(good[:8] + struct.pack("<I", 99) + good[12:])
    with pytest.raises(ValueError, match="unsupported PGBASE1 version"):
        parse_pgbase1(bad_ver)

    # Unknown flag bit.
    bad_flag = _re_sign_sha256(good[:12] + struct.pack("<I", 1 << 7) + good[16:])
    with pytest.raises(ValueError, match="unknown PGBASE1 flag bits"):
        parse_pgbase1(bad_flag)

    # Wrong schema_digest in header.
    bad_digest = _re_sign_sha256(good[:16] + (b"\xaa" * 32) + good[48:])
    with pytest.raises(ValueError, match="schema_digest mismatch"):
        validate_pgbase1(bad_digest)

    # Missing required q_norm when qk_norm=True.
    missing_qnorm = dict(tensors)
    del missing_qnorm["layer.0.q_norm"]
    blob_missing = serialize_pgbase1(pb_cfg, missing_qnorm, **_sample_counts())
    with pytest.raises(ValueError, match="missing required PGBASE1 tensor: layer.0.q_norm"):
        validate_pgbase1(blob_missing)

    # Unexpected q_norm when qk_norm=False.
    cfg_no_qk = PGBASE1Config(
        d_model=32, n_layers=1, n_heads=2, d_ff=64, qk_norm=False, dtype="fp32"
    )
    blob_extra = serialize_pgbase1(cfg_no_qk, tensors, **_sample_counts())
    with pytest.raises(ValueError, match="without FLAG_QK_NORM"):
        validate_pgbase1(blob_extra)

    # Refuses to serialize delta_root tensor.
    with_delta = dict(tensors)
    with_delta["delta_root"] = np.zeros((4, 32), dtype=np.float32)
    with pytest.raises(ValueError, match="delta_root"):
        serialize_pgbase1(pb_cfg, with_delta, **_sample_counts())

    # Rejects non-finite weights.
    with_nan = dict(tensors)
    with_nan["emb.norm"] = with_nan["emb.norm"].copy()
    with_nan["emb.norm"][0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        serialize_pgbase1(pb_cfg, with_nan, **_sample_counts())

    # Rejects fp16 overflow.
    pb_cfg_f16 = PGBASE1Config(
        d_model=32, n_layers=1, n_heads=2, d_ff=64, qk_norm=True, dtype="fp16"
    )
    with_ovf = dict(tensors)
    with_ovf["emb.w_sem_out"] = with_ovf["emb.w_sem_out"].copy()
    with_ovf["emb.w_sem_out"][0, 0] = 70000.0
    with pytest.raises(ValueError, match="fp16 cast overflowed"):
        serialize_pgbase1(pb_cfg_f16, with_ovf, **_sample_counts())

    # Rejects bad ufeat_counts length.
    with pytest.raises(ValueError, match="ufeat_counts length mismatch"):
        serialize_pgbase1(pb_cfg, tensors, ufeat_counts=[1, 2, 3])

    # Rejects non-canonical vocab sizes in header (n_upos, n_ufeat, n_uslot, n_uord).
    for offset, bad_val, label in (
        (64, UPOS_VOCAB_SIZE + 1, "n_upos"),
        (68, UFEAT_V2_DIM + 1, "n_ufeat"),
        (72, USLOT_VOCAB_SIZE + 1, "n_uslot"),
        (76, UORD_VOCAB_SIZE + 1, "n_uord"),
    ):
        mutated = _re_sign_sha256(good[:offset] + struct.pack("<I", bad_val) + good[offset + 4 :])
        with pytest.raises(ValueError, match=f"PGBASE1 {label}="):
            validate_pgbase1(mutated)

    # Rejects missing, None, bool, non-numeric, non-finite, or out-of-range rope_base/norm_eps.
    def _rebuild_with_meta(mutator: Any) -> bytes:
        hdr = good[:92]
        (meta_len,) = struct.unpack_from("<I", good, 92)
        meta_obj = json.loads(good[96 : 96 + meta_len].decode("utf-8"))
        mutator(meta_obj)
        new_meta = json.dumps(meta_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
        rest = good[96 + meta_len : -32]
        body = hdr + struct.pack("<I", len(new_meta)) + new_meta + rest
        return body + hashlib.sha256(body).digest()

    for label, mutator in (
        ("missing rope_base", lambda m: m.pop("rope_base")),
        ("missing norm_eps", lambda m: m.pop("norm_eps")),
        ("rope_base=None", lambda m: m.__setitem__("rope_base", None)),
        ("norm_eps=True", lambda m: m.__setitem__("norm_eps", True)),
        ("rope_base=str", lambda m: m.__setitem__("rope_base", "10000")),
        ("rope_base<1", lambda m: m.__setitem__("rope_base", 0.5)),
        ("norm_eps<=0", lambda m: m.__setitem__("norm_eps", 0.0)),
    ):
        bad_meta_blob = _rebuild_with_meta(mutator)
        with pytest.raises(ValueError, match="PGBASE1 metadata"):
            parse_pgbase1(bad_meta_blob)
        assert label


def test_export_base_cli_pgbase1_from_bundle_dir_is_torch_free(tmp_path: Path) -> None:
    cfg, sd = _synthetic_universal_state(qk_norm=True)
    bundle_dir = tmp_path / "base_bundle"
    export_base_bundle(
        {
            "schema_version": SCHEMA_VERSION,
            "schema_digest": SCHEMA_DIGEST,
            "cfg": cfg,
            "model_state": sd,
            **_sample_counts(),
        },
        bundle_dir,
        dtype="fp16",
        name="univ",
    )

    out_dir = tmp_path / "pgbase_out"
    script = (
        "import json, sys\n"
        "sys.modules['torch'] = None\n"
        "from pangloss_transformer import cli\n"
        f"rc = cli.main(['export-base', '--ckpt', {str(bundle_dir)!r}, "
        f"'--out-dir', {str(out_dir)!r}, '--dtype', 'fp16', '--name', 'univ', '--pgbase1'])\n"
        "assert rc == 0, f'unexpected rc={rc}'\n"
        "assert sys.modules['torch'] is None\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    pgbase_path = Path(summary["pgbase1_out"])
    assert pgbase_path == out_dir / "univ.pgbase1"
    assert pgbase_path.is_file()
    arch = validate_pgbase1(pgbase_path)
    assert arch.config.qk_norm is True
    assert arch.config.dtype == "fp16"


@pytest.mark.parametrize("qk_norm", [True, False])
@pytest.mark.parametrize("dtype", ["fp32", "fp16"])
def test_pgbase1_parity_fixture_matches_numpy_reference(
    tmp_path: Path, qk_norm: bool, dtype: str
) -> None:
    pytest.importorskip("torch")
    fixture_dir = tmp_path / f"fixture_qk_{qk_norm}_{dtype}"
    pgbase_path, parity_path = generate_pgbase1_parity_fixture(
        fixture_dir, qk_norm=qk_norm, dtype=dtype
    )

    assert pgbase_path.name == "tiny_base.pgbase1"
    assert parity_path.name == "parity_expected.json"
    arch = validate_pgbase1(pgbase_path)
    assert arch.config.d_model == 32
    assert arch.config.n_layers == 1
    assert arch.config.n_heads == 2
    assert arch.config.d_ff == 64
    assert arch.config.sem_dim == 64
    assert arch.config.qk_norm is qk_norm
    assert arch.config.dtype == dtype

    parity = json.loads(parity_path.read_text(encoding="utf-8"))
    assert parity["format"] == "pgbase1-parity-v1"
    assert parity["qk_norm"] is qk_norm
    assert parity["dtype"] == dtype
    assert parity["schema_digest"] == SCHEMA_DIGEST

    got = _numpy_forward_from_pgbase1(arch, parity["inputs"])
    for key in ("hidden", "upos_logits", "ufeat_logits", "root_h"):
        exp = np.asarray(parity["expected"][key], dtype=np.float32)
        assert got[key].shape == exp.shape
        np.testing.assert_allclose(got[key], exp, rtol=1e-5, atol=1e-5)


def test_export_base_cli_pgbase1_from_pt_checkpoint(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from pangloss_transformer import cli
    from pangloss_transformer.models.universal_enhancer import (
        UniversalEnhancerConfig,
        UniversalMorphEnhancer,
    )

    cfg = UniversalEnhancerConfig(
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        sem_dim=768,
        sem_bottleneck=64,
        qk_norm=True,
        n_roots=8,
    )
    model = UniversalMorphEnhancer(cfg)
    # Assign 1D values that cannot be represented exactly in fp16 to verify
    # export-base --dtype fp16 --pgbase1 preserves full F32 precision in PGBASE1.
    with torch.no_grad():
        model.emb_norm.weight[0] = 1.0001234
        model.E_mask[0] = 0.12345679
        model.upos_head.bias[0] = 0.000123456
    orig_norm0 = float(model.emb_norm.weight[0].item())
    orig_mask0 = float(model.E_mask[0].item())
    orig_bias0 = float(model.upos_head.bias[0].item())
    assert float(np.float16(orig_norm0)) != orig_norm0

    ckpt_path = tmp_path / "stage2.pt"
    torch.save(
        {
            "schema_version": SCHEMA_VERSION,
            "schema_digest": SCHEMA_DIGEST,
            "cfg": cfg,
            "model_state": model.state_dict(),
            **_sample_counts(),
        },
        str(ckpt_path),
    )

    out_dir = tmp_path / "cli_out"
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
            "stage2",
            "--pgbase1",
        ]
    )
    assert rc == 0
    assert (out_dir / "stage2.safetensors").is_file()
    assert (out_dir / "stage2.pgbase1").is_file()
    arch = validate_pgbase1(out_dir / "stage2.pgbase1")
    assert arch.config.qk_norm is True
    assert arch.config.sem_dim == 64
    assert "delta_root" not in arch.tensors
    assert "W_sem_64.weight" not in arch.tensors
    assert float(arch.tensors["emb.norm"].to_f32()[0]) == orig_norm0
    assert float(arch.tensors["emb.mask"].to_f32()[0]) == orig_mask0
    assert float(arch.tensors["head.upos_b"].to_f32()[0]) == orig_bias0
