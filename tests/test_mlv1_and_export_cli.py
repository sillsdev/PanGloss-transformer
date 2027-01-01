"""Unit tests for MLV1 v1 export, pgpack v2 META hash reader, restamp, CLI, and gloss seeding.

Non-torch tests run cleanly with ``torch`` blocked from import.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import struct
import subprocess
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from pangloss_transformer import cli
from pangloss_transformer.export.mlv1 import (
    MLV1_VERSION,
    export_mlv1_json,
    load_mlv1_json,
    validate_mlv1_json,
)
from pangloss_transformer.export.pgmlm1 import (
    ZERO_HASH,
    PGMLM1Config,
    build_pgmlm1_config,
    parse_pgmlm1,
    read_pgpack_grammar_hash,
    restamp_pgmlm1_grammar_hash,
    serialize_pgmlm1,
)
from pangloss_transformer.models.vocab import MorphVocab
from pangloss_transformer.semantics import (
    StaticGlossTable,
    seed_root_embeddings_from_glosses,
)


def _fake_guid(n: int) -> str:
    return str(uuid.UUID(int=n))


def _make_pgpack_v2(
    sections: list[tuple[bytes, int, bytes]],
    *,
    magic: bytes = b"PGLOPACK",
    version: int = 2,
    corrupt_digest: bool = False,
) -> bytes:
    """Build a synthetic .pgpack v2 buffer matching pg-pack/src/format/v2.rs."""
    count = len(sections)
    header_end = 16 + 24 * count
    buf = bytearray()
    buf.extend(magic)
    buf.extend(struct.pack("<II", version, count))
    offset = header_end
    for tag, flags, payload in sections:
        buf.extend(tag)
        buf.extend(struct.pack("<IQQ", flags, offset, len(payload)))
        offset += len(payload)
    for _tag, _flags, payload in sections:
        buf.extend(payload)
    digest = hashlib.sha256(buf).digest()
    if corrupt_digest:
        digest = bytes([digest[0] ^ 0xFF]) + digest[1:]
    buf.extend(digest)
    return bytes(buf)


def _sample_vocab_and_config() -> tuple[MorphVocab, PGMLM1Config]:
    r1 = f"{_fake_guid(1)}:{_fake_guid(2)}"
    r2 = f"{_fake_guid(3)}:{_fake_guid(4)}"
    m1 = f"{_fake_guid(5)}:{_fake_guid(6)}"
    s1 = f"{_fake_guid(7)}|pre"
    s2 = "<unslotted:suffix>"
    vocab = MorphVocab(
        root_to_id={
            "<PAD>": 0,
            "<UNK>": 1,
            "<MASK>": 2,
            "<UNPARSED>": 3,
            "<BOS>": 4,
            "<EOS>": 5,
            r1: 6,
            r2: 7,
        },
        pos_to_id={
            "<PAD>": 0,
            "<UNK>": 1,
            "<MASK>": 2,
            "<UNPARSED>": 3,
            "<BOS>": 4,
            "<EOS>": 5,
            "n": 6,
            "v": 7,
        },
        morph_to_id={"<PAD>": 0, "<UNK>": 1, m1: 2},
        slot_to_id={"<PAD>": 0, "<UNK>": 1, s1: 2, s2: 3},
        excl_slots=(),
        rep_morphs=(),
        unamb_root_counts={},
        unamb_pos_counts={},
        unamb_pat_counts={},
    )
    cfg = PGMLM1Config(
        d_model=16,
        n_layers=1,
        n_heads=2,
        d_ff=32,
        max_seq_len=16,
        n_roots=vocab.n_roots,
        n_pos=vocab.n_pos,
        n_root_pos=0,
        n_morph=vocab.n_morphs,
        n_slot=vocab.n_slots,
        n_ord=17,
        n_excl_logits=0,
        n_rep=0,
    )
    return vocab, cfg


def _make_minimal_pgmlm1(
    cfg: PGMLM1Config,
    *,
    dtype: str = "i8",
    grammar_hash: bytes = ZERO_HASH,
    vocab_hash: bytes = ZERO_HASH,
) -> bytes:
    d = cfg.d_model
    hd = cfg.head_dim
    rng = np.random.default_rng(7)

    def mat(r: int, c: int) -> np.ndarray:
        return rng.normal(0.0, 0.05, size=(r, c)).astype(np.float32)

    def vec(n: int) -> np.ndarray:
        return rng.normal(0.0, 0.05, size=(n,)).astype(np.float32)

    tensors: dict[str, np.ndarray] = {
        "emb.root": mat(cfg.n_roots, d),
        "emb.pos": mat(cfg.n_pos, d),
        "emb.mask": vec(d),
        "emb.norm": vec(d),
        "final_norm": vec(d),
        "head.pos_w": mat(cfg.n_pos, d),
        "head.pos_b": vec(cfg.n_pos),
        "cond_pos.weight": mat(d, d),
        "head.root_proj_w": mat(d, d),
        "head.root_b": vec(cfg.n_roots),
        "head.cond_aff_w1": mat(d, 2 * d),
        "head.cond_aff_w2": mat(d, d),
        "head.excl_w": np.zeros((cfg.n_excl_logits, d), dtype=np.float32),
        "head.excl_b": np.zeros((cfg.n_excl_logits,), dtype=np.float32),
        "head.rep_w": np.zeros((cfg.n_rep, d), dtype=np.float32),
        "head.rep_b": np.zeros((cfg.n_rep,), dtype=np.float32),
    }
    if cfg.n_morph > 0:
        tensors["emb.morph"] = mat(cfg.n_morph, d)
        tensors["emb.slot"] = mat(cfg.n_slot, d)
        tensors["emb.ord"] = mat(cfg.n_ord, d)
    for i in range(cfg.n_layers):
        p = f"layer.{i}"
        tensors[f"{p}.norm1"] = vec(d)
        tensors[f"{p}.qkv"] = mat(cfg.qkv_dim, d)
        if cfg.qk_norm:
            tensors[f"{p}.q_norm"] = vec(hd)
            tensors[f"{p}.k_norm"] = vec(hd)
        tensors[f"{p}.o_proj"] = mat(d, d)
        tensors[f"{p}.norm2"] = vec(d)
        tensors[f"{p}.w_gate_up"] = mat(2 * cfg.d_ff, d)
        tensors[f"{p}.w_down"] = mat(d, cfg.d_ff)
    return serialize_pgmlm1(
        cfg, tensors, dtype=dtype, grammar_hash=grammar_hash, vocab_hash=vocab_hash
    )


# ---------------------------------------------------------------------------
# MLV1 export & validation
# ---------------------------------------------------------------------------


def test_mlv1_export_validate_roundtrip(tmp_path: Path) -> None:
    vocab, cfg = _sample_vocab_and_config()
    out_file = tmp_path / "sample.mlv1.json"
    payload = export_mlv1_json(vocab, out_file, config=cfg)

    assert payload["version"] == MLV1_VERSION
    assert list(payload.keys()) == [
        "version",
        "root_to_id",
        "pos_to_id",
        "morph_to_id",
        "slot_to_id",
    ]
    assert list(payload["root_to_id"].items())[:6] == [
        ("<PAD>", 0),
        ("<UNK>", 1),
        ("<MASK>", 2),
        ("<UNPARSED>", 3),
        ("<BOS>", 4),
        ("<EOS>", 5),
    ]
    assert list(payload["morph_to_id"].items())[:2] == [("<PAD>", 0), ("<UNK>", 1)]
    loaded = load_mlv1_json(out_file, config=cfg)
    assert loaded == payload


def test_mlv1_validation_rejects_invalid_payloads() -> None:
    vocab, cfg = _sample_vocab_and_config()
    good = export_mlv1_json(vocab)

    bad_version = dict(good, version=2)
    with pytest.raises(ValueError, match="unsupported MLV1 version"):
        validate_mlv1_json(bad_version)

    bool_version = dict(good, version=True)
    with pytest.raises(ValueError, match="unsupported MLV1 version"):
        validate_mlv1_json(bool_version)

    missing_key = dict(good)
    del missing_key["slot_to_id"]
    with pytest.raises(ValueError, match="missing required key 'slot_to_id'"):
        validate_mlv1_json(missing_key)

    wrong_special = dict(good, pos_to_id=dict(good["pos_to_id"], **{"<UNK>": 9}))
    with pytest.raises(ValueError, match="must be 1"):
        validate_mlv1_json(wrong_special)

    dup_id = dict(good, pos_to_id=dict(good["pos_to_id"], adj=6))
    with pytest.raises(ValueError, match="duplicate id"):
        validate_mlv1_json(dup_id)

    bad_slot_key = dict(good, slot_to_id=dict(good["slot_to_id"], badslot=4))
    with pytest.raises(ValueError, match="slot_to_id key"):
        validate_mlv1_json(bad_slot_key)

    bad_len_cfg = PGMLM1Config(
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        max_seq_len=cfg.max_seq_len,
        n_roots=cfg.n_roots + 1,
        n_pos=cfg.n_pos,
        n_root_pos=0,
        n_morph=cfg.n_morph,
        n_slot=cfg.n_slot,
        n_ord=cfg.n_ord,
        n_excl_logits=0,
        n_rep=0,
    )
    with pytest.raises(ValueError, match="root_to_id length"):
        validate_mlv1_json(good, config=bad_len_cfg)

    no_aff_cfg = PGMLM1Config(
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        max_seq_len=cfg.max_seq_len,
        n_roots=cfg.n_roots,
        n_pos=cfg.n_pos,
        n_root_pos=0,
        n_morph=0,
        n_slot=0,
        n_ord=0,
        n_excl_logits=0,
        n_rep=0,
    )
    validate_mlv1_json(dict(good, morph_to_id={}, slot_to_id={}), config=no_aff_cfg)
    validate_mlv1_json(
        dict(
            good,
            morph_to_id={"<PAD>": 0, "<UNK>": 1},
            slot_to_id={"<PAD>": 0, "<UNK>": 1},
        ),
        config=no_aff_cfg,
    )
    with pytest.raises(ValueError, match="morph_to_id length"):
        validate_mlv1_json(good, config=no_aff_cfg)


# ---------------------------------------------------------------------------
# .pgpack v2 META.semanticHash reader
# ---------------------------------------------------------------------------


def test_read_pgpack_grammar_hash_plain_and_gzip(tmp_path: Path) -> None:
    sem_hex = hashlib.sha256(b"demo-grammar-v1").hexdigest()
    meta_json = json.dumps(
        {"metadataVersion": 1, "grammarId": "pg1:demo", "semanticHash": sem_hex}
    ).encode("utf-8")

    plain_path = tmp_path / "plain.pgpack"
    plain_path.write_bytes(
        _make_pgpack_v2([(b"MNFT", 0, b"{}"), (b"RUNT", 0, b"{}"), (b"META", 0, meta_json)])
    )
    assert read_pgpack_grammar_hash(plain_path) == bytes.fromhex(sem_hex)

    gz_path = tmp_path / "gz.pgpack"
    gz_meta = gzip.compress(meta_json)
    gz_path.write_bytes(
        _make_pgpack_v2([(b"MNFT", 0, b"{}"), (b"RUNT", 0, b"{}"), (b"META", 1, gz_meta)])
    )
    assert read_pgpack_grammar_hash(gz_path) == bytes.fromhex(sem_hex)


def _encode_guid_ref(slot: int) -> bytes:
    return bytes([0x01, (slot >> 14) & 0x7F, (slot >> 7) & 0x7F, slot & 0x7F])


def _make_pggr_pggt_pair(
    guids: list[bytes], meta_parts: list[bytes]
) -> tuple[bytes, bytes]:
    runt = bytearray(b"PGGT")
    runt.extend(struct.pack("<II", 2, len(guids)))
    for g in guids:
        runt.extend(g)
    runt.extend(b"{}")

    meta = bytearray(b"PGGR")
    meta.extend(struct.pack("<I", 2))
    for part in meta_parts:
        meta.extend(part)
    return bytes(runt), bytes(meta)


def test_read_pgpack_grammar_hash_pggr_pggt_plain_and_gzip(tmp_path: Path) -> None:
    sem_hex = hashlib.sha256(b"demo-pggr-grammar").hexdigest()
    # Cover slots 1, 0x22 ('"'), 0x5c ('\\'), and 16513 (0x01 byte inside index).
    max_slot = 16513
    guids = [uuid.UUID(int=i).bytes for i in range(max_slot + 1)]
    for slot in (1, 0x22, 0x5C, 16513):
        gid_text = str(uuid.UUID(int=slot)).encode("ascii")
        meta_parts = [
            b'{"metadataVersion":1,"grammarId":"pg1:demo","ref":"',
            _encode_guid_ref(slot),
            b'","semanticHash":"',
            sem_hex.encode("ascii"),
            b'","senseGlosses":{"',
            _encode_guid_ref(0x22),
            b'":"',
            gid_text,
            b'"}}',
        ]
        runt_raw, meta_raw = _make_pggr_pggt_pair(guids, meta_parts)

        plain_path = tmp_path / f"pggr_plain_{slot}.pgpack"
        plain_path.write_bytes(
            _make_pgpack_v2(
                [(b"MNFT", 0, b"{}"), (b"RUNT", 0, runt_raw), (b"META", 0, meta_raw)]
            )
        )
        assert read_pgpack_grammar_hash(plain_path) == bytes.fromhex(sem_hex)

        if slot in (0x22, 0x5C, 16513):
            gz_path = tmp_path / f"pggr_gz_{slot}.pgpack"
            gz_path.write_bytes(
                _make_pgpack_v2(
                    [
                        (b"MNFT", 0, b"{}"),
                        (b"RUNT", 1, gzip.compress(runt_raw)),
                        (b"META", 1, gzip.compress(meta_raw)),
                    ]
                )
            )
            assert read_pgpack_grammar_hash(gz_path) == bytes.fromhex(sem_hex)


def test_read_pgpack_grammar_hash_rejects_bad_inputs(tmp_path: Path) -> None:
    sem_hex = hashlib.sha256(b"demo-grammar").hexdigest()
    good_meta = json.dumps({"semanticHash": sem_hex}).encode("utf-8")

    bad_magic = tmp_path / "bad_magic.pgpack"
    bad_magic.write_bytes(_make_pgpack_v2([(b"MNFT", 0, b"{}")], magic=b"BADMAGIC"))
    with pytest.raises(ValueError, match="invalid .pgpack magic"):
        read_pgpack_grammar_hash(bad_magic)

    bad_ver = tmp_path / "bad_ver.pgpack"
    bad_ver.write_bytes(_make_pgpack_v2([(b"MNFT", 0, b"{}")], version=1))
    with pytest.raises(ValueError, match="unsupported .pgpack version"):
        read_pgpack_grammar_hash(bad_ver)

    mnft_not_first = tmp_path / "mnft_not_first.pgpack"
    mnft_not_first.write_bytes(
        _make_pgpack_v2([(b"META", 0, good_meta), (b"MNFT", 0, b"{}")])
    )
    with pytest.raises(ValueError, match="MNFT must be the first"):
        read_pgpack_grammar_hash(mnft_not_first)

    dup_tag = tmp_path / "dup_tag.pgpack"
    dup_tag.write_bytes(
        _make_pgpack_v2([(b"MNFT", 0, b"{}"), (b"RUNT", 0, b"{}"), (b"RUNT", 0, b"{}")])
    )
    with pytest.raises(ValueError, match="duplicate RUNT section"):
        read_pgpack_grammar_hash(dup_tag)

    bad_digest = tmp_path / "bad_digest.pgpack"
    bad_digest.write_bytes(
        _make_pgpack_v2([(b"MNFT", 0, b"{}"), (b"META", 0, good_meta)], corrupt_digest=True)
    )
    with pytest.raises(ValueError, match="SHA-256 integrity digest mismatch"):
        read_pgpack_grammar_hash(bad_digest)

    missing_meta = tmp_path / "no_meta.pgpack"
    missing_meta.write_bytes(_make_pgpack_v2([(b"MNFT", 0, b"{}"), (b"RUNT", 0, b"{}")]))
    with pytest.raises(ValueError, match="missing required META section"):
        read_pgpack_grammar_hash(missing_meta)

    missing_field = tmp_path / "missing_field.pgpack"
    missing_field.write_bytes(
        _make_pgpack_v2([(b"MNFT", 0, b"{}"), (b"META", 0, b'{"metadataVersion": 1}')])
    )
    with pytest.raises(ValueError, match="missing required 'semanticHash'"):
        read_pgpack_grammar_hash(missing_field)

    malformed_hash = tmp_path / "malformed.pgpack"
    malformed_hash.write_bytes(
        _make_pgpack_v2([(b"MNFT", 0, b"{}"), (b"META", 0, b'{"semanticHash": "not-hex"}')])
    )
    with pytest.raises(ValueError, match="valid 64-hex"):
        read_pgpack_grammar_hash(malformed_hash)

    # PGGR negative cases: missing RUNT, non-PGGT RUNT, out-of-range slot, bad PGGR version.
    pggr_meta = b"PGGR" + struct.pack("<I", 2) + b'{"ref":"' + _encode_guid_ref(0) + b'"}'
    pggr_no_runt = tmp_path / "pggr_no_runt.pgpack"
    pggr_no_runt.write_bytes(_make_pgpack_v2([(b"MNFT", 0, b"{}"), (b"META", 0, pggr_meta)]))
    with pytest.raises(ValueError, match="GUID table RUNT lacks"):
        read_pgpack_grammar_hash(pggr_no_runt)

    pggr_plain_runt = tmp_path / "pggr_plain_runt.pgpack"
    pggr_plain_runt.write_bytes(
        _make_pgpack_v2([(b"MNFT", 0, b"{}"), (b"RUNT", 0, b"{}"), (b"META", 0, pggr_meta)])
    )
    with pytest.raises(ValueError, match="GUID table RUNT lacks"):
        read_pgpack_grammar_hash(pggr_plain_runt)

    oob_runt, oob_meta = _make_pggr_pggt_pair(
        [uuid.UUID(int=1).bytes], [b'{"ref":"', _encode_guid_ref(5), b'"}']
    )
    pggr_oob = tmp_path / "pggr_oob.pgpack"
    pggr_oob.write_bytes(
        _make_pgpack_v2([(b"MNFT", 0, b"{}"), (b"RUNT", 0, oob_runt), (b"META", 0, oob_meta)])
    )
    with pytest.raises(ValueError, match="outside the RUNT GUID table"):
        read_pgpack_grammar_hash(pggr_oob)

    bad_pggr_ver = b"PGGR" + struct.pack("<I", 3) + b"{}"
    pggr_ver_path = tmp_path / "pggr_bad_ver.pgpack"
    pggr_ver_path.write_bytes(
        _make_pgpack_v2(
            [(b"MNFT", 0, b"{}"), (b"RUNT", 0, oob_runt), (b"META", 0, bad_pggr_ver)]
        )
    )
    with pytest.raises(ValueError, match="unsupported PGGR version"):
        read_pgpack_grammar_hash(pggr_ver_path)


# ---------------------------------------------------------------------------
# PGMLM1 restamping
# ---------------------------------------------------------------------------


def test_restamp_pgmlm1_grammar_hash_roundtrip_and_validation(tmp_path: Path) -> None:
    _, cfg = _sample_vocab_and_config()
    h1 = hashlib.sha256(b"g1").digest()
    h2 = hashlib.sha256(b"g2").digest()
    vh = hashlib.sha256(b"v1").digest()

    src = tmp_path / "src.i8.pgmlm1"
    dst = tmp_path / "dst.i8.pgmlm1"
    src.write_bytes(_make_minimal_pgmlm1(cfg, grammar_hash=h1, vocab_hash=vh))

    restamp_pgmlm1_grammar_hash(src, dst, h2.hex())
    arch = parse_pgmlm1(dst.read_bytes())
    assert arch.grammar_hash == h2
    assert arch.vocab_hash == vh
    assert set(arch.tensors.keys()) == set(parse_pgmlm1(src.read_bytes()).tensors.keys())

    # Atomic in-place restamp (src == dst)
    h3 = hashlib.sha256(b"g3").digest()
    restamp_pgmlm1_grammar_hash(dst, dst, h3)
    assert parse_pgmlm1(dst.read_bytes()).grammar_hash == h3

    # Rejects syntactically valid PGMLM1 missing required tensors
    incomplete = tmp_path / "incomplete.pgmlm1"
    incomplete.write_bytes(
        serialize_pgmlm1(
            cfg,
            {"emb.root": np.zeros((cfg.n_roots, cfg.d_model), dtype=np.float32)},
            dtype="f32",
            grammar_hash=h1,
            vocab_hash=vh,
        )
    )
    with pytest.raises(ValueError, match="missing required tensor"):
        restamp_pgmlm1_grammar_hash(incomplete, dst, h2)

    # Rejects bad hash string and corrupt source archive
    with pytest.raises(ValueError, match="valid 64-hex"):
        restamp_pgmlm1_grammar_hash(src, dst, "short")

    corrupt = tmp_path / "corrupt.pgmlm1"
    corrupt.write_bytes(b"NOT_A_PGMLM1_FILE" * 8)
    with pytest.raises(ValueError, match="invalid PGMLM1 magic"):
        restamp_pgmlm1_grammar_hash(corrupt, dst, h2)


def test_build_pgmlm1_config_accepts_dict_vocab() -> None:
    vocab, cfg = _sample_vocab_and_config()
    vocab_dict = export_mlv1_json(vocab)
    raw = _make_minimal_pgmlm1(cfg, dtype="f32")
    tensors = {k: v.to_f32() for k, v in parse_pgmlm1(raw).tensors.items()}
    cfg_dict = {
        "d_model": cfg.d_model,
        "n_layers": cfg.n_layers,
        "n_heads": cfg.n_heads,
        "d_ff": cfg.d_ff,
        "max_seq_len": cfg.max_seq_len,
    }
    derived = build_pgmlm1_config(cfg_dict, tensors, vocab_dict)
    assert derived.n_roots == vocab.n_roots
    assert derived.n_pos == vocab.n_pos
    assert derived.n_morph == vocab.n_morphs
    assert derived.n_slot == vocab.n_slots


# ---------------------------------------------------------------------------
# CLI torch-free tests (--help, --restamp)
# ---------------------------------------------------------------------------


def test_export_cli_help_and_restamp_without_torch(tmp_path: Path) -> None:
    _, cfg = _sample_vocab_and_config()
    h_old = hashlib.sha256(b"old-g").hexdigest()
    h_new = hashlib.sha256(b"new-g").hexdigest()
    vh = hashlib.sha256(b"vocab").digest()

    src = tmp_path / "model.i8.pgmlm1"
    dst = tmp_path / "model.restamped.i8.pgmlm1"
    pack = tmp_path / "grammar.pgpack"
    src.write_bytes(_make_minimal_pgmlm1(cfg, grammar_hash=bytes.fromhex(h_old), vocab_hash=vh))
    pack.write_bytes(
        _make_pgpack_v2(
            [(b"MNFT", 0, b"{}"), (b"META", 0, json.dumps({"semanticHash": h_new}).encode())]
        )
    )

    script = (
        "import sys; "
        "sys.modules['torch'] = None; "
        "from pangloss_transformer import cli; "
        "raise SystemExit(cli.main(['export', '--help']))"
    )
    proc_help = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert proc_help.returncode == 0, proc_help.stderr
    assert "--pgpack" in proc_help.stdout
    assert "--out-dir" in proc_help.stdout

    restamp_script = (
        "import sys; "
        "sys.modules['torch'] = None; "
        "from pangloss_transformer import cli; "
        f"rc = cli.main(['export', '--restamp', {str(src)!r}, '--pgpack', {str(pack)!r}, "
        f"'--out', {str(dst)!r}]); "
        "assert 'torch' not in sys.modules or sys.modules['torch'] is None; "
        "raise SystemExit(rc)"
    )
    proc_rs = subprocess.run(
        [sys.executable, "-c", restamp_script], capture_output=True, text=True, check=False
    )
    assert proc_rs.returncode == 0, proc_rs.stderr
    assert parse_pgmlm1(dst.read_bytes()).grammar_hash == bytes.fromhex(h_new)

    # Incompatible flags with --restamp are rejected instead of silently ignored
    for extra in (
        ["--vocab-hash", h_new],
        ["--use-ema"],
        ["--lang", "swh"],
        ["--variant", "base"],
        ["--dtype", "i8"],
    ):
        rc = cli.main(
            ["export", "--restamp", str(src), "--pgpack", str(pack), "--out", str(dst), *extra]
        )
        assert rc == 2, f"expected rc=2 for --restamp with {extra}"


# ---------------------------------------------------------------------------
# CLI --ckpt + --out-dir + manifest.json (requires torch)
# ---------------------------------------------------------------------------


def test_export_cli_ckpt_out_dir_bundle(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    torch = pytest.importorskip("torch")
    from pangloss_transformer.models.backbone import EnhancerConfig, TargetMorphEnhancer

    vocab, _ = _sample_vocab_and_config()
    cfg = EnhancerConfig(
        d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=16, qk_norm=False
    )
    net = TargetMorphEnhancer(cfg, vocab)
    ckpt_path = tmp_path / "swh_base.pt"
    torch.save({"cfg": vars(cfg), "state_dict": net.state_dict(), "vocab": vocab}, ckpt_path)

    sem_hex = hashlib.sha256(b"swh-pack").hexdigest()
    vocab_hex = hashlib.sha256(b"swh-inv").hexdigest()
    pack_path = tmp_path / "swh.pgpack"
    pack_path.write_bytes(
        _make_pgpack_v2(
            [(b"MNFT", 0, b"{}"), (b"META", 0, json.dumps({"semanticHash": sem_hex}).encode())]
        )
    )

    out_dir = tmp_path / "release"
    rc = cli.main(
        [
            "export",
            "--ckpt",
            str(ckpt_path),
            "--pgpack",
            str(pack_path),
            "--vocab-hash",
            vocab_hex,
            "--dtype",
            "i8",
            "--lang",
            "swh",
            "--variant",
            "base",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()

    mlm_file = out_dir / "swh_base.i8.pgmlm1"
    mlv_file = out_dir / "swh_base.mlv1.json"
    manifest_file = out_dir / "manifest.json"
    assert mlm_file.is_file()
    assert mlv_file.is_file()
    assert manifest_file.is_file()

    arch = parse_pgmlm1(mlm_file.read_bytes())
    assert arch.grammar_hash == bytes.fromhex(sem_hex)
    assert arch.vocab_hash == bytes.fromhex(vocab_hex)
    validate_mlv1_json(json.loads(mlv_file.read_text(encoding="utf-8")), config=arch.config)

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["lang"] == "swh"
    assert manifest["variant"] == "base"
    assert manifest["semanticHash"] == sem_hex
    assert manifest["vocabHash"] == vocab_hex
    assert manifest["mlmFile"] == "swh_base.i8.pgmlm1"
    assert manifest["mlvFile"] == "swh_base.mlv1.json"
    assert manifest["mlmBytes"] == mlm_file.stat().st_size
    assert manifest["mlvBytes"] == mlv_file.stat().st_size
    assert manifest["modelVersion"] == "0.1.0"

    # Also verify dict-formatted ckpt["vocab"] works end-to-end
    dict_ckpt = tmp_path / "swh_dict.pt"
    torch.save(
        {
            "cfg": vars(cfg),
            "state_dict": net.state_dict(),
            "vocab": export_mlv1_json(vocab),
        },
        dict_ckpt,
    )
    dict_out = tmp_path / "release_dict"
    rc_dict = cli.main(
        [
            "export",
            "--ckpt",
            str(dict_ckpt),
            "--pgpack",
            str(pack_path),
            "--vocab-hash",
            vocab_hex,
            "--lang",
            "swh",
            "--out-dir",
            str(dict_out),
        ]
    )
    assert rc_dict == 0
    _ = capsys.readouterr()
    assert (dict_out / "swh_base.i8.pgmlm1").is_file()
    assert (dict_out / "swh_base.mlv1.json").is_file()


# ---------------------------------------------------------------------------
# #21 gloss resolver + qualifier codec seeding helper (pure NumPy, torch-free)
# ---------------------------------------------------------------------------


def test_seed_root_embeddings_from_glosses_pure_numpy() -> None:
    vocab = MorphVocab(
        root_to_id={
            "<PAD>": 0,
            "<UNK>": 1,
            "<MASK>": 2,
            "<UNPARSED>": 3,
            "<BOS>": 4,
            "<EOS>": 5,
            "r:bank": 6,
            "r:walk": 7,
            "r:echo": 8,
            "r:keep": 9,
            "r:guid": 10,
        },
        pos_to_id={
            "<PAD>": 0,
            "<UNK>": 1,
            "<MASK>": 2,
            "<UNPARSED>": 3,
            "<BOS>": 4,
            "<EOS>": 5,
            "n": 6,
        },
        morph_to_id={"<PAD>": 0, "<UNK>": 1},
        slot_to_id={"<PAD>": 0, "<UNK>": 1},
        excl_slots=(),
        rep_morphs=(),
        unamb_root_counts={},
        unamb_pos_counts={},
        unamb_pat_counts={},
    )
    table = StaticGlossTable(
        {
            "bank": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "river": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            "walk": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
            "slow": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        }
    )
    raw_glosses = {
        "r:bank": {
            "glosses": {
                "en-x-unique": "bank.river (noun)",
                "en": "money place",
            }
        },
        "r:walk": "walk.slow (verb); run",
        "r:echo": {"en": "kula", "form": "kula"},
        "r:keep": {"en": "bank"},
        "r:guid": {"glosses": {"en-x-unique": _fake_guid(99), "en": "walk"}},
    }
    base = np.zeros((vocab.n_roots, 4), dtype=np.float32)
    base[9] = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    seeded, stats = seed_root_embeddings_from_glosses(
        vocab, raw_glosses, table, base_vecs=base, overwrite_existing=False
    )
    assert seeded is not None
    # en-x-unique bank.river puts head weight on axis 0 and decayed qualifier on axis 1
    assert seeded[6, 0] > seeded[6, 1] > 0.0
    # cleaned en walk.slow puts head weight on axis 2 and qualifier on axis 3
    assert seeded[7, 2] > seeded[7, 3] > 0.0
    # echo stays zero
    assert float(np.linalg.norm(seeded[8])) == 0.0
    # existing non-zero row preserved when overwrite_existing=False
    assert np.allclose(seeded[9], np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
    # GUID in en-x-unique skipped, falls back to cleaned en "walk"
    assert np.allclose(seeded[10], np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32))
    assert stats == {
        "n_seeded": 3,
        "n_from_en_x_unique": 1,
        "n_from_en": 2,
        "n_fallback_base": 1,
        "n_missing": 0,
        "n_echo": 1,
        "n_skipped_guid": 1,
    }

    # Graceful fallback when lookup is unavailable
    unchanged, fb_stats = seed_root_embeddings_from_glosses(
        vocab, raw_glosses, None, base_vecs=base
    )
    assert unchanged is not None
    assert np.allclose(unchanged, base)
    assert fb_stats["n_seeded"] == 0
    assert fb_stats["n_fallback_base"] == 1


def test_run_finetune_wires_gloss_seeding_with_fallback() -> None:
    torch = pytest.importorskip("torch")
    from pangloss_transformer.models.universal_enhancer import (
        UniversalEnhancerConfig,
        UniversalMorphEnhancer,
    )
    from pangloss_transformer.train.finetune import run_finetune

    @dataclass
    class _Root:
        id: str
        pos: str

    @dataclass
    class _Analysis:
        root: _Root
        pos: str
        layers: tuple = ()

    @dataclass
    class _Event:
        kind: str
        readings: tuple[_Analysis, ...] = ()
        analysis: _Analysis | None = None

    sents = [[_Event("word", (_Analysis(_Root("r:bank", "NOUN"), "NOUN"),))]]
    vocab = MorphVocab.fit(sents)
    vocab.root_to_id["r:walk"] = len(vocab.root_to_id)

    ucfg = UniversalEnhancerConfig(
        d_model=16, n_layers=1, n_heads=2, d_ff=32, sem_dim=4, sem_bottleneck=4, n_roots=8
    )
    umodel = UniversalMorphEnhancer(ucfg)
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        ckpt_path = Path(td) / "u.pt"
        torch.save({"cfg": vars(ucfg), "model_state": umodel.state_dict()}, ckpt_path)
        bundle = {
            "train": sents,
            "select": sents,
            "vocab": vocab,
            "uv2_inventory": {"pos_map": {"NOUN": "NOUN"}, "morph_map": {}, "slot_map": {}},
            "target_labse_vecs": torch.zeros((vocab.n_roots, 4), dtype=torch.float32),
        }
        table = StaticGlossTable(
            {
                "bank": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                "river": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
                "walk": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
            }
        )
        root_glosses = {
            "r:bank": {"glosses": {"en-x-unique": "bank.river", "en": "money"}},
            "r:walk": "walk",
        }
        res_with = run_finetune(
            lang="swh",
            data_bundle=bundle,
            arm="pretrained",
            pretrained_ckpt=ckpt_path,
            epochs=1,
            batch_size=1,
            gloss_lookup=table,
            root_glosses=root_glosses,
            device_str="cpu",
        )
        assert res_with["gloss_seed_stats"] is not None
        assert res_with["gloss_seed_stats"]["n_seeded"] == 2
        assert res_with["gloss_seed_stats"]["n_from_en_x_unique"] == 1
        assert res_with["gloss_seed_stats"]["n_from_en"] == 1

        res_without = run_finetune(
            lang="swh",
            data_bundle=bundle,
            arm="pretrained",
            pretrained_ckpt=ckpt_path,
            epochs=1,
            batch_size=1,
            device_str="cpu",
        )
        assert res_without["gloss_seed_stats"] is None

