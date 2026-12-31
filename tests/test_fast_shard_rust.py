"""Tests for ``pangloss_transformer.fast_parse.rust_frontend`` and ``pg-fast-shard`` parity."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from pangloss_transformer.fast_parse import (  # noqa: E402
    DEFAULT_HASH_SEEDS,
    DEFAULT_TABLE_ROWS,
    decode_token_strings,
    export_feature_overrides,
    extract_token_features,
    find_pg_fast_shard,
    hash_features_to_indices,
    hash_tokens_rust,
    murmurhash64a,
    read_safetensors,
    read_safetensors_pure,
    split_batch_by_sentence,
    write_safetensors_pure,
)

# ---------------------------------------------------------------------------
# Always-on pure-Python .safetensors tests (no Rust binary required in CI)
# ---------------------------------------------------------------------------


def test_pure_safetensors_roundtrip_and_alignment(tmp_path: Path) -> None:
    path = tmp_path / "sample.safetensors"
    feat_ids = np.arange(48, dtype=np.int32).reshape(2, 6, 4)
    feat_raw = np.array([[0, 1, 2, 3, 4, (1 << 63) + 7]], dtype=np.uint64)
    ws_after = np.array([1, 0], dtype=np.uint8)
    empty = np.empty((0, 6, 4), dtype=np.int32)
    meta = {"format": "pg-fast-shard-v1", "lang": "de"}

    write_safetensors_pure(
        path,
        {
            "feat_ids": feat_ids,
            "feat_raw": feat_raw,
            "ws_after": ws_after,
            "empty": empty,
        },
        metadata=meta,
    )

    # Header length is 8-byte aligned.
    raw = path.read_bytes()
    (header_len,) = struct.unpack_from("<Q", raw, 0)
    assert header_len % 8 == 0

    got, got_meta = read_safetensors_pure(path, return_metadata=True)
    assert got_meta == meta
    assert np.array_equal(got["feat_ids"], feat_ids)
    assert got["feat_ids"].dtype == np.int32
    assert np.array_equal(got["feat_raw"], feat_raw)
    assert got["feat_raw"].dtype == np.uint64
    assert np.array_equal(got["ws_after"], ws_after)
    assert got["empty"].shape == (0, 6, 4)
    assert got["empty"].dtype == np.int32

    # When safetensors package is installed, confirm wire compatibility.
    pkg_got = read_safetensors(path, use_safetensors_pkg=True)
    assert np.array_equal(pkg_got["feat_ids"], feat_ids)
    assert np.array_equal(pkg_got["feat_raw"], feat_raw)
    assert np.array_equal(pkg_got["ws_after"], ws_after)


def test_pure_safetensors_rejects_corrupt_files(tmp_path: Path) -> None:
    short = tmp_path / "short.safetensors"
    short.write_bytes(b"abc")
    with pytest.raises(ValueError, match="too short"):
        read_safetensors_pure(short)

    bad_len = tmp_path / "bad_len.safetensors"
    bad_len.write_bytes(struct.pack("<Q", 9999) + b"{}")
    with pytest.raises(ValueError, match="invalid safetensors header length"):
        read_safetensors_pure(bad_len)

    bad_off = tmp_path / "bad_off.safetensors"
    hdr = b'{"x":{"dtype":"I32","shape":[2],"data_offsets":[0,4]}}'
    bad_off.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 4)
    with pytest.raises(ValueError, match="byte length mismatch"):
        read_safetensors_pure(bad_off)

    bad_bool = tmp_path / "bad_bool.safetensors"
    hdr_b = b'{"x":{"dtype":"I32","shape":[true],"data_offsets":[0,4]}}'
    bad_bool.write_bytes(struct.pack("<Q", len(hdr_b)) + hdr_b + b"\x00" * 4)
    with pytest.raises(ValueError, match="invalid shape"):
        read_safetensors_pure(bad_bool)

    bad_bool_off = tmp_path / "bad_bool_off.safetensors"
    hdr_bo = b'{"x":{"dtype":"I32","shape":[1],"data_offsets":[false,4]}}'
    bad_bool_off.write_bytes(struct.pack("<Q", len(hdr_bo)) + hdr_bo + b"\x00" * 4)
    with pytest.raises(ValueError, match="invalid data_offsets"):
        read_safetensors_pure(bad_bool_off)

    with pytest.raises(ValueError, match="reserved"):
        write_safetensors_pure(
            tmp_path / "reserved.safetensors",
            {"__metadata__": np.array([1], dtype=np.int32)},
        )


def test_pretokenized_delimiter_validation(tmp_path: Path) -> None:
    fake_exe = tmp_path / "fake_pg_fast_shard"
    fake_exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_exe.chmod(0o755)
    for bad in ("a\tb", "a\nb", "a\rb"):
        with pytest.raises(ValueError, match="forbidden delimiter"):
            hash_tokens_rust([[bad]], pretokenized=True, binary_path=fake_exe)


def test_export_overrides_and_missing_binary(tmp_path: Path) -> None:
    ov_path = tmp_path / "ov.tsv"
    export_feature_overrides(ov_path, symbol_ids={"X": 101, "a\tb": 42}, lexeme_norm={1: 2})
    text = ov_path.read_text(encoding="utf-8")
    assert "S\tX\t101" in text
    assert "S\ta\\tb\t42" in text
    assert "N\t1\t2" in text

    assert find_pg_fast_shard(tmp_path / "does_not_exist") is None
    with pytest.raises(FileNotFoundError, match="pg-fast-shard binary not found"):
        hash_tokens_rust(["Hello"], binary_path=tmp_path / "does_not_exist")


# ---------------------------------------------------------------------------
# Live Rust binary parity tests (skipped when pg-fast-shard is not built)
# ---------------------------------------------------------------------------


_MULTILINGUAL_SAMPLES: list[tuple[str, list[str]]] = [
    ("en", ["The", "European", "Parliament", "adopted", "new", "rules", "in", "2025", "."]),
    ("en", ["We", "do", "n't", "ignore", "(", "important", ")", "facts", "!"]),
    ("de", ["Die", "Europäische", "Union", "beschloss", "gestern", "neue", "Regeln", "."]),
    ("de", ["Häuser", ",", "Straßen", "und", "Ämter", "wurden", "geprüft", "."]),
    ("fi", ["Euroopan", "unioni", "hyväksyi", "eilen", "uudet", "säännöt", "."]),
    ("fi", ["Meidän", "on", "tuettava", "kestävää", "kehitystä", "kaikissa", "maissa", "."]),
    ("pl", ["W", "związku", "z", "tym", ",", "mówimy", ":", "nie", "ma", "zgody", "!"]),
    ("el", ["Η", "Ευρωπαϊκή", "Ένωση", "ενέκρινε", "νέους", "κανόνες", "."]),
    ("el", ["Τι", "συμβαίνει", ";", "Είμαστε", "εδώ", "…"]),
    ("es", ["¿", "Cómo", "está", "usted", "hoy", ",", "señor", "López", "?"]),
]


def _require_rust_binary() -> Path:
    exe = find_pg_fast_shard()
    if exe is None:
        pytest.skip("pg-fast-shard binary is not built")
    return exe


def test_rust_bit_exact_hash_parity_multilingual() -> None:
    exe = _require_rust_binary()
    token_lists = [toks for _, toks in _MULTILINGUAL_SAMPLES]

    batch = hash_tokens_rust(
        token_lists,
        lang="en",
        pretokenized=True,
        include_raw=True,
        combined_offsets=False,
        binary_path=exe,
        use_safetensors_pkg=False,
    )
    # Also confirm the safetensors package reads Rust's output identically when installed.
    batch_pkg = hash_tokens_rust(
        token_lists,
        lang="en",
        pretokenized=True,
        include_raw=True,
        combined_offsets=False,
        binary_path=exe,
        use_safetensors_pkg=True,
    )
    assert np.array_equal(batch["feat_ids"], batch_pkg["feat_ids"])
    assert np.array_equal(batch["feat_raw"], batch_pkg["feat_raw"])

    decoded = decode_token_strings(batch)
    assert decoded == token_lists

    rust_raw_sents = split_batch_by_sentence(batch, "feat_raw")
    rust_idx_sents = split_batch_by_sentence(batch, "feat_ids")
    assert len(rust_raw_sents) == len(token_lists)

    for (lang, toks), r_raw, r_idx in zip(
        _MULTILINGUAL_SAMPLES, rust_raw_sents, rust_idx_sents, strict=True
    ):
        py_raw = extract_token_features(toks)
        py_idx = hash_features_to_indices(
            py_raw, DEFAULT_HASH_SEEDS, DEFAULT_TABLE_ROWS, combined_offsets=False
        )
        assert np.array_equal(r_raw, py_raw), f"raw mismatch for {lang}: {toks}"
        assert np.array_equal(r_idx, py_idx), f"bucket mismatch for {lang}: {toks}"

    # Combined offsets parity.
    batch_off = hash_tokens_rust(
        token_lists,
        lang="en",
        pretokenized=True,
        combined_offsets=True,
        binary_path=exe,
        use_safetensors_pkg=False,
    )
    rust_off_sents = split_batch_by_sentence(batch_off, "feat_ids")
    for (_, toks), r_off in zip(_MULTILINGUAL_SAMPLES, rust_off_sents, strict=True):
        py_off = extract_token_features(
            toks,
            return_hash_indices=True,
            seeds=DEFAULT_HASH_SEEDS,
            table_rows=DEFAULT_TABLE_ROWS,
            combined_offsets=True,
        )
        assert np.array_equal(r_off, py_off)


def test_rust_overrides_and_dedup() -> None:
    exe = _require_rust_binary()
    sym_ids = {"X": 101, "XX": 102, ".": 97}
    lex_norm = {murmurhash64a(b"cant", 1): murmurhash64a(b"cannot", 1)}
    toks = [["Cant", "X", "."], ["cant", "X", "."]]

    batch = hash_tokens_rust(
        toks,
        pretokenized=True,
        include_raw=True,
        symbol_ids=sym_ids,
        lexeme_norm=lex_norm,
        binary_path=exe,
        use_safetensors_pkg=False,
    )
    py_raw = np.concatenate(
        [
            extract_token_features(s, symbol_ids=sym_ids, lexeme_norm=lex_norm)
            for s in toks
        ],
        axis=0,
    )
    assert np.array_equal(batch["feat_raw"], py_raw)

    # Raw text tokenization + normalized exact-line dedup.
    raw_batch = hash_tokens_rust(
        [
            "The European Parliament met yesterday.",
            "  the   european parliament met yesterday.  ",
            "We don't agree with this proposal!",
        ],
        lang="en",
        dedup=True,
        binary_path=exe,
        use_safetensors_pkg=False,
    )
    decoded = decode_token_strings(raw_batch)
    assert len(decoded) == 2
    assert decoded[0] == ["The", "European", "Parliament", "met", "yesterday", "."]
    assert decoded[1] == ["We", "do", "n't", "agree", "with", "this", "proposal", "!"]

    # Zero-token batch with include_raw=True must still contain feat_raw with shape [0, 6].
    empty_batch = hash_tokens_rust(
        ["", "   "],
        lang="en",
        include_raw=True,
        drop_empty=True,
        binary_path=exe,
        use_safetensors_pkg=False,
    )
    assert empty_batch["feat_ids"].shape == (0, 6, 4)
    assert empty_batch["feat_raw"].shape == (0, 6)
    assert empty_batch["feat_raw"].dtype == np.uint64

    # Invalid --rows (zero) must return a clean non-zero error instead of panicking.
    with pytest.raises(RuntimeError, match="must be positive"):
        hash_tokens_rust(
            [["hi"]],
            pretokenized=True,
            table_rows=(0, 10, 10, 10, 10, 10),
            binary_path=exe,
        )
