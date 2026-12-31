"""Regression tests for issue #14 item 2, native ufeat_counts checkpoints, and WSD."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pangloss_transformer.fast_parse.pipeline import (  # noqa: E402
    build_uv2_shards,
)
from pangloss_transformer.fast_parse.rust_frontend import write_safetensors_pure  # noqa: E402
from pangloss_transformer.models.universal_enhancer import (  # noqa: E402
    UniversalEnhancerConfig,
    UniversalMorphEnhancer,
)
from pangloss_transformer.models.vocab import (  # noqa: E402
    ID_PAD,
    SPECIAL_TOKS,
    TOK_PAD,
    TOK_UNK,
    MorphVocab,
)
from pangloss_transformer.schema.pangloss_u_v2 import UFEAT_V2_DIM, UFEAT_V2_INDEX  # noqa: E402
from pangloss_transformer.train.finetune import (  # noqa: E402
    WSDScheduler,
    build_root_anchor_weights,
    calibrate_unseen_root_bias,
    compute_target_train_counts,
    count_frozen_unseen_rows,
    run_finetune,
)
from pangloss_transformer.train.pretrain import (  # noqa: E402
    _list_shard_paths,
    _load_root_vocab,
    _save_pretrain_checkpoint,
    compute_shard_ufeat_counts,
    load_universal_checkpoint,
    run_cooldown,
    run_pretrain,
)


@dataclass
class _Root:
    id: str
    pos: str


@dataclass
class _Layer:
    id: str
    slot: str
    side: str


@dataclass
class _Analysis:
    root: _Root
    pos: str
    layers: tuple[_Layer, ...] = ()


@dataclass
class _Event:
    kind: str
    readings: tuple[_Analysis, ...] = ()
    analysis: _Analysis | None = None


def _build_synthetic_bundle() -> tuple[dict, MorphVocab]:
    train_sents = [
        [
            _Event(
                "word",
                (
                    _Analysis(
                        _Root("r:run", "VERB"),
                        "VERB",
                        (_Layer("m:pst", "TAM", "pre"),),
                    ),
                ),
            ),
            _Event(
                "word",
                (
                    _Analysis(
                        _Root("r:cat", "NOUN"),
                        "NOUN",
                        (_Layer("m:pl", "NUM", "suf"),),
                    ),
                ),
            ),
        ],
        [
            _Event(
                "word",
                (
                    _Analysis(
                        _Root("r:run", "VERB"),
                        "VERB",
                        (_Layer("m:pst", "TAM", "pre"),),
                    ),
                ),
            ),
            _Event(
                "word",
                (
                    _Analysis(
                        _Root("r:tree", "NOUN"),
                        "NOUN",
                        (_Layer("m:sg", "NUM", "suf"),),
                    ),
                ),
            ),
        ],
    ]
    vocab = MorphVocab.fit(train_sents)
    # Add 2 unseen roots and 3 unseen non-special morphs (plus specials <PAD>, <UNK>)
    for name in ("r:unseen_a", "r:unseen_b"):
        vocab.root_to_id[name] = len(vocab.root_to_id)
    for name in ("m:unseen_1", "m:unseen_2", "m:unseen_3"):
        vocab.morph_to_id[name] = len(vocab.morph_to_id)

    select_sents = [
        [
            _Event("word", (_Analysis(_Root("r:unseen_a", "NOUN"), "NOUN", ()),)),
            _Event("word", (_Analysis(_Root("r:cat", "NOUN"), "NOUN", ()),)),
        ]
    ]
    uv2_map = {
        "pos_map": {"VERB": "VERB", "NOUN": "NOUN"},
        "morph_map": {
            "m:pst": ("TENSE_PST",),
            "m:pl": ("NUM_PL",),
            "m:sg": ("NUM_SG",),
        },
        "slot_map": {"TAM|pre": "TENSE_ASP_MOOD", "NUM|suf": "NUM_GEN"},
    }
    gen = torch.Generator().manual_seed(21)
    labse = torch.randn((vocab.n_roots, 16), generator=gen)
    labse[ID_PAD].zero_()
    bundle = {
        "train": train_sents,
        "select": select_sents,
        "test": select_sents,
        "vocab": vocab,
        "uv2_inventory": uv2_map,
        "target_labse_vecs": labse,
    }
    return bundle, vocab


def test_n_unseen_morphs_frozen_excludes_special_tokens_issue_14() -> None:
    bundle, vocab = _build_synthetic_bundle()
    # Explicitly ensure <PAD> and <UNK> exist with zero occurrences
    assert vocab.morph_to_id[TOK_PAD] == 0
    assert vocab.morph_to_id[TOK_UNK] == 1

    # Seen roots: r:run, r:cat, r:tree -> unseen non-special roots: r:unseen_a, r:unseen_b (2)
    # Seen morphs: m:pst, m:pl, m:sg -> unseen non-special morphs: m:unseen_{1,2,3} (3)
    root_counts = torch.zeros((vocab.n_roots,), dtype=torch.float32)
    for rkey in ("r:run", "r:cat", "r:tree"):
        root_counts[vocab.root_to_id[rkey]] = 1.0
    morph_counts = torch.zeros((vocab.n_morphs,), dtype=torch.float32)
    for mkey in ("m:pst", "m:pl", "m:sg"):
        morph_counts[vocab.morph_to_id[mkey]] = 1.0

    counts = count_frozen_unseen_rows(root_counts, morph_counts, vocab)
    assert counts["n_unseen_roots_frozen"] == 2
    assert counts["n_unseen_morphs_frozen"] == 3  # excludes <PAD> and <UNK>

    # Verify raw zero-count sum would have overcounted specials
    raw_unseen_morphs = int((morph_counts == 0).sum().item())
    assert raw_unseen_morphs == 5
    assert counts["n_unseen_morphs_frozen"] == raw_unseen_morphs - 2

    # End-to-end check through run_finetune(..., freeze_unseen=True)
    res = run_finetune(
        lang="swh",
        data_bundle=bundle,
        arm="scratch",
        seed=42,
        epochs=1,
        batch_size=2,
        freeze_unseen=True,
        device_str="cpu",
    )
    assert res["n_unseen_roots_frozen"] == 2
    assert res["n_unseen_morphs_frozen"] == 3

    # Also verify compute_target_train_counts keeps exact shape and special rows at zero
    rc, mc = compute_target_train_counts(
        torch.tensor([vocab.root_to_id["r:run"]]),
        torch.tensor([[vocab.morph_to_id["m:pl"], 0]]),
        vocab,
    )
    assert mc[vocab.morph_to_id[TOK_UNK]].item() == 0.0
    assert rc[ID_PAD].item() == 0.0


def test_save_pretrain_checkpoint_persists_ufeat_counts_roundtrip(tmp_path: Path) -> None:
    cfg = UniversalEnhancerConfig(
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        sem_dim=16,
        sem_bottleneck=8,
        n_roots=12,
    )
    model = UniversalMorphEnhancer(cfg)
    opt = torch.optim.AdamW(model.param_groups(lr=1e-3))
    sched = WSDScheduler(opt, warmup_steps=5)

    counts = np.zeros((UFEAT_V2_DIM,), dtype=np.int64)
    counts[UFEAT_V2_INDEX["NUM_PL"]] = 150
    counts[UFEAT_V2_INDEX["TENSE_PST"]] = 220

    ckpt_path = tmp_path / "stage1.pt"
    _save_pretrain_checkpoint(
        ckpt_path,
        phase="stable",
        model=model,
        optimizer=opt,
        scheduler=sched,
        step=10,
        sents_seen=640,
        epoch=0,
        shard_cursor=0,
        batch_cursor=10,
        saved_milestones=[],
        seed=42,
        py_rng=random.Random(42),
        data_dir=str(tmp_path),
        ufeat_counts=counts,
    )

    loaded_model, ckpt = load_universal_checkpoint(ckpt_path, device="cpu")
    assert "ufeat_counts" in ckpt
    assert ckpt["ufeat_counts"].dtype == torch.int64
    assert np.array_equal(ckpt["ufeat_counts"].numpy(), counts)
    assert loaded_model.cfg == cfg

    # Mismatched ufeat_counts length raises ValueError instead of silently corrupting checkpoint
    with pytest.raises(ValueError, match="ufeat_counts length"):
        _save_pretrain_checkpoint(
            tmp_path / "bad.pt",
            phase="stable",
            model=model,
            optimizer=opt,
            scheduler=sched,
            step=1,
            sents_seen=64,
            epoch=0,
            shard_cursor=0,
            batch_cursor=1,
            saved_milestones=[],
            seed=42,
            py_rng=random.Random(42),
            data_dir=str(tmp_path),
            ufeat_counts=np.zeros((UFEAT_V2_DIM - 1,), dtype=np.int64),
        )


def test_pretrain_cooldown_finetune_propagates_ufeat_counts(tmp_path: Path) -> None:
    # Build a tiny .safetensors shard matching fast-shard output format
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    vocab_tokens = list(SPECIAL_TOKS) + ["run", "house", "walk", "tree", "dog", "sun"]
    n_roots = len(vocab_tokens)
    (shard_dir / "root_vocab.json").write_text(
        json.dumps(
            {
                "vocab_size": n_roots,
                "special_toks": list(SPECIAL_TOKS),
                "tokens": vocab_tokens,
                "freqs": [0] * len(SPECIAL_TOKS) + [10, 8, 6, 5, 4, 3],
            }
        ),
        encoding="utf-8",
    )

    pl_id = UFEAT_V2_INDEX["NUM_PL"]
    pst_id = UFEAT_V2_INDEX["TENSE_PST"]
    # 4 sentences, 3 tokens each = 12 tokens
    sent_offsets = np.array([0, 3, 6, 9, 12], dtype=np.int64)
    root_ids = np.array([6, 7, 8, 9, 10, 11, 6, 8, 7, 10, 9, 11], dtype=np.int32)
    upos_ids = np.array([10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11], dtype=np.int32)
    ufeat_ids = np.array([pl_id, pst_id, pl_id, pst_id], dtype=np.uint8)
    ufeat_offsets = np.array([0, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 4, 4], dtype=np.int64)
    lang_ids = np.array([0, 0, 1, 1], dtype=np.int32)

    shard_path = shard_dir / "shard_0000.safetensors"
    write_safetensors_pure(
        shard_path,
        {
            "sent_offsets": sent_offsets,
            "root_ids": root_ids,
            "upos_ids": upos_ids,
            "ufeat_ids": ufeat_ids,
            "ufeat_offsets": ufeat_offsets,
            "lang_ids": lang_ids,
        },
    )
    (shard_dir / "manifest.json").write_text(
        json.dumps({"shards": [{"filename": "shard_0000.safetensors"}]}),
        encoding="utf-8",
    )

    expected_counts = compute_shard_ufeat_counts(shard_dir)
    assert expected_counts[pl_id] == 2
    assert expected_counts[pst_id] == 2
    assert int(expected_counts.sum()) == 4

    out_dir = tmp_path / "ckpt"
    pre_res = run_pretrain(
        data_dir=shard_dir,
        out_dir=out_dir,
        mock_labse=True,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        sem_dim=16,
        sem_bottleneck=8,
        batch_size=2,
        k_neg=4,
        warmup_steps=1,
        max_steps=2,
        milestones=[],
        log_every=0,
        seed=7,
        device_str="cpu",
    )
    assert pre_res["has_ufeat_counts"] is True
    stable_ckpt = Path(pre_res["out_ckpt"])
    _, stable_payload = load_universal_checkpoint(stable_ckpt)
    assert np.array_equal(stable_payload["ufeat_counts"].numpy(), expected_counts)

    cool_ckpt = tmp_path / "cool.pt"
    cool_res = run_cooldown(
        from_ckpt=stable_ckpt,
        out_ckpt=cool_ckpt,
        mock_labse=True,
        cooldown_steps=1,
        batch_size=2,
        k_neg=4,
        log_every=0,
        device_str="cpu",
    )
    assert cool_res["has_ufeat_counts"] is True
    _, cool_payload = load_universal_checkpoint(cool_ckpt)
    assert np.array_equal(cool_payload["ufeat_counts"].numpy(), expected_counts)

    # Fine-tune reads ufeat_counts natively from checkpoint without manual stamping
    bundle, _ = _build_synthetic_bundle()
    ft_res = run_finetune(
        lang="swh",
        data_bundle=bundle,
        arm="pretrained",
        pretrained_ckpt=cool_ckpt,
        epochs=1,
        batch_size=2,
        freeze_unseen=True,
        leipzig_seed=True,
        min_ufeat_count=2,
        device_str="cpu",
    )
    assert ft_res["n_active_ufeat"] == 2
    assert ft_res["n_unseen_roots_frozen"] == 2
    assert ft_res["n_unseen_morphs_frozen"] == 3


def test_wsd_branch_cooldown_and_root_anchor_weights() -> None:
    p = torch.nn.Parameter(torch.ones(2, 2))
    opt = torch.optim.SGD([p], lr=0.1)
    sched = WSDScheduler(opt, warmup_steps=2, min_lr_ratio=0.1, decay_start_step=None)
    assert sched.phase == "warmup"
    assert sched.step() == pytest.approx(0.5)
    assert sched.step() == pytest.approx(1.0)
    assert sched.phase == "stable"

    cool = sched.branch_cooldown(4, decay_style="linear")
    assert sched.phase == "stable"
    assert cool.phase == "decay"
    assert cool.step() < 1.0
    assert sched.current_step == 2

    counts = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 20.0])
    w = build_root_anchor_weights(counts, anchor_lambda=1.0, anchor_tau=5.0)
    assert float(w[:7].abs().max().item()) == 0.0
    assert w[7].item() == pytest.approx(0.5)
    assert w[8].item() == pytest.approx(0.2)

    class _BiasHolder:
        root_bias = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -9.0, 1.0, 3.0, 5.0])

    holder = _BiasHolder()
    unseen_m = torch.tensor([False] * 6 + [True, False, False, False])
    seen_m = torch.tensor([False] * 6 + [False, True, True, True])
    med = calibrate_unseen_root_bias(holder, unseen_m, seen_m)
    assert med == pytest.approx(3.0)
    assert holder.root_bias[6].item() == pytest.approx(3.0)


def test_list_shard_paths_manifest_keys_and_empty_shards_guard(tmp_path: Path) -> None:
    d_ok = tmp_path / "ok"
    d_ok.mkdir()
    (d_ok / "manifest.json").write_text(
        json.dumps({"shards": [{"filename": "shard_0000.safetensors"}]}),
        encoding="utf-8",
    )
    assert _list_shard_paths(d_ok) == [d_ok / "shard_0000.safetensors"]

    d_bad = tmp_path / "bad"
    d_bad.mkdir()
    (d_bad / "manifest.json").write_text(
        json.dumps({"shards": [{"index": 0}]}),
        encoding="utf-8",
    )
    with pytest.raises(KeyError, match="filename"):
        _list_shard_paths(d_bad)

    # All-empty shards raise ValueError instead of looping forever
    d_empty = tmp_path / "empty"
    d_empty.mkdir()
    vocab_tokens = list(SPECIAL_TOKS) + ["alpha", "beta"]
    (d_empty / "root_vocab.json").write_text(
        json.dumps(
            {
                "vocab_size": len(vocab_tokens),
                "special_tokens": list(SPECIAL_TOKS),
                "token_to_id": {t: i for i, t in enumerate(vocab_tokens)},
                "freqs": [0] * len(SPECIAL_TOKS) + [1, 1],
            }
        ),
        encoding="utf-8",
    )
    write_safetensors_pure(
        d_empty / "shard_0000.safetensors",
        {
            "sent_offsets": np.zeros(1, dtype=np.int64),
            "root_ids": np.empty(0, dtype=np.int32),
            "upos_ids": np.empty(0, dtype=np.int32),
            "ufeat_ids": np.empty(0, dtype=np.uint8),
            "ufeat_offsets": np.zeros(1, dtype=np.int64),
            "lang_ids": np.empty(0, dtype=np.int32),
        },
    )
    (d_empty / "manifest.json").write_text(
        json.dumps({"shards": [{"filename": "shard_0000.safetensors"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="All shards contain 0 sentences"):
        run_pretrain(
            data_dir=d_empty,
            out_dir=tmp_path / "empty_out",
            mock_labse=True,
            d_model=32,
            n_layers=2,
            n_heads=4,
            d_ff=64,
            sem_dim=16,
            sem_bottleneck=8,
            batch_size=2,
            k_neg=2,
            warmup_steps=1,
            max_steps=2,
            milestones=[],
            log_every=0,
            device_str="cpu",
        )


def test_fast_shard_root_vocab_freqs_roundtrip_and_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    en_txt = tmp_path / "en.txt"
    en_txt.write_text("run run walk\nrun dog\n", encoding="utf-8")

    def _mock_annotator(
        _lang: str, sents: list[list[str]]
    ) -> list[dict[str, list[str]]]:
        return [
            {
                "upos": ["VERB"] * len(toks),
                "morph": [""] * len(toks),
                "lemma": list(toks),
            }
            for toks in sents
        ]

    out_dir = tmp_path / "fast_shards"
    build_uv2_shards(
        inputs={"en": str(en_txt)},
        out_dir=out_dir,
        n_shards=1,
        alpha=0.5,
        seed=42,
        min_root_freq=1,
        license="CC0-1.0",
        use_rust=False,
        annotator=_mock_annotator,
    )
    rv = _load_root_vocab(out_dir)
    assert rv["freqs"][: len(SPECIAL_TOKS)] == [0] * len(SPECIAL_TOKS)
    t2i = rv["token_to_id"]
    assert rv["freqs"][t2i["run"]] == 3
    assert rv["freqs"][t2i["walk"]] == 1
    assert rv["freqs"][t2i["dog"]] == 1

    # Also verify pretrain reads fast-shard manifest ("filename") cleanly
    pre_res = run_pretrain(
        data_dir=out_dir,
        out_dir=tmp_path / "fast_ckpt",
        mock_labse=True,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        sem_dim=16,
        sem_bottleneck=8,
        batch_size=2,
        k_neg=2,
        warmup_steps=1,
        max_steps=1,
        milestones=[],
        log_every=0,
        device_str="cpu",
    )
    assert pre_res["steps_run"] == 1

    # Legacy root_vocab.json without 'freqs' logs a warning and falls back
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    (legacy_dir / "root_vocab.json").write_text(
        json.dumps({"token_to_id": {t: i for i, t in enumerate(SPECIAL_TOKS)}}),
        encoding="utf-8",
    )
    with caplog.at_level("WARNING", logger="pangloss_transformer.train.pretrain"):
        legacy_rv = _load_root_vocab(legacy_dir)
    assert legacy_rv["vocab_size"] == len(SPECIAL_TOKS)
    assert legacy_rv["freqs"] == [1] * len(SPECIAL_TOKS)
    assert any("lacks 'freqs'" in rec.message for rec in caplog.records)


def test_run_finetune_validates_ufeat_counts_shape() -> None:
    bundle, _ = _build_synthetic_bundle()
    with pytest.raises(ValueError, match="1D with length"):
        run_finetune(
            lang="swh",
            data_bundle=bundle,
            arm="scratch",
            epochs=1,
            batch_size=2,
            ufeat_counts=np.zeros((2, UFEAT_V2_DIM), dtype=np.int64),
            device_str="cpu",
        )
    with pytest.raises(ValueError, match="1D with length"):
        run_finetune(
            lang="swh",
            data_bundle=bundle,
            arm="scratch",
            epochs=1,
            batch_size=2,
            ufeat_counts=np.zeros((UFEAT_V2_DIM - 1,), dtype=np.int64),
            device_str="cpu",
        )
