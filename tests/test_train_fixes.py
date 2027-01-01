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
from pangloss_transformer.schema.pangloss_u_v2 import (  # noqa: E402
    SCHEMA_DIGEST,
    SCHEMA_VERSION,
    UFEAT_V2_DIM,
    UFEAT_V2_INDEX,
    UORD_VOCAB_SIZE,
    USLOT_TO_ID,
    USLOT_VOCAB_SIZE,
    validate_schema_identity,
)
from pangloss_transformer.train.finetune import (  # noqa: E402
    WSDScheduler,
    build_root_anchor_weights,
    calibrate_unseen_root_bias,
    compute_target_train_counts,
    count_frozen_unseen_rows,
    run_finetune,
)
from pangloss_transformer.train.pretrain import (  # noqa: E402
    ShardBatchDataset,
    _list_shard_paths,
    _load_root_vocab,
    _save_pretrain_checkpoint,
    compute_shard_counts,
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


def test_shard_v2_produces_nonzero_e_uslot_gradients_and_persists_counts(
    tmp_path: Path,
) -> None:
    en_txt = tmp_path / "de.txt"
    en_txt.write_text("cat runs quickly .\ndog walked happily .\n", encoding="utf-8")

    def _multi_slot_annotator(
        _lang: str, sents: list[list[str]]
    ) -> list[dict[str, list[str]]]:
        return [
            {
                "upos": ["NOUN", "VERB", "ADV", "PUNCT"][: len(toks)],
                "morph": [
                    "Case=Nom|Number=Sing",
                    "Mood=Ind|Tense=Pres|Person=3|Number=Sing|Voice=Act",
                    "Degree=Cmp",
                    "",
                ][: len(toks)],
                "lemma": list(toks),
            }
            for toks in sents
        ]

    shard_dir = tmp_path / "v2_shards"
    build_uv2_shards(
        inputs={"de": en_txt},
        out_dir=shard_dir,
        n_shards=1,
        alpha=0.5,
        seed=7,
        min_root_freq=1,
        use_rust=False,
        annotator=_multi_slot_annotator,
    )

    shard = ShardBatchDataset(shard_dir / "shard_0000.safetensors")
    assert shard.shard_format == "pg-uv2-shard-v2"
    assert shard.max_aff >= 3
    assert int((shard.rd_aff_slot > 0).sum()) > 0
    assert np.any(shard.rd_aff_slot == USLOT_TO_ID["CASE"])
    assert np.any(shard.rd_aff_slot == USLOT_TO_ID["TAM"])
    assert np.any(shard.rd_aff_slot == USLOT_TO_ID["VALENCY"])

    rv = _load_root_vocab(shard_dir)
    n_roots = int(rv["vocab_size"])
    cfg = UniversalEnhancerConfig(
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        sem_dim=16,
        sem_bottleneck=8,
        n_roots=n_roots,
        bundle_flatten_p=0.0,
    )
    model = UniversalMorphEnhancer(cfg)
    model.train()
    batch = shard.collate_batch(
        [0, 1],
        device=torch.device("cpu"),
        mask_prob=0.25,
        py_rng=random.Random(123),
    )
    gen = torch.Generator().manual_seed(0)
    labse = torch.randn((n_roots, 16), generator=gen)
    labse[0].zero_()
    h = model.forward_readings(
        batch["B"],
        batch["T"],
        batch["tok_pos"],
        batch["tok_weights"],
        batch["readings"],
        labse,
        valid_mask=batch["valid_mask"],
        masked_pos=batch["masked_pos"],
    )
    assert isinstance(h, torch.Tensor)
    h[batch["masked_pos"]].sum().backward()
    grad = model.E_uslot.weight.grad
    assert grad is not None
    # PAD row stays zero; active functional slots receive non-zero gradients.
    assert float(grad[0].abs().max().item()) == 0.0
    assert float(grad[1:].abs().max().item()) > 0.0
    nonzero_slots = (grad[1:].abs().sum(dim=-1) > 0).nonzero().view(-1) + 1
    assert nonzero_slots.numel() >= 2

    # Checkpoints persist ufeat_counts, uslot_counts, uord_counts, schema_version, schema_digest.
    expected = compute_shard_counts(shard_dir)
    assert expected["uslot_counts"].shape == (USLOT_VOCAB_SIZE,)
    assert expected["uord_counts"].shape == (UORD_VOCAB_SIZE,)
    assert int(expected["uslot_counts"][1:].sum()) > 0
    assert int(expected["uord_counts"].sum()) > 0

    pre_res = run_pretrain(
        data_dir=shard_dir,
        out_dir=tmp_path / "v2_ckpt",
        mock_labse=True,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        sem_dim=16,
        sem_bottleneck=8,
        qk_norm=True,
        mask_prob=0.25,
        mask_inactive_ufeat=True,
        ufeat_norm="sum",
        w_ufeat=2.0,
        batch_size=2,
        k_neg=2,
        warmup_steps=1,
        max_steps=1,
        milestones=[],
        log_every=0,
        seed=13,
        device_str="cpu",
    )
    assert pre_res["has_uslot_counts"] is True
    assert pre_res["has_uord_counts"] is True
    assert pre_res["qk_norm"] is True
    assert pre_res["mask_prob"] == pytest.approx(0.25)
    assert pre_res["mask_inactive_ufeat"] is True
    assert pre_res["ufeat_norm"] == "sum"

    loaded_model, payload = load_universal_checkpoint(pre_res["out_ckpt"])
    assert loaded_model.cfg.qk_norm is True
    assert loaded_model.blocks[0].self_attn.q_norm is not None
    assert loaded_model.blocks[0].self_attn.k_norm is not None
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["schema_digest"] == SCHEMA_DIGEST
    assert np.array_equal(payload["ufeat_counts"].numpy(), expected["ufeat_counts"])
    assert np.array_equal(payload["uslot_counts"].numpy(), expected["uslot_counts"])
    assert np.array_equal(payload["uord_counts"].numpy(), expected["uord_counts"])

    # Cooldown propagates uslot_counts and uord_counts cleanly.
    cool_ckpt = tmp_path / "v2_cool.pt"
    cool_res = run_cooldown(
        from_ckpt=pre_res["out_ckpt"],
        out_ckpt=cool_ckpt,
        mock_labse=True,
        cooldown_steps=1,
        batch_size=2,
        k_neg=2,
        mask_prob=0.25,
        mask_inactive_ufeat=True,
        ufeat_norm="sum",
        log_every=0,
        device_str="cpu",
    )
    assert cool_res["has_uslot_counts"] is True
    assert cool_res["has_uord_counts"] is True
    _, cool_payload = load_universal_checkpoint(cool_ckpt)
    assert np.array_equal(cool_payload["uslot_counts"].numpy(), expected["uslot_counts"])
    assert np.array_equal(cool_payload["uord_counts"].numpy(), expected["uord_counts"])


def test_schema_identity_mismatch_fails_fast(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="schema_version mismatch"):
        validate_schema_identity("pangloss-u-v9.9", SCHEMA_DIGEST, context="unit")
    with pytest.raises(ValueError, match="schema_digest mismatch"):
        validate_schema_identity(SCHEMA_VERSION, "sha256:deadbeef", context="unit")

    # Bad schema metadata in a .safetensors shard fails fast on load.
    bad_shard = tmp_path / "bad.safetensors"
    write_safetensors_pure(
        bad_shard,
        {
            "sent_offsets": np.array([0, 1], dtype=np.int64),
            "root_ids": np.array([6], dtype=np.int32),
            "upos_ids": np.array([10], dtype=np.int32),
            "ufeat_ids": np.empty(0, dtype=np.uint8),
            "ufeat_offsets": np.array([0, 0], dtype=np.int64),
            "lang_ids": np.array([0], dtype=np.int32),
        },
        metadata={
            "format": "pg-uv2-shard-v2",
            "schema_version": SCHEMA_VERSION,
            "schema_digest": "sha256:0000",
        },
    )
    with pytest.raises(ValueError, match="schema_digest mismatch"):
        ShardBatchDataset(bad_shard)

    # Bad schema metadata in manifest.json fails fast.
    bad_dir = tmp_path / "bad_manifest"
    bad_dir.mkdir()
    (bad_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "pangloss-u-v0.1",
                "schema_digest": SCHEMA_DIGEST,
                "shards": [{"filename": "shard_0000.safetensors"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="schema_version mismatch"):
        _list_shard_paths(bad_dir)

    # Bad schema metadata in checkpoint fails fast.
    cfg = UniversalEnhancerConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, sem_dim=8, n_roots=8)
    m = UniversalMorphEnhancer(cfg)
    bad_ckpt = tmp_path / "bad_ckpt.pt"
    torch.save(
        {
            "cfg": {
                "d_model": 32,
                "n_layers": 1,
                "n_heads": 4,
                "d_ff": 64,
                "sem_dim": 8,
                "n_roots": 8,
            },
            "model_state": m.state_dict(),
            "schema_version": SCHEMA_VERSION,
            "schema_digest": "sha256:bad",
        },
        str(bad_ckpt),
    )
    with pytest.raises(ValueError, match="schema_digest mismatch"):
        load_universal_checkpoint(bad_ckpt)


def test_loss_ufeat_active_atom_masking_and_scaling() -> None:
    from pangloss_transformer.train.finetune import SampledRootSoftmax

    torch.manual_seed(5)
    n_roots = 12
    cfg = UniversalEnhancerConfig(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        sem_dim=8,
        sem_bottleneck=4,
        n_roots=n_roots,
        qk_norm=True,
    )
    model = UniversalMorphEnhancer(cfg)
    assert cfg.to_enhancer_config().qk_norm is True
    sampler = SampledRootSoftmax(
        n_roots, root_freqs=torch.ones(n_roots, dtype=torch.float64), k_neg=4, exclude_ids=[0, 1]
    )
    labse = torch.randn((n_roots, 8))
    labse[0].zero_()

    h = torch.randn((2, 3, 32), requires_grad=True)
    masked_pos = torch.tensor([[True, False, True], [False, True, False]])
    tgt_root = torch.tensor([[6, 7, 8], [9, 10, 11]])
    tgt_upos = torch.tensor([[10, 11, 10], [11, 10, 11]])
    tgt_ufeat = torch.zeros((2, 3, UFEAT_V2_DIM))
    active_ids = [0, 2, 5, 30]
    for fid in active_ids:
        tgt_ufeat[0, 0, fid] = 1.0
    active_mask = torch.zeros(UFEAT_V2_DIM, dtype=torch.bool)
    active_mask[active_ids] = True

    model.zero_grad(set_to_none=True)
    out_mean = model.compute_pretrain_loss(
        h,
        masked_pos,
        tgt_root,
        tgt_upos,
        tgt_ufeat,
        labse,
        sampler,
        exclude_ids=[0, 1],
        k_neg=4,
        w_root=0.0,
        w_upos=0.0,
        w_ufeat=1.0,
        active_ufeat_mask=active_mask,
        ufeat_norm="mean",
        generator=torch.Generator().manual_seed(99),
    )
    out_mean["loss"].backward()
    w_grad = model.ufeat_head.weight.grad
    b_grad = model.ufeat_head.bias.grad
    assert w_grad is not None and b_grad is not None
    inactive_mask = ~active_mask
    # Inactive atoms receive exact zero gradient on both weight rows and bias entries.
    assert float(w_grad[inactive_mask].abs().max().item()) == 0.0
    assert float(b_grad[inactive_mask].abs().max().item()) == 0.0
    assert float(w_grad[active_mask].abs().max().item()) > 0.0

    # Active-atom "sum" equals n_active * "mean", and w_ufeat scales linearly.
    out_sum = model.compute_pretrain_loss(
        h.detach(),
        masked_pos,
        tgt_root,
        tgt_upos,
        tgt_ufeat,
        labse,
        sampler,
        exclude_ids=[0, 1],
        k_neg=4,
        w_root=0.0,
        w_upos=0.0,
        w_ufeat=2.5,
        active_ufeat_mask=active_mask,
        ufeat_norm="sum",
        generator=torch.Generator().manual_seed(99),
    )
    assert out_sum["loss_ufeat"].item() == pytest.approx(
        out_mean["loss_ufeat"].item() * len(active_ids), rel=1e-5
    )
    assert out_sum["loss"].item() == pytest.approx(2.5 * out_sum["loss_ufeat"].item(), rel=1e-5)

    with pytest.raises(ValueError, match="active_ufeat_mask shape"):
        model.compute_pretrain_loss(
            h.detach(),
            masked_pos,
            tgt_root,
            tgt_upos,
            tgt_ufeat,
            labse,
            sampler,
            active_ufeat_mask=torch.ones(UFEAT_V2_DIM - 1, dtype=torch.bool),
        )
    with pytest.raises(ValueError, match="invalid ufeat_norm"):
        model.compute_pretrain_loss(
            h.detach(),
            masked_pos,
            tgt_root,
            tgt_upos,
            tgt_ufeat,
            labse,
            sampler,
            ufeat_norm="bogus",
        )
    # Invalid ufeat_norm is also rejected on empty masked_pos and empty active_ufeat_mask.
    with pytest.raises(ValueError, match="invalid ufeat_norm"):
        model.compute_pretrain_loss(
            h.detach(),
            torch.zeros_like(masked_pos),
            tgt_root,
            tgt_upos,
            tgt_ufeat,
            labse,
            sampler,
            ufeat_norm="bogus",
        )
    with pytest.raises(ValueError, match="invalid ufeat_norm"):
        model.compute_pretrain_loss(
            h.detach(),
            masked_pos,
            tgt_root,
            tgt_upos,
            tgt_ufeat,
            labse,
            sampler,
            active_ufeat_mask=torch.zeros(UFEAT_V2_DIM, dtype=torch.bool),
            ufeat_norm="bogus",
        )


def test_corrupt_v2_shard_and_vocab_manifest_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pangloss_transformer.fast_parse import rust_frontend

    # 1. Corrupt v2 shard: non-monotonic aff_offsets.
    bad_mono = tmp_path / "bad_mono.safetensors"
    write_safetensors_pure(
        bad_mono,
        {
            "sent_offsets": np.array([0, 2], dtype=np.int64),
            "root_ids": np.array([6, 7], dtype=np.int32),
            "upos_ids": np.array([10, 10], dtype=np.int32),
            "root_upos_ids": np.array([10, 10], dtype=np.int32),
            "ufeat_ids": np.array([0, 1], dtype=np.uint8),
            "ufeat_offsets": np.array([0, 1, 2], dtype=np.int64),
            "aff_offsets": np.array([0, 2, 1], dtype=np.int64),
            "aff_slot_ids": np.array([1, 2], dtype=np.uint8),
            "aff_ord_ids": np.array([0, 0], dtype=np.uint8),
            "aff_feat_offsets": np.array([0, 1, 2], dtype=np.int64),
            "lang_ids": np.array([0], dtype=np.int32),
        },
        metadata={
            "format": "pg-uv2-shard-v2",
            "schema_version": SCHEMA_VERSION,
            "schema_digest": SCHEMA_DIGEST,
        },
    )
    with pytest.raises(ValueError, match="aff_offsets"):
        ShardBatchDataset(bad_mono)

    # 2. Corrupt v2 shard: aff_feat_offsets[aff_offsets] != ufeat_offsets.
    bad_align = tmp_path / "bad_align.safetensors"
    write_safetensors_pure(
        bad_align,
        {
            "sent_offsets": np.array([0, 2], dtype=np.int64),
            "root_ids": np.array([6, 7], dtype=np.int32),
            "upos_ids": np.array([10, 10], dtype=np.int32),
            "root_upos_ids": np.array([10, 10], dtype=np.int32),
            "ufeat_ids": np.array([0, 1], dtype=np.uint8),
            "ufeat_offsets": np.array([0, 2, 2], dtype=np.int64),
            "aff_offsets": np.array([0, 1, 2], dtype=np.int64),
            "aff_slot_ids": np.array([1, 2], dtype=np.uint8),
            "aff_ord_ids": np.array([0, 0], dtype=np.uint8),
            "aff_feat_offsets": np.array([0, 1, 2], dtype=np.int64),
            "lang_ids": np.array([0], dtype=np.int32),
        },
        metadata={
            "format": "pg-uv2-shard-v2",
            "schema_version": SCHEMA_VERSION,
            "schema_digest": SCHEMA_DIGEST,
        },
    )
    with pytest.raises(ValueError, match="aff_feat_offsets\\[aff_offsets\\] != ufeat_offsets"):
        ShardBatchDataset(bad_align)

    # 3. Corrupt v2 shard: out-of-range aff_slot_ids.
    bad_slot = tmp_path / "bad_slot.safetensors"
    write_safetensors_pure(
        bad_slot,
        {
            "sent_offsets": np.array([0, 1], dtype=np.int64),
            "root_ids": np.array([6], dtype=np.int32),
            "upos_ids": np.array([10], dtype=np.int32),
            "root_upos_ids": np.array([10], dtype=np.int32),
            "ufeat_ids": np.array([0], dtype=np.uint8),
            "ufeat_offsets": np.array([0, 1], dtype=np.int64),
            "aff_offsets": np.array([0, 1], dtype=np.int64),
            "aff_slot_ids": np.array([USLOT_VOCAB_SIZE], dtype=np.uint8),
            "aff_ord_ids": np.array([0], dtype=np.uint8),
            "aff_feat_offsets": np.array([0, 1], dtype=np.int64),
            "lang_ids": np.array([0], dtype=np.int32),
        },
        metadata={
            "format": "pg-uv2-shard-v2",
            "schema_version": SCHEMA_VERSION,
            "schema_digest": SCHEMA_DIGEST,
        },
    )
    with pytest.raises(ValueError, match="aff_slot_ids out of range"):
        ShardBatchDataset(bad_slot)

    # 4. Pre-unification root_vocab.json with old <BOS>/<EOS>/<MASK>/<ROOT> order fails fast.
    old_vocab_dir = tmp_path / "old_vocab"
    old_vocab_dir.mkdir()
    old_specials = ["<PAD>", "<UNK>", "<BOS>", "<EOS>", "<MASK>", "<ROOT>"]
    (old_vocab_dir / "root_vocab.json").write_text(
        json.dumps(
            {
                "special_tokens": old_specials,
                "token_to_id": {t: i for i, t in enumerate(old_specials)},
                "freqs": [0] * 6,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="special tokens mismatch"):
        _load_root_vocab(old_vocab_dir)

    # root_vocab.json with mismatched schema_digest fails fast.
    bad_rv_dir = tmp_path / "bad_rv"
    bad_rv_dir.mkdir()
    (bad_rv_dir / "root_vocab.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "schema_digest": "sha256:bad",
                "special_tokens": list(SPECIAL_TOKS),
                "token_to_id": {t: i for i, t in enumerate(SPECIAL_TOKS)},
                "freqs": [0] * 6,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="schema_digest mismatch"):
        _load_root_vocab(bad_rv_dir)

    # 5. Empty top-level schema_version="" does not fall through to valid nested schema.version.
    empty_ver_dir = tmp_path / "empty_ver"
    empty_ver_dir.mkdir()
    (empty_ver_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "",
                "schema": {"version": SCHEMA_VERSION, "digest": SCHEMA_DIGEST},
                "shards": [{"filename": "shard_0000.safetensors"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="conflicting schema_version|schema_version mismatch"):
        _list_shard_paths(empty_ver_dir)

    # Conflicting top-level vs nested schema.digest fails fast.
    conflict_dir = tmp_path / "conflict"
    conflict_dir.mkdir()
    (conflict_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "schema_digest": SCHEMA_DIGEST,
                "schema": {"version": SCHEMA_VERSION, "digest": "sha256:other"},
                "shards": [{"filename": "shard_0000.safetensors"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="conflicting schema_digest"):
        _list_shard_paths(conflict_dir)

    # 6. read_safetensors falls back to read_safetensors_pure when _st_safe_open is None.
    monkeypatch.setattr(rust_frontend, "_st_safe_open", None)
    tensors, meta = rust_frontend.read_safetensors(bad_mono, return_metadata=True)
    assert meta["format"] == "pg-uv2-shard-v2"
    assert meta["schema_digest"] == SCHEMA_DIGEST
    assert "aff_offsets" in tensors


def test_collapse_qk_norm_and_v1_shard_fallback(tmp_path: Path) -> None:
    from pangloss_transformer.models.universal_enhancer import collapse_to_target_enhancer

    # Direct test: collapse_to_target_enhancer preserves qk_norm weights and eps.
    bundle, vocab = _build_synthetic_bundle()
    cfg = UniversalEnhancerConfig(
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        sem_dim=16,
        sem_bottleneck=8,
        n_roots=vocab.n_roots,
        norm_eps=1e-5,
        qk_norm=True,
    )
    umodel = UniversalMorphEnhancer(cfg)
    with torch.no_grad():
        for i, blk in enumerate(umodel.blocks):
            assert blk.self_attn.q_norm is not None and blk.self_attn.k_norm is not None
            blk.self_attn.q_norm.weight.fill_(1.1 + 0.1 * i)
            blk.self_attn.k_norm.weight.fill_(0.9 - 0.1 * i)

    target = collapse_to_target_enhancer(
        umodel,
        vocab,
        bundle["target_labse_vecs"],
        bundle["uv2_inventory"],
    )
    assert target.cfg.qk_norm is True
    for i, blk in enumerate(target.blocks):
        assert blk.self_attn.q_norm is not None and blk.self_attn.k_norm is not None
        assert torch.equal(blk.self_attn.q_norm.weight, umodel.blocks[i].self_attn.q_norm.weight)
        assert torch.equal(blk.self_attn.k_norm.weight, umodel.blocks[i].self_attn.k_norm.weight)
        assert blk.self_attn.q_norm.eps == pytest.approx(1e-5)
        assert blk.self_attn.k_norm.eps == pytest.approx(1e-5)

    # Legacy v1 .safetensors shard fallback loads cleanly with max_aff=1 and rd_aff_slot=0.
    v1_shard = tmp_path / "legacy_v1.safetensors"
    write_safetensors_pure(
        v1_shard,
        {
            "sent_offsets": np.array([0, 2], dtype=np.int64),
            "root_ids": np.array([6, 7], dtype=np.int32),
            "upos_ids": np.array([10, 11], dtype=np.int32),
            "ufeat_ids": np.array([UFEAT_V2_INDEX["NUM_PL"]], dtype=np.uint8),
            "ufeat_offsets": np.array([0, 1, 1], dtype=np.int64),
            "lang_ids": np.array([0], dtype=np.int32),
        },
        metadata={"format": "pg-uv2-shard-v1"},
    )
    ds = ShardBatchDataset(v1_shard)
    assert ds.shard_format == "pg-uv2-shard-v1"
    assert ds.max_aff == 1
    assert np.all(ds.rd_aff_slot == 0)
    assert np.all(ds.rd_aff_ord == 0)
    assert int(ds.rd_aff_feat_ids[0, 0, 0]) == UFEAT_V2_INDEX["NUM_PL"]
