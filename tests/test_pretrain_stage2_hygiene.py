"""Unit tests for Stage 2 pre-flight training hygiene in pretrain & UniversalMorphEnhancer."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pangloss_transformer.export.base_bundle import export_base_bundle  # noqa: E402
from pangloss_transformer.export.pgbase1 import export_pgbase1  # noqa: E402
from pangloss_transformer.fast_parse.rust_frontend import write_safetensors_pure  # noqa: E402
from pangloss_transformer.models.universal_enhancer import (  # noqa: E402
    UniversalEnhancerConfig,
    UniversalMorphEnhancer,
)
from pangloss_transformer.models.vocab import ID_BOS, ID_EOS, ID_UNK, SPECIAL_TOKS  # noqa: E402
from pangloss_transformer.schema.pangloss_u_v2 import (  # noqa: E402
    SCHEMA_DIGEST,
    SCHEMA_VERSION,
    UPOS_TO_ID,
    USLOT_TO_ID,
)
from pangloss_transformer.train.finetune import SampledRootSoftmax, WSDScheduler  # noqa: E402
from pangloss_transformer.train.pretrain import (  # noqa: E402
    ShardBatchDataset,
    load_universal_checkpoint,
    run_cooldown,
    run_pretrain,
)


def _write_synthetic_shards(
    data_dir: Path,
    *,
    n_roots: int = 24,
    n_sents: int = 16,
    sent_len: int = 6,
    freqs: list[int] | None = None,
) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    if freqs is None:
        freqs = [1] * len(SPECIAL_TOKS) + [100 - i for i in range(n_roots - len(SPECIAL_TOKS))]
    vocab_doc = {
        "schema_version": SCHEMA_VERSION,
        "schema_digest": SCHEMA_DIGEST,
        "special_tokens": list(SPECIAL_TOKS),
        "vocab_size": n_roots,
        "freqs": freqs,
    }
    (data_dir / "root_vocab.json").write_text(json.dumps(vocab_doc), encoding="utf-8")

    n_toks = n_sents * sent_len
    sent_offsets = np.arange(0, n_toks + 1, sent_len, dtype=np.int64)
    root_ids = np.array(
        [len(SPECIAL_TOKS) + (i % (n_roots - len(SPECIAL_TOKS))) for i in range(n_toks)],
        dtype=np.int64,
    )
    upos_ids = np.full((n_toks,), UPOS_TO_ID["NOUN"], dtype=np.int64)
    root_upos_ids = upos_ids.copy()
    aff_offsets = np.arange(0, n_toks + 1, dtype=np.int64)
    aff_slot_ids = np.full((n_toks,), USLOT_TO_ID["NUM_GEN"], dtype=np.int64)
    aff_ord_ids = np.full((n_toks,), 5, dtype=np.int64)
    aff_feat_offsets = np.arange(0, n_toks + 1, dtype=np.int64)
    ufeat_ids = np.array([(i % 5) for i in range(n_toks)], dtype=np.int64)
    ufeat_offsets = aff_feat_offsets.copy()

    shard_path = data_dir / "shard_0000.safetensors"
    write_safetensors_pure(
        shard_path,
        {
            "sent_offsets": sent_offsets,
            "root_ids": root_ids,
            "upos_ids": upos_ids,
            "root_upos_ids": root_upos_ids,
            "aff_offsets": aff_offsets,
            "aff_slot_ids": aff_slot_ids,
            "aff_ord_ids": aff_ord_ids,
            "aff_feat_offsets": aff_feat_offsets,
            "ufeat_ids": ufeat_ids,
            "ufeat_offsets": ufeat_offsets,
        },
        metadata={
            "format": "pg-uv2-shard-v2",
            "schema_version": SCHEMA_VERSION,
            "schema_digest": SCHEMA_DIGEST,
        },
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "schema_digest": SCHEMA_DIGEST,
        "shards": [{"filename": "shard_0000.safetensors"}],
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return shard_path


def test_max_delta_roots_cap_tail_fallback_and_export_stripping(tmp_path: Path) -> None:
    n_roots = 20
    cap = 4
    sem_dim = 16
    cfg = UniversalEnhancerConfig(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        sem_dim=sem_dim,
        sem_bottleneck=8,
        n_roots=n_roots,
        max_delta_roots=cap,
        delta_dropout=0.0,
    )
    assert cfg.n_delta_roots == cap

    # Place highest-frequency roots at tail IDs to prove frequency-based mapping works.
    freqs = torch.zeros((n_roots,), dtype=torch.float32)
    freqs[18] = 500.0
    freqs[14] = 400.0
    freqs[9] = 300.0
    freqs[7] = 200.0
    freqs[6] = 10.0

    model = UniversalMorphEnhancer(cfg, root_freqs=freqs)
    assert model.delta_root is not None
    assert model.delta_root.shape == (cap, cfg.d_model)
    with torch.no_grad():
        model.delta_root.fill_(0.25)

    labse = torch.randn((n_roots, sem_dim))
    labse[0].zero_()
    all_ids = torch.arange(n_roots, dtype=torch.long)
    out = model.embed_roots(all_ids, labse)
    pure_sem = model.project_sem(labse)

    top_set = {18, 14, 9, 7}
    for rid in range(n_roots):
        if rid in top_set:
            assert torch.allclose(out[rid], pure_sem[rid] + 0.25, atol=1e-6)
        else:
            assert torch.allclose(out[rid], pure_sem[rid], atol=1e-6)

    # Also ensure drop_mask sampled at delta_root.size(0) never causes OOB indexing.
    model.train()
    dm = torch.tensor([1.0, 0.0, 1.0, 0.0])
    out_dm = model.embed_roots(all_ids, labse, drop_mask=dm)
    assert out_dm.shape == (n_roots, cfg.d_model)
    assert torch.allclose(out_dm[18], pure_sem[18] + 0.25, atol=1e-6)
    assert torch.allclose(out_dm[14], pure_sem[14], atol=1e-6)
    assert torch.allclose(out_dm[6], pure_sem[6], atol=1e-6)

    # max_delta_roots=0 disables delta_root completely.
    cfg_zero = UniversalEnhancerConfig(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        sem_dim=sem_dim,
        sem_bottleneck=8,
        n_roots=n_roots,
        max_delta_roots=0,
    )
    model_zero = UniversalMorphEnhancer(cfg_zero)
    assert model_zero.delta_root is None
    assert torch.allclose(model_zero.embed_roots(all_ids, labse), model_zero.project_sem(labse))

    # delta_root and non-persistent _delta_root_map must be absent from exports.
    assert "_delta_root_map" not in model.state_dict()
    bundle_dir = tmp_path / "base_bundle"
    out_dir = export_base_bundle(
        model.state_dict(),
        bundle_dir,
        name="capped-test",
        dtype="fp32",
        config=cfg,
    )
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert "delta_root" in manifest["stripped_keys"]
    pgbase_path = tmp_path / "capped.pgbase1"
    export_pgbase1(
        model.state_dict(),
        pgbase_path,
        dtype="fp32",
        config=cfg,
    )
    assert pgbase_path.is_file()


def test_context_noise_prob_zero_is_clean_and_positive_corrupts_neighbors(tmp_path: Path) -> None:
    shard_path = _write_synthetic_shards(tmp_path / "data", n_roots=20, n_sents=8, sent_len=8)
    ds = ShardBatchDataset(shard_path)
    orig_roots = ds.rd_root_id.copy()
    orig_feats = ds.rd_aff_feat_ids.copy()

    clean_batch = ds.collate_batch(
        list(range(8)),
        device=torch.device("cpu"),
        mask_prob=0.15,
        context_noise_prob=0.0,
        py_rng=random.Random(7),
    )
    assert (clean_batch["readings"]["root_id"] != ID_UNK).all()
    assert clean_batch["readings"]["aff_mask"].all()

    noisy_batch = ds.collate_batch(
        list(range(8)),
        device=torch.device("cpu"),
        mask_prob=0.15,
        context_noise_prob=1.0,
        py_rng=random.Random(7),
    )
    # Every context reading had affixes dropped, and some were replaced with UNK.
    assert not noisy_batch["readings"]["aff_mask"].any()
    assert (noisy_batch["readings"]["aff_feat_ids"] == -1).all()
    assert (noisy_batch["readings"]["root_id"] == ID_UNK).any()
    # In-memory shard arrays must never be mutated.
    assert np.array_equal(ds.rd_root_id, orig_roots)
    assert np.array_equal(ds.rd_aff_feat_ids, orig_feats)

    with pytest.raises(ValueError, match="context_noise_prob"):
        ds.collate_batch(
            [0],
            device=torch.device("cpu"),
            context_noise_prob=1.5,
            py_rng=random.Random(0),
        )

    # Special tokens (BOS/EOS/PAD/MASK) must never be corrupted by context noise.
    ds.rd_root_id[0] = ID_BOS
    ds.rd_root_id[1] = ID_BOS
    ds.rd_root_id[6] = ID_EOS
    ds.rd_root_id[7] = ID_EOS
    bos_eos_batch = ds.collate_batch(
        [0],
        device=torch.device("cpu"),
        mask_prob=0.0,
        context_noise_prob=1.0,
        py_rng=random.Random(1),
    )
    ctx_roots = bos_eos_batch["readings"]["root_id"].tolist()
    ctx_aff = bos_eos_batch["readings"]["aff_mask"].tolist()
    assert ID_BOS in ctx_roots
    assert ID_EOS in ctx_roots
    for rid, amask in zip(ctx_roots, ctx_aff, strict=True):
        if rid in (ID_BOS, ID_EOS):
            assert amask == [True]


def test_z_loss_increases_loss_and_matches_formula() -> None:
    torch.manual_seed(11)
    n_roots = 16
    cfg = UniversalEnhancerConfig(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        sem_dim=8,
        sem_bottleneck=8,
        n_roots=n_roots,
        delta_dropout=0.0,
    )
    model = UniversalMorphEnhancer(cfg)
    labse = torch.randn((n_roots, 8))
    labse[0].zero_()
    sampler = SampledRootSoftmax(n_roots, k_neg=8, exclude_ids=list(range(len(SPECIAL_TOKS))))

    h = torch.randn((2, 4, 32)) * 2.0
    masked_pos = torch.tensor([[True, False, True, False], [False, True, False, True]])
    tgt_root = torch.tensor([[6, 7, 8, 9], [10, 11, 12, 13]])
    tgt_upos = torch.full((2, 4), UPOS_TO_ID["NOUN"])
    tgt_ufeat = torch.zeros((2, 4, cfg.n_ufeat))

    torch.manual_seed(99)
    out0 = model.compute_pretrain_loss(
        h, masked_pos, tgt_root, tgt_upos, tgt_ufeat, labse, sampler, z_loss_weight=0.0
    )
    torch.manual_seed(99)
    outz = model.compute_pretrain_loss(
        h, masked_pos, tgt_root, tgt_upos, tgt_ufeat, labse, sampler, z_loss_weight=1e-2
    )

    assert outz["loss_root"].item() > out0["loss_root"].item()
    assert outz["loss_upos"].item() > out0["loss_upos"].item()
    assert torch.allclose(outz["loss_ufeat"], out0["loss_ufeat"], atol=1e-6)
    assert outz["loss"].item() > out0["loss"].item()

    # Exact UPOS z-loss formula check.
    upos_logits = model.upos_head(h[masked_pos]).float()
    expected_z = 1e-2 * torch.logsumexp(upos_logits, dim=-1).pow(2).mean()
    assert torch.allclose(outz["loss_upos"] - out0["loss_upos"], expected_z, atol=1e-5)

    with pytest.raises(ValueError, match="z_loss_weight"):
        model.compute_pretrain_loss(
            h, masked_pos, tgt_root, tgt_upos, tgt_ufeat, labse, sampler, z_loss_weight=-1e-4
        )


def test_pretrain_wsd_token_milestones_cosine_and_cooldown(tmp_path: Path) -> None:
    data_dir = tmp_path / "shards"
    _write_synthetic_shards(data_dir, n_roots=24, n_sents=16, sent_len=6)

    # 1. WSD schedule saves token-count milestone checkpoints + capped delta_root_map.
    wsd_dir = tmp_path / "wsd_out"
    res_wsd = run_pretrain(
        data_dir=data_dir,
        out_dir=wsd_dir,
        mock_labse=True,
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        sem_dim=16,
        sem_bottleneck=8,
        max_delta_roots=6,
        schedule="wsd",
        warmup_steps=1,
        batch_size=4,
        max_steps=4,
        k_neg=8,
        milestones=[],
        wsd_milestones=[24, 60],
        context_noise_prob=0.05,
        z_loss_weight=1e-4,
        log_every=0,
        device_str="cpu",
    )
    assert res_wsd["schedule"] == "wsd"
    assert res_wsd["scheduler_phase"] == "stable"
    assert res_wsd["tokens_seen"] == 4 * 4 * 6
    assert res_wsd["max_delta_roots"] == 6
    assert len(res_wsd["wsd_milestones_saved"]) == 2
    tok24_ckpt = wsd_dir / "stable_tok_24.pt"
    tok60_ckpt = wsd_dir / "stable_tok_60.pt"
    assert tok24_ckpt.is_file()
    assert tok60_ckpt.is_file()

    # Reload preserves delta_root shape and non-persistent map.
    loaded, meta = load_universal_checkpoint(tok24_ckpt, device="cpu")
    assert loaded.delta_root is not None
    assert loaded.delta_root.shape == (6, 32)
    assert loaded._delta_root_map is not None
    assert meta["tokens_seen"] >= 24

    # 2. Branch 1-sqrt cooldown from saved stable milestone without mutating it.
    cool_ckpt = tmp_path / "cool_from_24.pt"
    res_cool = run_cooldown(
        from_ckpt=tok24_ckpt,
        out_ckpt=cool_ckpt,
        mock_labse=True,
        cooldown_steps=4,
        decay_style="1-sqrt",
        min_lr_ratio=0.1,
        batch_size=4,
        k_neg=8,
        z_loss_weight=1e-4,
        log_every=0,
        device_str="cpu",
    )
    assert cool_ckpt.is_file()
    assert res_cool["decay_style"] == "1-sqrt"
    assert res_cool["last_lr_scale"] == pytest.approx(0.1, abs=1e-5)

    # Verify WSDScheduler 1-sqrt curve matches 1 - sqrt(t).
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=1.0)
    sched = WSDScheduler(
        opt,
        warmup_steps=0,
        min_lr_ratio=0.0,
        decay_style="1-sqrt",
        decay_start_step=0,
        decay_steps=4,
    )
    scales = [sched.step() for _ in range(4)]
    expected = [1.0 - math.sqrt(i / 4.0) for i in range(1, 5)]
    assert scales == pytest.approx(expected, abs=1e-6)

    # 3. Cosine schedule decays smoothly to min_lr_ratio.
    cos_dir = tmp_path / "cos_out"
    res_cos = run_pretrain(
        data_dir=data_dir,
        out_dir=cos_dir,
        mock_labse=True,
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        sem_dim=16,
        sem_bottleneck=8,
        schedule="cosine",
        warmup_steps=1,
        min_lr_ratio=0.1,
        batch_size=4,
        max_steps=5,
        k_neg=8,
        milestones=[],
        log_every=0,
        device_str="cpu",
    )
    assert res_cos["schedule"] == "cosine"
    assert res_cos["last_lr_scale"] == pytest.approx(0.1, abs=1e-5)

    # Cooldown must refuse cosine checkpoints.
    cos_ckpt = cos_dir / "stable_last.pt"
    assert cos_ckpt.is_file()
    with pytest.raises(ValueError, match="only 'wsd' checkpoints may enter cooldown"):
        run_cooldown(
            from_ckpt=cos_ckpt,
            out_ckpt=tmp_path / "cool_from_cos.pt",
            mock_labse=True,
            cooldown_steps=2,
            batch_size=4,
            k_neg=8,
            log_every=0,
            device_str="cpu",
        )

    with pytest.raises(ValueError, match="requires max_steps or max_sents"):
        run_pretrain(
            data_dir=data_dir,
            out_dir=tmp_path / "cos_err",
            mock_labse=True,
            schedule="cosine",
            device_str="cpu",
        )


def test_pretrain_resume_infers_cosine_schedule(tmp_path: Path) -> None:
    data_dir = tmp_path / "shards"
    _write_synthetic_shards(data_dir, n_roots=24, n_sents=16, sent_len=6)

    cos_dir = tmp_path / "cos_out"
    res1 = run_pretrain(
        data_dir=data_dir,
        out_dir=cos_dir,
        mock_labse=True,
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        sem_dim=16,
        sem_bottleneck=8,
        schedule="cosine",
        warmup_steps=1,
        min_lr_ratio=0.1,
        batch_size=4,
        max_steps=4,
        k_neg=8,
        milestones=[],
        log_every=0,
        device_str="cpu",
    )
    assert res1["schedule"] == "cosine"
    ckpt_path = cos_dir / "stable_last.pt"

    # Resume without specifying schedule: must infer 'cosine', never stamp 'wsd'.
    resumed_dir = tmp_path / "cos_resumed"
    res2 = run_pretrain(
        data_dir=data_dir,
        out_dir=resumed_dir,
        resume_ckpt=ckpt_path,
        mock_labse=True,
        sem_dim=16,
        batch_size=4,
        max_steps=1,
        k_neg=8,
        milestones=[],
        log_every=0,
        device_str="cpu",
    )
    assert res2["schedule"] == "cosine"
    resumed_ckpt = torch.load(
        resumed_dir / "stable_last.pt", map_location="cpu", weights_only=False
    )
    assert resumed_ckpt["schedule"] == "cosine"

    # Legacy checkpoint without top-level/metrics schedule should also infer 'cosine'
    # from scheduler_state.
    legacy_ckpt_path = tmp_path / "legacy_cos.pt"
    legacy = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    legacy.pop("schedule", None)
    if isinstance(legacy.get("metrics"), dict):
        legacy["metrics"].pop("schedule", None)
    torch.save(legacy, legacy_ckpt_path)

    legacy_resumed_dir = tmp_path / "legacy_resumed"
    res3 = run_pretrain(
        data_dir=data_dir,
        out_dir=legacy_resumed_dir,
        resume_ckpt=legacy_ckpt_path,
        mock_labse=True,
        sem_dim=16,
        batch_size=4,
        max_steps=1,
        k_neg=8,
        milestones=[],
        log_every=0,
        device_str="cpu",
    )
    assert res3["schedule"] == "cosine"
    legacy_resumed = torch.load(
        legacy_resumed_dir / "stable_last.pt", map_location="cpu", weights_only=False
    )
    assert legacy_resumed["schedule"] == "cosine"

    # Explicit override is still honored.
    override_dir = tmp_path / "override_wsd"
    res4 = run_pretrain(
        data_dir=data_dir,
        out_dir=override_dir,
        resume_ckpt=ckpt_path,
        mock_labse=True,
        sem_dim=16,
        schedule="wsd",
        batch_size=4,
        max_steps=1,
        k_neg=8,
        milestones=[],
        log_every=0,
        device_str="cpu",
    )
    assert res4["schedule"] == "wsd"
