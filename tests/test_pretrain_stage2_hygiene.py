"""Unit tests for Stage 2 pre-flight training hygiene in pretrain & UniversalMorphEnhancer."""

from __future__ import annotations

import json
import math
import random
import time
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


def test_vectorized_context_noise_semantics_zero_rng_and_speed(tmp_path: Path) -> None:
    shard_path = _write_synthetic_shards(tmp_path / "shards", n_roots=200, n_sents=64, sent_len=128)
    ds = ShardBatchDataset(shard_path)
    # Place BOS/EOS at sentence boundaries to verify special tokens are never corrupted.
    for si in range(ds.n_sents):
        s0 = int(ds.sent_tok_offsets[si])
        s1 = int(ds.sent_tok_offsets[si + 1])
        ds.rd_root_id[s0] = ID_BOS
        ds.rd_root_id[s1 - 1] = ID_EOS

    idxs = list(range(ds.n_sents))
    n_total = ds.n_sents * 128

    # context_noise_prob=0.0 must consume zero RNG draws beyond token masking.
    rng_clean = random.Random(123)
    clean_batch = ds.collate_batch(
        idxs,
        device=torch.device("cpu"),
        mask_prob=0.15,
        context_noise_prob=0.0,
        py_rng=rng_clean,
    )
    expected_rng = random.Random(123)
    for _ in range(n_total):
        expected_rng.random()
    assert rng_clean.getstate() == expected_rng.getstate()
    assert (clean_batch["readings"]["root_id"] != ID_UNK).all()
    assert clean_batch["readings"]["aff_mask"].all()

    # Over 6 batches (~40k+ unmasked non-special tokens), p=0.02 corrupts ~2% of eligible tokens,
    # never corrupts special/masked tokens, and runs quickly.
    n_iters = 6
    n_elig = 0
    n_corrupt = 0
    n_unk = 0
    t0 = time.perf_counter()
    for seed in range(n_iters):
        batch = ds.collate_batch(
            idxs,
            device=torch.device("cpu"),
            mask_prob=0.15,
            context_noise_prob=0.02,
            py_rng=random.Random(1000 + seed),
        )
        r = batch["readings"]
        ctx_root = r["root_id"]
        ctx_aff_mask = r["aff_mask"].squeeze(-1)
        ctx_feat = r["aff_feat_ids"].reshape(ctx_root.numel(), -1)
        ctx_slot = r["aff_slot"].squeeze(-1)
        ctx_ord = r["aff_ord"].squeeze(-1)

        # Special tokens (BOS/EOS) must stay untouched.
        special_mask = (ctx_root == ID_BOS) | (ctx_root == ID_EOS)
        assert ctx_aff_mask[special_mask].all()
        assert (ctx_feat[special_mask] >= 0).all()

        # Masked target root IDs must remain strictly non-special/non-UNK.
        masked_targets = batch["tgt_root_ids"][batch["masked_pos"]]
        assert (masked_targets != ID_UNK).all()

        # Eligible count comes from the corresponding uncorrupted positions.
        orig_ctx_roots = ds.rd_root_id[
            torch.nonzero(~batch["masked_pos"], as_tuple=False).numpy()[:, 0] * 128
            + torch.nonzero(~batch["masked_pos"], as_tuple=False).numpy()[:, 1]
        ]
        elig_mask = torch.from_numpy(orig_ctx_roots >= len(SPECIAL_TOKS))
        corrupt_mask = elig_mask & ~ctx_aff_mask
        n_elig += int(elig_mask.sum().item())
        n_corrupt += int(corrupt_mask.sum().item())
        n_unk += int((corrupt_mask & (ctx_root == ID_UNK)).sum().item())

        # Corrupted entries must have affix features/slot/ord fully cleared.
        assert (ctx_feat[corrupt_mask] == -1).all()
        assert (ctx_slot[corrupt_mask] == 0).all()
        assert (ctx_ord[corrupt_mask] == 0).all()

    elapsed_s = time.perf_counter() - t0
    frac_corrupt = n_corrupt / max(1, n_elig)
    frac_unk = n_unk / max(1, n_corrupt)
    assert 0.012 <= frac_corrupt <= 0.028, f"frac_corrupt={frac_corrupt:.4f}"
    assert 0.35 <= frac_unk <= 0.65, f"frac_unk={frac_unk:.4f}"
    assert elapsed_s < 5.0, f"vectorized collate_batch too slow: {elapsed_s:.3f}s"


def test_ffn_weight_decay_splits_groups_and_wires_pretrain_cooldown(tmp_path: Path) -> None:
    cfg = UniversalEnhancerConfig(
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        sem_dim=16,
        sem_bottleneck=8,
        n_roots=24,
        qk_norm=True,
    )
    model = UniversalMorphEnhancer(cfg)

    def _wd_by_name(groups: list[dict]) -> dict[str, float]:
        id_to_name = {id(p): name for name, p in model.named_parameters()}
        out: dict[str, float] = {}
        for g in groups:
            for p in g["params"]:
                out[id_to_name[id(p)]] = float(g["weight_decay"])
        return out

    # Default (ffn_weight_decay=None): backwards-compatible 3-group layout.
    default_groups = model.param_groups(lr=1e-3, weight_decay=0.01)
    assert len(default_groups) == 3
    wds_default = _wd_by_name(default_groups)
    assert wds_default["blocks.0.self_attn.qkv.weight"] == pytest.approx(0.01)
    assert wds_default["blocks.0.self_attn.out.weight"] == pytest.approx(0.01)
    assert wds_default["blocks.0.ffn.w1.weight"] == pytest.approx(0.01)
    assert wds_default["blocks.0.ffn.w2.weight"] == pytest.approx(0.01)
    assert wds_default["blocks.0.ffn.w3.weight"] == pytest.approx(0.01)

    # Split mode: FFN 2D weights get ffn_weight_decay while attention keeps weight_decay.
    split_groups = model.param_groups(lr=1e-3, weight_decay=0.01, ffn_weight_decay=0.05)
    assert len(split_groups) == 4
    wds_split = _wd_by_name(split_groups)
    for li in range(cfg.n_layers):
        assert wds_split[f"blocks.{li}.self_attn.qkv.weight"] == pytest.approx(0.01)
        assert wds_split[f"blocks.{li}.self_attn.out.weight"] == pytest.approx(0.01)
        assert wds_split[f"blocks.{li}.ffn.w1.weight"] == pytest.approx(0.05)
        assert wds_split[f"blocks.{li}.ffn.w2.weight"] == pytest.approx(0.05)
        assert wds_split[f"blocks.{li}.ffn.w3.weight"] == pytest.approx(0.05)
        assert wds_split[f"blocks.{li}.self_attn.q_norm.weight"] == pytest.approx(0.0)
        assert wds_split[f"blocks.{li}.norm2.weight"] == pytest.approx(0.0)
    assert wds_split["delta_root"] == pytest.approx(cfg.delta_wd)

    with pytest.raises(ValueError, match="ffn_weight_decay"):
        model.param_groups(lr=1e-3, weight_decay=0.01, ffn_weight_decay=-0.01)
    with pytest.raises(ValueError, match="ffn_weight_decay"):
        model.param_groups(lr=1e-3, weight_decay=0.01, ffn_weight_decay=float("nan"))
    with pytest.raises(ValueError, match="ffn_weight_decay"):
        model.param_groups(lr=1e-3, weight_decay=0.01, ffn_weight_decay=True)

    # End-to-end pretrain -> resume -> cooldown wiring.
    data_dir = tmp_path / "shards"
    _write_synthetic_shards(data_dir, n_roots=24, n_sents=16, sent_len=6)

    with pytest.raises(ValueError, match="ffn_weight_decay"):
        run_pretrain(
            data_dir=data_dir,
            out_dir=tmp_path / "pre_bad_bool",
            mock_labse=True,
            ffn_weight_decay=True,  # type: ignore[arg-type]
            device_str="cpu",
        )

    pre_dir = tmp_path / "pre_split"
    res_pre = run_pretrain(
        data_dir=data_dir,
        out_dir=pre_dir,
        mock_labse=True,
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        sem_dim=16,
        sem_bottleneck=8,
        qk_norm=True,
        weight_decay=0.01,
        ffn_weight_decay=0.05,
        warmup_steps=1,
        batch_size=4,
        max_steps=2,
        k_neg=8,
        milestones=[4],
        wsd_milestones=[24],
        log_every=0,
        device_str="cpu",
    )
    assert res_pre["ffn_weight_decay"] == pytest.approx(0.05)
    pre_ckpt = torch.load(pre_dir / "stable_last.pt", map_location="cpu", weights_only=False)
    pre_pgs = pre_ckpt["optimizer_state"]["param_groups"]
    assert len(pre_pgs) == 4
    ffn_pg = [pg for pg in pre_pgs if pg.get("group_name") == "ffn_decay"]
    assert len(ffn_pg) == 1
    assert ffn_pg[0]["weight_decay"] == pytest.approx(0.05)
    assert pre_pgs[0]["weight_decay"] == pytest.approx(0.01)

    # Both sentence and token milestones record ffn_weight_decay and enter cooldown cleanly.
    sent_ms = pre_dir / "stable_4.pt"
    tok_ms = pre_dir / "stable_tok_24.pt"
    for ms_path in (sent_ms, tok_ms):
        ms_ckpt = torch.load(ms_path, map_location="cpu", weights_only=False)
        assert ms_ckpt["metrics"]["ffn_weight_decay"] == pytest.approx(0.05)
    res_tok_cool = run_cooldown(
        from_ckpt=tok_ms,
        out_ckpt=tmp_path / "cool_from_tok_ms.pt",
        mock_labse=True,
        cooldown_steps=1,
        batch_size=4,
        k_neg=8,
        log_every=0,
        device_str="cpu",
    )
    assert res_tok_cool["ffn_weight_decay"] == pytest.approx(0.05)

    # Legacy milestone missing metrics["ffn_weight_decay"] falls back to optimizer group_name.
    legacy_ms = tmp_path / "legacy_tok_ms.pt"
    legacy_obj = torch.load(tok_ms, map_location="cpu", weights_only=False)
    legacy_obj["metrics"].pop("ffn_weight_decay", None)
    torch.save(legacy_obj, legacy_ms)
    res_legacy_cool = run_cooldown(
        from_ckpt=legacy_ms,
        out_ckpt=tmp_path / "cool_from_legacy_ms.pt",
        mock_labse=True,
        cooldown_steps=1,
        batch_size=4,
        k_neg=8,
        log_every=0,
        device_str="cpu",
    )
    assert res_legacy_cool["ffn_weight_decay"] == pytest.approx(0.05)

    # Resume with ffn_weight_decay=None preserves the 4-group split and 0.05 decay.
    resumed_dir = tmp_path / "pre_resumed"
    res_resume = run_pretrain(
        data_dir=data_dir,
        out_dir=resumed_dir,
        resume_ckpt=pre_dir / "stable_last.pt",
        mock_labse=True,
        sem_dim=16,
        batch_size=4,
        max_steps=1,
        k_neg=8,
        milestones=[],
        log_every=0,
        device_str="cpu",
    )
    assert res_resume["ffn_weight_decay"] == pytest.approx(0.05)

    # Cooldown overrides ffn_weight_decay cleanly when explicitly specified.
    cool_path = tmp_path / "cool_split.pt"
    res_cool = run_cooldown(
        from_ckpt=pre_dir / "stable_last.pt",
        out_ckpt=cool_path,
        mock_labse=True,
        cooldown_steps=2,
        ffn_weight_decay=0.02,
        batch_size=4,
        k_neg=8,
        log_every=0,
        device_str="cpu",
    )
    assert res_cool["ffn_weight_decay"] == pytest.approx(0.02)
    cool_ckpt = torch.load(cool_path, map_location="cpu", weights_only=False)
    cool_ffn_pg = [
        pg
        for pg in cool_ckpt["optimizer_state"]["param_groups"]
        if pg.get("group_name") == "ffn_decay"
    ]
    assert len(cool_ffn_pg) == 1
    assert cool_ffn_pg[0]["weight_decay"] == pytest.approx(0.02)

    # Cooldown from a default 3-group checkpoint can opt into ffn_weight_decay cleanly.
    base_dir = tmp_path / "pre_base"
    run_pretrain(
        data_dir=data_dir,
        out_dir=base_dir,
        mock_labse=True,
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        sem_dim=16,
        sem_bottleneck=8,
        weight_decay=0.01,
        warmup_steps=1,
        batch_size=4,
        max_steps=2,
        k_neg=8,
        milestones=[],
        log_every=0,
        device_str="cpu",
    )
    migrated_cool = tmp_path / "cool_migrated.pt"
    res_mig = run_cooldown(
        from_ckpt=base_dir / "stable_last.pt",
        out_ckpt=migrated_cool,
        mock_labse=True,
        cooldown_steps=2,
        ffn_weight_decay=0.04,
        batch_size=4,
        k_neg=8,
        log_every=0,
        device_str="cpu",
    )
    assert res_mig["ffn_weight_decay"] == pytest.approx(0.04)
    mig_ckpt = torch.load(migrated_cool, map_location="cpu", weights_only=False)
    mig_pgs = mig_ckpt["optimizer_state"]["param_groups"]
    assert len(mig_pgs) == 4
    assert mig_pgs[0]["weight_decay"] == pytest.approx(0.01)
    mig_ffn_pg = [pg for pg in mig_pgs if pg.get("group_name") == "ffn_decay"]
    assert len(mig_ffn_pg) == 1
    assert mig_ffn_pg[0]["weight_decay"] == pytest.approx(0.04)
    # AdamW step counter preserved across migration (2 pretrain + 2 cooldown = 4).
    first_ffn_pid = mig_ffn_pg[0]["params"][0]
    assert int(mig_ckpt["optimizer_state"]["state"][first_ffn_pid]["step"]) == 4


def test_embed_and_attn_weight_decay_routing_and_persistence(tmp_path: Path) -> None:
    cfg = UniversalEnhancerConfig(
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        sem_dim=16,
        sem_bottleneck=8,
        n_roots=24,
        qk_norm=True,
    )
    model = UniversalMorphEnhancer(cfg)

    def _group_map(groups: list[dict]) -> dict[str, tuple[str | None, float]]:
        id_to_name = {id(p): name for name, p in model.named_parameters()}
        out: dict[str, tuple[str | None, float]] = {}
        for g in groups:
            for p in g["params"]:
                out[id_to_name[id(p)]] = (g.get("group_name"), float(g["weight_decay"]))
        return out

    # Default: E_mask is 1D so it lands in nodecay (0.0).
    gm_default = _group_map(model.param_groups(lr=1e-3, weight_decay=0.01))
    assert gm_default["E_mask"] == (None, 0.0)
    assert gm_default["E_upos.weight"] == (None, 0.01)
    assert gm_default["W_sem_64.weight"] == (None, 0.01)
    assert gm_default["blocks.0.self_attn.qkv.weight"] == (None, 0.01)

    # Full 6-group split: ffn + embed + attn + default decay + nodecay + delta.
    groups = model.param_groups(
        lr=1e-3,
        weight_decay=0.01,
        ffn_weight_decay=0.10,
        embed_weight_decay=0.05,
        attn_weight_decay=0.02,
    )
    assert len(groups) == 6
    gm = _group_map(groups)

    embed_names = (
        "E_mask",
        "E_upos.weight",
        "E_ufeat.weight",
        "E_uslot.weight",
        "E_uord.weight",
        "E_root_upos.weight",
        "W_sem_64.weight",
        "W_sem_out.weight",
    )
    for ename in embed_names:
        assert gm[ename] == ("embed_decay", 0.05), f"{ename}: {gm[ename]}"

    for li in range(cfg.n_layers):
        assert gm[f"blocks.{li}.self_attn.qkv.weight"] == ("attn_decay", 0.02)
        assert gm[f"blocks.{li}.self_attn.out.weight"] == ("attn_decay", 0.02)
        assert gm[f"blocks.{li}.ffn.w1.weight"] == ("ffn_decay", 0.10)
        assert gm[f"blocks.{li}.ffn.w2.weight"] == ("ffn_decay", 0.10)
        assert gm[f"blocks.{li}.ffn.w3.weight"] == ("ffn_decay", 0.10)
        assert gm[f"blocks.{li}.norm1.weight"] == (None, 0.0)
        assert gm[f"blocks.{li}.norm2.weight"] == (None, 0.0)
        assert gm[f"blocks.{li}.self_attn.q_norm.weight"] == (None, 0.0)
        assert gm[f"blocks.{li}.self_attn.k_norm.weight"] == (None, 0.0)

    assert gm["emb_norm.weight"] == (None, 0.0)
    assert gm["final_norm.weight"] == (None, 0.0)
    assert gm["upos_head.bias"] == (None, 0.0)
    assert gm["ufeat_head.bias"] == (None, 0.0)
    assert gm["root_proj.weight"] == (None, 0.01)
    assert gm["upos_head.weight"] == (None, 0.01)
    assert gm["ufeat_head.weight"] == (None, 0.01)
    assert gm["delta_root"] == (None, cfg.delta_wd)

    # Confirm E_mask actually decays under decoupled AdamW when embed_weight_decay > 0.
    with torch.no_grad():
        model.E_mask.fill_(2.0)
    init_norm = float(model.E_mask.norm().item())
    opt = torch.optim.AdamW(
        model.param_groups(lr=1e-2, weight_decay=0.01, embed_weight_decay=0.2)
    )
    model.E_mask.grad = torch.zeros_like(model.E_mask)
    opt.step()
    assert float(model.E_mask.norm().item()) < init_norm

    # Reject bool, negative, and NaN values.
    for kw_name in ("embed_weight_decay", "attn_weight_decay"):
        for bad_val in (True, False, -0.01, float("nan"), float("inf")):
            with pytest.raises(ValueError, match=kw_name):
                model.param_groups(lr=1e-3, **{kw_name: bad_val})  # type: ignore[arg-type]

    # End-to-end pretrain -> milestone persistence -> resume inference -> legacy fallback.
    data_dir = tmp_path / "shards"
    _write_synthetic_shards(data_dir, n_roots=24, n_sents=16, sent_len=6)

    for kw_name in ("embed_weight_decay", "attn_weight_decay"):
        with pytest.raises(ValueError, match=kw_name):
            run_pretrain(
                data_dir=data_dir,
                out_dir=tmp_path / f"bad_{kw_name}",
                mock_labse=True,
                **{kw_name: True},  # type: ignore[arg-type]
                device_str="cpu",
            )

    pre_dir = tmp_path / "pre_6grp"
    res_pre = run_pretrain(
        data_dir=data_dir,
        out_dir=pre_dir,
        mock_labse=True,
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        sem_dim=16,
        sem_bottleneck=8,
        qk_norm=True,
        weight_decay=0.01,
        ffn_weight_decay=0.10,
        embed_weight_decay=0.05,
        attn_weight_decay=0.02,
        warmup_steps=1,
        batch_size=4,
        max_steps=2,
        k_neg=8,
        milestones=[4],
        wsd_milestones=[24],
        log_every=0,
        device_str="cpu",
    )
    assert res_pre["ffn_weight_decay"] == pytest.approx(0.10)
    assert res_pre["embed_weight_decay"] == pytest.approx(0.05)
    assert res_pre["attn_weight_decay"] == pytest.approx(0.02)

    for ms_name in ("stable_4.pt", "stable_tok_24.pt", "stable_last.pt"):
        ms_ckpt = torch.load(pre_dir / ms_name, map_location="cpu", weights_only=False)
        assert ms_ckpt["metrics"]["ffn_weight_decay"] == pytest.approx(0.10)
        assert ms_ckpt["metrics"]["embed_weight_decay"] == pytest.approx(0.05)
        assert ms_ckpt["metrics"]["attn_weight_decay"] == pytest.approx(0.02)

    # Resume with None infers all three splits cleanly.
    resumed_dir = tmp_path / "resumed_6grp"
    res_resume = run_pretrain(
        data_dir=data_dir,
        out_dir=resumed_dir,
        resume_ckpt=pre_dir / "stable_last.pt",
        mock_labse=True,
        sem_dim=16,
        batch_size=4,
        max_steps=1,
        k_neg=8,
        milestones=[],
        log_every=0,
        device_str="cpu",
    )
    assert res_resume["ffn_weight_decay"] == pytest.approx(0.10)
    assert res_resume["embed_weight_decay"] == pytest.approx(0.05)
    assert res_resume["attn_weight_decay"] == pytest.approx(0.02)

    # Legacy checkpoint missing metrics keys falls back to optimizer group_name.
    legacy_path = tmp_path / "legacy_embed_attn.pt"
    legacy_obj = torch.load(pre_dir / "stable_tok_24.pt", map_location="cpu", weights_only=False)
    for k in ("ffn_weight_decay", "embed_weight_decay", "attn_weight_decay"):
        legacy_obj["metrics"].pop(k, None)
    torch.save(legacy_obj, legacy_path)
    res_legacy = run_cooldown(
        from_ckpt=legacy_path,
        out_ckpt=tmp_path / "cool_legacy_ea.pt",
        mock_labse=True,
        cooldown_steps=1,
        batch_size=4,
        k_neg=8,
        log_every=0,
        device_str="cpu",
    )
    assert res_legacy["ffn_weight_decay"] == pytest.approx(0.10)
    assert res_legacy["embed_weight_decay"] == pytest.approx(0.05)
    assert res_legacy["attn_weight_decay"] == pytest.approx(0.02)

    # Equal-length different split migration: embed-only (4 groups) -> attn-only (4 groups).
    emb_only_dir = tmp_path / "emb_only"
    run_pretrain(
        data_dir=data_dir,
        out_dir=emb_only_dir,
        mock_labse=True,
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        sem_dim=16,
        sem_bottleneck=8,
        embed_weight_decay=0.05,
        warmup_steps=1,
        batch_size=4,
        max_steps=2,
        k_neg=8,
        milestones=[],
        log_every=0,
        device_str="cpu",
    )
    emb_ckpt = torch.load(emb_only_dir / "stable_last.pt", map_location="cpu", weights_only=False)
    assert len(emb_ckpt["optimizer_state"]["param_groups"]) == 4

    # Cooldown from embed-only adding attn_weight_decay produces 5 groups cleanly.
    res_add_attn = run_cooldown(
        from_ckpt=emb_only_dir / "stable_last.pt",
        out_ckpt=tmp_path / "cool_emb_plus_attn.pt",
        mock_labse=True,
        cooldown_steps=1,
        attn_weight_decay=0.03,
        batch_size=4,
        k_neg=8,
        log_every=0,
        device_str="cpu",
    )
    assert res_add_attn["embed_weight_decay"] == pytest.approx(0.05)
    assert res_add_attn["attn_weight_decay"] == pytest.approx(0.03)
    add_attn_ckpt = torch.load(
        tmp_path / "cool_emb_plus_attn.pt", map_location="cpu", weights_only=False
    )
    assert len(add_attn_ckpt["optimizer_state"]["param_groups"]) == 5


def test_cooldown_wd_scale_scales_groups_without_mutating_plateau(tmp_path: Path) -> None:
    import hashlib

    data_dir = tmp_path / "shards"
    _write_synthetic_shards(data_dir, n_roots=24, n_sents=16, sent_len=6)

    pre_dir = tmp_path / "plateau"
    run_pretrain(
        data_dir=data_dir,
        out_dir=pre_dir,
        mock_labse=True,
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        sem_dim=16,
        sem_bottleneck=8,
        delta_wd=1.0,
        weight_decay=0.01,
        ffn_weight_decay=0.10,
        embed_weight_decay=0.05,
        attn_weight_decay=0.02,
        warmup_steps=1,
        batch_size=4,
        max_steps=2,
        k_neg=8,
        milestones=[],
        log_every=0,
        device_str="cpu",
    )
    plateau_path = pre_dir / "stable_last.pt"
    plateau_sha_before = hashlib.sha256(plateau_path.read_bytes()).hexdigest()

    for bad_scale in (True, False, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="cooldown_wd_scale"):
            run_cooldown(
                from_ckpt=plateau_path,
                out_ckpt=tmp_path / "bad_scale.pt",
                mock_labse=True,
                cooldown_steps=1,
                cooldown_wd_scale=bad_scale,  # type: ignore[arg-type]
                batch_size=4,
                k_neg=8,
                log_every=0,
                device_str="cpu",
            )

    cool_01 = tmp_path / "cool_01.pt"
    res_01 = run_cooldown(
        from_ckpt=plateau_path,
        out_ckpt=cool_01,
        mock_labse=True,
        cooldown_steps=2,
        cooldown_wd_scale=0.1,
        batch_size=4,
        k_neg=8,
        log_every=0,
        device_str="cpu",
    )
    assert res_01["cooldown_wd_scale"] == pytest.approx(0.1)
    assert res_01["ffn_weight_decay"] == pytest.approx(0.10)
    assert res_01["embed_weight_decay"] == pytest.approx(0.05)
    assert res_01["attn_weight_decay"] == pytest.approx(0.02)

    ckpt_01 = torch.load(cool_01, map_location="cpu", weights_only=False)
    assert ckpt_01["metrics"]["cooldown_wd_scale"] == pytest.approx(0.1)
    pgs_01 = ckpt_01["optimizer_state"]["param_groups"]
    assert [pg["weight_decay"] for pg in pgs_01] == pytest.approx(
        [0.001, 0.01, 0.005, 0.002, 0.0, 0.1], abs=1e-10
    )

    cool_0 = tmp_path / "cool_0.pt"
    res_0 = run_cooldown(
        from_ckpt=plateau_path,
        out_ckpt=cool_0,
        mock_labse=True,
        cooldown_steps=2,
        cooldown_wd_scale=0.0,
        batch_size=4,
        k_neg=8,
        log_every=0,
        device_str="cpu",
    )
    assert res_0["cooldown_wd_scale"] == pytest.approx(0.0)
    ckpt_0 = torch.load(cool_0, map_location="cpu", weights_only=False)
    assert all(
        pg["weight_decay"] == 0.0 for pg in ckpt_0["optimizer_state"]["param_groups"]
    )

    # Plateau checkpoint on disk must remain byte-for-byte identical.
    plateau_sha_after = hashlib.sha256(plateau_path.read_bytes()).hexdigest()
    assert plateau_sha_after == plateau_sha_before
    plateau_obj = torch.load(plateau_path, map_location="cpu", weights_only=False)
    assert [
        pg["weight_decay"] for pg in plateau_obj["optimizer_state"]["param_groups"]
    ] == pytest.approx([0.01, 0.10, 0.05, 0.02, 0.0, 1.0], abs=1e-10)
