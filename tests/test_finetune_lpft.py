"""Unit tests for LP-FT trunk warmup and ADR 0003 morph embedding L2 anchoring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pangloss_transformer.models.universal_enhancer import (  # noqa: E402
    UniversalEnhancerConfig,
    UniversalMorphEnhancer,
)
from pangloss_transformer.models.vocab import MorphVocab  # noqa: E402
from pangloss_transformer.schema.pangloss_u_v2 import UFEAT_V2_DIM, UFEAT_V2_INDEX  # noqa: E402
from pangloss_transformer.train.finetune import (  # noqa: E402
    WSDScheduler,
    _is_backbone_param,
    build_morph_anchor_weights,
    run_finetune,
)
from pangloss_transformer.train.pretrain import _save_pretrain_checkpoint  # noqa: E402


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


def _build_bundle() -> tuple[dict, MorphVocab]:
    train_sents = [
        [
            _Event(
                "word",
                (
                    _Analysis(
                        _Root("r:walk", "VERB"),
                        "VERB",
                        (_Layer("m:pst", "TAM", "suf"),),
                    ),
                ),
            ),
            _Event(
                "word",
                (
                    _Analysis(
                        _Root("r:dog", "NOUN"),
                        "NOUN",
                        (_Layer("m:nc1", "CLASS", "pre"),),
                    ),
                ),
            ),
        ]
        for _ in range(4)
    ]
    select_sents = [train_sents[0]]
    vocab = MorphVocab.fit(train_sents + select_sents)
    uv2_inv = {
        "pos_map": {"VERB": "VERB", "NOUN": "NOUN"},
        "morph_map": {
            "m:pst": {"feats": [UFEAT_V2_INDEX["TENSE_PST"]]},
            # m:nc1 intentionally unmapped to verify it stays unanchored.
        },
        "slot_map": {
            "TAM|suf": {"slot_class": "TAM"},
            "CLASS|pre": {"slot_class": "MOD_DERIV"},
        },
    }
    labse = np.random.RandomState(0).randn(vocab.n_roots, 16).astype(np.float32)
    labse[0] = 0.0
    bundle = {
        "train": train_sents,
        "select": select_sents,
        "vocab": vocab,
        "uv2_inventory": uv2_inv,
        "target_labse_vecs": labse,
    }
    return bundle, vocab


def _save_tiny_universal_ckpt(path: Path) -> Path:
    cfg = UniversalEnhancerConfig(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        sem_dim=16,
        sem_bottleneck=8,
        n_roots=10,
    )
    model = UniversalMorphEnhancer(cfg)
    opt = torch.optim.AdamW(model.param_groups(lr=1e-3))
    sched = WSDScheduler(opt, warmup_steps=1)
    counts = np.zeros((UFEAT_V2_DIM,), dtype=np.int64)
    counts[UFEAT_V2_INDEX["TENSE_PST"]] = 500
    _save_pretrain_checkpoint(
        path,
        phase="stable",
        model=model,
        optimizer=opt,
        scheduler=sched,
        step=1,
        sents_seen=4,
        epoch=0,
        shard_cursor=0,
        batch_cursor=0,
        saved_milestones=[],
        seed=0,
        py_rng=__import__("random").Random(0),
        data_dir=".",
        ufeat_counts=counts,
    )
    return path


def test_build_morph_anchor_weights_mirrors_adr0003() -> None:
    counts = torch.tensor([0.0, 5.0, 0.0, 3.0, 9.0])
    seeded = torch.tensor([False, False, True, True, False])
    w = build_morph_anchor_weights(counts, anchor_weight=2.0, feature_seeded_mask=seeded)
    assert w[0].item() == 0.0  # PAD
    assert w[1].item() == 0.0  # UNK
    assert w[2].item() == 0.0  # unseen
    assert w[3].item() == pytest.approx(2.0 / (1.0 + 3.0))  # seen + seeded
    assert w[4].item() == 0.0  # seen + unmapped (left unanchored)

    w_all = build_morph_anchor_weights(counts, anchor_weight=2.0, feature_seeded_mask=None)
    assert w_all[3].item() == pytest.approx(2.0 / 4.0)
    assert w_all[4].item() == pytest.approx(2.0 / 10.0)

    with pytest.raises(ValueError, match="morph_anchor_weight"):
        build_morph_anchor_weights(counts, anchor_weight=-0.5)


def test_lp_ft_warmup_freezes_trunk_then_unfreezes(tmp_path: Path) -> None:
    bundle, _vocab = _build_bundle()
    ckpt = _save_tiny_universal_ckpt(tmp_path / "base.pt")

    # Instrument AdamW.step via subclass hook: capture backbone gradients per epoch
    # by monkeypatching run_finetune's internal net? Simpler: run with epochs == lp_ft_warmup_epochs
    # and verify backbone weights are bit-identical before/after, then run with more epochs
    # and verify backbone weights actually move.
    captured_states: list[dict[str, torch.Tensor]] = []
    orig_step = torch.optim.AdamW.step

    def _recording_step(self, *args, **kwargs):
        out = orig_step(self, *args, **kwargs)
        return out

    # Capture backbone init weights via build_finetune_param_groups wrapper.
    import pangloss_transformer.train.finetune as ft_mod

    orig_build_groups = ft_mod.build_finetune_param_groups
    net_ref: dict[str, torch.nn.Module] = {}

    def _spy_build_groups(model, **kwargs):
        net_ref["model"] = model
        captured_states.append(
            {n: p.detach().clone() for n, p in model.named_parameters() if _is_backbone_param(n)}
        )
        return orig_build_groups(model, **kwargs)

    ft_mod.build_finetune_param_groups = _spy_build_groups
    try:
        res_frozen = run_finetune(
            lang="swh",
            data_bundle=bundle,
            arm="pretrained",
            pretrained_ckpt=ckpt,
            seed=42,
            epochs=2,
            lp_ft_warmup_epochs=2,
            batch_size=2,
            lr=5e-3,
            device_str="cpu",
        )
        init_bb = captured_states[0]
        for n, p in net_ref["model"].named_parameters():
            if _is_backbone_param(n):
                assert torch.equal(p.detach(), init_bb[n]), f"trunk param {n} moved during LP"
        assert res_frozen["lp_ft_warmup_epochs"] == 2

        captured_states.clear()
        res_unfrozen = run_finetune(
            lang="swh",
            data_bundle=bundle,
            arm="pretrained",
            pretrained_ckpt=ckpt,
            seed=42,
            epochs=3,
            lp_ft_warmup_epochs=1,
            batch_size=2,
            lr=5e-3,
            device_str="cpu",
        )
        init_bb2 = captured_states[0]
        moved = any(
            not torch.equal(p.detach(), init_bb2[n])
            for n, p in net_ref["model"].named_parameters()
            if _is_backbone_param(n)
        )
        assert moved, "trunk parameters should update after LP warmup epochs"
        assert res_unfrozen["lp_ft_warmup_epochs"] == 1
    finally:
        ft_mod.build_finetune_param_groups = orig_build_groups
    del _recording_step


def test_morph_anchor_weight_anchors_only_feature_seeded_morphs(tmp_path: Path) -> None:
    bundle, vocab = _build_bundle()
    ckpt = _save_tiny_universal_ckpt(tmp_path / "base.pt")

    import pangloss_transformer.train.finetune as ft_mod

    orig_build_groups = ft_mod.build_finetune_param_groups
    captured_morph: dict[str, torch.Tensor] = {}

    def _spy_build_groups(model, **kwargs):
        captured_morph["init"] = model.E_morph.weight.detach().clone()
        captured_morph["model"] = model
        return orig_build_groups(model, **kwargs)

    ft_mod.build_finetune_param_groups = _spy_build_groups
    try:
        res_unanchored = run_finetune(
            lang="swh",
            data_bundle=bundle,
            arm="pretrained",
            pretrained_ckpt=ckpt,
            seed=7,
            epochs=4,
            batch_size=2,
            lr=5e-3,
            morph_anchor_weight=0.0,
            device_str="cpu",
        )
        assert res_unanchored["morph_anchor_weight"] == 0.0
        assert res_unanchored["n_morphs_anchored"] == 0
        m_pst = vocab.morph_to_id["m:pst"]
        m_nc1 = vocab.morph_to_id["m:nc1"]
        drift_pst_no_anchor = (
            captured_morph["model"].E_morph.weight[m_pst] - captured_morph["init"][m_pst]
        ).norm().item()

        res_anchored = run_finetune(
            lang="swh",
            data_bundle=bundle,
            arm="pretrained",
            pretrained_ckpt=ckpt,
            seed=7,
            epochs=4,
            batch_size=2,
            lr=5e-3,
            morph_anchor_weight=50.0,
            device_str="cpu",
        )
        # Only feature-seeded m:pst is anchored; unmapped m:nc1 is unanchored.
        assert res_anchored["morph_anchor_weight"] == 50.0
        assert res_anchored["n_morphs_anchored"] == 1
        drift_pst_anchored = (
            captured_morph["model"].E_morph.weight[m_pst] - captured_morph["init"][m_pst]
        ).norm().item()
        drift_nc1_anchored = (
            captured_morph["model"].E_morph.weight[m_nc1] - captured_morph["init"][m_nc1]
        ).norm().item()
        assert drift_pst_anchored < drift_pst_no_anchor
        assert drift_nc1_anchored > 0.0
    finally:
        ft_mod.build_finetune_param_groups = orig_build_groups


def test_morph_anchor_disabled_for_scratch_and_sem_init(tmp_path: Path) -> None:
    bundle, _vocab = _build_bundle()
    res_scratch = run_finetune(
        lang="swh",
        data_bundle=bundle,
        arm="scratch",
        seed=11,
        epochs=2,
        batch_size=2,
        lr=5e-3,
        morph_anchor_weight=50.0,
        device_str="cpu",
    )
    assert res_scratch["n_morphs_anchored"] == 0

    ckpt = _save_tiny_universal_ckpt(tmp_path / "base.pt")
    bundle_no_inv = dict(bundle)
    bundle_no_inv.pop("uv2_inventory", None)
    res_sem = run_finetune(
        lang="swh",
        data_bundle=bundle_no_inv,
        arm="sem_init_only",
        pretrained_ckpt=ckpt,
        seed=11,
        epochs=2,
        batch_size=2,
        lr=5e-3,
        morph_anchor_weight=50.0,
        device_str="cpu",
    )
    assert res_sem["n_morphs_anchored"] == 0


def test_finetune_validation_errors(tmp_path: Path) -> None:
    bundle, _vocab = _build_bundle()
    with pytest.raises(ValueError, match="lp_ft_warmup_epochs"):
        run_finetune(
            lang="swh",
            data_bundle=bundle,
            arm="scratch",
            lp_ft_warmup_epochs=-1,
            device_str="cpu",
        )
    with pytest.raises(ValueError, match="morph_anchor_weight"):
        run_finetune(
            lang="swh",
            data_bundle=bundle,
            arm="scratch",
            morph_anchor_weight=-1.0,
            device_str="cpu",
        )


def test_target_sentence_dataset_wrap_bos_eos_and_eval_parity() -> None:
    from pangloss_transformer.models.backbone import EnhancerConfig, TargetMorphEnhancer
    from pangloss_transformer.models.vocab import ID_BOS, ID_EOS
    from pangloss_transformer.train.finetune import (
        TargetSentenceDataset,
        eval_unseen_root_nll,
        eval_verse_split,
    )

    bundle, vocab = _build_bundle()
    sents = bundle["train"][:2]
    n_words = sum(len(s) for s in sents)

    ds_wrapped = TargetSentenceDataset(sents, vocab, wrap_bos_eos=True)
    assert ds_wrapped.wrap_bos_eos is True
    assert ds_wrapped.sent_lens == [len(s) + 2 for s in sents]
    for si in range(ds_wrapped.n_sents):
        s0 = ds_wrapped.sent_tok_offsets[si]
        s1 = ds_wrapped.sent_tok_offsets[si + 1]
        assert ds_wrapped.tok_is_tgt[s0] is False
        assert ds_wrapped.tok_is_tgt[s1 - 1] is False
        r_bos = ds_wrapped.tok_rd_offsets[s0]
        r_eos = ds_wrapped.tok_rd_offsets[s1 - 1]
        assert int(ds_wrapped.rd["root_id"][r_bos].item()) == ID_BOS
        assert int(ds_wrapped.rd["pos_id"][r_bos].item()) == ID_BOS
        assert int(ds_wrapped.rd["root_pos_id"][r_bos].item()) == ID_BOS
        assert int(ds_wrapped.rd["root_id"][r_eos].item()) == ID_EOS
        assert int(ds_wrapped.rd["pos_id"][r_eos].item()) == ID_EOS
        assert int(ds_wrapped.rd["root_pos_id"][r_eos].item()) == ID_EOS

    # Even explicit masked_override on BOS/EOS positions must never mask or score them.
    override = {(0, 0): True, (0, ds_wrapped.sent_lens[0] - 1): True}
    assert ds_wrapped.make_batch([0], masked_override=override) is None
    override_with_word = {(0, 0): True, (0, 1): True, (0, ds_wrapped.sent_lens[0] - 1): True}
    batch = ds_wrapped.make_batch([0], masked_override=override_with_word)
    assert batch is not None
    assert batch["n_tgt"] == 1
    assert batch["tgt_t"].tolist() == [1]
    assert bool(batch["masked_pos"][0, 0].item()) is False
    assert bool(batch["masked_pos"][0, ds_wrapped.sent_lens[0] - 1].item()) is False

    # Evaluation counts only word tokens (never BOS/EOS).
    net = TargetMorphEnhancer(EnhancerConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64), vocab)
    ev = eval_verse_split(net, ds_wrapped, batch_size=4, n_passes=4)
    assert ev["n_toks"] == n_words
    unseen_rid = vocab.root_to_id["r:dog"]
    ev_u = eval_unseen_root_nll(net, ds_wrapped, {unseen_rid}, batch_size=4, n_passes=4)
    assert ev_u["n_unseen_toks"] == 2

    # wrap_bos_eos=False preserves exact unwrapped sentence lengths.
    ds_raw = TargetSentenceDataset(sents, vocab, wrap_bos_eos=False)
    assert ds_raw.wrap_bos_eos is False
    assert ds_raw.sent_lens == [len(s) for s in sents]
    ev_raw = eval_verse_split(net, ds_raw, batch_size=4, n_passes=4)
    assert ev_raw["n_toks"] == n_words

    res_default = run_finetune(
        lang="swh",
        data_bundle=bundle,
        arm="scratch",
        seed=42,
        epochs=1,
        batch_size=2,
        device_str="cpu",
    )
    assert res_default["wrap_bos_eos"] is True
    res_nowrap = run_finetune(
        lang="swh",
        data_bundle=bundle,
        arm="scratch",
        seed=42,
        epochs=1,
        batch_size=2,
        wrap_bos_eos=False,
        device_str="cpu",
    )
    assert res_nowrap["wrap_bos_eos"] is False
