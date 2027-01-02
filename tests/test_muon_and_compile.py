"""Unit tests for batched MuonV2 and compiled forward routing in finetune."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from pangloss_transformer.models.backbone import EnhancerConfig, TargetMorphEnhancer  # noqa: E402
from pangloss_transformer.models.vocab import MorphVocab  # noqa: E402
from pangloss_transformer.train import (  # noqa: E402
    MuonV2,
    zeropower_via_newtonschulz5,
    zeropower_via_newtonschulz5_batched,
)
from pangloss_transformer.train.finetune import (  # noqa: E402
    TargetSentenceDataset,
    _forward_cand_lps,
    maybe_compile,
)


@pytest.mark.parametrize("shape", [(4, 16, 48), (4, 48, 16), (5, 32, 32)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_newtonschulz5_batched_matches_reference(
    shape: tuple[int, int, int], dtype: torch.dtype
) -> None:
    gen = torch.Generator().manual_seed(17)
    g = torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype)
    batched = zeropower_via_newtonschulz5_batched(g, steps=5)
    ref = torch.stack([zeropower_via_newtonschulz5(g[i], steps=5) for i in range(shape[0])])
    assert batched.dtype == dtype
    atol = 1e-4 if dtype == torch.float32 else 2e-2
    assert torch.allclose(batched.float(), ref.float(), atol=atol, rtol=1e-2)


def test_newtonschulz5_edge_and_validation() -> None:
    empty = torch.zeros((0, 8, 8), dtype=torch.float32)
    out = zeropower_via_newtonschulz5_batched(empty)
    assert out.shape == (0, 8, 8)
    with pytest.raises(ValueError, match="expected 2D"):
        zeropower_via_newtonschulz5(torch.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match="expected 3D"):
        zeropower_via_newtonschulz5_batched(torch.zeros((2, 2)))


def _make_param_pair_set(
    dtype: torch.dtype, seed: int = 123
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    gen = torch.Generator().manual_seed(seed)
    shapes_muon = [
        (32, 16),
        (32, 16),
        (32, 16),
        (16, 48),
        (16, 48),
        (24, 24),
        (24, 24),
        (12, 20),  # singleton 2D shape
        (16,),  # 1D tensor handled via unbatched momentum path
    ]
    shapes_adamw = [(64, 16), (16,)]
    muon_p = [
        nn.Parameter(torch.randn(s, generator=gen, dtype=torch.float32).to(dtype) * 0.1)
        for s in shapes_muon
    ]
    adamw_p = [
        nn.Parameter(torch.randn(s, generator=gen, dtype=torch.float32).to(dtype) * 0.1)
        for s in shapes_adamw
    ]
    return muon_p, adamw_p


@pytest.mark.parametrize("nesterov", [True, False])
@pytest.mark.parametrize(
    "cwd,cautious", [(False, False), (True, False), (False, True), (True, True)]
)
def test_muonv2_batched_matches_reference_all_options(
    nesterov: bool, cwd: bool, cautious: bool
) -> None:
    pm_ref, pa_ref = _make_param_pair_set(torch.float32, seed=99)
    pm_bat = [nn.Parameter(p.detach().clone()) for p in pm_ref]
    pa_bat = [nn.Parameter(p.detach().clone()) for p in pa_ref]

    opt_ref = MuonV2(
        pm_ref,
        pa_ref,
        lr=1e-2,
        adamw_lr=2e-3,
        momentum=0.9,
        weight_decay=0.02,
        adamw_weight_decay=0.01,
        nesterov=nesterov,
        cwd=cwd,
        cautious=cautious,
        batched=False,
    )
    opt_bat = MuonV2(
        pm_bat,
        pa_bat,
        lr=1e-2,
        adamw_lr=2e-3,
        momentum=0.9,
        weight_decay=0.02,
        adamw_weight_decay=0.01,
        nesterov=nesterov,
        cwd=cwd,
        cautious=cautious,
        batched=True,
    )

    gen = torch.Generator().manual_seed(7)
    for step_idx in range(4):
        grads_m = [torch.randn(p.shape, generator=gen) * 0.05 for p in pm_ref]
        grads_a = [torch.randn(p.shape, generator=gen) * 0.05 for p in pa_ref]
        if step_idx == 2:
            # Verify None-gradient parameters are skipped cleanly
            grads_m[1] = None  # type: ignore[assignment]
        for p_r, p_b, g in zip(pm_ref, pm_bat, grads_m, strict=True):
            p_r.grad = None if g is None else g.clone()
            p_b.grad = None if g is None else g.clone()
        for p_r, p_b, g in zip(pa_ref, pa_bat, grads_a, strict=True):
            p_r.grad = g.clone()
            p_b.grad = g.clone()
        opt_ref.step()
        opt_bat.step()

    for idx, (p_r, p_b) in enumerate(zip(pm_ref, pm_bat, strict=True)):
        max_diff = (p_r - p_b).abs().max().item()
        assert max_diff < 1e-4, f"muon param {idx} diff {max_diff} >= 1e-4"
    for idx, (p_r, p_b) in enumerate(zip(pa_ref, pa_bat, strict=True)):
        max_diff = (p_r - p_b).abs().max().item()
        assert max_diff < 1e-5, f"adamw param {idx} diff {max_diff} >= 1e-5"


def test_muonv2_batched_bfloat16_and_state_dict_roundtrip() -> None:
    pm_ref, pa_ref = _make_param_pair_set(torch.bfloat16, seed=55)
    pm_bat = [nn.Parameter(p.detach().clone()) for p in pm_ref]
    pa_bat = [nn.Parameter(p.detach().clone()) for p in pa_ref]

    opt_ref = MuonV2(pm_ref, pa_ref, lr=1e-2, adamw_lr=1e-3, batched=False)
    opt_bat = MuonV2(pm_bat, pa_bat, lr=1e-2, adamw_lr=1e-3, batched=True)

    gen = torch.Generator().manual_seed(11)
    for _ in range(3):
        for p_r, p_b in zip(pm_ref, pm_bat, strict=True):
            g = (torch.randn(p_r.shape, generator=gen) * 0.05).to(torch.bfloat16)
            p_r.grad = g.clone()
            p_b.grad = g.clone()
        for p_r, p_b in zip(pa_ref, pa_bat, strict=True):
            g = (torch.randn(p_r.shape, generator=gen) * 0.05).to(torch.bfloat16)
            p_r.grad = g.clone()
            p_b.grad = g.clone()
        opt_ref.step()
        opt_bat.step()

    for p_r, p_b in zip(pm_ref, pm_bat, strict=True):
        assert torch.allclose(p_r.float(), p_b.float(), atol=5e-3, rtol=1e-2)
    for p_r, p_b in zip(pa_ref, pa_bat, strict=True):
        assert torch.allclose(p_r.float(), p_b.float(), atol=1e-4, rtol=1e-2)

    # Round-trip state_dict (deepcopy mirrors torch.save/torch.load checkpointing)
    sd = copy.deepcopy(opt_bat.state_dict())
    assert "_inner_adamw" in sd
    pm_ld = [nn.Parameter(p.detach().clone()) for p in pm_bat]
    pa_ld = [nn.Parameter(p.detach().clone()) for p in pa_bat]
    opt_ld = MuonV2(pm_ld, pa_ld, lr=1e-2, adamw_lr=1e-3, batched=True)
    opt_ld.load_state_dict(sd)

    for p_b, p_l in zip(pm_bat, pm_ld, strict=True):
        g = (torch.randn(p_b.shape, generator=gen) * 0.05).to(torch.bfloat16)
        p_b.grad = g.clone()
        p_l.grad = g.clone()
    for p_b, p_l in zip(pa_bat, pa_ld, strict=True):
        g = (torch.randn(p_b.shape, generator=gen) * 0.05).to(torch.bfloat16)
        p_b.grad = g.clone()
        p_l.grad = g.clone()
    opt_bat.step()
    opt_ld.step()

    for p_b, p_l in zip(pm_bat + pa_bat, pm_ld + pa_ld, strict=True):
        assert torch.equal(p_b, p_l)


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


def test_finetune_forward_cand_lps_uses_module_forward_for_compile() -> None:
    sents = [
        [
            _Event("word", (_Analysis(_Root("r:run", "VERB"), "VERB"),)),
            _Event("word", (_Analysis(_Root("r:cat", "NOUN"), "NOUN"),)),
        ]
    ]
    vocab = MorphVocab.fit(sents)
    net = TargetMorphEnhancer(
        EnhancerConfig(d_model=32, n_layers=2, n_heads=4, d_ff=64), vocab
    )
    net.eval()
    ds = TargetSentenceDataset(sents, vocab, device="cpu")
    batch = ds.make_batch([0], masked_override={(0, 1): True})
    assert batch is not None

    # Mirror OptimizedModule: attribute lookups delegate to _orig_mod, while __call__ hits forward.
    class _SpyCompiledWrapper(nn.Module):
        def __init__(self, mod: TargetMorphEnhancer) -> None:
            super().__init__()
            self._orig_mod = mod
            self.forward_calls = 0

        def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
            self.forward_calls += 1
            return self._orig_mod(x, valid_mask=valid_mask)

        def __getattr__(self, name: str):
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self._orig_mod, name)

    spy = _SpyCompiledWrapper(net)
    lp_spy = _forward_cand_lps(spy, ds, batch)
    lp_ref = _forward_cand_lps(net, ds, batch)
    assert spy.forward_calls == 1
    assert torch.allclose(lp_spy, lp_ref, atol=1e-6)

    # Confirm maybe_compile stays a no-op when CUDA is unavailable (CPU test environments).
    if not torch.cuda.is_available():
        assert maybe_compile(net, enabled=True) is net


def test_muonv2_load_cautious_false_into_true_preserves_adamw_state() -> None:
    pm_src, pa_src = _make_param_pair_set(torch.float32, seed=41)
    opt_src = MuonV2(pm_src, pa_src, lr=1e-2, adamw_lr=2e-3, cautious=False, batched=True)

    gen = torch.Generator().manual_seed(17)
    for _ in range(3):
        for p in pm_src + pa_src:
            p.grad = torch.randn(p.shape, generator=gen) * 0.05
        opt_src.step()

    assert opt_src._inner_adamw is not None
    src_sd = copy.deepcopy(opt_src.state_dict())
    assert "_inner_adamw" in src_sd

    pm_dst = [nn.Parameter(p.detach().clone()) for p in pm_src]
    pa_dst = [nn.Parameter(p.detach().clone()) for p in pa_src]
    opt_dst = MuonV2(pm_dst, pa_dst, lr=1e-2, adamw_lr=2e-3, cautious=True, batched=True)
    assert opt_dst._inner_adamw is None

    opt_dst.load_state_dict(src_sd)
    assert all(g["cautious"] is True for g in opt_dst.param_groups)
    for p_s, p_d in zip(pa_src, pa_dst, strict=True):
        ist = opt_src._inner_adamw.state[p_s]
        dst_st = opt_dst.state[p_d]
        assert dst_st["step"] == int(ist["step"].item())
        assert torch.equal(dst_st["exp_avg"], ist["exp_avg"])
        assert torch.equal(dst_st["exp_avg_sq"], ist["exp_avg_sq"])
        # Verify no tensor aliasing with source optimizer state.
        assert dst_st["exp_avg"].data_ptr() != ist["exp_avg"].data_ptr()
        assert dst_st["exp_avg_sq"].data_ptr() != ist["exp_avg_sq"].data_ptr()

    # Step works cleanly after load and increments migrated AdamW step count.
    for p in pm_dst + pa_dst:
        p.grad = torch.randn(p.shape, generator=gen) * 0.05
    opt_dst.step()
    for p_d in pa_dst:
        assert opt_dst.state[p_d]["step"] == 4

    # Round-trip back: cautious=True -> cautious=False preserves group["cautious"]=False.
    true_sd = copy.deepcopy(opt_dst.state_dict())
    assert "_inner_adamw" not in true_sd
    pm_rt = [nn.Parameter(p.detach().clone()) for p in pm_dst]
    pa_rt = [nn.Parameter(p.detach().clone()) for p in pa_dst]
    opt_rt = MuonV2(pm_rt, pa_rt, lr=1e-2, adamw_lr=2e-3, cautious=False, batched=True)
    opt_rt.load_state_dict(true_sd)
    assert opt_rt._inner_adamw is not None
    assert all(g["cautious"] is False for g in opt_rt.param_groups)
    for p_d, p_r in zip(pa_dst, pa_rt, strict=True):
        assert "exp_avg" not in opt_rt.state.get(p_r, {})
        st_in = opt_rt._inner_adamw.state[p_r]
        assert int(st_in["step"].item()) == 4
        assert torch.equal(st_in["exp_avg"], opt_dst.state[p_d]["exp_avg"])
        assert torch.equal(st_in["exp_avg_sq"], opt_dst.state[p_d]["exp_avg_sq"])
    for p in pm_rt + pa_rt:
        p.grad = torch.randn(p.shape, generator=gen) * 0.05
    opt_rt.step()
    for p_r in pa_rt:
        assert int(opt_rt._inner_adamw.state[p_r]["step"].item()) == 5


def test_muonv2_legacy_migration_no_collisions_stale_keys_or_aliasing() -> None:
    gen = torch.Generator().manual_seed(31)
    pm = [nn.Parameter(torch.randn(16, 16, generator=gen) * 0.1)]
    pa_g1 = [nn.Parameter(torch.randn(8, generator=gen) * 0.1)]
    pa_g2 = [nn.Parameter(torch.randn(6, 4, generator=gen) * 0.1)]

    # Build a legacy optimizer with two distinct non-Muon groups (no _inner_adamw).
    opt_leg = MuonV2(pm, pa_g1, lr=1e-2, adamw_lr=1e-3, cautious=True, batched=True)
    opt_leg.add_param_group(
        {
            "params": pa_g2,
            "use_muon": False,
            "lr": 1e-3,
            "weight_decay": 0.0,
        }
    )
    for _ in range(2):
        for p in pm + pa_g1 + pa_g2:
            p.grad = torch.randn(p.shape, generator=gen) * 0.05
        opt_leg.step()

    legacy_sd = opt_leg.state_dict()
    assert "_inner_adamw" not in legacy_sd
    saved_eas = [opt_leg.state[p]["exp_avg"].clone() for p in pa_g1 + pa_g2]
    saved_easqs = [opt_leg.state[p]["exp_avg_sq"].clone() for p in pa_g1 + pa_g2]

    pm_d = [nn.Parameter(pm[0].detach().clone())]
    pa_d1 = [nn.Parameter(pa_g1[0].detach().clone())]
    pa_d2 = [nn.Parameter(pa_g2[0].detach().clone())]
    opt_dst = MuonV2(pm_d, pa_d1, lr=1e-2, adamw_lr=1e-3, cautious=False, batched=True)
    opt_dst.add_param_group(
        {
            "params": pa_d2,
            "use_muon": False,
            "lr": 1e-3,
            "weight_decay": 0.0,
        }
    )
    assert opt_dst._inner_adamw is not None
    opt_dst._inner_adamw.add_param_group(
        {"params": pa_d2, "lr": 1e-3, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.0}
    )

    opt_dst.load_state_dict(legacy_sd)
    for p_d, ea_ref, easq_ref in zip(pa_d1 + pa_d2, saved_eas, saved_easqs, strict=True):
        # Stale keys are removed from outer self.state.
        st_outer = opt_dst.state.get(p_d, {})
        assert "exp_avg" not in st_outer
        assert "exp_avg_sq" not in st_outer
        assert "step" not in st_outer
        # Both non-Muon groups migrated accurately with no collisions.
        st_inner = opt_dst._inner_adamw.state[p_d]
        assert int(st_inner["step"].item()) == 2
        assert torch.equal(st_inner["exp_avg"], ea_ref)
        assert torch.equal(st_inner["exp_avg_sq"], easq_ref)

    # Mutating source legacy state_dict tensors does not affect migrated inner state (no aliasing).
    for st_entry in legacy_sd["state"].values():
        if "exp_avg" in st_entry:
            st_entry["exp_avg"].fill_(999.0)
    for p_d, ea_ref in zip(pa_d1 + pa_d2, saved_eas, strict=True):
        assert torch.equal(opt_dst._inner_adamw.state[p_d]["exp_avg"], ea_ref)
