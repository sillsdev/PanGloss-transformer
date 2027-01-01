"""Pure-PyTorch MuonV2 optimizer with batched Newton-Schulz orthogonalization.

Implements 5-step Newton-Schulz orthogonalization for 2D hidden weight matrices with
optional Cautious Weight Decay and Cautious Momentum. When ``batched=True`` (the
default), same-shape 2D parameter tensors are stacked into ``(K, M, N)`` batches and
orthogonalized with ``torch.bmm`` instead of launching sequential per-parameter
``mm`` kernels. Non-2D parameters, embeddings, biases, and output heads use an
AdamW fallback group.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import torch

_NS_COEFFS: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)
_ShapeKey = tuple[tuple[int, int], torch.dtype, torch.device]
_DevDtypeKey = tuple[torch.device, torch.dtype]


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Compute 5-step Newton-Schulz orthogonalization for a single 2D matrix."""
    if G.ndim != 2:
        raise ValueError(f"expected 2D tensor (M, N), got shape {tuple(G.shape)}")
    a, b, c = _NS_COEFFS
    x = G.bfloat16()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        mat_a = torch.mm(x, x.T)
        mat_b = torch.addmm(mat_a, mat_a, mat_a, beta=b, alpha=c)
        x = torch.addmm(x, mat_b, x, beta=a, alpha=1.0)
    if transposed:
        x = x.T
    return x.to(G.dtype)


def zeropower_via_newtonschulz5_batched(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Compute batched 5-step Newton-Schulz orthogonalization for ``(K, M, N)`` tensors.

    Executes fused ``torch.bmm`` and ``torch.baddbmm`` ops across all ``K`` matrices of
    the same shape, matching :func:`zeropower_via_newtonschulz5` rounding step for step.
    """
    if G.ndim != 3:
        raise ValueError(f"expected 3D tensor (K, M, N), got shape {tuple(G.shape)}")
    if G.size(0) == 0:
        return G
    a, b, c = _NS_COEFFS
    x = G.bfloat16()
    transposed = x.size(1) > x.size(2)
    if transposed:
        x = x.transpose(1, 2)
    norms = x.norm(dim=(1, 2), keepdim=True) + 1e-7
    x = x / norms
    for _ in range(steps):
        mat_a = torch.bmm(x, x.transpose(1, 2))
        mat_b = torch.baddbmm(mat_a, mat_a, mat_a, beta=b, alpha=c)
        x = torch.baddbmm(x, mat_b, x, beta=a, alpha=1.0)
    if transposed:
        x = x.transpose(1, 2)
    return x.to(G.dtype)


def _is_cpu_bf16(tensors: Sequence[torch.Tensor]) -> bool:
    return bool(tensors) and tensors[0].dtype == torch.bfloat16 and not tensors[0].is_cuda


class MuonV2(torch.optim.Optimizer):
    """Muon optimizer with optional Nesterov momentum, CWD, and Cautious Momentum.

    When ``batched=True`` (default), 2D hidden matrices with ``min(shape) >= 2`` are
    grouped by ``(shape, dtype, device)``, orthogonalized via ``torch.bmm``
    Newton-Schulz iterations, and updated with ``torch._foreach_*`` ops while keeping
    per-parameter ``momentum_buffer`` state compatible with ``batched=False``.
    Parameters passed in ``adamw_params`` are updated with AdamW (fused on CUDA when
    ``cautious=False``).
    """

    def __init__(
        self,
        muon_params: Sequence[torch.nn.Parameter],
        adamw_params: Sequence[torch.nn.Parameter] = (),
        *,
        lr: float = 0.02,
        adamw_lr: float = 1e-3,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        adamw_weight_decay: float = 0.0,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        nesterov: bool = True,
        cwd: bool = False,
        cautious: bool = False,
        batched: bool = True,
    ) -> None:
        muon_list = list(muon_params)
        adamw_list = list(adamw_params)
        defaults: dict[str, Any] = {
            "lr": lr,
            "adamw_lr": adamw_lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "ns_steps": ns_steps,
            "betas": betas,
            "eps": eps,
            "nesterov": nesterov,
            "cwd": cwd,
            "cautious": cautious,
            "batched": batched,
        }
        groups: list[dict[str, Any]] = [
            {
                "params": muon_list,
                "use_muon": True,
                "lr": lr,
                "weight_decay": weight_decay,
            },
            {
                "params": adamw_list,
                "use_muon": False,
                "lr": adamw_lr,
                "weight_decay": adamw_weight_decay,
            },
        ]
        super().__init__(groups, defaults)

        if not cautious and adamw_list:
            use_fused = all(p.is_cuda for p in adamw_list)
            self._inner_adamw: torch.optim.AdamW | None = torch.optim.AdamW(
                adamw_list,
                lr=adamw_lr,
                betas=betas,
                eps=eps,
                weight_decay=adamw_weight_decay,
                fused=use_fused,
            )
        else:
            self._inner_adamw = None

    @staticmethod
    def _apply_cautious_mask(u: torch.Tensor, g: torch.Tensor, *, batched: bool) -> torch.Tensor:
        mask = (u * g > 0).to(u.dtype)
        if batched:
            denom = mask.flatten(1).mean(dim=1).view(-1, 1, 1) + 1e-6
        else:
            denom = mask.mean() + 1e-6
        return u * mask / denom

    @staticmethod
    def _step_muon_batched(
        params: list[torch.Tensor],
        state: dict[torch.Tensor, dict[str, Any]],
        *,
        lr: float,
        mu: float,
        wd: float,
        ns_steps: int,
        nesterov: bool,
        cwd: bool,
        cautious: bool,
    ) -> None:
        shape_groups: dict[
            _ShapeKey, tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]
        ] = {}
        unbatched: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        bufs_by_dd: dict[_DevDtypeKey, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}

        for p in params:
            if p.grad is None:
                continue
            g = p.grad
            st = state[p]
            if "momentum_buffer" not in st:
                st["momentum_buffer"] = torch.zeros_like(g)
            buf = st["momentum_buffer"]
            dd_key = (buf.device, buf.dtype)
            if dd_key not in bufs_by_dd:
                bufs_by_dd[dd_key] = ([], [])
            bufs_by_dd[dd_key][0].append(buf)
            bufs_by_dd[dd_key][1].append(g)

            if p.ndim == 2 and min(p.shape) >= 2:
                key: _ShapeKey = ((p.size(0), p.size(1)), p.dtype, p.device)
                if key not in shape_groups:
                    shape_groups[key] = ([], [], [])
                shape_groups[key][0].append(p)
                shape_groups[key][1].append(g)
                shape_groups[key][2].append(buf)
            else:
                unbatched.append((p, g, buf))

        # buf = mu * buf + g (avoid _foreach scalar rounding drift on CPU bfloat16)
        for b_list, g_list in bufs_by_dd.values():
            if _is_cpu_bf16(b_list):
                for b_t, g_t in zip(b_list, g_list, strict=True):
                    b_t.mul_(mu).add_(g_t)
            else:
                torch._foreach_mul_(b_list, mu)
                torch._foreach_add_(b_list, g_list)

        upd_by_dd: dict[_DevDtypeKey, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}

        for ((rows, cols), _dtype, _dev), (ps_g, gs_g, bs_g) in shape_groups.items():
            scale = max(1.0, rows / cols) ** 0.5
            if len(ps_g) == 1:
                p, g, buf = ps_g[0], gs_g[0], bs_g[0]
                u = (g + mu * buf) if nesterov else buf
                u = zeropower_via_newtonschulz5(u, steps=ns_steps)
                if scale != 1.0:
                    u = u * scale
                if cautious:
                    u = MuonV2._apply_cautious_mask(u, g, batched=False)
                if wd > 0.0 and cwd:
                    d_mask = (u * p >= 0).to(p.dtype)
                    p.add_(p * d_mask, alpha=-lr * wd)
                dd_key = (p.device, p.dtype)
                if dd_key not in upd_by_dd:
                    upd_by_dd[dd_key] = ([], [])
                upd_by_dd[dd_key][0].append(p)
                upd_by_dd[dd_key][1].append(u)
                continue

            g_s = torch.stack(gs_g, dim=0)
            b_s = torch.stack(bs_g, dim=0)
            u_s = (g_s + mu * b_s) if nesterov else b_s
            u_s = zeropower_via_newtonschulz5_batched(u_s, steps=ns_steps)
            if scale != 1.0:
                u_s = u_s * scale
            if cautious:
                u_s = MuonV2._apply_cautious_mask(u_s, g_s, batched=True)
            if wd > 0.0 and cwd:
                p_s = torch.stack(ps_g, dim=0)
                d_mask = (u_s * p_s >= 0).to(p_s.dtype)
                d_upd = (p_s * d_mask).unbind(0)
                if _is_cpu_bf16(ps_g):
                    for p_t, d_t in zip(ps_g, d_upd, strict=True):
                        p_t.add_(d_t, alpha=-lr * wd)
                else:
                    torch._foreach_add_(ps_g, d_upd, alpha=-lr * wd)
            us_g = u_s.unbind(0)
            dd_key = (ps_g[0].device, ps_g[0].dtype)
            if dd_key not in upd_by_dd:
                upd_by_dd[dd_key] = ([], [])
            upd_by_dd[dd_key][0].extend(ps_g)
            upd_by_dd[dd_key][1].extend(us_g)

        for p, g, buf in unbatched:
            u = (g + mu * buf) if nesterov else buf
            if cautious:
                u = MuonV2._apply_cautious_mask(u, g, batched=False)
            if wd > 0.0 and cwd:
                d_mask = (u * p >= 0).to(p.dtype)
                p.add_(p * d_mask, alpha=-lr * wd)
            dd_key = (p.device, p.dtype)
            if dd_key not in upd_by_dd:
                upd_by_dd[dd_key] = ([], [])
            upd_by_dd[dd_key][0].append(p)
            upd_by_dd[dd_key][1].append(u)

        for p_list, u_list in upd_by_dd.values():
            if _is_cpu_bf16(p_list):
                for p_t, u_t in zip(p_list, u_list, strict=True):
                    if wd > 0.0 and not cwd:
                        p_t.mul_(1.0 - lr * wd)
                    p_t.add_(u_t, alpha=-lr)
            else:
                if wd > 0.0 and not cwd:
                    torch._foreach_mul_(p_list, 1.0 - lr * wd)
                torch._foreach_add_(p_list, u_list, alpha=-lr)

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            cwd = bool(group["cwd"])
            cautious = bool(group["cautious"])
            if group["use_muon"]:
                lr = float(group["lr"])
                mu = float(group["momentum"])
                wd = float(group["weight_decay"])
                ns_steps = int(group["ns_steps"])
                nesterov = bool(group["nesterov"])
                if group.get("batched", True):
                    self._step_muon_batched(
                        group["params"],
                        self.state,
                        lr=lr,
                        mu=mu,
                        wd=wd,
                        ns_steps=ns_steps,
                        nesterov=nesterov,
                        cwd=cwd,
                        cautious=cautious,
                    )
                    continue
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(g)
                    buf = st["momentum_buffer"]
                    buf.mul_(mu).add_(g)
                    u = (g + mu * buf) if nesterov else buf
                    if u.ndim == 2 and min(u.shape) >= 2:
                        u = zeropower_via_newtonschulz5(u, steps=ns_steps)
                        u = u * (max(1.0, u.size(0) / u.size(1)) ** 0.5)
                    if cautious:
                        u = self._apply_cautious_mask(u, g, batched=False)
                    if wd > 0.0:
                        if cwd:
                            d_mask = (u * p >= 0).to(p.dtype)
                            p.add_(p * d_mask, alpha=-lr * wd)
                        else:
                            p.mul_(1.0 - lr * wd)
                    p.add_(u, alpha=-lr)
            elif self._inner_adamw is not None:
                for inner_pg in self._inner_adamw.param_groups:
                    inner_pg["lr"] = group["lr"]
                    inner_pg["betas"] = group["betas"]
                    inner_pg["eps"] = group["eps"]
                    inner_pg["weight_decay"] = group["weight_decay"]
                self._inner_adamw.step()
            else:
                lr = float(group["lr"])
                wd = float(group["weight_decay"])
                b1, b2 = group["betas"]
                eps = float(group["eps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if len(st) == 0:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p)
                        st["exp_avg_sq"] = torch.zeros_like(p)
                    st["step"] += 1
                    ea, easq = st["exp_avg"], st["exp_avg_sq"]
                    ea.mul_(b1).add_(g, alpha=1.0 - b1)
                    easq.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    bc1 = 1.0 - b1 ** st["step"]
                    bc2 = 1.0 - b2 ** st["step"]
                    u = (ea / bc1) / ((easq.sqrt() / math.sqrt(bc2)).add_(eps))
                    if cautious:
                        u = self._apply_cautious_mask(u, g, batched=False)
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(u, alpha=-lr)
        return loss

    def state_dict(self) -> dict[str, Any]:
        sd = super().state_dict()
        if self._inner_adamw is not None:
            sd["_inner_adamw"] = self._inner_adamw.state_dict()
        return sd

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        sd = dict(state_dict)
        inner = sd.pop("_inner_adamw", None)
        target_cautious = [bool(g["cautious"]) for g in self.param_groups]
        super().load_state_dict(sd)
        for group, orig_cautious in zip(self.param_groups, target_cautious, strict=True):
            group["cautious"] = orig_cautious
        if self._inner_adamw is None:
            # Migrate _inner_adamw state into self.state when loading cautious=False -> True.
            if inner is not None:
                non_muon_params = [
                    p
                    for group in self.param_groups
                    if not group.get("use_muon")
                    for p in group["params"]
                ]
                inner_state = inner.get("state", {})
                inner_ids = [
                    pid
                    for pg in inner.get("param_groups", [])
                    for pid in pg.get("params", [])
                ]
                if len(inner_ids) != len(non_muon_params):
                    raise ValueError(
                        f"cannot migrate _inner_adamw state: {len(inner_ids)} saved params "
                        f"!= {len(non_muon_params)} non-Muon params"
                    )
                for pid, p in zip(inner_ids, non_muon_params, strict=True):
                    ist = inner_state.get(pid)
                    if ist and "exp_avg" in ist and "exp_avg_sq" in ist:
                        step_val = ist.get("step", 0)
                        step_int = (
                            int(step_val.item())
                            if isinstance(step_val, torch.Tensor)
                            else int(step_val)
                        )
                        self.state[p] = {
                            "step": step_int,
                            "exp_avg": (
                                ist["exp_avg"].detach().to(device=p.device, dtype=p.dtype).clone()
                            ),
                            "exp_avg_sq": (
                                ist["exp_avg_sq"]
                                .detach()
                                .to(device=p.device, dtype=p.dtype)
                                .clone()
                            ),
                        }
            return
        if inner is not None:
            self._inner_adamw.load_state_dict(inner)
            return
        # Migrate legacy per-param AdamW state into _inner_adamw when loading old checkpoints.
        inner_idx_by_id: dict[int, int] = {}
        next_idx = 0
        for pg in self._inner_adamw.param_groups:
            for p in pg["params"]:
                inner_idx_by_id[id(p)] = next_idx
                next_idx += 1
        legacy_state: dict[int, dict[str, torch.Tensor]] = {}
        for group in self.param_groups:
            if group.get("use_muon"):
                continue
            for p in group["params"]:
                st = self.state.get(p)
                if st and "exp_avg" in st and "exp_avg_sq" in st:
                    ea_raw = st.pop("exp_avg")
                    easq_raw = st.pop("exp_avg_sq")
                    step_val = st.pop("step", 0)
                    if not st:
                        self.state.pop(p, None)
                    p_idx = inner_idx_by_id.get(id(p))
                    if p_idx is None:
                        continue
                    if isinstance(step_val, torch.Tensor):
                        step_t = step_val.detach().to(dtype=torch.float32, device=p.device).clone()
                    else:
                        step_t = torch.tensor(float(step_val), dtype=torch.float32, device=p.device)
                    legacy_state[p_idx] = {
                        "step": step_t,
                        "exp_avg": ea_raw.detach().to(device=p.device, dtype=p.dtype).clone(),
                        "exp_avg_sq": easq_raw.detach().to(device=p.device, dtype=p.dtype).clone(),
                    }
        if legacy_state:
            new_groups: list[dict[str, Any]] = []
            cursor = 0
            for pg in self._inner_adamw.param_groups:
                n_p = len(pg["params"])
                pg_copy = dict(pg)
                pg_copy["params"] = list(range(cursor, cursor + n_p))
                new_groups.append(pg_copy)
                cursor += n_p
            self._inner_adamw.load_state_dict({"state": legacy_state, "param_groups": new_groups})
