"""Fast training primitives and target-language fine-tuning harness.

Provides:
  * ``enable_fast_cuda``, ``maybe_compile``, ``pad_bucket_len``,
    ``length_bucketed_batches`` for low-padding stochastic batching and optional
    compilation.
  * ``WSDScheduler``: warmup-stable-decay LR schedule with non-mutating cooldown
    branching.
  * ``SampledRootSoftmax``: unbiased importance-sampled negative softmax with strict
    ``exclude_ids`` zero-gradient masking.
  * ``branchless_pareto_loss``: zero-sync combined aligned/unaligned marginal loss.
  * Target-language fine-tuning stabilization (zero-count freeze, frequency-adaptive
    L2 root anchoring, unseen root-bias calibration, and exact non-special frozen
    counter telemetry for both roots and morphemes).
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..export.pgmlm1 import (
    ZERO_HASH,
    build_pgmlm1_config,
    extract_pgmlm1_tensors,
    resolve_grammar_hash,
    resolve_vocab_hash,
    serialize_pgmlm1,
    validate_pgmlm1,
)
from ..models.backbone import EnhancerConfig, TargetMorphEnhancer
from ..models.vocab import (
    ID_BOS,
    ID_EOS,
    ID_PAD,
    ID_UNK,
    SPECIAL_TOKS,
    EncodedReading,
    MorphVocab,
    pack_readings,
)
from ..schema.leipzig_uv2 import LEIPZIG_BRIDGE_VERSION, map_pangloss_to_uv2_leipzig
from ..schema.pangloss_u_v2 import UFEAT_V2_DIM, PanGlossUV2Inventory, map_pangloss_to_uv2
from ..semantics.gloss_seeding import seed_root_embeddings_from_glosses
from ..semantics.qualifier_codec import GlossVectorLookup

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------------------------
# CUDA / Precision / Compile Helpers
# ---------------------------------------------------------------------------------------------
def enable_fast_cuda(inductor_cache_dir: str | Path | None = None) -> bool:
    """Enable TF32 matmul/cuDNN and optional inductor cache dir when CUDA is available."""
    if inductor_cache_dir is not None:
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(inductor_cache_dir))
    if not torch.cuda.is_available():
        return False
    torch.set_float32_matmul_precision("high")
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = True
    return True


def maybe_compile(
    model: nn.Module,
    enabled: bool = False,
    *,
    mode: str = "reduce-overhead",
    dynamic: bool = False,
) -> nn.Module:
    """Optionally wrap ``model`` with ``torch.compile`` on CUDA with graceful fallback."""
    if not enabled or not torch.cuda.is_available():
        return model
    compile_fn = getattr(torch, "compile", None)
    if compile_fn is None:
        logger.warning("torch.compile unavailable; running eager model")
        return model
    try:
        return compile_fn(model, mode=mode, dynamic=dynamic)
    except Exception as exc:
        logger.warning(
            "torch.compile failed (%s: %s); falling back to eager", type(exc).__name__, exc
        )
        return model


# ---------------------------------------------------------------------------------------------
# Length Bucketing
# ---------------------------------------------------------------------------------------------
def pad_bucket_len(
    actual_len: int,
    fixed_buckets: tuple[int, ...] = (32, 64, 96, 128),
) -> int:
    """Snap ``actual_len`` up to the smallest static bucket ``>= actual_len``."""
    for b in fixed_buckets:
        if actual_len <= b:
            return b
    return actual_len


def length_bucketed_batches(
    lengths: Sequence[int] | torch.Tensor,
    batch_size: int,
    rng: random.Random | None = None,
    *,
    bucket_mult: int = 8,
    fixed_buckets: tuple[int, ...] = (32, 64, 96, 128),
) -> list[list[int]]:
    """Build stochastic length-bucketed mini-batches covering every index exactly once."""
    del fixed_buckets
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if isinstance(lengths, torch.Tensor):
        len_list = lengths.detach().cpu().tolist()
    else:
        len_list = list(lengths)
    n = len(len_list)
    if n == 0:
        return []

    py_rng = rng if rng is not None else random.Random()
    indices = list(range(n))
    py_rng.shuffle(indices)

    mega_sz = batch_size * max(1, bucket_mult)
    batches: list[list[int]] = []
    for a in range(0, n, mega_sz):
        chunk = indices[a : a + mega_sz]
        chunk.sort(key=lambda i: len_list[i])
        for b in range(0, len(chunk), batch_size):
            batches.append(chunk[b : b + batch_size])
    py_rng.shuffle(batches)
    return batches


# ---------------------------------------------------------------------------------------------
# Branchless Marginal / Distillation Loss
# ---------------------------------------------------------------------------------------------
def branchless_pareto_loss(
    lp: torch.Tensor,
    cand_grp: torch.Tensor,
    cand_qa: torch.Tensor,
    tgt_is_al: torch.Tensor,
    n_tgt: int,
    *,
    kl_weight: float = 1.0,
    margin_weight: float = 0.5,
    margin: float = 1.0,
) -> torch.Tensor:
    """Zero-sync branchless combined aligned/unaligned marginal NLL and margin loss."""
    if n_tgt == 0 or lp.numel() == 0:
        return lp.sum() * 0.0

    lp_f = lp.float()
    qa_f = cand_qa.float()
    al_f = tgt_is_al.float()
    c_al_f = al_f[cand_grp]
    zeros_g = torch.zeros((n_tgt,), dtype=torch.float32, device=lp_f.device)

    neg_inf = torch.full((n_tgt,), float("-inf"), dtype=torch.float32, device=lp_f.device)
    g_max = neg_inf.scatter_reduce(0, cand_grp, lp_f, reduce="amax", include_self=True)
    g_sum = torch.zeros((n_tgt,), dtype=torch.float32, device=lp_f.device)
    g_sum.index_add_(0, cand_grp, torch.exp(lp_f - g_max[cand_grp]))
    lse = g_max + torch.log(g_sum.clamp(min=1e-30))
    log_p_cond = lp_f - lse[cand_grp]

    gen_nll_sum = -(qa_f * lp_f * c_al_f).sum()
    log_qa = torch.where(qa_f > 0, torch.log(qa_f.clamp(min=1e-30)), torch.zeros_like(qa_f))
    kl_sum = (qa_f * (log_qa - log_p_cond) * c_al_f).sum()

    q_max = torch.full((n_tgt,), -1.0, dtype=torch.float32, device=lp_f.device)
    q_max = q_max.scatter_reduce(0, cand_grp, qa_f, reduce="amax", include_self=True)
    is_top = qa_f >= (q_max[cand_grp] - 1e-6)
    n_top = torch.zeros((n_tgt,), dtype=torch.float32, device=lp_f.device)
    n_top.index_add_(0, cand_grp, is_top.float())
    n_all = torch.zeros((n_tgt,), dtype=torch.float32, device=lp_f.device)
    n_all.index_add_(0, cand_grp, torch.ones_like(qa_f))
    has_margin = tgt_is_al & (n_all > 1.5) & (n_top < 1.5)

    pos_lp = neg_inf.scatter_reduce(
        0,
        cand_grp,
        torch.where(is_top, lp_f, torch.full_like(lp_f, float("-inf"))),
        reduce="amax",
        include_self=True,
    )
    neg_lp = neg_inf.scatter_reduce(
        0,
        cand_grp,
        torch.where(~is_top, lp_f, torch.full_like(lp_f, float("-inf"))),
        reduce="amax",
        include_self=True,
    )
    safe_pos = torch.where(has_margin, pos_lp, zeros_g)
    safe_neg = torch.where(has_margin, neg_lp, zeros_g)
    has_m_f = has_margin.float()
    margin_mean_al = (
        F.relu(margin - (safe_pos - safe_neg)) * has_m_f
    ).sum() / has_m_f.sum().clamp(min=1.0)

    un_nll_sum = torch.where((~tgt_is_al) & (n_all > 0.5), -lse, zeros_g).sum()

    return (
        gen_nll_sum
        + kl_weight * kl_sum
        + un_nll_sum
        + margin_weight * margin_mean_al * al_f.sum()
    ) / float(n_tgt)


# ---------------------------------------------------------------------------------------------
# Warmup-Stable-Decay (WSD) LR Scheduler
# ---------------------------------------------------------------------------------------------
class WSDScheduler:
    """Warmup-stable-decay LR scheduler with non-mutating cooldown branching."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        warmup_steps: int,
        base_lrs: Sequence[float] | None = None,
        min_lr_ratio: float = 0.08,
        decay_style: str = "cosine",
        decay_start_step: int | None = None,
        decay_steps: int = 0,
        start_step: int = 0,
    ) -> None:
        if decay_style not in ("linear", "cosine", "1-sqrt"):
            raise ValueError(
                f"Unsupported decay_style={decay_style!r}; expected 'linear', 'cosine', or '1-sqrt'"
            )
        self.optimizer = optimizer
        self.warmup_steps = max(0, int(warmup_steps))
        self.base_lrs = (
            list(base_lrs)
            if base_lrs is not None
            else [float(pg["lr"]) for pg in optimizer.param_groups]
        )
        self.min_lr_ratio = float(min_lr_ratio)
        self.decay_style = decay_style
        self.decay_start_step = decay_start_step
        self.decay_steps = max(0, int(decay_steps))
        self.current_step = int(start_step)

    @property
    def phase(self) -> str:
        if self.current_step < self.warmup_steps:
            return "warmup"
        if (
            self.decay_start_step is not None
            and self.decay_steps > 0
            and self.current_step >= self.decay_start_step
        ):
            return "decay"
        return "stable"

    def lr_scale(self, step: int | None = None) -> float:
        st = self.current_step if step is None else int(step)
        if self.warmup_steps > 0 and st < self.warmup_steps:
            return float(st + 1) / float(self.warmup_steps)
        if (
            self.decay_start_step is not None
            and self.decay_steps > 0
            and st >= self.decay_start_step
        ):
            prog = min(1.0, float(st - self.decay_start_step + 1) / float(self.decay_steps))
            if self.decay_style == "linear":
                fac = 1.0 - prog
            elif self.decay_style == "1-sqrt":
                fac = 1.0 - math.sqrt(prog)
            else:
                fac = 0.5 * (1.0 + math.cos(math.pi * prog))
            return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * fac
        return 1.0

    def apply(self, step: int | None = None) -> float:
        sc = self.lr_scale(step)
        for pg, bl in zip(self.optimizer.param_groups, self.base_lrs, strict=True):
            pg["lr"] = bl * sc
        return sc

    def step(self) -> float:
        sc = self.apply(self.current_step)
        self.current_step += 1
        return sc

    def branch_cooldown(
        self,
        decay_steps: int,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        decay_style: str | None = None,
        min_lr_ratio: float | None = None,
    ) -> WSDScheduler:
        """Return a forked cooldown scheduler without mutating this stable tracker."""
        if decay_steps <= 0:
            raise ValueError(f"decay_steps must be positive, got {decay_steps}")
        return WSDScheduler(
            self.optimizer if optimizer is None else optimizer,
            warmup_steps=self.warmup_steps,
            base_lrs=list(self.base_lrs),
            min_lr_ratio=self.min_lr_ratio if min_lr_ratio is None else min_lr_ratio,
            decay_style=self.decay_style if decay_style is None else decay_style,
            decay_start_step=self.current_step,
            decay_steps=decay_steps,
            start_step=self.current_step,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "warmup_steps": self.warmup_steps,
            "base_lrs": list(self.base_lrs),
            "min_lr_ratio": self.min_lr_ratio,
            "decay_style": self.decay_style,
            "decay_start_step": self.decay_start_step,
            "decay_steps": self.decay_steps,
            "current_step": self.current_step,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.warmup_steps = int(state["warmup_steps"])
        self.base_lrs = list(state["base_lrs"])
        self.min_lr_ratio = float(state["min_lr_ratio"])
        self.decay_style = str(state["decay_style"])
        self.decay_start_step = state["decay_start_step"]
        self.decay_steps = int(state["decay_steps"])
        self.current_step = int(state["current_step"])


# ---------------------------------------------------------------------------------------------
# Sampled Negative Softmax for Large Root Vocabularies
# ---------------------------------------------------------------------------------------------
class SampledRootSoftmax(nn.Module):
    """Unbiased importance-sampled softmax with strict ``exclude_ids`` masking."""

    def __init__(
        self,
        vocab_size: int,
        root_freqs: torch.Tensor | None = None,
        *,
        k_neg: int = 4096,
        alpha: float = 0.75,
        freq_eps: float = 1.0,
        exclude_ids: torch.Tensor | Sequence[int] | None = None,
        include_in_batch_pos: bool = True,
    ) -> None:
        super().__init__()
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        self.vocab_size = int(vocab_size)
        self.k_neg = int(k_neg)
        self.alpha = float(alpha)
        self.include_in_batch_pos = bool(include_in_batch_pos)

        if root_freqs is None:
            freqs = torch.ones((self.vocab_size,), dtype=torch.float64)
        else:
            freqs = root_freqs.detach().to(dtype=torch.float64).clamp(min=0.0)
            if freqs.shape != (self.vocab_size,):
                raise ValueError(f"root_freqs shape {tuple(freqs.shape)} != ({self.vocab_size},)")

        excl_mask = self._to_exclude_mask(exclude_ids, self.vocab_size, freqs.device)
        p_raw = torch.where(excl_mask, torch.zeros_like(freqs), freqs)
        p_sum = p_raw.sum()
        if p_sum.item() <= 0.0:
            p_raw = torch.where(excl_mask, torch.zeros_like(freqs), torch.ones_like(freqs))
            p_sum = p_raw.sum()
        p_data = (p_raw / p_sum.clamp(min=1e-30)).to(torch.float32)

        q_raw = torch.where(excl_mask, torch.zeros_like(freqs), (freqs + freq_eps).pow(self.alpha))
        q_sum = q_raw.sum()
        if q_sum.item() <= 0.0:
            raise ValueError("exclude_ids masks out the entire vocabulary")
        q_probs = (q_raw / q_sum).to(torch.float32)

        self.register_buffer("exclude_mask", excl_mask, persistent=False)
        self.register_buffer("p_data", p_data, persistent=False)
        self.register_buffer("q_probs", q_probs, persistent=False)

    @staticmethod
    def _to_exclude_mask(
        exclude_ids: torch.Tensor | Sequence[int] | None,
        vocab_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if exclude_ids is None:
            return torch.zeros((vocab_size,), dtype=torch.bool, device=device)
        if isinstance(exclude_ids, torch.Tensor):
            if exclude_ids.dtype == torch.bool:
                return exclude_ids.to(device=device, dtype=torch.bool).clone()
            mask = torch.zeros((vocab_size,), dtype=torch.bool, device=device)
            if exclude_ids.numel() > 0:
                mask[exclude_ids.to(device=device, dtype=torch.long)] = True
            return mask
        mask = torch.zeros((vocab_size,), dtype=torch.bool, device=device)
        if len(exclude_ids) > 0:
            mask[torch.tensor(list(exclude_ids), dtype=torch.long, device=device)] = True
        return mask

    def effective_q(
        self, exclude_ids: torch.Tensor | Sequence[int] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if exclude_ids is None:
            return self.q_probs, self.p_data, self.exclude_mask
        extra = self._to_exclude_mask(exclude_ids, self.vocab_size, self.q_probs.device)
        excl = self.exclude_mask | extra
        q = torch.where(excl, torch.zeros_like(self.q_probs), self.q_probs)
        q_sum = q.sum()
        if q_sum.item() <= 0.0:
            raise ValueError("exclude_ids masks out the entire vocabulary")
        q = q / q_sum
        p = torch.where(excl, torch.zeros_like(self.p_data), self.p_data)
        p_sum = p.sum()
        p = p / p_sum.clamp(min=1e-30)
        return q, p, excl

    def sample_negatives(
        self,
        k_neg: int | None = None,
        *,
        exclude_ids: torch.Tensor | Sequence[int] | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k = self.k_neg if k_neg is None else int(k_neg)
        q, _p, _excl = self.effective_q(exclude_ids)
        if k <= 0:
            dev = q.device
            return (
                torch.zeros((0,), dtype=torch.long, device=dev),
                torch.zeros((0,), dtype=torch.float32, device=dev),
            )
        neg_ids = torch.multinomial(q, num_samples=k, replacement=True, generator=generator)
        neg_log_q = torch.log(q[neg_ids].clamp(min=1e-30))
        return neg_ids, neg_log_q

    def forward(
        self,
        h: torch.Tensor,
        target_ids: torch.Tensor,
        weight_or_embed: torch.Tensor | Callable[[torch.Tensor], torch.Tensor],
        bias: torch.Tensor | None = None,
        *,
        exclude_ids: torch.Tensor | Sequence[int] | None = None,
        k_neg: int | None = None,
        generator: torch.Generator | None = None,
        reduction: str = "mean",
        z_loss_weight: float = 0.0,
    ) -> torch.Tensor:
        """Compute importance-sampled cross-entropy projecting only active candidate roots."""
        if not math.isfinite(z_loss_weight) or z_loss_weight < 0.0:
            raise ValueError(f"z_loss_weight must be finite and >= 0, got {z_loss_weight}")
        if h.size(0) == 0 or target_ids.numel() == 0:
            return h.sum() * 0.0

        dev = h.device
        q, p_data, excl = self.effective_q(exclude_ids)
        k = self.k_neg if k_neg is None else int(k_neg)

        valid_tgt = ~excl[target_ids]
        if not valid_tgt.any():
            return h.sum() * 0.0
        if not valid_tgt.all():
            h = h[valid_tgt]
            target_ids = target_ids[valid_tgt]

        n_batch = target_ids.numel()
        neg_raw, _ = self.sample_negatives(k, exclude_ids=exclude_ids, generator=generator)
        if neg_raw.numel() > 0:
            neg_u, neg_cnt = torch.unique(neg_raw, return_counts=True)
        else:
            neg_u = torch.zeros((0,), dtype=torch.long, device=dev)
            neg_cnt = torch.zeros((0,), dtype=torch.long, device=dev)

        tgt_u, tgt_inv, tgt_cnt = torch.unique(target_ids, return_inverse=True, return_counts=True)
        cand_u = torch.unique(torch.cat([tgt_u, neg_u])) if neg_u.numel() > 0 else tgt_u

        n_cand = cand_u.numel()
        neg_c = torch.zeros((n_cand,), dtype=torch.float32, device=dev)
        if neg_u.numel() > 0:
            pos_neg = torch.searchsorted(cand_u, neg_u)
            neg_c[pos_neg] = neg_cnt.float()

        tgt_pos_in_cand = torch.searchsorted(cand_u, tgt_u)
        target_col = tgt_pos_in_cand[tgt_inv]

        if self.include_in_batch_pos and n_batch > 1:
            batch_c = torch.zeros((n_cand,), dtype=torch.float32, device=dev)
            batch_c[tgt_pos_in_cand] = tgt_cnt.float()
            mass = float(k) * q[cand_u] + float(n_batch - 1) * p_data[cand_u]
            total_c = neg_c + batch_c
            log_w = torch.log(total_c.clamp(min=1e-30)) - torch.log(mass.clamp(min=1e-30))
            has_neg_col = total_c > 0
        else:
            mass = float(max(1, k)) * q[cand_u]
            log_w = torch.log(neg_c.clamp(min=1e-30)) - torch.log(mass.clamp(min=1e-30))
            has_neg_col = neg_c > 0

        w_act = weight_or_embed(cand_u) if callable(weight_or_embed) else weight_or_embed[cand_u]
        logits = F.linear(h, w_act)
        if bias is not None:
            logits = logits + bias[cand_u].unsqueeze(0)
        logits_f = logits.float()

        neg_logits = logits_f + log_w.unsqueeze(0)
        neg_logits = neg_logits.masked_fill(~has_neg_col.unsqueeze(0), float("-inf"))
        ar = torch.arange(n_batch, device=dev)
        pos_logits = logits_f[ar, target_col]
        neg_logits[ar, target_col] = float("-inf")

        all_terms = torch.cat([pos_logits.unsqueeze(1), neg_logits], dim=1)
        lse = torch.logsumexp(all_terms, dim=1)
        losses = lse - pos_logits
        if z_loss_weight > 0.0:
            losses = losses + float(z_loss_weight) * lse.pow(2)
        if reduction == "sum":
            return losses.sum()
        if reduction == "none":
            return losses
        return losses.mean()


# ---------------------------------------------------------------------------------------------
# Unseen-Row Stabilization & Fine-Tuning Telemetry Helpers
# ---------------------------------------------------------------------------------------------
def build_non_special_root_mask(
    vocab: MorphVocab,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return a bool mask that is ``False`` on reserved special root token rows."""
    mask = torch.ones((vocab.n_roots,), dtype=torch.bool, device=device)
    for tok in SPECIAL_TOKS:
        rid = vocab.root_to_id.get(tok)
        if rid is not None and 0 <= rid < vocab.n_roots:
            mask[rid] = False
    return mask


def build_non_special_morph_mask(
    vocab: MorphVocab,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return a bool mask that is ``False`` on reserved special morph rows (``<PAD>``, ``<UNK>``).

    Mirrors ``build_non_special_root_mask`` so ``n_unseen_morphs_frozen`` excludes special
    token rows rather than overcounting them.
    """
    mask = torch.ones((vocab.n_morphs,), dtype=torch.bool, device=device)
    for tok in SPECIAL_TOKS:
        mid = vocab.morph_to_id.get(tok)
        if mid is not None and 0 <= mid < vocab.n_morphs:
            mask[mid] = False
    return mask


def compute_target_train_counts(
    root_ids: torch.Tensor,
    aff_morph: torch.Tensor,
    vocab: MorphVocab,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Count occurrences of each ``root_id`` and ``morph_id`` across training readings."""
    n_roots = vocab.n_roots
    n_morphs = vocab.n_morphs
    root_counts = torch.bincount(
        root_ids.detach().cpu().long().reshape(-1), minlength=n_roots
    )[:n_roots].float()
    morph_counts = torch.bincount(
        aff_morph.detach().cpu().long().reshape(-1), minlength=n_morphs
    )[:n_morphs].float()
    return root_counts, morph_counts


def count_frozen_unseen_rows(
    root_counts: torch.Tensor,
    morph_counts: torch.Tensor,
    vocab: MorphVocab,
) -> dict[str, int]:
    """Count non-special zero-count root and morph rows frozen during fine-tuning."""
    non_special_root = build_non_special_root_mask(vocab, device=root_counts.device)
    non_special_morph = build_non_special_morph_mask(vocab, device=morph_counts.device)
    unseen_roots = (root_counts == 0) & non_special_root
    unseen_morphs = (morph_counts == 0) & non_special_morph
    return {
        "n_unseen_roots_frozen": int(unseen_roots.sum().item()),
        "n_unseen_morphs_frozen": int(unseen_morphs.sum().item()),
    }


def build_root_anchor_weights(
    root_counts: torch.Tensor,
    *,
    anchor_lambda: float,
    anchor_tau: float = 5.0,
    n_special: int = len(SPECIAL_TOKS),
) -> torch.Tensor:
    """Compute frequency-adaptive L2 anchor weights ``lambda / (1 + c / tau)``."""
    if not math.isfinite(anchor_lambda) or anchor_lambda < 0.0:
        raise ValueError(f"root_anchor_lambda must be finite and >= 0, got {anchor_lambda}")
    if not math.isfinite(anchor_tau) or anchor_tau <= 0.0:
        raise ValueError(f"root_anchor_tau must be finite and > 0, got {anchor_tau}")
    c = root_counts.detach().float()
    w = torch.zeros_like(c)
    if anchor_lambda == 0.0:
        return w
    seen = c > 0
    if n_special > 0:
        seen[: min(n_special, seen.numel())] = False
    w[seen] = float(anchor_lambda) / (1.0 + c[seen] / float(anchor_tau))
    return w


def build_morph_anchor_weights(
    morph_counts: torch.Tensor,
    *,
    anchor_weight: float,
    feature_seeded_mask: torch.Tensor | None = None,
    n_special: int = 2,
) -> torch.Tensor:
    """Compute frequency-adaptive L2 anchor weights ``w / (1 + c_m)`` on seen morphs.

    Mirrors ADR 0003: when ``feature_seeded_mask`` is supplied, only feature-seeded
    morph rows are anchored toward their collapsed pretrained init so unmapped
    random-init affixes can specialize freely.
    """
    if not math.isfinite(anchor_weight) or anchor_weight < 0.0:
        raise ValueError(f"morph_anchor_weight must be finite and >= 0, got {anchor_weight}")
    c = morph_counts.detach().float()
    w = torch.zeros_like(c)
    if anchor_weight == 0.0:
        return w
    seen = c > 0
    if n_special > 0:
        seen[: min(n_special, seen.numel())] = False
    if feature_seeded_mask is not None:
        if feature_seeded_mask.shape != seen.shape:
            raise ValueError(
                f"feature_seeded_mask shape {tuple(feature_seeded_mask.shape)} != "
                f"{tuple(seen.shape)}"
            )
        seen = seen & feature_seeded_mask.to(device=seen.device, dtype=torch.bool)
    w[seen] = float(anchor_weight) / (1.0 + c[seen])
    return w


@torch.no_grad()
def calibrate_unseen_root_bias(
    net: TargetMorphEnhancer,
    unseen_root_mask: torch.Tensor,
    seen_root_mask: torch.Tensor,
    *,
    n_special: int = len(SPECIAL_TOKS),
) -> float:
    """Set non-special ``root_bias[unseen] = median(root_bias[seen])`` and return that value."""
    eff_unseen = unseen_root_mask.clone()
    if n_special > 0:
        eff_unseen[: min(n_special, eff_unseen.numel())] = False
    eff_seen = seen_root_mask.clone()
    if n_special > 0:
        eff_seen[: min(n_special, eff_seen.numel())] = False
    if not eff_unseen.any() or not eff_seen.any():
        return 0.0
    med = torch.median(net.root_bias[eff_seen].float())
    net.root_bias[eff_unseen] = med.to(net.root_bias.dtype)
    return float(med.item())


_BACKBONE_PARAM_PREFIXES: tuple[str, ...] = ("blocks.", "final_norm.", "emb_norm.")


def _is_backbone_param(name: str) -> bool:
    return name.startswith(_BACKBONE_PARAM_PREFIXES)


def build_finetune_param_groups(
    model: nn.Module,
    *,
    lr: float,
    backbone_lr: float | None = None,
    weight_decay: float = 0.01,
    delta_wd: float | None = None,
) -> list[dict[str, Any]]:
    """Build optimizer param groups with optional lower LR for the transformer backbone."""
    eff_lr = float(lr)
    if eff_lr <= 0.0:
        raise ValueError(f"lr must be positive, got {lr}")
    eff_backbone_lr = float(lr if backbone_lr is None else backbone_lr)
    if eff_backbone_lr <= 0.0:
        raise ValueError(f"backbone_lr must be positive, got {backbone_lr}")
    eff_delta_wd = (
        float(delta_wd)
        if delta_wd is not None
        else float(getattr(getattr(model, "cfg", None), "delta_wd", 1.0))
    )

    backbone_params: list[nn.Parameter] = []
    other_params: list[nn.Parameter] = []
    delta_params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name == "delta_root":
            delta_params.append(p)
        elif _is_backbone_param(name):
            backbone_params.append(p)
        else:
            other_params.append(p)

    groups: list[dict[str, Any]] = []
    if other_params:
        groups.append(
            {"name": "head_emb", "params": other_params, "lr": eff_lr, "weight_decay": weight_decay}
        )
    if backbone_params:
        groups.append(
            {
                "name": "backbone",
                "params": backbone_params,
                "lr": eff_backbone_lr,
                "weight_decay": weight_decay,
            }
        )
    if delta_params:
        groups.append(
            {"name": "delta", "params": delta_params, "lr": eff_lr, "weight_decay": eff_delta_wd}
        )
    return groups


# ---------------------------------------------------------------------------------------------
# Lightweight Target-Language Dataset & Batcher
# ---------------------------------------------------------------------------------------------
class TargetSentenceDataset:
    """Packed reading tensors for target-language fine-tuning and evaluation."""

    def __init__(
        self,
        sents: Sequence[Sequence[Any]],
        vocab: MorphVocab,
        device: torch.device | str = "cpu",
        *,
        wrap_bos_eos: bool = True,
    ) -> None:
        self.vocab = vocab
        self.device = torch.device(device)
        self.wrap_bos_eos = bool(wrap_bos_eos)
        all_rd: list[EncodedReading] = []
        self.sent_tok_offsets: list[int] = [0]
        self.tok_rd_offsets: list[int] = [0]
        self.tok_q0: list[list[float]] = []
        self.tok_is_tgt: list[bool] = []
        self.sent_lens: list[int] = []

        for sent in sents:
            slen = 0
            if self.wrap_bos_eos:
                all_rd.append(vocab.encode_special(ID_BOS))
                self.tok_q0.append([1.0])
                self.tok_is_tgt.append(False)
                self.tok_rd_offsets.append(len(all_rd))
                slen += 1
            for ev in sent:
                if ev.kind == "word" and ev.readings:
                    q0 = vocab.q0_priors(ev.readings)
                    for a in ev.readings:
                        all_rd.append(vocab.encode_analysis(a))
                    self.tok_q0.append(q0)
                    self.tok_is_tgt.append(True)
                elif ev.kind == "punct" and ev.analysis is not None:
                    all_rd.append(vocab.encode_analysis(ev.analysis))
                    self.tok_q0.append([1.0])
                    self.tok_is_tgt.append(False)
                else:
                    all_rd.append(vocab.encode_special(ID_UNK))
                    self.tok_q0.append([1.0])
                    self.tok_is_tgt.append(False)
                self.tok_rd_offsets.append(len(all_rd))
                slen += 1
            if self.wrap_bos_eos:
                all_rd.append(vocab.encode_special(ID_EOS))
                self.tok_q0.append([1.0])
                self.tok_is_tgt.append(False)
                self.tok_rd_offsets.append(len(all_rd))
                slen += 1
            self.sent_tok_offsets.append(len(self.tok_is_tgt))
            self.sent_lens.append(slen)

        self.rd = pack_readings(all_rd, vocab, device=self.device)
        self.n_sents = len(self.sent_lens)

    def make_batch(
        self,
        sent_indices: Sequence[int],
        *,
        mask_prob: float = 0.25,
        masked_override: dict[tuple[int, int], bool] | None = None,
        rng: random.Random | None = None,
        max_seq_len: int = 128,
    ) -> dict[str, Any] | None:
        if not sent_indices:
            return None
        py_rng = rng if rng is not None else random.Random(0)
        b_sz = len(sent_indices)
        t_max = max(min(self.sent_lens[i], max_seq_len) for i in sent_indices)
        t_max = max(1, t_max)

        valid_mask = torch.zeros((b_sz, t_max), dtype=torch.bool, device=self.device)
        masked_pos = torch.zeros((b_sz, t_max), dtype=torch.bool, device=self.device)
        act_pos: list[int] = []
        act_w: list[float] = []
        ctx_rids: list[int] = []
        tgt_b: list[int] = []
        tgt_t: list[int] = []
        tgt_is_al: list[bool] = []
        cand_grp: list[int] = []
        cand_rid: list[int] = []
        cand_qa: list[float] = []

        for bi, si in enumerate(sent_indices):
            ts = self.sent_tok_offsets[si]
            te = min(self.sent_tok_offsets[si + 1], ts + t_max)
            slen = te - ts
            valid_mask[bi, :slen] = True
            for ti in range(slen):
                tid = ts + ti
                is_m = False
                if self.tok_is_tgt[tid]:
                    if masked_override is not None:
                        is_m = bool(masked_override.get((si, ti), False))
                    else:
                        is_m = py_rng.random() < mask_prob
                rs = self.tok_rd_offsets[tid]
                re_ = self.tok_rd_offsets[tid + 1]
                q0 = self.tok_q0[tid]
                if is_m:
                    masked_pos[bi, ti] = True
                    gid = len(tgt_b)
                    tgt_b.append(bi)
                    tgt_t.append(ti)
                    tgt_is_al.append(False)
                    for offset, rid in enumerate(range(rs, re_)):
                        cand_grp.append(gid)
                        cand_rid.append(rid)
                        cand_qa.append(float(q0[offset]))
                else:
                    flat = bi * t_max + ti
                    for offset, rid in enumerate(range(rs, re_)):
                        act_pos.append(flat)
                        act_w.append(float(q0[offset]))
                        ctx_rids.append(rid)

        if not tgt_b:
            return None

        ctx_idx = torch.tensor(ctx_rids, dtype=torch.long, device=self.device)
        ctx_rd = {k: v[ctx_idx] for k, v in self.rd.items()}
        return {
            "B": b_sz,
            "T": t_max,
            "valid_mask": valid_mask,
            "masked_pos": masked_pos,
            "act_pos": torch.tensor(act_pos, dtype=torch.long, device=self.device),
            "act_w": torch.tensor(act_w, dtype=torch.float32, device=self.device),
            "ctx_rd": ctx_rd,
            "tgt_b": torch.tensor(tgt_b, dtype=torch.long, device=self.device),
            "tgt_t": torch.tensor(tgt_t, dtype=torch.long, device=self.device),
            "tgt_is_al": torch.tensor(tgt_is_al, dtype=torch.bool, device=self.device),
            "cand_grp": torch.tensor(cand_grp, dtype=torch.long, device=self.device),
            "cand_rid": torch.tensor(cand_rid, dtype=torch.long, device=self.device),
            "cand_qa": torch.tensor(cand_qa, dtype=torch.float32, device=self.device),
            "n_tgt": len(tgt_b),
        }


def _forward_cand_lps(
    net: TargetMorphEnhancer | nn.Module,
    data: TargetSentenceDataset,
    batch: Mapping[str, Any],
) -> torch.Tensor:
    x = net.build_weighted_inputs(
        batch["B"],
        batch["T"],
        batch["act_pos"],
        batch["act_w"],
        batch["ctx_rd"],
        batch["masked_pos"],
    )
    # Route through __call__/forward so torch.compile OptimizedModule actually fires.
    h_all = net(x, valid_mask=batch["valid_mask"])
    h_tgt = h_all[batch["tgt_b"], batch["tgt_t"]]
    cr = batch["cand_rid"]
    return net.score_reading_factors(
        h_tgt,
        batch["cand_grp"],
        data.rd["pos_id"][cr].long(),
        data.rd["root_id"][cr].long(),
        data.rd["excl_vals"][cr].long(),
        data.rd["rep_bits"][cr],
    )


@torch.no_grad()
def eval_verse_split(
    net: TargetMorphEnhancer,
    data: TargetSentenceDataset,
    *,
    batch_size: int = 64,
    n_passes: int = 4,
    max_seq_len: int = 128,
) -> dict[str, Any]:
    """Evaluate marginal NLL over all target word tokens in ``n_passes`` deterministic masks."""
    net.eval()
    sum_nll = 0.0
    n_tok = 0
    for p in range(n_passes):
        mask_ov: dict[tuple[int, int], bool] = {}
        active_sents: list[int] = []
        for si in range(data.n_sents):
            ts = data.sent_tok_offsets[si]
            te = min(data.sent_tok_offsets[si + 1], ts + max_seq_len)
            has_any = False
            for ti in range(te - ts):
                if data.tok_is_tgt[ts + ti] and (ti % n_passes == p):
                    mask_ov[(si, ti)] = True
                    has_any = True
            if has_any:
                active_sents.append(si)
        for a in range(0, len(active_sents), batch_size):
            chunk = active_sents[a : a + batch_size]
            batch = data.make_batch(chunk, masked_override=mask_ov, max_seq_len=max_seq_len)
            if batch is None:
                continue
            lp = _forward_cand_lps(net, data, batch)
            cg = batch["cand_grp"]
            n_tgt = int(batch["n_tgt"])
            neg_inf = torch.full((n_tgt,), float("-inf"), dtype=torch.float32, device=lp.device)
            g_max = neg_inf.scatter_reduce(0, cg, lp.float(), reduce="amax", include_self=True)
            g_sum = torch.zeros((n_tgt,), dtype=torch.float32, device=lp.device)
            g_sum.index_add_(0, cg, torch.exp(lp.float() - g_max[cg]))
            lse = g_max + torch.log(g_sum.clamp(min=1e-30))
            sum_nll += float((-lse).sum().item())
            n_tok += n_tgt
    return {
        "marg_nll": round(sum_nll / n_tok, 4) if n_tok > 0 else 0.0,
        "n_toks": n_tok,
    }


@torch.no_grad()
def eval_unseen_root_nll(
    net: TargetMorphEnhancer,
    data: TargetSentenceDataset,
    unseen_root_ids: set[int],
    *,
    batch_size: int = 64,
    n_passes: int = 4,
    max_seq_len: int = 128,
) -> dict[str, Any]:
    """Compute mean ``-log P(gold_root | h, gold_pos)`` over masked unseen-root tokens."""
    if not unseen_root_ids:
        return {"unseen_root_nll": None, "n_unseen_toks": 0}
    net.eval()
    dev = data.device
    unseen_lut = torch.zeros((data.vocab.n_roots,), dtype=torch.bool, device=dev)
    for rid in unseen_root_ids:
        if 0 <= rid < data.vocab.n_roots and rid not in (ID_PAD, ID_UNK):
            unseen_lut[rid] = True
    if not unseen_lut.any():
        return {"unseen_root_nll": None, "n_unseen_toks": 0}

    sum_nll = 0.0
    n_tok = 0
    ranks_all: list[int] = []
    for p in range(n_passes):
        mask_ov: dict[tuple[int, int], bool] = {}
        active_sents: list[int] = []
        for si in range(data.n_sents):
            ts = data.sent_tok_offsets[si]
            te = min(data.sent_tok_offsets[si + 1], ts + max_seq_len)
            has_any = False
            for ti in range(te - ts):
                if data.tok_is_tgt[ts + ti] and (ti % n_passes == p):
                    mask_ov[(si, ti)] = True
                    has_any = True
            if has_any:
                active_sents.append(si)
        for a in range(0, len(active_sents), batch_size):
            chunk = active_sents[a : a + batch_size]
            batch = data.make_batch(chunk, masked_override=mask_ov, max_seq_len=max_seq_len)
            if batch is None:
                continue
            cg = batch["cand_grp"].cpu().tolist()
            cr = batch["cand_rid"]
            n_tgt = int(batch["n_tgt"])
            first_idx = [-1] * n_tgt
            for ci, g in enumerate(cg):
                if first_idx[g] < 0:
                    first_idx[g] = ci
            r0_idx = torch.tensor(first_idx, dtype=torch.long, device=dev)
            r0_rid = cr[r0_idx]
            r0_root = data.rd["root_id"][r0_rid].long()
            r0_pos = data.rd["pos_id"][r0_rid].long()
            is_unseen = unseen_lut[r0_root]
            if not is_unseen.any():
                continue

            x = net.build_weighted_inputs(
                batch["B"],
                batch["T"],
                batch["act_pos"],
                batch["act_w"],
                batch["ctx_rd"],
                batch["masked_pos"],
            )
            h_all = net.encode(x, valid_mask=batch["valid_mask"])
            h_tgt = h_all[batch["tgt_b"], batch["tgt_t"]][is_unseen]
            u_pos = r0_pos[is_unseen]
            u_root = r0_root[is_unseen]
            _, lp_root, _, _ = net.factor_log_probs(h_tgt, cond_pos_id=u_pos)
            ar = torch.arange(h_tgt.size(0), device=dev)
            gold_lp = lp_root[ar, u_root].float()
            sum_nll += float((-gold_lp).sum().item())
            n_tok += int(h_tgt.size(0))
            higher = (lp_root.float() > gold_lp.unsqueeze(-1)).sum(dim=-1) + 1
            ranks_all.extend(higher.detach().cpu().tolist())

    med_rank = round(float(np.median(ranks_all)), 1) if ranks_all else None
    return {
        "unseen_root_nll": round(sum_nll / n_tok, 4) if n_tok > 0 else None,
        "n_unseen_toks": n_tok,
        "median_rank_all": med_rank,
    }


def _append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(row), sort_keys=False) + "\n")


def run_finetune(
    *,
    lang: str,
    data_bundle: Mapping[str, Any] | str | Path,
    arm: str = "pretrained",
    seed: int = 42,
    pretrained_ckpt: str | Path | None = None,
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 1e-3,
    backbone_lr: float | None = None,
    weight_decay: float = 0.01,
    freeze_unseen: bool = False,
    root_anchor_lambda: float = 0.0,
    root_anchor_tau: float = 5.0,
    morph_anchor_weight: float = 0.0,
    lp_ft_warmup_epochs: int = 0,
    leipzig_seed: bool = False,
    leipzig_overlay: bool = False,
    ufeat_counts: Sequence[int] | np.ndarray | torch.Tensor | None = None,
    min_ufeat_count: int = 100,
    affix_compose: str | None = None,
    gloss_lookup: GlossVectorLookup | Mapping[str, np.ndarray] | None = None,
    root_glosses: Mapping[str, Any] | None = None,
    overwrite_gloss_seeds: bool = False,
    wrap_bos_eos: bool = True,
    eval_every: int = 5,
    export_pgmlm1_path: str | Path | None = None,
    grammar_hash_str: str | None = None,
    vocab_hash_str: str | None = None,
    out_jsonl: str | Path | None = None,
    compile_model: bool = False,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Fine-tune a target-language enhancer from scratch, semantic init, or collapsed base."""
    from ..models.universal_enhancer import (
        UniversalEnhancerConfig,
        UniversalMorphEnhancer,
        collapse_to_target_enhancer,
    )

    if arm not in ("scratch", "sem_init_only", "pretrained"):
        raise ValueError(
            f"invalid arm {arm!r}; expected 'scratch', 'sem_init_only', or 'pretrained'"
        )
    if arm in ("sem_init_only", "pretrained") and pretrained_ckpt is None:
        raise ValueError(f"pretrained_ckpt is required for arm={arm!r}")
    if backbone_lr is not None and float(backbone_lr) <= 0.0:
        raise ValueError(f"backbone_lr must be positive, got {backbone_lr}")
    if not math.isfinite(root_anchor_lambda) or root_anchor_lambda < 0.0:
        raise ValueError(f"root_anchor_lambda must be finite and >= 0, got {root_anchor_lambda}")
    if not math.isfinite(root_anchor_tau) or root_anchor_tau <= 0.0:
        raise ValueError(f"root_anchor_tau must be finite and > 0, got {root_anchor_tau}")
    if not math.isfinite(morph_anchor_weight) or morph_anchor_weight < 0.0:
        raise ValueError(f"morph_anchor_weight must be finite and >= 0, got {morph_anchor_weight}")
    if lp_ft_warmup_epochs < 0:
        raise ValueError(f"lp_ft_warmup_epochs must be >= 0, got {lp_ft_warmup_epochs}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    enable_fast_cuda()
    device = torch.device(device_str) if device_str else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    is_cuda = device.type == "cuda"

    umodel: UniversalMorphEnhancer | None = None
    umodel_ckpt: dict[str, Any] = {}
    if arm in ("sem_init_only", "pretrained"):
        assert pretrained_ckpt is not None
        umodel_ckpt = torch.load(str(pretrained_ckpt), map_location="cpu", weights_only=False)
        if "cfg" not in umodel_ckpt or "model_state" not in umodel_ckpt:
            raise ValueError(f"invalid universal checkpoint {pretrained_ckpt}")
        ucfg = UniversalEnhancerConfig(**umodel_ckpt["cfg"])
        umodel = UniversalMorphEnhancer(ucfg).to(device)
        umodel.load_state_dict(umodel_ckpt["model_state"], strict=True)
        max_seq_len = umodel.cfg.max_seq_len
    else:
        max_seq_len = 128

    eff_ufeat_counts: Sequence[int] | np.ndarray | torch.Tensor | None = ufeat_counts
    if eff_ufeat_counts is None and umodel_ckpt.get("ufeat_counts") is not None:
        eff_ufeat_counts = umodel_ckpt["ufeat_counts"]

    bundle = (
        torch.load(str(data_bundle), map_location="cpu", weights_only=False)
        if isinstance(data_bundle, (str, Path))
        else data_bundle
    )
    train_sents = list(bundle["train"])
    select_sents = list(bundle["select"])
    test_sents = list(bundle.get("test", []))
    vocab: MorphVocab = bundle["vocab"]
    uv2_inv: PanGlossUV2Inventory | Mapping[str, Any] | None = bundle.get("uv2_inventory")
    leipzig_report: dict[str, Any] | None = None
    if uv2_inv is None and bundle.get("inventory") is not None:
        raw_inv = bundle["inventory"]
        if leipzig_seed:
            uv2_inv, rep_obj = map_pangloss_to_uv2_leipzig(
                raw_inv, lang=lang, lang_overlay=leipzig_overlay
            )
            leipzig_report = rep_obj.to_dict()
        else:
            uv2_inv = map_pangloss_to_uv2(raw_inv, lang=lang)
    target_labse_vecs = bundle.get("target_labse_vecs")
    eff_root_glosses = root_glosses if root_glosses is not None else bundle.get("root_glosses")
    eff_gloss_lookup = gloss_lookup if gloss_lookup is not None else bundle.get("gloss_lookup")
    gloss_seed_stats: dict[str, int] | None = None
    if (
        arm in ("sem_init_only", "pretrained")
        and eff_root_glosses is not None
        and eff_gloss_lookup is not None
    ):
        orig_is_tensor = isinstance(target_labse_vecs, torch.Tensor)
        base_np = (
            target_labse_vecs.detach().cpu().to(torch.float32).numpy()
            if orig_is_tensor
            else (
                np.asarray(target_labse_vecs, dtype=np.float32)
                if target_labse_vecs is not None
                else None
            )
        )
        seeded_np, gloss_seed_stats = seed_root_embeddings_from_glosses(
            vocab,
            eff_root_glosses,
            eff_gloss_lookup,
            base_vecs=base_np,
            overwrite_existing=overwrite_gloss_seeds,
        )
        if seeded_np is not None:
            target_labse_vecs = (
                torch.from_numpy(seeded_np).to(
                    device=target_labse_vecs.device, dtype=target_labse_vecs.dtype
                )
                if orig_is_tensor
                else torch.from_numpy(seeded_np)
            )
    unseen_root_ids: set[int] = {
        int(x) for x in (bundle.get("unseen_root_ids") or ())
    }

    train_data = TargetSentenceDataset(
        train_sents, vocab, device=device, wrap_bos_eos=wrap_bos_eos
    )
    select_data = TargetSentenceDataset(
        select_sents, vocab, device=device, wrap_bos_eos=wrap_bos_eos
    )
    test_data = (
        TargetSentenceDataset(test_sents, vocab, device=device, wrap_bos_eos=wrap_bos_eos)
        if test_sents
        else None
    )

    if not unseen_root_ids:
        seen_train_roots = set(train_data.rd["root_id"].detach().cpu().tolist())
        eval_roots = set(select_data.rd["root_id"].detach().cpu().tolist())
        unseen_root_ids = {
            r for r in eval_roots if r not in seen_train_roots and r not in (ID_PAD, ID_UNK)
        }

    if arm == "scratch":
        cfg = EnhancerConfig(max_seq_len=max_seq_len)
        torch.manual_seed(seed)
        net = TargetMorphEnhancer(cfg, vocab).to(device)
    else:
        assert umodel is not None
        if target_labse_vecs is None:
            raise ValueError(f"target_labse_vecs required for arm={arm!r}")
        if uv2_inv is None:
            if arm == "pretrained":
                raise ValueError("uv2_inventory is required for arm='pretrained'")
            uv2_inv = {"pos_map": {}, "morph_map": {}, "slot_map": {}}
        net = collapse_to_target_enhancer(
            umodel,
            vocab,
            target_labse_vecs,
            uv2_inv,
            sem_init_only=(arm == "sem_init_only"),
            max_seq_len=max_seq_len,
            seed=seed,
            ufeat_counts=eff_ufeat_counts,
            min_ufeat_count=min_ufeat_count,
            leipzig_seed=leipzig_seed,
            affix_compose=affix_compose,
        ).to(device)

    train_root_counts, train_morph_counts = compute_target_train_counts(
        train_data.rd["root_id"], train_data.rd["aff_morph"], vocab
    )
    unseen_root_mask_d = (train_root_counts == 0).to(device)
    non_special_unseen_mask_d = unseen_root_mask_d & build_non_special_root_mask(
        vocab, device=device
    )
    seen_root_mask_d = (train_root_counts > 0).to(device) & build_non_special_root_mask(
        vocab, device=device
    )
    unseen_morph_mask_d = (train_morph_counts == 0).to(device)
    frozen_counts = count_frozen_unseen_rows(train_root_counts, train_morph_counts, vocab)

    init_E_root_d = (
        net.E_root.weight.detach().clone()
        if (freeze_unseen or root_anchor_lambda > 0.0)
        else None
    )
    init_root_bias_d = net.root_bias.detach().clone() if freeze_unseen else None
    init_E_morph_d = (
        net.E_morph.weight.detach().clone()
        if (freeze_unseen or morph_anchor_weight > 0.0)
        else None
    )
    root_anchor_w_d = (
        build_root_anchor_weights(
            train_root_counts,
            anchor_lambda=root_anchor_lambda,
            anchor_tau=root_anchor_tau,
        ).to(device)
        if root_anchor_lambda > 0.0
        else None
    )
    morph_anchor_w_d: torch.Tensor | None = None
    if morph_anchor_weight > 0.0:
        if arm != "pretrained" or uv2_inv is None:
            logger.warning(
                "morph_anchor_weight=%s ignored for arm=%r without uv2_inventory "
                "(ADR 0003 anchors only feature-seeded pretrained affixes)",
                morph_anchor_weight,
                arm,
            )
        else:
            from ..models.universal_enhancer import target_vocab_to_uv2_tables

            tables = target_vocab_to_uv2_tables(vocab, uv2_inv)
            active_ufeat_flags: list[bool] | None = None
            if eff_ufeat_counts is not None and umodel is not None:
                raw_c = (
                    eff_ufeat_counts.detach().cpu().numpy()
                    if isinstance(eff_ufeat_counts, torch.Tensor)
                    else eff_ufeat_counts
                )
                c_np = np.asarray(raw_c, dtype=np.int64).reshape(-1)
                if c_np.size == umodel.cfg.n_ufeat:
                    active_ufeat_flags = [bool(x >= int(min_ufeat_count)) for x in c_np.tolist()]
            unk_mid = vocab.morph_to_id.get(SPECIAL_TOKS[ID_UNK], -1)
            seeded_mask_d = torch.zeros((vocab.n_morphs,), dtype=torch.bool, device=device)
            for mid, feat_ids in enumerate(tables["morph_to_feats"]):
                if mid == 0 or mid == unk_mid:
                    continue
                eff_feats = (
                    [f for f in feat_ids if active_ufeat_flags[f]]
                    if active_ufeat_flags is not None
                    else feat_ids
                )
                if eff_feats:
                    seeded_mask_d[mid] = True
            morph_anchor_w_d = build_morph_anchor_weights(
                train_morph_counts,
                anchor_weight=morph_anchor_weight,
                feature_seeded_mask=seeded_mask_d,
            ).to(device)

    train_net = maybe_compile(net, enabled=compile_model, mode="default", dynamic=True)
    param_groups = build_finetune_param_groups(
        net, lr=lr, backbone_lr=backbone_lr, weight_decay=weight_decay
    )
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8, fused=is_cuda)

    steps_per_ep = max(1, math.ceil(max(1, train_data.n_sents) / max(1, batch_size)))
    total_steps = max(1, steps_per_ep * max(1, epochs))
    warmup_steps = max(1, int(0.06 * total_steps))
    scheduler = WSDScheduler(
        optimizer,
        warmup_steps=warmup_steps,
        min_lr_ratio=0.08,
        decay_style="cosine",
        decay_start_step=warmup_steps,
        decay_steps=max(1, total_steps - warmup_steps),
    )

    py_rng = random.Random(seed)
    best_score = float("inf")
    best_ep = 0
    best_sel: dict[str, Any] = {}
    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    curve: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    backbone_params_for_lpft: list[nn.Parameter] = [
        p for name, p in net.named_parameters() if _is_backbone_param(name)
    ]
    backbone_frozen = False

    for ep in range(1, epochs + 1):
        should_freeze_backbone = ep <= lp_ft_warmup_epochs
        if should_freeze_backbone != backbone_frozen:
            for p in backbone_params_for_lpft:
                p.requires_grad = not should_freeze_backbone
            backbone_frozen = should_freeze_backbone
        net.train()
        epoch_batches = length_bucketed_batches(train_data.sent_lens, batch_size, rng=py_rng)
        ep_loss_t = torch.zeros((), dtype=torch.float32, device=device)
        ep_batches = 0

        for idx_chunk in epoch_batches:
            batch = train_data.make_batch(idx_chunk, rng=py_rng, max_seq_len=max_seq_len)
            if batch is None:
                continue
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            lp = _forward_cand_lps(train_net, train_data, batch)
            loss = branchless_pareto_loss(
                lp,
                batch["cand_grp"],
                batch["cand_qa"],
                batch["tgt_is_al"],
                batch["n_tgt"],
                kl_weight=1.0,
                margin_weight=0.5,
                margin=1.0,
            )
            if root_anchor_w_d is not None and init_E_root_d is not None:
                diff = net.E_root.weight - init_E_root_d
                loss = loss + (root_anchor_w_d.unsqueeze(-1) * diff.float().pow(2)).sum()
            if morph_anchor_w_d is not None and init_E_morph_d is not None:
                mdiff = net.E_morph.weight - init_E_morph_d
                loss = loss + (morph_anchor_w_d.unsqueeze(-1) * mdiff.float().pow(2)).sum()
            loss.backward()

            if freeze_unseen:
                if net.E_root.weight.grad is not None and unseen_root_mask_d.any():
                    net.E_root.weight.grad[unseen_root_mask_d] = 0
                if net.root_bias.grad is not None and unseen_root_mask_d.any():
                    net.root_bias.grad[unseen_root_mask_d] = 0
                if net.E_morph.weight.grad is not None and unseen_morph_mask_d.any():
                    net.E_morph.weight.grad[unseen_morph_mask_d] = 0

            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()

            if freeze_unseen:
                with torch.no_grad():
                    if init_E_root_d is not None and unseen_root_mask_d.any():
                        net.E_root.weight[unseen_root_mask_d] = init_E_root_d[unseen_root_mask_d]
                    if init_root_bias_d is not None and unseen_root_mask_d.any():
                        net.root_bias[unseen_root_mask_d] = init_root_bias_d[unseen_root_mask_d]
                    if init_E_morph_d is not None and unseen_morph_mask_d.any():
                        net.E_morph.weight[unseen_morph_mask_d] = init_E_morph_d[
                            unseen_morph_mask_d
                        ]

            ep_loss_t = ep_loss_t + loss.detach()
            ep_batches += 1

        ep_loss = (float(ep_loss_t.item()) / float(ep_batches)) if ep_batches > 0 else 0.0
        if ep == 1 or ep == epochs or (eval_every > 0 and ep % eval_every == 0):
            saved_unseen_bias = None
            if freeze_unseen and non_special_unseen_mask_d.any():
                saved_unseen_bias = net.root_bias[non_special_unseen_mask_d].detach().clone()
                calibrate_unseen_root_bias(net, non_special_unseen_mask_d, seen_root_mask_d)
            sel = eval_verse_split(
                net, select_data, batch_size=batch_size, n_passes=4, max_seq_len=max_seq_len
            )
            if saved_unseen_bias is not None:
                with torch.no_grad():
                    net.root_bias[non_special_unseen_mask_d] = saved_unseen_bias
            score = sel["marg_nll"]
            if score < best_score:
                best_score = score
                best_ep = ep
                best_sel = sel
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            curve.append({"ep": ep, "tr_loss": round(ep_loss, 4), "sel_marg_nll": score})

    wall_s = round(time.perf_counter() - t_start, 3)
    net.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
    calibrated_unseen_bias: float | None = None
    if freeze_unseen:
        calibrated_unseen_bias = calibrate_unseen_root_bias(
            net, non_special_unseen_mask_d, seen_root_mask_d
        )
    net.eval()

    unseen_res = eval_unseen_root_nll(
        net, select_data, unseen_root_ids, batch_size=batch_size, max_seq_len=max_seq_len
    )
    test_res: dict[str, Any] = {}
    if test_data is not None:
        test_res = eval_verse_split(
            net, test_data, batch_size=batch_size, n_passes=4, max_seq_len=max_seq_len
        )

    active_count: int | None = None
    if eff_ufeat_counts is not None:
        expected_n_ufeat = umodel.cfg.n_ufeat if umodel is not None else UFEAT_V2_DIM
        raw_counts = (
            eff_ufeat_counts.detach().cpu().numpy()
            if isinstance(eff_ufeat_counts, torch.Tensor)
            else eff_ufeat_counts
        )
        counts_arr = np.asarray(raw_counts, dtype=np.int64)
        if counts_arr.ndim != 1 or counts_arr.size != expected_n_ufeat:
            raise ValueError(
                f"ufeat_counts must be 1D with length {expected_n_ufeat}, "
                f"got shape {counts_arr.shape}"
            )
        active_count = int(np.sum(counts_arr >= int(min_ufeat_count)))

    res: dict[str, Any] = {
        "lang": lang,
        "arm": arm,
        "seed": seed,
        "n_train": len(train_sents),
        "epochs": epochs,
        "best_ep": best_ep,
        "lr": lr,
        "backbone_lr": lr if backbone_lr is None else backbone_lr,
        "freeze_unseen": freeze_unseen,
        "root_anchor_lambda": root_anchor_lambda,
        "root_anchor_tau": root_anchor_tau,
        "morph_anchor_weight": float(morph_anchor_weight),
        "n_morphs_anchored": (
            int((morph_anchor_w_d > 0).sum().item()) if morph_anchor_w_d is not None else 0
        ),
        "lp_ft_warmup_epochs": int(lp_ft_warmup_epochs),
        "wrap_bos_eos": bool(wrap_bos_eos),
        "leipzig_seed": leipzig_seed,
        "leipzig_overlay": leipzig_overlay if leipzig_seed else None,
        "leipzig_bridge_version": LEIPZIG_BRIDGE_VERSION if leipzig_seed else None,
        "affix_compose": (
            affix_compose if affix_compose is not None else ("inv_sqrt" if leipzig_seed else "sum")
        ),
        "min_ufeat_count": min_ufeat_count if eff_ufeat_counts is not None else None,
        "n_active_ufeat": active_count,
        "gloss_seed_stats": gloss_seed_stats,
        "calibrated_unseen_bias": (
            round(calibrated_unseen_bias, 6) if calibrated_unseen_bias is not None else None
        ),
        "params": net.count_params(),
        "n_roots": vocab.n_roots,
        "n_pos": vocab.n_pos,
        "n_unseen_roots_frozen": frozen_counts["n_unseen_roots_frozen"] if freeze_unseen else 0,
        "n_unseen_morphs_frozen": frozen_counts["n_unseen_morphs_frozen"] if freeze_unseen else 0,
        "select_marg_nll": best_sel.get("marg_nll"),
        "test_mono_marg_nll": test_res.get("marg_nll"),
        "unseen_root_nll": unseen_res["unseen_root_nll"],
        "n_unseen_toks": unseen_res["n_unseen_toks"],
        "unseen_median_rank": unseen_res.get("median_rank_all"),
        "leipzig_report": leipzig_report,
        "pretrained_ckpt": str(pretrained_ckpt) if pretrained_ckpt is not None else None,
        "wall_s": wall_s,
        "curve": curve,
    }

    if export_pgmlm1_path is not None:
        g_hash = resolve_grammar_hash(grammar_hash_str) if grammar_hash_str else ZERO_HASH
        v_hash = resolve_vocab_hash(vocab_hash_str) if vocab_hash_str else ZERO_HASH
        cfg_d = vars(net.cfg)
        tensors = extract_pgmlm1_tensors(net.state_dict(), cfg_d)
        norm_eps = umodel.cfg.norm_eps if umodel is not None else 1e-6
        pconf = build_pgmlm1_config(cfg_d, tensors, vocab, norm_eps=norm_eps)
        blob = serialize_pgmlm1(pconf, tensors, dtype="i8", grammar_hash=g_hash, vocab_hash=v_hash)
        out_p = Path(export_pgmlm1_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(blob)
        validate_pgmlm1(blob, expected_grammar_hash=g_hash, expected_vocab_hash=v_hash)
        res["pgmlm1_path"] = str(out_p)
        res["pgmlm1_bytes"] = len(blob)
        res["pgmlm1_valid"] = True

    if out_jsonl is not None:
        _append_jsonl(Path(out_jsonl), res)

    return res
