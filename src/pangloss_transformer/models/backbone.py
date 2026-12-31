"""Compact masked-morpheme transformer backbone and target-language model.

Implements the monolingual 4-layer, 192-dimension bidirectional transformer with
rotary position embeddings (RoPE), RMSNorm, SwiGLU feed-forward layers, tied root
output embeddings, and a factored conditional reading head matching the ``PGMLM1``
v1 binary wire format.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .vocab import (
    ID_PAD,
    MAX_AFFIX_DEFAULT,
    MorphVocab,
    build_excl_pack_buffers,
    fused_excl_log_softmax,
)

DEFAULT_NORM_EPS = 1e-6


@dataclass(frozen=True)
class EnhancerConfig:
    """Configuration for ``TargetMorphEnhancer`` (``PGMLM1`` v1 compatible)."""

    d_model: int = 192
    n_layers: int = 4
    n_heads: int = 6
    d_ff: int = 512
    dropout: float = 0.1
    max_seq_len: int = 128
    max_affix: int = MAX_AFFIX_DEFAULT
    rope_base: float = 10000.0
    norm_eps: float = DEFAULT_NORM_EPS
    tie_root_out: bool = True
    factored_cond: bool = True
    qk_norm: bool = False
    qwen_gate: str = "none"
    diff_v2: str = "none"

    def __post_init__(self) -> None:
        if self.d_model <= 0 or self.n_heads <= 0 or self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} must be positive and divisible by n_heads={self.n_heads}"
            )
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError(f"head_dim={self.d_model // self.n_heads} must be even for RoPE")
        if self.n_layers <= 0:
            raise ValueError(f"n_layers={self.n_layers} must be positive")
        if self.d_ff <= 0:
            raise ValueError(f"d_ff={self.d_ff} must be positive")
        if self.norm_eps <= 0.0:
            raise ValueError(f"norm_eps={self.norm_eps} must be positive")
        if self.qwen_gate not in ("none", "headwise"):
            raise ValueError(
                f"qwen_gate={self.qwen_gate!r} not supported (expected 'none' or 'headwise')"
            )
        if self.diff_v2 != "none":
            raise ValueError(
                f"diff_v2={self.diff_v2!r} not supported in standard enhancer backbone"
            )
        if not self.factored_cond:
            raise ValueError("PGMLM1 v1 requires factored_cond=True")


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = DEFAULT_NORM_EPS) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


class RotaryEmbedding(nn.Module):
    """Rotary position embeddings (RoPE) for multi-head bidirectional self-attention."""

    def __init__(self, head_dim: int, max_seq_len: int = 128, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos", torch.cos(freqs), persistent=False)
        self.register_buffer("sin", torch.sin(freqs), persistent=False)

    def apply(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = q.size(2)
        cos = self.cos[:seq_len].to(q.dtype).unsqueeze(0).unsqueeze(0)
        sin = self.sin[:seq_len].to(q.dtype).unsqueeze(0).unsqueeze(0)

        def _rot(x: torch.Tensor) -> torch.Tensor:
            x1 = x[..., ::2]
            x2 = x[..., 1::2]
            return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)

        return _rot(q), _rot(k)


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward network matching ``PGMLM1`` v1 ``w1/w2/w3`` layout."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        del valid_mask
        return self.drop(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class EnhancerSelfAttention(nn.Module):
    """Bidirectional multi-head self-attention with RoPE and optional QK-norm/gating."""

    def __init__(self, cfg: EnhancerConfig) -> None:
        super().__init__()
        d_model, n_heads = cfg.d_model, cfg.n_heads
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qk_norm = cfg.qk_norm
        self.gate_headwise = cfg.qwen_gate == "headwise"
        self.attn_drop = cfg.dropout
        self.resid_drop = nn.Dropout(cfg.dropout)

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps) if self.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps) if self.qk_norm else None
        self.gate_proj = (
            nn.Linear(d_model, n_heads, bias=False) if self.gate_headwise else None
        )

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_sz, seq_len, d_model = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(batch_sz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_sz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_sz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        if self.qk_norm and self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q, k = rope.apply(q, k)

        attn_mask = valid_mask[:, None, None, :] if valid_mask is not None else None
        dp = self.attn_drop if self.training else 0.0
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=dp, is_causal=False
        )
        if self.gate_proj is not None:
            gate = torch.sigmoid(self.gate_proj(x)).transpose(1, 2).unsqueeze(-1)
            y = y * gate
        y = y.transpose(1, 2).contiguous().view(batch_sz, seq_len, d_model)
        return self.resid_drop(self.out(y))


class EnhancerBlock(nn.Module):
    """Pre-norm Transformer block shared between universal and target-language models."""

    def __init__(self, cfg: EnhancerConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.self_attn = EnhancerSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ffn = SwiGLUFFN(cfg.d_model, cfg.d_ff, dropout=cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.norm1(x), rope, valid_mask)
        x = x + self.ffn(self.norm2(x), valid_mask=valid_mask)
        return x


class TargetMorphEnhancer(nn.Module):
    """Monolingual target-language compact masked-morpheme transformer.

    Uses expected/weighted reading mixtures at unmasked context positions, a learned
    ``E_mask`` vector at masked positions, ``1 / sqrt(max(1, n_aff))`` affix scaling
    before ``emb_norm``, and a factored conditional generative head for exact
    ``PGMLM1`` v1 export.
    """

    def __init__(self, cfg: EnhancerConfig, vocab: MorphVocab) -> None:
        super().__init__()
        self.cfg = cfg
        self.excl_slices = vocab.excl_slices
        self.n_excl = vocab.n_excl
        self.n_rep = vocab.n_rep
        self.n_roots = vocab.n_roots
        self.n_pos = vocab.n_pos

        d_model = cfg.d_model
        self.E_root = nn.Embedding(vocab.n_roots, d_model, padding_idx=ID_PAD)
        self.E_pos = nn.Embedding(vocab.n_pos, d_model, padding_idx=ID_PAD)
        self.E_root_pos = nn.Embedding(vocab.n_pos, d_model, padding_idx=ID_PAD)
        self.E_morph = nn.Embedding(vocab.n_morphs, d_model, padding_idx=0)
        self.E_slot = nn.Embedding(vocab.n_slots, d_model, padding_idx=0)
        self.E_ord = nn.Embedding(17, d_model, padding_idx=0)
        self.E_mask = nn.Parameter(torch.zeros(d_model))
        self.emb_norm = RMSNorm(d_model, eps=cfg.norm_eps)
        self.emb_drop = nn.Dropout(cfg.dropout)

        self.rope = RotaryEmbedding(
            d_model // cfg.n_heads,
            max_seq_len=cfg.max_seq_len,
            base=cfg.rope_base,
        )
        self.blocks = nn.ModuleList([EnhancerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(d_model, eps=cfg.norm_eps)

        # Factored conditional generative head
        self.pos_head = nn.Linear(d_model, vocab.n_pos)
        self.root_proj = nn.Linear(d_model, d_model, bias=False)
        self.root_bias = nn.Parameter(torch.zeros(vocab.n_roots))
        self.root_out = (
            None if cfg.tie_root_out else nn.Parameter(torch.empty(vocab.n_roots, d_model))
        )
        self.excl_head = (
            nn.Linear(d_model, vocab.n_excl_logits) if vocab.n_excl_logits > 0 else None
        )
        self.rep_head = nn.Linear(d_model, vocab.n_rep) if vocab.n_rep > 0 else None

        self.cond_pos = nn.Sequential(
            nn.Linear(d_model, d_model, bias=False),
            nn.SiLU(),
            nn.Linear(d_model, d_model, bias=False),
        )
        self.cond_pr = nn.Sequential(
            nn.Linear(2 * d_model, d_model, bias=False),
            nn.SiLU(),
            nn.Linear(d_model, d_model, bias=False),
        )

        if vocab.n_excl_logits > 0:
            slot_offsets = torch.tensor([a for a, _ in vocab.excl_slices], dtype=torch.long)
            p_src, p_mask, g_idx = build_excl_pack_buffers(vocab.excl_slices)
        else:
            slot_offsets = torch.zeros(0, dtype=torch.long)
            p_src, p_mask, g_idx = build_excl_pack_buffers(())
        self.register_buffer("excl_offsets", slot_offsets, persistent=False)
        self.register_buffer("excl_pad_src_idx", p_src, persistent=False)
        self.register_buffer("excl_pad_mask", p_mask, persistent=False)
        self.register_buffer("excl_gather_idx", g_idx, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.padding_idx is not None:
                    with torch.no_grad():
                        m.weight[m.padding_idx].zero_()
        nn.init.normal_(self.E_mask, mean=0.0, std=std)
        if self.root_out is not None:
            nn.init.normal_(self.root_out, mean=0.0, std=std)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def embed_readings(
        self,
        root_id: torch.Tensor,
        pos_id: torch.Tensor,
        root_pos_id: torch.Tensor,
        aff_morph: torch.Tensor,
        aff_slot: torch.Tensor,
        aff_ord: torch.Tensor,
    ) -> torch.Tensor:
        """Compute additive reading embeddings with ``1 / sqrt(max(1, n_aff))`` scaling."""
        e = self.E_root(root_id) + self.E_pos(pos_id) + self.E_root_pos(root_pos_id)
        aff_mask = (aff_morph != 0).unsqueeze(-1).to(e.dtype)
        aff_e = (self.E_morph(aff_morph) + self.E_slot(aff_slot) + self.E_ord(aff_ord)) * aff_mask
        aff_sum = aff_e.sum(dim=-2)
        aff_cnt = aff_mask.sum(dim=-2).clamp(min=1.0).sqrt()
        return self.emb_norm(e + aff_sum / aff_cnt)

    def build_weighted_inputs(
        self,
        batch_size: int,
        seq_len: int,
        tok_pos: torch.Tensor,
        tok_weights: torch.Tensor,
        readings: Mapping[str, torch.Tensor],
        masked_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Assemble expected-reading input tensor ``(B, T, D)`` with masked positions replaced."""
        d_model = self.cfg.d_model
        dev = self.E_root.weight.device
        dtype = self.E_root.weight.dtype
        x_flat = torch.zeros((batch_size * seq_len, d_model), dtype=dtype, device=dev)
        if tok_pos.numel() > 0:
            e_act = self.embed_readings(
                readings["root_id"].long(),
                readings["pos_id"].long(),
                readings["root_pos_id"].long(),
                readings["aff_morph"].long(),
                readings["aff_slot"].long(),
                readings["aff_ord"].long(),
            )
            w = tok_weights.to(e_act.dtype).unsqueeze(-1)
            x_flat.index_add_(0, tok_pos, e_act * w)
        x = x_flat.view(batch_size, seq_len, d_model)
        if masked_pos is not None:
            x = torch.where(
                masked_pos.unsqueeze(-1), self.E_mask.to(x.dtype).view(1, 1, d_model), x
            )
        return self.emb_drop(x)

    def encode(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the Transformer stack and return final hidden states ``(B, T, D)``."""
        for blk in self.blocks:
            x = blk(x, self.rope, valid_mask)
        return self.final_norm(x)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.encode(x, valid_mask=valid_mask)

    def factor_log_probs(
        self,
        h: torch.Tensor,
        *,
        cond_pos_id: torch.Tensor | None = None,
        cond_root_id: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Compute factored log-probabilities ``(lp_pos, lp_root, lp_excl, logits_rep)``."""
        lp_pos = F.log_softmax(self.pos_head(h), dim=-1)

        if cond_pos_id is not None:
            ep = self.E_pos(cond_pos_id).to(h.dtype)
            h_root = h + self.cond_pos(ep)
        else:
            h_root = h
        rw = self.E_root.weight if self.root_out is None else self.root_out
        root_logits = F.linear(self.root_proj(h_root), rw) + self.root_bias
        lp_root = F.log_softmax(root_logits, dim=-1)

        if cond_pos_id is not None and cond_root_id is not None:
            ep = self.E_pos(cond_pos_id).to(h.dtype)
            er = self.E_root(cond_root_id).to(h.dtype)
            h_aff = h + self.cond_pr(torch.cat([ep, er], dim=-1))
        else:
            h_aff = h

        lp_excl = None
        if self.excl_head is not None:
            raw = self.excl_head(h_aff)
            lp_excl = fused_excl_log_softmax(
                raw, self.excl_pad_src_idx, self.excl_pad_mask, self.excl_gather_idx
            )
        logits_rep = self.rep_head(h_aff) if self.rep_head is not None else None
        return lp_pos, lp_root, lp_excl, logits_rep

    def score_reading_factors(
        self,
        h: torch.Tensor,
        cand_h_idx: torch.Tensor,
        cand_pos_id: torch.Tensor,
        cand_root_id: torch.Tensor,
        cand_excl: torch.Tensor,
        cand_rep: torch.Tensor,
    ) -> torch.Tensor:
        """Compute exact factored log-probability for each candidate reading."""
        n_c = cand_h_idx.numel()
        if n_c == 0:
            return torch.zeros((0,), dtype=torch.float32, device=h.device)

        lp_pos_h = F.log_softmax(self.pos_head(h), dim=-1)
        lp = lp_pos_h[cand_h_idx, cand_pos_id].float()

        h_c = h[cand_h_idx]
        ep = self.E_pos(cand_pos_id).to(h_c.dtype)
        er = self.E_root(cand_root_id).to(h_c.dtype)

        h_root = h_c + self.cond_pos(ep)
        rw = self.E_root.weight if self.root_out is None else self.root_out
        root_logits = F.linear(self.root_proj(h_root), rw) + self.root_bias
        lp_root = F.log_softmax(root_logits, dim=-1)
        ar = torch.arange(n_c, device=h.device)
        lp = lp + lp_root[ar, cand_root_id].float()

        h_aff = h_c + self.cond_pr(torch.cat([ep, er], dim=-1))
        if self.excl_head is not None and self.n_excl > 0:
            raw_excl = self.excl_head(h_aff)
            lp_excl = fused_excl_log_softmax(
                raw_excl, self.excl_pad_src_idx, self.excl_pad_mask, self.excl_gather_idx
            )
            valid_e = cand_excl >= 0
            safe_e = cand_excl.clamp(min=0)
            idx_e = self.excl_offsets.unsqueeze(0) + safe_e
            gathered = lp_excl.gather(1, idx_e).float()
            lp = lp + (gathered * valid_e.float()).sum(dim=1)

        if self.rep_head is not None and self.n_rep > 0:
            rep_logits = self.rep_head(h_aff).float()
            rep_bce = F.binary_cross_entropy_with_logits(
                rep_logits, cand_rep.float(), reduction="none"
            )
            lp = lp - rep_bce.sum(dim=1)

        return lp
