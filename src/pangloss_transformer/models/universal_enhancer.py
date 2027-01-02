"""Universal morpheme-bundle transformer with LaBSE root seeding and PGMLM1 collapse.

Wraps the shared compact masked-morpheme transformer backbone with universal
``PanGloss-U v2`` tables:
  * Root: ``W_sem_out(W_sem_64(labse_vec)) + delta_root[root_id]`` (with per-root
    ``delta_dropout`` during pretraining so unseen roots stay calibrated on the
    semantic projection alone).
  * Word POS and root POS: ``E_upos[upos_id]`` and ``E_root_upos[root_upos_id]``.
  * Affix element ``k``: ``sum_{f in feats(k)} E_ufeat[f] + E_uslot[slot_class(k)]
    + E_uord[ord_bucket(k)]``, scaled by ``1 / sqrt(max(1, n_aff))`` before ``emb_norm``.

``collapse_to_target_enhancer`` algebraically folds a pretrained universal model, a
target ``MorphVocab``, target LaBSE vectors, and a ``PanGloss-U v2`` inventory map
into a single-language ``TargetMorphEnhancer`` ready for fine-tuning and ``PGMLM1``
v1 export.
"""

from __future__ import annotations

import collections
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..export.pgmlm1 import (
    DEFAULT_NORM_EPS,
    ZERO_HASH,
    build_pgmlm1_config,
    extract_pgmlm1_tensors,
    serialize_pgmlm1,
    validate_pgmlm1,
)
from ..schema.pangloss_u_v2 import (
    UFEAT_V2_DIM,
    UFEAT_V2_INDEX,
    UORD_PRE_INNER,
    UORD_PRE_OUTER,
    UORD_SUF_INNER,
    UORD_SUF_OUTER,
    UORD_UNORDERED,
    UORD_VOCAB_SIZE,
    UPOS_TO_ID,
    UPOS_VOCAB_SIZE,
    USLOT_TO_ID,
    USLOT_VOCAB_SIZE,
    MorphElem,
    PanGlossUV2Inventory,
)
from ..train.finetune import SampledRootSoftmax
from .backbone import (
    EnhancerBlock,
    EnhancerConfig,
    RMSNorm,
    RotaryEmbedding,
    TargetMorphEnhancer,
)
from .vocab import (
    ID_PAD,
    MAX_AFFIX_DEFAULT,
    TOK_BOS,
    TOK_EOS,
    TOK_MASK,
    TOK_PAD,
    TOK_UNK,
    TOK_UNPARSED,
    MorphVocab,
)

_SPECIAL_POS_TO_UPOS_ID: dict[str, int] = {
    TOK_PAD: UPOS_TO_ID["PAD"],
    TOK_UNK: UPOS_TO_ID["UNK"],
    TOK_MASK: UPOS_TO_ID["UNK"],
    TOK_UNPARSED: UPOS_TO_ID["UNK"],
    TOK_BOS: UPOS_TO_ID["BOS"],
    TOK_EOS: UPOS_TO_ID["EOS"],
}

_DEFAULT_USLOT_FALLBACK = USLOT_TO_ID["MOD_DERIV"]

_EMBED_DECAY_NAMES: frozenset[str] = frozenset(
    {
        "E_mask",
        "E_upos.weight",
        "E_ufeat.weight",
        "E_uslot.weight",
        "E_uord.weight",
        "E_root_upos.weight",
        "W_sem_64.weight",
        "W_sem_out.weight",
    }
)


def _validate_optional_wd(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name}={value!r} must be a non-negative float, not bool")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name}={value} must be finite and >= 0")
    return val


# ---------------------------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class UniversalEnhancerConfig:
    """Configuration for ``UniversalMorphEnhancer`` (monolingual backbone)."""

    d_model: int = 192
    n_layers: int = 4
    n_heads: int = 6
    d_ff: int = 512
    sem_dim: int = 768
    sem_bottleneck: int = 64
    delta_dropout: float = 0.30
    delta_wd: float = 1.0
    bundle_flatten_p: float = 0.30
    dropout: float = 0.1
    max_seq_len: int = 128
    max_affix: int = MAX_AFFIX_DEFAULT
    rope_base: float = 10000.0
    norm_eps: float = DEFAULT_NORM_EPS
    qk_norm: bool = False
    use_en: bool = False
    n_roots: int = 0
    max_delta_roots: int | None = None
    n_upos: int = UPOS_VOCAB_SIZE
    n_ufeat: int = UFEAT_V2_DIM
    n_uslot: int = USLOT_VOCAB_SIZE
    n_uord: int = UORD_VOCAB_SIZE

    def __post_init__(self) -> None:
        if self.use_en:
            raise ValueError("UniversalEnhancerConfig is strictly monolingual (use_en=False)")
        if self.d_model <= 0 or self.n_heads <= 0 or self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} must be positive and divisible by n_heads={self.n_heads}"
            )
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError(f"head_dim={self.d_model // self.n_heads} must be even for RoPE")
        if not (0.0 <= self.delta_dropout <= 1.0):
            raise ValueError(f"delta_dropout={self.delta_dropout} must be in [0, 1]")
        if not (0.0 <= self.bundle_flatten_p <= 1.0):
            raise ValueError(f"bundle_flatten_p={self.bundle_flatten_p} must be in [0, 1]")
        if self.n_roots < 0:
            raise ValueError(f"n_roots={self.n_roots} must be >= 0")
        if self.max_delta_roots is not None and self.max_delta_roots < 0:
            raise ValueError(
                f"max_delta_roots={self.max_delta_roots} must be >= 0 or None"
            )
        if self.norm_eps <= 0.0:
            raise ValueError(f"norm_eps={self.norm_eps} must be > 0")

    @property
    def n_delta_roots(self) -> int:
        """Number of trainable ``delta_root`` rows allocated for this configuration."""
        if self.max_delta_roots is None:
            return self.n_roots
        return min(self.n_roots, int(self.max_delta_roots))

    def to_enhancer_config(self, **overrides: Any) -> EnhancerConfig:
        """Build the matching ``PGMLM1`` v1-compatible target enhancer configuration."""
        base: dict[str, Any] = {
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "d_ff": self.d_ff,
            "dropout": self.dropout,
            "max_seq_len": self.max_seq_len,
            "max_affix": self.max_affix,
            "rope_base": self.rope_base,
            "norm_eps": self.norm_eps,
            "tie_root_out": True,
            "factored_cond": True,
            "qk_norm": self.qk_norm,
            "qwen_gate": "none",
            "diff_v2": "none",
        }
        base.update(overrides)
        return EnhancerConfig(**base)


# ---------------------------------------------------------------------------------------------
# Target <-> Universal Mapping Helpers
# ---------------------------------------------------------------------------------------------
def target_ord_to_uord(ord_id: int) -> int:
    """Map ``MorphVocab`` ``aff_ord`` (``0=pad, 1..8=pre, 9..16=suf``) to ``UORD_11``."""
    if ord_id <= 0:
        return UORD_UNORDERED
    if 1 <= ord_id <= 8:
        return min(UORD_PRE_OUTER, max(UORD_PRE_INNER, ord_id))
    return min(UORD_SUF_OUTER, max(UORD_SUF_INNER, UORD_SUF_INNER + (ord_id - 9)))


def _unpack_uv2_maps(
    uv2_inventory_map: PanGlossUV2Inventory | Mapping[str, Any],
) -> tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any], Mapping[int, int] | None]:
    if isinstance(uv2_inventory_map, PanGlossUV2Inventory):
        return (
            uv2_inventory_map.pos_map,
            uv2_inventory_map.morph_map,
            uv2_inventory_map.slot_map,
            None,
        )
    if isinstance(uv2_inventory_map, Mapping):
        pos_map = uv2_inventory_map.get("pos_map", {})
        morph_map = uv2_inventory_map.get("morph_map", {})
        slot_map = uv2_inventory_map.get("slot_map", {})
        ord_map = uv2_inventory_map.get("ord_map")
        return pos_map, morph_map, slot_map, ord_map
    raise TypeError(
        "uv2_inventory_map must be a PanGlossUV2Inventory or mapping with "
        f"pos_map/morph_map/slot_map, got {type(uv2_inventory_map)}"
    )


def resolve_target_pos_to_upos_id(pos_key: str, pos_map: Mapping[str, Any]) -> int:
    """Resolve a target ``MorphVocab`` POS key to a ``UPOS_21`` integer ID."""
    if pos_key in _SPECIAL_POS_TO_UPOS_ID:
        return _SPECIAL_POS_TO_UPOS_ID[pos_key]
    raw = pos_map.get(pos_key)
    if isinstance(raw, int):
        return raw if 0 <= raw < UPOS_VOCAB_SIZE else UPOS_TO_ID["UNK"]
    if isinstance(raw, str):
        return UPOS_TO_ID.get(raw, UPOS_TO_ID["UNK"])
    return UPOS_TO_ID.get(pos_key.upper(), UPOS_TO_ID["UNK"])


def resolve_target_morph_feat_ids(morph_key: str, morph_map: Mapping[str, Any]) -> tuple[int, ...]:
    """Resolve a target ``MorphVocab`` morph key to canonical ``UFEAT_V2`` integer indices."""
    entry = morph_map.get(morph_key)
    if entry is None:
        return ()
    if isinstance(entry, MorphElem):
        return entry.feat_ids()
    if isinstance(entry, Mapping):
        feats = entry.get("feats", ())
    elif isinstance(entry, (tuple, list, set, frozenset)):
        feats = entry
    else:
        return ()
    out: list[int] = []
    for f in feats:
        if isinstance(f, bool):
            raise ValueError(f"morph {morph_key!r}: bool feat ID {f!r} is not allowed")
        if isinstance(f, int):
            if not (0 <= f < UFEAT_V2_DIM):
                raise ValueError(
                    f"morph {morph_key!r}: feat ID {f} out of range 0..{UFEAT_V2_DIM - 1}"
                )
            out.append(f)
        elif isinstance(f, str) and f in UFEAT_V2_INDEX:
            out.append(UFEAT_V2_INDEX[f])
    return tuple(out)


def resolve_target_slot_to_uslot_id(slot_key: str, slot_map: Mapping[str, Any]) -> int:
    """Resolve a target ``MorphVocab`` slot key (``<slot>|<side>``) to a ``USLOT_12`` ID."""
    if slot_key == TOK_PAD:
        return USLOT_TO_ID["PAD"]
    entry = slot_map.get(slot_key)
    if entry is None and "|" in slot_key:
        entry = slot_map.get(slot_key.rsplit("|", 1)[0])
    if entry is None and "|" in slot_key:
        entry = slot_map.get(slot_key.split("|", 1)[0])
    if entry is None:
        return _DEFAULT_USLOT_FALLBACK
    if isinstance(entry, tuple) and entry:
        sc = entry[0]
    elif isinstance(entry, Mapping):
        sc = entry.get("slot_class", "")
    else:
        sc = entry
    if isinstance(sc, int):
        return sc if 1 <= sc < USLOT_VOCAB_SIZE else _DEFAULT_USLOT_FALLBACK
    if isinstance(sc, str):
        uid = USLOT_TO_ID.get(sc, _DEFAULT_USLOT_FALLBACK)
        return uid if uid != 0 else _DEFAULT_USLOT_FALLBACK
    return _DEFAULT_USLOT_FALLBACK


def target_vocab_to_uv2_tables(
    target_vocab: MorphVocab,
    uv2_inventory_map: PanGlossUV2Inventory | Mapping[str, Any],
) -> dict[str, Any]:
    """Precompute exact target-to-universal index lookup tables for encoding and collapse."""
    pos_map, morph_map, slot_map, ord_map = _unpack_uv2_maps(uv2_inventory_map)

    pos_to_upos = [UPOS_TO_ID["UNK"]] * target_vocab.n_pos
    for pos_key, pid in target_vocab.pos_to_id.items():
        pos_to_upos[pid] = resolve_target_pos_to_upos_id(pos_key, pos_map)

    morph_to_feats: list[tuple[int, ...]] = [()] * target_vocab.n_morphs
    for morph_key, mid in target_vocab.morph_to_id.items():
        if mid == 0 or morph_key in (TOK_PAD, TOK_UNK):
            continue
        morph_to_feats[mid] = resolve_target_morph_feat_ids(morph_key, morph_map)

    slot_to_uslot = [USLOT_TO_ID["PAD"]] * target_vocab.n_slots
    for slot_key, sid in target_vocab.slot_to_id.items():
        if sid == 0 or slot_key == TOK_PAD:
            continue
        slot_to_uslot[sid] = resolve_target_slot_to_uslot_id(slot_key, slot_map)

    ord_to_uord = [
        int(ord_map[o]) if (ord_map is not None and o in ord_map) else target_ord_to_uord(o)
        for o in range(17)
    ]

    return {
        "pos_to_upos": pos_to_upos,
        "morph_to_feats": morph_to_feats,
        "slot_to_uslot": slot_to_uslot,
        "ord_to_uord": ord_to_uord,
    }


def map_target_readings_to_uv2(
    readings: Mapping[str, torch.Tensor],
    target_vocab: MorphVocab,
    uv2_inventory_map: PanGlossUV2Inventory | Mapping[str, Any],
) -> dict[str, torch.Tensor]:
    """Convert target ``MorphVocab``-indexed reading tensors into ``PanGloss-U v2`` tensors."""
    tables = target_vocab_to_uv2_tables(target_vocab, uv2_inventory_map)
    device = readings["root_id"].device

    pos_lut = torch.tensor(tables["pos_to_upos"], dtype=torch.long, device=device)
    slot_lut = torch.tensor(tables["slot_to_uslot"], dtype=torch.long, device=device)
    ord_lut = torch.tensor(tables["ord_to_uord"], dtype=torch.long, device=device)

    aff_morph = readings["aff_morph"]
    n_r, k_aff = aff_morph.shape
    morph_feats = tables["morph_to_feats"]
    max_f = max((len(fs) for fs in morph_feats), default=0)

    aff_feat_ids = torch.full((n_r, k_aff, max_f), -1, dtype=torch.long, device=device)
    if max_f > 0 and n_r > 0:
        am_cpu = aff_morph.detach().cpu().tolist()
        af_cpu = [[[-1] * max_f for _ in range(k_aff)] for _ in range(n_r)]
        for i in range(n_r):
            row = am_cpu[i]
            for j in range(k_aff):
                mid = row[j]
                if mid > 0:
                    fs = morph_feats[mid]
                    for fi, fid in enumerate(fs):
                        af_cpu[i][j][fi] = fid
        aff_feat_ids = torch.tensor(af_cpu, dtype=torch.long, device=device)

    return {
        "root_id": readings["root_id"],
        "upos_id": pos_lut[readings["pos_id"].long()],
        "root_upos_id": pos_lut[readings["root_pos_id"].long()],
        "aff_feat_ids": aff_feat_ids,
        "aff_slot": slot_lut[readings["aff_slot"].long()],
        "aff_ord": ord_lut[readings["aff_ord"].long()],
        "aff_mask": aff_morph != 0,
    }


# ---------------------------------------------------------------------------------------------
# Universal Morpheme-Bundle Transformer
# ---------------------------------------------------------------------------------------------
class UniversalMorphEnhancer(nn.Module):
    """Universal ``PanGloss-U v2`` + LaBSE model sharing the compact enhancer backbone."""

    def __init__(
        self,
        cfg: UniversalEnhancerConfig | None = None,
        *,
        root_freqs: Sequence[float] | np.ndarray | torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else UniversalEnhancerConfig()
        d_model = self.cfg.d_model

        # Semantic root projection: LaBSE(sem_dim) -> bottleneck(64) -> d_model, bias=False
        # so zero vectors (PAD or unglossed roots) map identically to zero.
        self.W_sem_64 = nn.Linear(self.cfg.sem_dim, self.cfg.sem_bottleneck, bias=False)
        self.W_sem_out = nn.Linear(self.cfg.sem_bottleneck, d_model, bias=False)

        n_delta = self.cfg.n_delta_roots
        if n_delta > 0:
            self.delta_root = nn.Parameter(torch.zeros(n_delta, d_model))
        else:
            self.register_parameter("delta_root", None)
        # Non-persistent root_id -> delta_root row map (-1 for tail roots) so
        # state_dict/export stay identical to uncapped checkpoints.
        self.register_buffer("_delta_root_map", None, persistent=False)
        if root_freqs is not None and self.cfg.max_delta_roots is not None:
            self.set_delta_root_freqs(root_freqs)

        # Universal PanGloss-U v2 embedding tables (additive before emb_norm)
        self.E_upos = nn.Embedding(self.cfg.n_upos, d_model, padding_idx=0)
        self.E_root_upos = nn.Embedding(self.cfg.n_upos, d_model, padding_idx=0)
        self.E_ufeat = nn.Embedding(self.cfg.n_ufeat, d_model)  # index 0 is NUM_SG, not PAD
        self.E_uslot = nn.Embedding(self.cfg.n_uslot, d_model, padding_idx=0)
        self.E_uord = nn.Embedding(self.cfg.n_uord, d_model, padding_idx=0)

        self.E_mask = nn.Parameter(torch.zeros(d_model))
        self.emb_norm = RMSNorm(d_model, eps=self.cfg.norm_eps)
        self.emb_drop = nn.Dropout(self.cfg.dropout)

        # Shared Transformer backbone copied 1:1 into TargetMorphEnhancer during collapse
        self.backbone_cfg = self.cfg.to_enhancer_config()
        self.rope = RotaryEmbedding(
            d_model // self.cfg.n_heads,
            max_seq_len=self.cfg.max_seq_len,
            base=self.cfg.rope_base,
        )
        self.blocks = nn.ModuleList(
            [EnhancerBlock(self.backbone_cfg) for _ in range(self.cfg.n_layers)]
        )
        self.final_norm = RMSNorm(d_model, eps=self.cfg.norm_eps)

        # Universal pretraining heads
        self.root_proj = nn.Linear(d_model, d_model, bias=False)
        self.upos_head = nn.Linear(d_model, self.cfg.n_upos)
        self.ufeat_head = nn.Linear(d_model, self.cfg.n_ufeat)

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
        if self.delta_root is not None:
            with torch.no_grad():
                self.delta_root.zero_()

    def param_groups(
        self,
        lr: float,
        weight_decay: float = 0.01,
        *,
        ffn_weight_decay: float | None = None,
        embed_weight_decay: float | None = None,
        attn_weight_decay: float | None = None,
    ) -> list[dict[str, Any]]:
        """Separate optimizer parameter groups with strong weight decay on ``delta_root``.

        Optional overrides split parameters into dedicated named groups:
          * ``ffn_weight_decay``: 2D SwiGLU FFN weights (``blocks.*.ffn.w1/w2/w3.weight``)
            in group ``"ffn_decay"``.
          * ``embed_weight_decay``: ``E_mask`` (1D, otherwise in no-decay!), ``E_upos``,
            ``E_ufeat``, ``E_uslot``, ``E_uord``, ``E_root_upos``, ``W_sem_64``, and
            ``W_sem_out`` in group ``"embed_decay"``.
          * ``attn_weight_decay``: ``blocks.*.self_attn.{qkv,out}.weight`` in group
            ``"attn_decay"``.

        Leaving all three overrides ``None`` preserves the exact default 3-group layout
        for full checkpoint compatibility. Norms, biases, and ``delta_root`` keep their
        existing groups (``0.0`` and ``self.cfg.delta_wd``).
        """
        ffn_wd = _validate_optional_wd(ffn_weight_decay, "ffn_weight_decay")
        embed_wd = _validate_optional_wd(embed_weight_decay, "embed_weight_decay")
        attn_wd = _validate_optional_wd(attn_weight_decay, "attn_weight_decay")

        delta_params: list[nn.Parameter] = []
        decay_params: list[nn.Parameter] = []
        ffn_decay_params: list[nn.Parameter] = []
        embed_decay_params: list[nn.Parameter] = []
        attn_decay_params: list[nn.Parameter] = []
        nodecay_params: list[nn.Parameter] = []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name == "delta_root":
                delta_params.append(p)
            elif embed_wd is not None and name in _EMBED_DECAY_NAMES:
                embed_decay_params.append(p)
            elif p.ndim < 2 or "norm" in name or "bias" in name:
                nodecay_params.append(p)
            elif ffn_wd is not None and ".ffn." in f".{name}":
                ffn_decay_params.append(p)
            elif (
                attn_wd is not None
                and name.startswith("blocks.")
                and (
                    name.endswith(".self_attn.qkv.weight")
                    or name.endswith(".self_attn.out.weight")
                )
            ):
                attn_decay_params.append(p)
            else:
                decay_params.append(p)
        groups: list[dict[str, Any]] = []
        if decay_params:
            groups.append({"params": decay_params, "lr": lr, "weight_decay": weight_decay})
        if ffn_decay_params:
            groups.append(
                {
                    "params": ffn_decay_params,
                    "lr": lr,
                    "weight_decay": ffn_wd,
                    "group_name": "ffn_decay",
                }
            )
        if embed_decay_params:
            groups.append(
                {
                    "params": embed_decay_params,
                    "lr": lr,
                    "weight_decay": embed_wd,
                    "group_name": "embed_decay",
                }
            )
        if attn_decay_params:
            groups.append(
                {
                    "params": attn_decay_params,
                    "lr": lr,
                    "weight_decay": attn_wd,
                    "group_name": "attn_decay",
                }
            )
        if nodecay_params:
            groups.append({"params": nodecay_params, "lr": lr, "weight_decay": 0.0})
        if delta_params:
            groups.append({"params": delta_params, "lr": lr, "weight_decay": self.cfg.delta_wd})
        return groups

    def project_sem(self, labse_vecs: torch.Tensor) -> torch.Tensor:
        """Project ``(..., sem_dim)`` LaBSE vectors through ``W_sem_64 -> W_sem_out``."""
        v = labse_vecs.to(self.W_sem_64.weight.dtype)
        return self.W_sem_out(self.W_sem_64(v))

    def sample_delta_drop_mask(
        self,
        n_roots: int,
        device: torch.device | str,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor | None:
        """Sample a per-root float keep mask in ``{0.0, 1.0}`` for ``delta_dropout``."""
        if not self.training or self.cfg.delta_dropout <= 0.0:
            return None
        keep_p = 1.0 - self.cfg.delta_dropout
        return (torch.rand((n_roots,), device=device, generator=generator) < keep_p).float()

    def set_delta_root_map(self, root_to_delta: torch.Tensor | np.ndarray | Sequence[int]) -> None:
        """Install a ``(n_roots,)`` lookup mapping root IDs to ``delta_root`` rows (``-1``=tail)."""
        if self.delta_root is None:
            self._delta_root_map = None
            return
        dev = self.delta_root.device
        map_t = torch.as_tensor(root_to_delta, dtype=torch.long, device=dev).reshape(-1).clone()
        if self.cfg.n_roots > 0 and map_t.numel() != self.cfg.n_roots:
            raise ValueError(
                f"delta_root_map length {map_t.numel()} != n_roots={self.cfg.n_roots}"
            )
        n_delta = self.delta_root.size(0)
        if map_t.numel() > 0:
            min_v = int(map_t.min().item())
            max_v = int(map_t.max().item())
            if min_v < -1 or max_v >= n_delta:
                raise ValueError(
                    f"delta_root_map values must be in [-1, {n_delta - 1}], got [{min_v}, {max_v}]"
                )
        self._delta_root_map = map_t

    def set_delta_root_freqs(
        self, root_freqs: Sequence[float] | np.ndarray | torch.Tensor
    ) -> torch.Tensor | None:
        """Assign trainable ``delta_root`` rows to the top-``max_delta_roots`` frequent roots."""
        if self.delta_root is None or self.cfg.n_roots <= 0:
            self._delta_root_map = None
            return None
        if isinstance(root_freqs, torch.Tensor):
            freq_np = root_freqs.detach().cpu().to(dtype=torch.float64).numpy().reshape(-1).copy()
        else:
            freq_np = np.asarray(root_freqs, dtype=np.float64).reshape(-1).copy()
        if freq_np.size != self.cfg.n_roots:
            raise ValueError(
                f"root_freqs length {freq_np.size} != n_roots={self.cfg.n_roots}"
            )
        n_delta = self.delta_root.size(0)
        if n_delta >= self.cfg.n_roots:
            self._delta_root_map = None
            return None
        # Exclude PAD from consuming a delta_root slot; break ties stably by root ID.
        if freq_np.size > ID_PAD:
            freq_np[ID_PAD] = -1.0
        top_ids = np.argsort(-freq_np, kind="stable")[:n_delta]
        mapping = np.full((self.cfg.n_roots,), -1, dtype=np.int64)
        for row_idx, rid in enumerate(top_ids):
            if freq_np[rid] >= 0.0:
                mapping[int(rid)] = row_idx
        self.set_delta_root_map(mapping)
        return self._delta_root_map

    def embed_roots(
        self,
        root_ids: torch.Tensor,
        labse_table: torch.Tensor,
        *,
        drop_mask: torch.Tensor | None = None,
        zero_delta: bool = False,
        force_zero_roots: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute ``W_sem_out(W_sem_64(labse_table[root_ids])) + delta_root[root_ids]``."""
        v = labse_table[root_ids]
        base = self.project_sem(v)
        if zero_delta or self.delta_root is None:
            return base
        n_delta = self.delta_root.size(0)
        if self._delta_root_map is not None:
            raw_idx = self._delta_root_map[root_ids]
            in_delta = raw_idx >= 0
            safe_idx = raw_idx.clamp(min=0, max=n_delta - 1)
        else:
            in_delta = (root_ids >= 0) & (root_ids < n_delta)
            safe_idx = root_ids.clamp(min=0, max=n_delta - 1)
        delta = F.embedding(safe_idx, self.delta_root).to(base.dtype)
        active = ((root_ids != ID_PAD) & in_delta).to(base.dtype).unsqueeze(-1)
        if force_zero_roots is not None:
            active = active * (~force_zero_roots[root_ids]).to(base.dtype).unsqueeze(-1)
        if drop_mask is not None:
            if drop_mask.size(0) == n_delta:
                active = active * drop_mask[safe_idx].to(base.dtype).unsqueeze(-1)
            else:
                active = active * drop_mask[root_ids].to(base.dtype).unsqueeze(-1)
        return base + delta * active

    def embed_readings(
        self,
        root_id: torch.Tensor,
        upos_id: torch.Tensor,
        root_upos_id: torch.Tensor,
        aff_feat_ids: torch.Tensor,
        aff_slot: torch.Tensor,
        aff_ord: torch.Tensor,
        labse_table: torch.Tensor,
        *,
        aff_mask: torch.Tensor | None = None,
        drop_mask: torch.Tensor | None = None,
        zero_delta: bool = False,
        force_zero_roots: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute universal additive embeddings with ``1 / sqrt(max(1, n_aff))`` scaling."""
        e_root = self.embed_roots(
            root_id,
            labse_table,
            drop_mask=drop_mask,
            zero_delta=zero_delta,
            force_zero_roots=force_zero_roots,
        )
        e = e_root + self.E_upos(upos_id) + self.E_root_upos(root_upos_id)

        if aff_mask is None:
            aff_mask_f = (aff_slot != 0).unsqueeze(-1).to(e.dtype)
        else:
            aff_mask_f = aff_mask.unsqueeze(-1).to(e.dtype)

        if aff_feat_ids.ndim == aff_slot.ndim + 1 and aff_feat_ids.dtype in (
            torch.long,
            torch.int32,
            torch.int64,
        ):
            if aff_feat_ids.size(-1) > 0:
                valid_f = (aff_feat_ids >= 0).unsqueeze(-1).to(e.dtype)
                safe_f = aff_feat_ids.clamp(min=0)
                e_feat = (self.E_ufeat(safe_f) * valid_f).sum(dim=-2)
            else:
                e_feat = torch.zeros_like(self.E_uslot(aff_slot))
        else:
            e_feat = torch.matmul(aff_feat_ids.to(self.E_ufeat.weight.dtype), self.E_ufeat.weight)

        aff_e = (e_feat + self.E_uslot(aff_slot) + self.E_uord(aff_ord)) * aff_mask_f
        aff_sum = aff_e.sum(dim=-2)
        aff_cnt = aff_mask_f.sum(dim=-2).clamp(min=1.0).sqrt()
        return self.emb_norm(e + aff_sum / aff_cnt)

    def encode(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the Transformer encoder stack matching ``TargetMorphEnhancer.encode``."""
        for blk in self.blocks:
            x = blk(x, self.rope, valid_mask)
        return self.final_norm(x)

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor | dict[str, torch.Tensor]:
        return self.forward_readings(*args, **kwargs)

    def forward_readings(
        self,
        batch_size: int,
        seq_len: int,
        tok_pos: torch.Tensor,
        tok_weights: torch.Tensor,
        readings: Mapping[str, torch.Tensor],
        labse_table: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        masked_pos: torch.Tensor | None = None,
        drop_mask: torch.Tensor | None = None,
        zero_delta: bool = False,
        force_zero_roots: torch.Tensor | None = None,
        apply_bundle_flatten: bool = True,
        flatten_mask: torch.Tensor | None = None,
        return_heads: bool = False,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Forward pass over multi-reading ambiguity sets with expected-reading mixture.

        During training, ``bundle_flatten_p`` (default ``0.30``) randomly resets
        ``aff_ord -> 0`` (``UORD_UNORDERED``) per token for unordered-bundle compatibility.
        """
        d_model = self.cfg.d_model
        dev = self.E_upos.weight.device
        dtype = self.W_sem_64.weight.dtype

        if drop_mask is None and self.training and not zero_delta and self.delta_root is not None:
            drop_mask = self.sample_delta_drop_mask(
                self.delta_root.size(0), dev, generator=generator
            )

        x_flat = torch.zeros((batch_size * seq_len, d_model), dtype=dtype, device=dev)
        if tok_pos.numel() > 0:
            aff_ord = readings["aff_ord"]
            eff_flatten_mask = flatten_mask
            if (
                eff_flatten_mask is None
                and apply_bundle_flatten
                and self.training
                and self.cfg.bundle_flatten_p > 0.0
            ):
                eff_flatten_mask = (
                    torch.rand((batch_size, seq_len), device=dev, generator=generator)
                    < self.cfg.bundle_flatten_p
                )
            if eff_flatten_mask is not None:
                tok_flat = eff_flatten_mask.reshape(batch_size * seq_len)[tok_pos]
                aff_ord = torch.where(tok_flat.unsqueeze(-1), torch.zeros_like(aff_ord), aff_ord)

            e_act = self.embed_readings(
                readings["root_id"],
                readings["upos_id"],
                readings["root_upos_id"],
                readings["aff_feat_ids"],
                readings["aff_slot"],
                aff_ord,
                labse_table,
                aff_mask=readings.get("aff_mask"),
                drop_mask=drop_mask,
                zero_delta=zero_delta,
                force_zero_roots=force_zero_roots,
            )
            w = tok_weights.to(e_act.dtype).unsqueeze(-1)
            x_flat.index_add_(0, tok_pos, e_act * w)

        x = x_flat.view(batch_size, seq_len, d_model)
        if masked_pos is not None:
            x = torch.where(
                masked_pos.unsqueeze(-1), self.E_mask.to(x.dtype).view(1, 1, d_model), x
            )
        x = self.emb_drop(x)
        h = self.encode(x, valid_mask=valid_mask)
        if not return_heads:
            return h
        return {
            "hidden": h,
            "upos_logits": self.upos_head(h),
            "ufeat_logits": self.ufeat_head(h),
            "root_h": self.root_proj(h),
        }

    def compute_pretrain_loss(
        self,
        h: torch.Tensor,
        masked_pos: torch.Tensor,
        tgt_root_ids: torch.Tensor,
        tgt_upos_ids: torch.Tensor,
        tgt_ufeat: torch.Tensor,
        labse_table: torch.Tensor,
        sampler: SampledRootSoftmax,
        *,
        exclude_ids: torch.Tensor | Sequence[int] | None = None,
        drop_mask: torch.Tensor | None = None,
        zero_delta: bool = False,
        force_zero_roots: torch.Tensor | None = None,
        k_neg: int | None = None,
        w_root: float = 1.0,
        w_upos: float = 1.0,
        w_ufeat: float = 1.0,
        active_ufeat_mask: torch.Tensor | None = None,
        ufeat_norm: str = "mean",
        z_loss_weight: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute combined sampled-root softmax, UPOS cross-entropy, and UFeat BCE loss.

        When ``active_ufeat_mask`` (bool tensor of shape ``(n_ufeat,)``) is provided,
        inactive/never-seen atoms are excluded before BCE so their ``ufeat_head``
        weights and biases receive exact zero gradient. ``ufeat_norm`` selects either
        ``"mean"`` (average across active atoms and tokens) or ``"sum"`` (sum across
        active atoms per token, averaged across masked tokens). When
        ``z_loss_weight > 0``, adds ``z_loss_weight * logsumexp(logits)^2`` to the
        sampled-root softmax and UPOS head losses.
        """
        if ufeat_norm not in ("mean", "sum"):
            raise ValueError(f"invalid ufeat_norm {ufeat_norm!r}; expected 'mean' or 'sum'")
        if not math.isfinite(z_loss_weight) or z_loss_weight < 0.0:
            raise ValueError(f"z_loss_weight must be finite and >= 0, got {z_loss_weight}")
        if masked_pos.dtype != torch.bool:
            masked_pos = masked_pos.bool()
        h_m = h[masked_pos]
        if h_m.size(0) == 0:
            z = h.sum() * 0.0
            return {"loss": z, "loss_root": z, "loss_upos": z, "loss_ufeat": z}

        r_tgt = tgt_root_ids[masked_pos].long()
        u_tgt = tgt_upos_ids[masked_pos].long()
        f_tgt = tgt_ufeat[masked_pos].float()

        r_proj = self.root_proj(h_m)

        def _embed_cand(cand_u: torch.Tensor) -> torch.Tensor:
            return self.embed_roots(
                cand_u,
                labse_table,
                drop_mask=drop_mask,
                zero_delta=zero_delta,
                force_zero_roots=force_zero_roots,
            )

        sampler_kwargs: dict[str, Any] = {
            "bias": None,
            "exclude_ids": exclude_ids,
            "k_neg": k_neg,
            "generator": generator,
        }
        if z_loss_weight > 0.0:
            sampler_kwargs["z_loss_weight"] = float(z_loss_weight)
        loss_root = sampler(r_proj, r_tgt, _embed_cand, **sampler_kwargs)

        upos_logits = self.upos_head(h_m).float()
        upos_valid = u_tgt != 0
        if upos_valid.any():
            loss_upos = F.cross_entropy(upos_logits, u_tgt, ignore_index=0)
            if z_loss_weight > 0.0:
                upos_lse = torch.logsumexp(upos_logits[upos_valid], dim=-1)
                loss_upos = loss_upos + float(z_loss_weight) * upos_lse.pow(2).mean()
        else:
            loss_upos = upos_logits.sum() * 0.0

        ufeat_logits = self.ufeat_head(h_m).float()
        if active_ufeat_mask is not None:
            mask_t = active_ufeat_mask.to(device=ufeat_logits.device, dtype=torch.bool)
            if mask_t.shape != (self.cfg.n_ufeat,):
                raise ValueError(
                    f"active_ufeat_mask shape {tuple(mask_t.shape)} != ({self.cfg.n_ufeat},)"
                )
            if not mask_t.any():
                loss_ufeat = ufeat_logits.sum() * 0.0
            else:
                bce_active = F.binary_cross_entropy_with_logits(
                    ufeat_logits[:, mask_t], f_tgt[:, mask_t], reduction="none"
                )
                loss_ufeat = (
                    bce_active.mean() if ufeat_norm == "mean" else bce_active.sum(dim=-1).mean()
                )
        elif ufeat_norm == "mean":
            loss_ufeat = F.binary_cross_entropy_with_logits(ufeat_logits, f_tgt)
        else:
            bce = F.binary_cross_entropy_with_logits(ufeat_logits, f_tgt, reduction="none")
            loss_ufeat = bce.sum(dim=-1).mean()

        loss = w_root * loss_root + w_upos * loss_upos + w_ufeat * loss_ufeat
        return {
            "loss": loss,
            "loss_root": loss_root,
            "loss_upos": loss_upos,
            "loss_ufeat": loss_ufeat,
        }


# ---------------------------------------------------------------------------------------------
# Algebraic Collapse into TargetMorphEnhancer and PGMLM1 v1 Export
# ---------------------------------------------------------------------------------------------
def _compose_scale(k: int, mode: str) -> float:
    if k <= 0:
        return 0.0
    if mode == "inv_sqrt":
        return 1.0 / math.sqrt(float(k))
    if mode == "mean":
        return 1.0 / float(k)
    if mode == "sum":
        return 1.0
    raise ValueError(f"invalid affix_compose mode {mode!r}; expected 'sum', 'inv_sqrt', or 'mean'")


@torch.no_grad()
def collapse_to_target_enhancer(
    universal_model: UniversalMorphEnhancer,
    target_vocab: MorphVocab,
    target_labse_vecs: torch.Tensor | np.ndarray,
    uv2_inventory_map: PanGlossUV2Inventory | Mapping[str, Any],
    *,
    sem_init_only: bool = False,
    target_delta_root: torch.Tensor | None = None,
    max_seq_len: int | None = None,
    seed: int | None = None,
    ufeat_counts: Sequence[int] | np.ndarray | torch.Tensor | None = None,
    min_ufeat_count: int = 100,
    leipzig_seed: bool = False,
    affix_compose: str | None = None,
    unmapped_std: float = 0.02,
    tie_jitter_std: float = 0.005,
) -> TargetMorphEnhancer:
    """Algebraically collapse ``UniversalMorphEnhancer`` into ``TargetMorphEnhancer``.

    When ``ufeat_counts`` is provided, masks out features with
    ``count < min_ufeat_count`` so untrained weights are never copied into target
    affix embeddings or heads. When ``leipzig_seed=True``, defaults to ``"inv_sqrt"``
    portmanteau scaling, zeros mapped ``excl_head`` biases, averages ``rep_head``
    biases, adds deterministic tie-breaking jitter on colliding active-feature sets,
    and initializes unmapped affixes from ``N(0, unmapped_std^2)``.
    """
    compose_mode = (
        affix_compose if affix_compose is not None else ("inv_sqrt" if leipzig_seed else "sum")
    )
    _compose_scale(1, compose_mode)

    dev = universal_model.W_sem_64.weight.device
    dtype = universal_model.W_sem_64.weight.dtype

    eff_max_len = universal_model.cfg.max_seq_len if max_seq_len is None else int(max_seq_len)
    t_cfg = universal_model.cfg.to_enhancer_config(max_seq_len=eff_max_len)

    if seed is not None:
        torch.manual_seed(seed)
    target = TargetMorphEnhancer(t_cfg, target_vocab).to(device=dev, dtype=dtype)

    labse_t = torch.as_tensor(target_labse_vecs, dtype=dtype, device=dev)
    if labse_t.shape != (target_vocab.n_roots, universal_model.cfg.sem_dim):
        raise ValueError(
            f"target_labse_vecs shape {tuple(labse_t.shape)} != "
            f"({target_vocab.n_roots}, {universal_model.cfg.sem_dim})"
        )

    baked_root = universal_model.project_sem(labse_t)
    if target_delta_root is not None:
        if target_delta_root.shape != baked_root.shape:
            raise ValueError(
                f"target_delta_root shape {tuple(target_delta_root.shape)} != "
                f"{tuple(baked_root.shape)}"
            )
        baked_root = baked_root + target_delta_root.to(device=dev, dtype=dtype)
    target.E_root.weight.copy_(baked_root)
    target.E_root.weight[ID_PAD].zero_()

    if sem_init_only:
        target.train(universal_model.training)
        return target

    active_ufeat: list[bool] | None = None
    if ufeat_counts is not None:
        raw_counts = (
            ufeat_counts.detach().cpu().numpy()
            if isinstance(ufeat_counts, torch.Tensor)
            else ufeat_counts
        )
        counts_np = np.asarray(raw_counts, dtype=np.int64).reshape(-1)
        if counts_np.size != universal_model.cfg.n_ufeat:
            raise ValueError(
                f"ufeat_counts length {counts_np.size} != n_ufeat={universal_model.cfg.n_ufeat}"
            )
        active_ufeat = [bool(c >= int(min_ufeat_count)) for c in counts_np.tolist()]

    tables = target_vocab_to_uv2_tables(target_vocab, uv2_inventory_map)
    pos_to_upos: list[int] = tables["pos_to_upos"]
    raw_morph_to_feats: list[tuple[int, ...]] = tables["morph_to_feats"]
    if active_ufeat is not None:
        morph_to_feats = [tuple(f for f in fs if active_ufeat[f]) for fs in raw_morph_to_feats]
    else:
        morph_to_feats = raw_morph_to_feats
    slot_to_uslot: list[int] = tables["slot_to_uslot"]
    ord_to_uord: list[int] = tables["ord_to_uord"]

    init_gen = torch.Generator(device="cpu")
    init_gen.manual_seed(0 if seed is None else int(seed))

    # 1. Bake universal embeddings into target matrices
    pos_idx = torch.tensor(pos_to_upos, dtype=torch.long, device=dev)
    target.E_pos.weight.copy_(universal_model.E_upos.weight[pos_idx])
    target.E_root_pos.weight.copy_(universal_model.E_root_upos.weight[pos_idx])

    target.E_morph.weight.zero_()
    unk_mid = target_vocab.morph_to_id.get(TOK_UNK, -1)
    feat_sig_counts: collections.Counter[tuple[int, ...]] = collections.Counter()
    for mid, feat_ids in enumerate(morph_to_feats):
        if mid > 0 and mid != unk_mid and feat_ids:
            feat_sig_counts[tuple(sorted(feat_ids))] += 1

    for mid, feat_ids in enumerate(morph_to_feats):
        if mid == 0 or mid == unk_mid:
            continue
        if feat_ids:
            idx = torch.tensor(feat_ids, dtype=torch.long, device=dev)
            scale = _compose_scale(len(feat_ids), compose_mode)
            vec = universal_model.E_ufeat.weight[idx].sum(dim=0) * scale
            if (
                leipzig_seed
                and tie_jitter_std > 0.0
                and feat_sig_counts[tuple(sorted(feat_ids))] > 1
            ):
                jitter = torch.randn(
                    (universal_model.cfg.d_model,),
                    generator=init_gen,
                    dtype=torch.float32,
                ).to(device=dev, dtype=dtype) * float(tie_jitter_std)
                vec = vec + jitter
            target.E_morph.weight[mid].copy_(vec)
        elif leipzig_seed and unmapped_std > 0.0:
            rnd = torch.randn(
                (universal_model.cfg.d_model,),
                generator=init_gen,
                dtype=torch.float32,
            ).to(device=dev, dtype=dtype) * float(unmapped_std)
            target.E_morph.weight[mid].copy_(rnd)

    slot_idx = torch.tensor(slot_to_uslot, dtype=torch.long, device=dev)
    target.E_slot.weight.copy_(universal_model.E_uslot.weight[slot_idx])

    ord_idx = torch.tensor(ord_to_uord, dtype=torch.long, device=dev)
    target.E_ord.weight.copy_(universal_model.E_uord.weight[ord_idx])

    # 2. Copy shared Transformer backbone 1:1 (including norm_eps)
    target.E_mask.copy_(universal_model.E_mask)
    target.emb_norm.load_state_dict(universal_model.emb_norm.state_dict())
    target.emb_norm.eps = universal_model.cfg.norm_eps
    target.final_norm.load_state_dict(universal_model.final_norm.state_dict())
    target.final_norm.eps = universal_model.cfg.norm_eps
    for i, blk in enumerate(universal_model.blocks):
        target.blocks[i].load_state_dict(blk.state_dict())
        target.blocks[i].norm1.eps = universal_model.cfg.norm_eps
        target.blocks[i].norm2.eps = universal_model.cfg.norm_eps
        if universal_model.cfg.qk_norm:
            if target.blocks[i].self_attn.q_norm is not None:
                target.blocks[i].self_attn.q_norm.eps = universal_model.cfg.norm_eps
            if target.blocks[i].self_attn.k_norm is not None:
                target.blocks[i].self_attn.k_norm.eps = universal_model.cfg.norm_eps

    # 3. Initialize target factored heads from universal heads
    target.pos_head.weight.copy_(universal_model.upos_head.weight[pos_idx])
    target.pos_head.bias.copy_(universal_model.upos_head.bias[pos_idx])
    target.root_proj.weight.copy_(universal_model.root_proj.weight)
    target.root_bias.zero_()

    # Zero-init final layers of residual conditioning MLPs so step-0 logits match
    # the universal heads exactly while keeping gradients live.
    target.cond_pos[2].weight.zero_()
    target.cond_pr[2].weight.zero_()

    if target.excl_head is not None:
        target.excl_head.weight.zero_()
        target.excl_head.bias.zero_()
        for (start, _end), (_sk, mids) in zip(
            target_vocab.excl_slices, target_vocab.excl_slots, strict=True
        ):
            for k, morph_key in enumerate(mids):
                row = start + 1 + k
                mid = target_vocab.morph_to_id.get(morph_key, 0)
                feat_ids = morph_to_feats[mid] if mid > 0 else ()
                if feat_ids:
                    idx = torch.tensor(feat_ids, dtype=torch.long, device=dev)
                    scale = _compose_scale(len(feat_ids), compose_mode)
                    target.excl_head.weight[row].copy_(
                        universal_model.ufeat_head.weight[idx].sum(dim=0) * scale
                    )
                    if leipzig_seed:
                        target.excl_head.bias[row].zero_()
                    else:
                        target.excl_head.bias[row].copy_(
                            universal_model.ufeat_head.bias[idx].sum(dim=0)
                        )
                elif leipzig_seed and unmapped_std > 0.0:
                    rnd_w = torch.randn(
                        (universal_model.cfg.d_model,),
                        generator=init_gen,
                        dtype=torch.float32,
                    ).to(device=dev, dtype=dtype) * float(unmapped_std)
                    target.excl_head.weight[row].copy_(rnd_w)
                    target.excl_head.bias[row].zero_()

    if target.rep_head is not None:
        target.rep_head.weight.zero_()
        target.rep_head.bias.zero_()
        for j, morph_key in enumerate(target_vocab.rep_morphs):
            mid = target_vocab.morph_to_id.get(morph_key, 0)
            feat_ids = morph_to_feats[mid] if mid > 0 else ()
            if feat_ids:
                idx = torch.tensor(feat_ids, dtype=torch.long, device=dev)
                scale = _compose_scale(len(feat_ids), compose_mode)
                target.rep_head.weight[j].copy_(
                    universal_model.ufeat_head.weight[idx].sum(dim=0) * scale
                )
                if leipzig_seed:
                    target.rep_head.bias[j].copy_(
                        universal_model.ufeat_head.bias[idx].mean(dim=0)
                    )
                else:
                    target.rep_head.bias[j].copy_(
                        universal_model.ufeat_head.bias[idx].sum(dim=0)
                    )
            elif leipzig_seed and unmapped_std > 0.0:
                rnd_w = torch.randn(
                    (universal_model.cfg.d_model,),
                    generator=init_gen,
                    dtype=torch.float32,
                ).to(device=dev, dtype=dtype) * float(unmapped_std)
                target.rep_head.weight[j].copy_(rnd_w)
                target.rep_head.bias[j].zero_()

    target.train(universal_model.training)
    return target


def export_universal_to_pgmlm1(
    universal_model: UniversalMorphEnhancer,
    target_vocab: MorphVocab,
    target_labse_vecs: torch.Tensor | np.ndarray,
    uv2_inventory_map: PanGlossUV2Inventory | Mapping[str, Any],
    out_path: str | Path,
    *,
    dtype: str = "i8",
    grammar_hash: bytes = ZERO_HASH,
    vocab_hash: bytes = ZERO_HASH,
    sem_init_only: bool = False,
    target_delta_root: torch.Tensor | None = None,
    max_seq_len: int | None = None,
    seed: int | None = None,
    ufeat_counts: Sequence[int] | np.ndarray | torch.Tensor | None = None,
    min_ufeat_count: int = 100,
    leipzig_seed: bool = False,
    affix_compose: str | None = None,
    unmapped_std: float = 0.02,
    tie_jitter_std: float = 0.005,
    validate: bool = True,
) -> dict[str, Any]:
    """Collapse ``UniversalMorphEnhancer`` and export a validated ``PGMLM1`` v1 file."""
    collapsed = collapse_to_target_enhancer(
        universal_model,
        target_vocab,
        target_labse_vecs,
        uv2_inventory_map,
        sem_init_only=sem_init_only,
        target_delta_root=target_delta_root,
        max_seq_len=max_seq_len,
        seed=seed,
        ufeat_counts=ufeat_counts,
        min_ufeat_count=min_ufeat_count,
        leipzig_seed=leipzig_seed,
        affix_compose=affix_compose,
        unmapped_std=unmapped_std,
        tie_jitter_std=tie_jitter_std,
    )
    cfg_d = vars(collapsed.cfg)
    tensors = extract_pgmlm1_tensors(collapsed.state_dict(), cfg_d)
    pconf = build_pgmlm1_config(
        cfg_d, tensors, target_vocab, norm_eps=universal_model.cfg.norm_eps
    )
    blob = serialize_pgmlm1(
        pconf,
        tensors,
        dtype=dtype,
        grammar_hash=grammar_hash,
        vocab_hash=vocab_hash,
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(blob)

    if validate:
        validate_pgmlm1(
            blob,
            expected_grammar_hash=grammar_hash,
            expected_vocab_hash=vocab_hash,
        )

    return {
        "bytes": len(blob),
        "dtype": dtype,
        "n_tensors": len(tensors),
        "mono_params": int(sum(int(v.size) for v in tensors.values())),
        "d_model": pconf.d_model,
        "n_layers": pconf.n_layers,
        "n_heads": pconf.n_heads,
        "d_ff": pconf.d_ff,
        "n_roots": pconf.n_roots,
        "n_pos": pconf.n_pos,
        "flags": pconf.flags,
        "sem_init_only": sem_init_only,
        "grammar_hash": grammar_hash.hex(),
        "vocab_hash": vocab_hash.hex(),
        "out": str(out),
    }
