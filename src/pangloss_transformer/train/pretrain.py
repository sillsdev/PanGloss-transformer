"""Universal morpheme-bundle transformer pretraining and WSD cooldown harness.

Supports both ``.safetensors`` shards produced by ``pg-transformer fast-shard``
and ``.pt`` shards storing pre-encoded readings. Stage 1 checkpoints natively
persist ``ufeat_counts`` so downstream target collapse and Tier-1 Leipzig-to-UFeat
seeding apply active-feature masking automatically without manual stamping.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import random
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..fast_parse.rust_frontend import read_safetensors
from ..models.universal_enhancer import (
    UniversalEnhancerConfig,
    UniversalMorphEnhancer,
)
from ..models.vocab import ID_UNK, SPECIAL_TOKS
from ..schema.pangloss_u_v2 import (
    SCHEMA_DIGEST,
    SCHEMA_VERSION,
    UFEAT_V2_DIM,
    UORD_VOCAB_SIZE,
    UPOS_TO_ID,
    USLOT_VOCAB_SIZE,
    validate_schema_identity,
)
from .finetune import (
    SampledRootSoftmax,
    WSDScheduler,
    enable_fast_cuda,
    length_bucketed_batches,
    maybe_compile,
    pad_bucket_len,
)

CKPT_FORMAT = "universal_enhancer_ckpt_v1"
logger = logging.getLogger(__name__)


def _infer_ckpt_schedule(ckpt: Mapping[str, Any]) -> str:
    """Infer training schedule ('wsd' or 'cosine') from checkpoint metadata."""
    ckpt_schedule = ckpt.get("schedule") or (ckpt.get("metrics") or {}).get("schedule")
    if ckpt_schedule is not None:
        return str(ckpt_schedule)
    sched_state = ckpt.get("scheduler_state") or {}
    if (
        ckpt.get("phase") == "stable"
        and sched_state.get("decay_start_step") is not None
        and sched_state.get("decay_style") == "cosine"
    ):
        return "cosine"
    return "wsd"


def _parse_int_list(raw: str | None) -> list[int]:
    if not raw:
        return []
    out: list[int] = []
    for part in raw.replace(",", " ").split():
        val = int(part)
        if val <= 0:
            raise ValueError(f"milestone must be positive, got {val}")
        out.append(val)
    return sorted(set(out))


def _resolve_device(device_str: str | None = None) -> torch.device:
    if device_str:
        return torch.device(device_str)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_csr_offsets(
    offsets: np.ndarray,
    expected_end: int,
    *,
    name: str,
    context: str,
) -> None:
    if offsets.ndim != 1 or offsets.shape[0] < 1:
        raise ValueError(f"{context}: {name} must be 1D non-empty, got shape {offsets.shape}")
    if int(offsets[0]) != 0:
        raise ValueError(f"{context}: {name}[0] must be 0, got {int(offsets[0])}")
    if int(offsets[-1]) != expected_end:
        raise ValueError(
            f"{context}: {name}[-1] must equal {expected_end}, got {int(offsets[-1])}"
        )
    if offsets.shape[0] > 1 and not bool(np.all(np.diff(offsets) >= 0)):
        raise ValueError(f"{context}: {name} must be monotonically non-decreasing")


def _validate_manifest_schema(manifest: Mapping[str, Any], context: str) -> None:
    schema_obj = manifest.get("schema") if isinstance(manifest.get("schema"), Mapping) else {}
    has_top_ver = "schema_version" in manifest
    has_nest_ver = "version" in schema_obj
    top_ver = manifest.get("schema_version") if has_top_ver else None
    nest_ver = schema_obj.get("version") if has_nest_ver else None
    if has_top_ver and has_nest_ver and top_ver != nest_ver:
        raise ValueError(
            f"{context}: conflicting schema_version ({top_ver!r}) vs schema.version ({nest_ver!r})"
        )
    has_top_dig = "schema_digest" in manifest
    has_nest_dig = "digest" in schema_obj
    top_dig = manifest.get("schema_digest") if has_top_dig else None
    nest_dig = schema_obj.get("digest") if has_nest_dig else None
    if has_top_dig and has_nest_dig and top_dig != nest_dig:
        raise ValueError(
            f"{context}: conflicting schema_digest ({top_dig!r}) vs schema.digest ({nest_dig!r})"
        )
    eff_ver = top_ver if has_top_ver else nest_ver
    eff_dig = top_dig if has_top_dig else nest_dig
    validate_schema_identity(eff_ver, eff_dig, context=context)


def _list_shard_paths(data_dir: str | Path) -> list[Path]:
    d = Path(data_dir)
    manifest_path = d / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        _validate_manifest_schema(manifest, str(manifest_path))
        entries = manifest.get("shards") or []
        paths: list[Path] = []
        for e in entries:
            if isinstance(e, Mapping):
                fname = e.get("filename") or e.get("file")
                if not fname:
                    raise KeyError(
                        f"manifest shard entry missing 'filename' (or 'file'): {e!r}"
                    )
                paths.append(d / str(fname))
            else:
                paths.append(d / str(e))
        if paths:
            return paths
    st_paths = sorted(d.glob("shard_*.safetensors"))
    if st_paths:
        return st_paths
    pt_paths = sorted(d.glob("shard_*.pt"))
    if pt_paths:
        return pt_paths
    raise FileNotFoundError(f"no shard_*.safetensors or shard_*.pt files found in {d}")


def _load_root_vocab(data_dir: str | Path) -> dict[str, Any]:
    path = Path(data_dir) / "root_vocab.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing root_vocab.json in {data_dir}")
    data = json.loads(path.read_text(encoding="utf-8"))
    validate_schema_identity(
        data.get("schema_version") if "schema_version" in data else None,
        data.get("schema_digest") if "schema_digest" in data else None,
        context=str(path),
    )
    specials = (
        data["special_tokens"]
        if "special_tokens" in data
        else (data["special_toks"] if "special_toks" in data else None)
    )
    if specials is not None and tuple(specials) != SPECIAL_TOKS:
        raise ValueError(
            f"{path}: special tokens mismatch: got {tuple(specials)!r}, expected {SPECIAL_TOKS!r}"
        )
    token_to_id = data.get("token_to_id")
    if isinstance(token_to_id, Mapping):
        for idx, tok in enumerate(SPECIAL_TOKS):
            if tok in token_to_id and int(token_to_id[tok]) != idx:
                raise ValueError(
                    f"{path}: special token {tok!r} has id {token_to_id[tok]!r}, expected {idx}"
                )
    tokens = data.get("tokens")
    if isinstance(tokens, Sequence) and not isinstance(tokens, (str, bytes)):
        if len(tokens) >= len(SPECIAL_TOKS) and tuple(tokens[: len(SPECIAL_TOKS)]) != SPECIAL_TOKS:
            raise ValueError(
                f"{path}: tokens prefix mismatch: "
                f"got {tuple(tokens[: len(SPECIAL_TOKS)])!r}, expected {SPECIAL_TOKS!r}"
            )
    if "vocab_size" not in data:
        if "token_to_id" in data:
            data["vocab_size"] = len(data["token_to_id"])
        elif "tokens" in data:
            data["vocab_size"] = len(data["tokens"])
        elif "id_to_lemma" in data:
            data["vocab_size"] = len(data["id_to_lemma"])
    if "freqs" not in data:
        logger.warning(
            "root_vocab.json in %s lacks 'freqs'; falling back to uniform negative proposal",
            data_dir,
        )
        data["freqs"] = [1] * int(data["vocab_size"])
    return data


def _mock_labse_table(vocab_size: int, sem_dim: int, *, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    table = torch.randn((vocab_size, sem_dim), generator=gen, dtype=torch.float32)
    norms = table.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    table = table / norms
    if vocab_size > 0:
        table[0].zero_()
    return table


def _select_special_exclude_ids(root_vocab: Mapping[str, Any]) -> list[int]:
    specials = root_vocab.get("special_toks") or root_vocab.get("special_tokens")
    n_special = len(specials) if specials is not None else len(SPECIAL_TOKS)
    return list(range(n_special))


def _normalize_counts(
    counts: Sequence[int] | np.ndarray | torch.Tensor,
    *,
    n_items: int,
    name: str,
) -> torch.Tensor:
    if isinstance(counts, torch.Tensor):
        counts_t = counts.detach().cpu().to(dtype=torch.int64).reshape(-1).clone()
    else:
        counts_t = torch.as_tensor(np.asarray(counts, dtype=np.int64).reshape(-1))
    if counts_t.numel() != n_items:
        raise ValueError(f"{name} length {counts_t.numel()} != {n_items}")
    return counts_t


def _normalize_ufeat_counts(
    ufeat_counts: Sequence[int] | np.ndarray | torch.Tensor,
    *,
    n_ufeat: int,
) -> torch.Tensor:
    return _normalize_counts(ufeat_counts, n_items=n_ufeat, name="ufeat_counts")


def compute_shard_counts(
    data_dir: str | Path,
    *,
    n_ufeat: int = UFEAT_V2_DIM,
    n_uslot: int = USLOT_VOCAB_SIZE,
    n_uord: int = UORD_VOCAB_SIZE,
) -> dict[str, np.ndarray]:
    """Count occurrences of ``UFEAT_V2``, ``USLOT_12``, and ``UORD_11`` across shards."""
    shard_paths = _list_shard_paths(data_dir)
    ufeat_counts = np.zeros((n_ufeat,), dtype=np.int64)
    uslot_counts = np.zeros((n_uslot,), dtype=np.int64)
    uord_counts = np.zeros((n_uord,), dtype=np.int64)
    for sp in shard_paths:
        if sp.suffix == ".safetensors":
            tensors, meta = read_safetensors(sp, return_metadata=True)
            validate_schema_identity(
                meta.get("schema_version"),
                meta.get("schema_digest"),
                context=str(sp),
            )
            f = np.asarray(tensors["ufeat_ids"], dtype=np.int64).ravel()
            if "aff_slot_ids" in tensors:
                s = np.asarray(tensors["aff_slot_ids"], dtype=np.int64).ravel()
                s = s[(s >= 0) & (s < n_uslot)]
                if s.size > 0:
                    uslot_counts += np.bincount(s, minlength=n_uslot)
            if "aff_ord_ids" in tensors:
                o = np.asarray(tensors["aff_ord_ids"], dtype=np.int64).ravel()
                o = o[(o >= 0) & (o < n_uord)]
                if o.size > 0:
                    uord_counts += np.bincount(o, minlength=n_uord)
        else:
            data = torch.load(str(sp), map_location="cpu", weights_only=True)
            f = data["rd_aff_feat_ids"].numpy().ravel()
            mask = data["rd_aff_mask"].numpy().astype(bool)
            if "rd_aff_slot" in data:
                s = data["rd_aff_slot"].numpy()[mask].astype(np.int64).ravel()
                s = s[(s >= 0) & (s < n_uslot)]
                if s.size > 0:
                    uslot_counts += np.bincount(s, minlength=n_uslot)
            if "rd_aff_ord" in data:
                o = data["rd_aff_ord"].numpy()[mask].astype(np.int64).ravel()
                o = o[(o >= 0) & (o < n_uord)]
                if o.size > 0:
                    uord_counts += np.bincount(o, minlength=n_uord)
        f = f[(f >= 0) & (f < n_ufeat)]
        if f.size > 0:
            ufeat_counts += np.bincount(f, minlength=n_ufeat)
    return {
        "ufeat_counts": ufeat_counts,
        "uslot_counts": uslot_counts,
        "uord_counts": uord_counts,
    }


def compute_shard_ufeat_counts(
    data_dir: str | Path,
    *,
    n_ufeat: int = UFEAT_V2_DIM,
) -> np.ndarray:
    """Count occurrences of each ``UFEAT_V2`` atom across shards in ``data_dir``."""
    return compute_shard_counts(data_dir, n_ufeat=n_ufeat)["ufeat_counts"]


def _validate_optional_wd(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name}={value!r} must be a non-negative float, not bool")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name}={value} must be finite and >= 0")
    return val


def _validate_ffn_weight_decay(ffn_weight_decay: float | None) -> float | None:
    return _validate_optional_wd(ffn_weight_decay, "ffn_weight_decay")


def _validate_embed_weight_decay(embed_weight_decay: float | None) -> float | None:
    return _validate_optional_wd(embed_weight_decay, "embed_weight_decay")


def _validate_attn_weight_decay(attn_weight_decay: float | None) -> float | None:
    return _validate_optional_wd(attn_weight_decay, "attn_weight_decay")


def _validate_cooldown_wd_scale(cooldown_wd_scale: float) -> float:
    if isinstance(cooldown_wd_scale, bool):
        raise ValueError(
            f"cooldown_wd_scale={cooldown_wd_scale!r} must be a non-negative float, not bool"
        )
    val = float(cooldown_wd_scale)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"cooldown_wd_scale={cooldown_wd_scale} must be finite and >= 0")
    return val


def _infer_ckpt_group_weight_decay(
    ckpt: Mapping[str, Any], *, metric_key: str, group_name: str
) -> float | None:
    raw = (ckpt.get("metrics") or {}).get(metric_key)
    if raw is not None:
        return _validate_optional_wd(raw, metric_key)
    opt_state = ckpt.get("optimizer_state") or {}
    for pg in opt_state.get("param_groups") or ():
        if isinstance(pg, Mapping) and pg.get("group_name") == group_name:
            return _validate_optional_wd(pg.get("weight_decay"), metric_key)
    return None


def _infer_ckpt_ffn_weight_decay(ckpt: Mapping[str, Any]) -> float | None:
    """Infer ``ffn_weight_decay`` from checkpoint metrics or optimizer param groups."""
    return _infer_ckpt_group_weight_decay(
        ckpt, metric_key="ffn_weight_decay", group_name="ffn_decay"
    )


def _infer_ckpt_embed_weight_decay(ckpt: Mapping[str, Any]) -> float | None:
    """Infer ``embed_weight_decay`` from checkpoint metrics or optimizer param groups."""
    return _infer_ckpt_group_weight_decay(
        ckpt, metric_key="embed_weight_decay", group_name="embed_decay"
    )


def _infer_ckpt_attn_weight_decay(ckpt: Mapping[str, Any]) -> float | None:
    """Infer ``attn_weight_decay`` from checkpoint metrics or optimizer param groups."""
    return _infer_ckpt_group_weight_decay(
        ckpt, metric_key="attn_weight_decay", group_name="attn_decay"
    )


def _load_optimizer_and_scheduler_state(
    optimizer: torch.optim.Optimizer,
    scheduler: WSDScheduler,
    opt_state: Mapping[str, Any],
    sched_state: Mapping[str, Any],
    model: UniversalMorphEnhancer,
    *,
    saved_ffn_wd: float | None,
    target_lr: float,
    target_wd: float,
    target_ffn_wd: float | None,
    saved_embed_wd: float | None = None,
    saved_attn_wd: float | None = None,
    target_embed_wd: float | None = None,
    target_attn_wd: float | None = None,
) -> None:
    """Load optimizer/scheduler states, migrating AdamW groups if WD splits changed."""
    saved_pgs = opt_state.get("param_groups", [])
    saved_group_names = [pg.get("group_name") for pg in saved_pgs]
    target_group_names = [pg.get("group_name") for pg in optimizer.param_groups]
    same_layout = (
        len(saved_pgs) == len(optimizer.param_groups)
        and saved_group_names == target_group_names
        and all(
            len(spg["params"]) == len(tpg["params"])
            for spg, tpg in zip(saved_pgs, optimizer.param_groups, strict=True)
        )
    )
    if same_layout:
        optimizer.load_state_dict(dict(opt_state))
        scheduler.load_state_dict(sched_state)
    else:
        old_groups = model.param_groups(
            lr=target_lr,
            weight_decay=target_wd,
            ffn_weight_decay=saved_ffn_wd,
            embed_weight_decay=saved_embed_wd,
            attn_weight_decay=saved_attn_wd,
        )
        saved_base_lrs = list(sched_state.get("base_lrs", []))
        if (
            len(old_groups) != len(saved_pgs)
            or len(saved_base_lrs) != len(saved_pgs)
            or any(
                len(og["params"]) != len(sg["params"])
                for og, sg in zip(old_groups, saved_pgs, strict=True)
            )
        ):
            # Fall back to PyTorch's standard error message for unexpected mismatches.
            optimizer.load_state_dict(dict(opt_state))
            scheduler.load_state_dict(sched_state)
            return
        old_info_by_id: dict[int, tuple[int, Mapping[str, Any], float]] = {}
        for og, sg, old_blr in zip(old_groups, saved_pgs, saved_base_lrs, strict=True):
            for p, pid in zip(og["params"], sg["params"], strict=True):
                old_info_by_id[id(p)] = (pid, sg, float(old_blr))
        saved_states = opt_state.get("state", {})
        new_pgs: list[dict[str, Any]] = []
        new_states: dict[int, Any] = {}
        new_base_lrs: list[float] = []
        cursor = 0
        for pg in optimizer.param_groups:
            if not pg["params"]:
                continue
            _, first_old_sg, first_old_blr = old_info_by_id[id(pg["params"][0])]
            new_ids: list[int] = []
            for p in pg["params"]:
                old_pid, _, _ = old_info_by_id[id(p)]
                if old_pid in saved_states:
                    new_states[cursor] = saved_states[old_pid]
                new_ids.append(cursor)
                cursor += 1
            pg_copy = {k: v for k, v in first_old_sg.items() if k not in ("params", "group_name")}
            if pg.get("group_name") is not None:
                pg_copy["group_name"] = pg["group_name"]
            pg_copy["params"] = new_ids
            new_pgs.append(pg_copy)
            new_base_lrs.append(first_old_blr)
        optimizer.load_state_dict({"state": new_states, "param_groups": new_pgs})
        scheduler.load_state_dict(sched_state)
        scheduler.base_lrs = new_base_lrs

    target_overrides: dict[str, float] = {}
    if target_ffn_wd is not None:
        target_overrides["ffn_decay"] = float(target_ffn_wd)
    if target_embed_wd is not None:
        target_overrides["embed_decay"] = float(target_embed_wd)
    if target_attn_wd is not None:
        target_overrides["attn_decay"] = float(target_attn_wd)
    if target_overrides:
        for pg in optimizer.param_groups:
            gname = pg.get("group_name")
            if gname in target_overrides:
                pg["weight_decay"] = target_overrides[gname]


def _make_adamw(
    param_groups: Sequence[dict[str, Any]],
    *,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    is_cuda: bool = False,
) -> torch.optim.AdamW:
    return torch.optim.AdamW(list(param_groups), betas=betas, eps=eps, fused=is_cuda)


def _save_pretrain_checkpoint(
    path: Path,
    *,
    phase: str,
    schedule: str = "wsd",
    model: UniversalMorphEnhancer,
    optimizer: torch.optim.Optimizer,
    scheduler: WSDScheduler,
    step: int,
    sents_seen: int,
    tokens_seen: int = 0,
    epoch: int,
    shard_cursor: int,
    batch_cursor: int,
    saved_milestones: Sequence[int],
    saved_wsd_milestones: Sequence[int] = (),
    seed: int,
    py_rng: random.Random,
    data_dir: str,
    ufeat_counts: Sequence[int] | np.ndarray | torch.Tensor | None = None,
    uslot_counts: Sequence[int] | np.ndarray | torch.Tensor | None = None,
    uord_counts: Sequence[int] | np.ndarray | torch.Tensor | None = None,
    metrics: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Save a resumable universal pretraining checkpoint with native schema counts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_model = getattr(model, "_orig_mod", model)
    payload: dict[str, Any] = {
        "format": CKPT_FORMAT,
        "schema_version": SCHEMA_VERSION,
        "schema_digest": SCHEMA_DIGEST,
        "phase": phase,
        "schedule": str(schedule),
        "cfg": asdict(raw_model.cfg),
        "model_state": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "step": int(step),
        "sents_seen": int(sents_seen),
        "tokens_seen": int(tokens_seen),
        "epoch": int(epoch),
        "shard_cursor": int(shard_cursor),
        "batch_cursor": int(batch_cursor),
        "saved_milestones": list(saved_milestones),
        "saved_wsd_milestones": list(saved_wsd_milestones),
        "seed": int(seed),
        "rng_state_torch": torch.get_rng_state(),
        "rng_state_py": py_rng.getstate(),
        "data_dir": str(data_dir),
        "metrics": dict(metrics) if metrics else {},
        "saved_utc": datetime.now(UTC).isoformat(),
    }
    if ufeat_counts is not None:
        payload["ufeat_counts"] = _normalize_counts(
            ufeat_counts, n_items=raw_model.cfg.n_ufeat, name="ufeat_counts"
        )
    if uslot_counts is not None:
        payload["uslot_counts"] = _normalize_counts(
            uslot_counts, n_items=raw_model.cfg.n_uslot, name="uslot_counts"
        )
    if uord_counts is not None:
        payload["uord_counts"] = _normalize_counts(
            uord_counts, n_items=raw_model.cfg.n_uord, name="uord_counts"
        )
    if raw_model._delta_root_map is not None:
        payload["delta_root_map"] = raw_model._delta_root_map.detach().cpu()
    if torch.cuda.is_available():
        payload["rng_state_cuda"] = torch.cuda.get_rng_state().cpu()
    if extra:
        payload["extra"] = dict(extra)
    torch.save(payload, str(path))
    return path


def load_universal_checkpoint(
    ckpt_path: str | Path,
    *,
    device: torch.device | str = "cpu",
) -> tuple[UniversalMorphEnhancer, dict[str, Any]]:
    """Load a saved ``UniversalMorphEnhancer`` checkpoint and its full metadata dict."""
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if "cfg" not in ckpt or "model_state" not in ckpt:
        raise ValueError(f"invalid universal checkpoint {ckpt_path}: missing cfg/model_state")
    validate_schema_identity(
        ckpt.get("schema_version"),
        ckpt.get("schema_digest"),
        context=str(ckpt_path),
    )
    cfg = UniversalEnhancerConfig(**ckpt["cfg"])
    model = UniversalMorphEnhancer(cfg).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    if ckpt.get("delta_root_map") is not None:
        model.set_delta_root_map(ckpt["delta_root_map"])
    return model, ckpt


# ---------------------------------------------------------------------------------------------
# Shard Loader & CPU Batch Collator (supports .safetensors and .pt)
# ---------------------------------------------------------------------------------------------
class ShardBatchDataset:
    """In-memory view of one ``shard_*.safetensors`` or ``shard_*.pt`` file."""

    def __init__(self, shard_path: str | Path) -> None:
        self.path = Path(shard_path)
        if self.path.suffix == ".safetensors":
            self._init_from_safetensors(self.path)
        else:
            self._init_from_pt(self.path)
        self.sent_lens: list[int] = (
            self.sent_tok_offsets[1:] - self.sent_tok_offsets[:-1]
        ).tolist()

    def _init_from_safetensors(self, path: Path) -> None:
        tensors, meta = read_safetensors(path, return_metadata=True)
        validate_schema_identity(
            meta.get("schema_version"),
            meta.get("schema_digest"),
            context=str(path),
        )
        fmt = meta.get("format", "pg-uv2-shard-v1")
        self.shard_format = fmt

        sent_offs = np.asarray(tensors["sent_offsets"], dtype=np.int64)
        root_ids = np.asarray(tensors["root_ids"], dtype=np.int64)
        upos_ids = np.asarray(tensors["upos_ids"], dtype=np.int64)
        ufeat_ids = np.asarray(tensors["ufeat_ids"], dtype=np.int64)
        ufeat_offs = np.asarray(tensors["ufeat_offsets"], dtype=np.int64)

        n_toks = int(root_ids.shape[0])
        self.n_sents = int(sent_offs.shape[0]) - 1
        self.n_tokens = n_toks
        self.n_readings = n_toks
        ctx = str(path)
        _validate_csr_offsets(sent_offs, n_toks, name="sent_offsets", context=ctx)
        _validate_csr_offsets(
            ufeat_offs, int(ufeat_ids.shape[0]), name="ufeat_offsets", context=ctx
        )
        if ufeat_offs.shape != (n_toks + 1,):
            raise ValueError(
                f"{ctx}: ufeat_offsets shape {ufeat_offs.shape} != ({n_toks + 1},)"
            )

        v2_keys = ("aff_offsets", "aff_slot_ids", "aff_ord_ids", "aff_feat_offsets")
        has_v2 = all(k in tensors for k in v2_keys)
        if fmt == "pg-uv2-shard-v2" and not has_v2:
            missing = [k for k in v2_keys if k not in tensors]
            raise ValueError(f"{path}: pg-uv2-shard-v2 missing required tensors {missing}")

        if has_v2:
            root_upos_ids = (
                np.asarray(tensors["root_upos_ids"], dtype=np.int64)
                if "root_upos_ids" in tensors
                else upos_ids
            )
            aff_offs = np.asarray(tensors["aff_offsets"], dtype=np.int64)
            aff_slot_ids = np.asarray(tensors["aff_slot_ids"], dtype=np.int64)
            aff_ord_ids = np.asarray(tensors["aff_ord_ids"], dtype=np.int64)
            aff_feat_offs = np.asarray(tensors["aff_feat_offsets"], dtype=np.int64)

            if aff_offs.shape != (n_toks + 1,):
                raise ValueError(
                    f"{path}: aff_offsets shape {aff_offs.shape} != ({n_toks + 1},)"
                )
            n_aff = int(aff_slot_ids.shape[0])
            if aff_ord_ids.shape != (n_aff,):
                raise ValueError(
                    f"{path}: aff_ord_ids shape {aff_ord_ids.shape} != ({n_aff},)"
                )
            if aff_feat_offs.shape != (n_aff + 1,):
                raise ValueError(
                    f"{path}: aff_feat_offsets shape {aff_feat_offs.shape} != ({n_aff + 1},)"
                )
            if root_upos_ids.shape != (n_toks,):
                raise ValueError(
                    f"{path}: root_upos_ids shape {root_upos_ids.shape} != ({n_toks},)"
                )
            _validate_csr_offsets(aff_offs, n_aff, name="aff_offsets", context=ctx)
            _validate_csr_offsets(
                aff_feat_offs, int(ufeat_ids.shape[0]), name="aff_feat_offsets", context=ctx
            )
            if not np.array_equal(aff_feat_offs[aff_offs], ufeat_offs):
                raise ValueError(
                    f"{ctx}: aff_feat_offsets[aff_offsets] != ufeat_offsets"
                )
            if n_aff > 0:
                if int(aff_slot_ids.min()) < 0 or int(aff_slot_ids.max()) >= USLOT_VOCAB_SIZE:
                    raise ValueError(
                        f"{ctx}: aff_slot_ids out of range [0, {USLOT_VOCAB_SIZE})"
                    )
                if int(aff_ord_ids.min()) < 0 or int(aff_ord_ids.max()) >= UORD_VOCAB_SIZE:
                    raise ValueError(
                        f"{ctx}: aff_ord_ids out of range [0, {UORD_VOCAB_SIZE})"
                    )

            max_aff_raw = int(np.max(aff_offs[1:] - aff_offs[:-1])) if n_toks > 0 else 0
            max_f_raw = int(np.max(aff_feat_offs[1:] - aff_feat_offs[:-1])) if n_aff > 0 else 0
            self.max_aff = max(1, max_aff_raw)
            self.max_feats = max(1, max_f_raw)

            rd_aff_feat = np.full((n_toks, self.max_aff, self.max_feats), -1, dtype=np.int64)
            rd_aff_slot = np.zeros((n_toks, self.max_aff), dtype=np.int64)
            rd_aff_ord = np.zeros((n_toks, self.max_aff), dtype=np.int64)
            rd_aff_mask = np.zeros((n_toks, self.max_aff), dtype=bool)
            for ti in range(n_toks):
                a0 = int(aff_offs[ti])
                a1 = int(aff_offs[ti + 1])
                for ai, a in enumerate(range(a0, a1)):
                    rd_aff_slot[ti, ai] = int(aff_slot_ids[a])
                    rd_aff_ord[ti, ai] = int(aff_ord_ids[a])
                    rd_aff_mask[ti, ai] = True
                    f0 = int(aff_feat_offs[a])
                    f1 = int(aff_feat_offs[a + 1])
                    if f1 > f0:
                        rd_aff_feat[ti, ai, : f1 - f0] = ufeat_ids[f0:f1]

            self.sent_tok_offsets = sent_offs
            self.tok_rd_offsets = np.arange(n_toks + 1, dtype=np.int64)
            self.tok_tgt_rid = np.arange(n_toks, dtype=np.int64)
            self.rd_root_id = root_ids
            self.rd_upos_id = upos_ids
            self.rd_root_upos_id = root_upos_ids
            self.rd_aff_feat_ids = rd_aff_feat
            self.rd_aff_slot = rd_aff_slot
            self.rd_aff_ord = rd_aff_ord
            self.rd_aff_mask = rd_aff_mask
            return

        # Backward-compatible reader for legacy pg-uv2-shard-v1 flat shards.
        self.max_aff = 1
        max_f = int(np.max(ufeat_offs[1:] - ufeat_offs[:-1])) if n_toks > 0 else 0
        self.max_feats = max(1, max_f)
        rd_aff_feat = np.full((n_toks, 1, self.max_feats), -1, dtype=np.int64)
        for ti in range(n_toks):
            a = int(ufeat_offs[ti])
            b = int(ufeat_offs[ti + 1])
            if b > a:
                rd_aff_feat[ti, 0, : b - a] = ufeat_ids[a:b]

        self.sent_tok_offsets = sent_offs
        self.tok_rd_offsets = np.arange(n_toks + 1, dtype=np.int64)
        self.tok_tgt_rid = np.arange(n_toks, dtype=np.int64)
        self.rd_root_id = root_ids
        self.rd_upos_id = upos_ids
        self.rd_root_upos_id = upos_ids
        self.rd_aff_feat_ids = rd_aff_feat
        self.rd_aff_slot = np.zeros((n_toks, 1), dtype=np.int64)
        self.rd_aff_ord = np.zeros((n_toks, 1), dtype=np.int64)
        self.rd_aff_mask = np.any(rd_aff_feat >= 0, axis=2)

    def _init_from_pt(self, path: Path) -> None:
        data = torch.load(str(path), map_location="cpu", weights_only=True)
        self.n_sents = int(data["n_sents"])
        self.n_tokens = int(data["n_tokens"])
        self.n_readings = int(data["n_readings"])
        self.max_aff = int(data["max_aff"])
        self.max_feats = int(data["max_feats"])

        self.sent_tok_offsets = data["sent_tok_offsets"].numpy()
        self.tok_rd_offsets = data["tok_rd_offsets"].numpy()
        self.tok_tgt_rid = data["tok_tgt_rid"].numpy()
        self.rd_root_id = data["rd_root_id"].numpy()
        self.rd_upos_id = data["rd_upos_id"].numpy()
        self.rd_root_upos_id = data["rd_root_upos_id"].numpy()
        self.rd_aff_feat_ids = data["rd_aff_feat_ids"].numpy()
        self.rd_aff_slot = data["rd_aff_slot"].numpy()
        self.rd_aff_ord = data["rd_aff_ord"].numpy()
        self.rd_aff_mask = data["rd_aff_mask"].numpy()

    def collate_batch(
        self,
        sent_indices: Sequence[int],
        *,
        device: torch.device,
        mask_prob: float = 0.15,
        context_noise_prob: float = 0.0,
        max_seq_len: int = 128,
        py_rng: random.Random,
        pad_to_bucket: bool = False,
        fixed_buckets: tuple[int, ...] = (32, 64, 96, 128),
    ) -> dict[str, Any]:
        """Collate a batch of sentences on CPU with zero CUDA synchronization."""
        if not (0.0 <= context_noise_prob <= 1.0):
            raise ValueError(
                f"context_noise_prob={context_noise_prob} must be in [0, 1]"
            )
        b_sz = len(sent_indices)
        raw_max_t = max(min(self.sent_lens[i], max_seq_len) for i in sent_indices)
        t_b = pad_bucket_len(raw_max_t, fixed_buckets) if pad_to_bucket else raw_max_t
        t_b = min(max(1, t_b), max_seq_len)

        valid_mask = np.zeros((b_sz, t_b), dtype=bool)
        masked_pos = np.zeros((b_sz, t_b), dtype=bool)
        tgt_root_ids = np.zeros((b_sz, t_b), dtype=np.int64)
        tgt_upos_ids = np.zeros((b_sz, t_b), dtype=np.int64)
        tgt_ufeat = np.zeros((b_sz, t_b, UFEAT_V2_DIM), dtype=np.float32)

        tok_pos_list: list[int] = []
        tok_w_list: list[float] = []
        ctx_rids: list[int] = []
        valid_coords: list[tuple[int, int]] = []

        s_offs = self.sent_tok_offsets
        t_offs = self.tok_rd_offsets
        t_tgt = self.tok_tgt_rid
        rd_root = self.rd_root_id
        rd_upos = self.rd_upos_id
        rd_aff_feat = self.rd_aff_feat_ids

        for bi, si in enumerate(sent_indices):
            ts = int(s_offs[si])
            te = min(int(s_offs[si + 1]), ts + t_b)
            slen = te - ts
            if slen <= 0:
                continue
            valid_mask[bi, :slen] = True
            for ti in range(slen):
                if py_rng.random() < mask_prob:
                    masked_pos[bi, ti] = True
                valid_coords.append((bi, ti))

        if not masked_pos.any() and valid_coords:
            bi0, ti0 = py_rng.choice(valid_coords)
            masked_pos[bi0, ti0] = True

        for bi, si in enumerate(sent_indices):
            ts = int(s_offs[si])
            te = min(int(s_offs[si + 1]), ts + t_b)
            for ti in range(te - ts):
                tid = ts + ti
                if masked_pos[bi, ti]:
                    gold_rid = int(t_tgt[tid])
                    tgt_root_ids[bi, ti] = int(rd_root[gold_rid])
                    tgt_upos_ids[bi, ti] = int(rd_upos[gold_rid])
                    f_mat = rd_aff_feat[gold_rid]
                    for j in range(f_mat.shape[0]):
                        row = f_mat[j]
                        for fi in range(row.shape[0]):
                            fid = int(row[fi])
                            if 0 <= fid < UFEAT_V2_DIM:
                                tgt_ufeat[bi, ti, fid] = 1.0
                else:
                    rs = int(t_offs[tid])
                    re_ = int(t_offs[tid + 1])
                    nr = re_ - rs
                    if nr > 0:
                        w = 1.0 / float(nr)
                        flat_pos = bi * t_b + ti
                        for rid in range(rs, re_):
                            tok_pos_list.append(flat_pos)
                            tok_w_list.append(w)
                            ctx_rids.append(rid)

        non_block = device.type == "cuda"
        if ctx_rids:
            rid_arr = np.asarray(ctx_rids, dtype=np.int64)
            c_root = self.rd_root_id[rid_arr].astype(np.int64, copy=False)
            c_upos = self.rd_upos_id[rid_arr].astype(np.int64, copy=False)
            c_root_upos = self.rd_root_upos_id[rid_arr].astype(np.int64, copy=False)
            c_aff_feat = self.rd_aff_feat_ids[rid_arr].astype(np.int64, copy=False)
            c_aff_slot = self.rd_aff_slot[rid_arr].astype(np.int64, copy=False)
            c_aff_ord = self.rd_aff_ord[rid_arr].astype(np.int64, copy=False)
            c_aff_mask = self.rd_aff_mask[rid_arr]
            if context_noise_prob > 0.0:
                unk_upos = int(UPOS_TO_ID["UNK"])
                n_special = len(SPECIAL_TOKS)
                elig_idx = np.flatnonzero(c_root >= n_special)
                if elig_idx.size > 0:
                    np_rng = np.random.default_rng(py_rng.getrandbits(64))
                    if context_noise_prob >= 1.0:
                        noisy_idx = elig_idx
                    else:
                        noisy_idx = elig_idx[np_rng.random(elig_idx.size) < context_noise_prob]
                    if noisy_idx.size > 0:
                        unk_idx = noisy_idx[np_rng.random(noisy_idx.size) < 0.5]
                        if unk_idx.size > 0:
                            c_root[unk_idx] = ID_UNK
                            c_upos[unk_idx] = unk_upos
                            c_root_upos[unk_idx] = unk_upos
                        # Drop affix features for both UNK-replace and feat-drop modes.
                        c_aff_feat[noisy_idx] = -1
                        c_aff_slot[noisy_idx] = 0
                        c_aff_ord[noisy_idx] = 0
                        c_aff_mask[noisy_idx] = False
            readings = {
                "root_id": torch.from_numpy(c_root).to(device, non_blocking=non_block),
                "upos_id": torch.from_numpy(c_upos).to(device, non_blocking=non_block),
                "root_upos_id": torch.from_numpy(c_root_upos).to(device, non_blocking=non_block),
                "aff_feat_ids": torch.from_numpy(c_aff_feat).to(device, non_blocking=non_block),
                "aff_slot": torch.from_numpy(c_aff_slot).to(device, non_blocking=non_block),
                "aff_ord": torch.from_numpy(c_aff_ord).to(device, non_blocking=non_block),
                "aff_mask": torch.from_numpy(c_aff_mask).to(device, non_blocking=non_block),
            }
            tok_pos = torch.tensor(tok_pos_list, dtype=torch.long).to(
                device, non_blocking=non_block
            )
            tok_weights = torch.tensor(tok_w_list, dtype=torch.float32).to(
                device, non_blocking=non_block
            )
        else:
            k_aff = max(1, self.max_aff)
            k_f = max(1, self.max_feats)
            readings = {
                "root_id": torch.zeros((0,), dtype=torch.long, device=device),
                "upos_id": torch.zeros((0,), dtype=torch.long, device=device),
                "root_upos_id": torch.zeros((0,), dtype=torch.long, device=device),
                "aff_feat_ids": torch.full((0, k_aff, k_f), -1, dtype=torch.long, device=device),
                "aff_slot": torch.zeros((0, k_aff), dtype=torch.long, device=device),
                "aff_ord": torch.zeros((0, k_aff), dtype=torch.long, device=device),
                "aff_mask": torch.zeros((0, k_aff), dtype=torch.bool, device=device),
            }
            tok_pos = torch.zeros((0,), dtype=torch.long, device=device)
            tok_weights = torch.zeros((0,), dtype=torch.float32, device=device)

        return {
            "B": b_sz,
            "T": t_b,
            "valid_mask": torch.from_numpy(valid_mask).to(device, non_blocking=non_block),
            "masked_pos": torch.from_numpy(masked_pos).to(device, non_blocking=non_block),
            "tok_pos": tok_pos,
            "tok_weights": tok_weights,
            "readings": readings,
            "tgt_root_ids": torch.from_numpy(tgt_root_ids).to(device, non_blocking=non_block),
            "tgt_upos_ids": torch.from_numpy(tgt_upos_ids).to(device, non_blocking=non_block),
            "tgt_ufeat": torch.from_numpy(tgt_ufeat).to(device, non_blocking=non_block),
        }


def _load_labse_table(
    labse_path: str | Path | None,
    vocab_size: int,
    sem_dim: int,
    device: torch.device,
    *,
    mock_labse: bool = False,
) -> torch.Tensor:
    if mock_labse:
        return _mock_labse_table(vocab_size, sem_dim).to(device)
    if labse_path is None:
        raise ValueError("missing --labse-table (pass --mock-labse for synthetic CPU runs)")
    table = torch.load(str(labse_path), map_location=device, weights_only=True).to(
        dtype=torch.float32
    )
    if table.shape != (vocab_size, sem_dim):
        raise ValueError(f"labse_table shape {tuple(table.shape)} != ({vocab_size}, {sem_dim})")
    return table


# ---------------------------------------------------------------------------------------------
# Shared Pretrain / Cooldown Execution Engine
# ---------------------------------------------------------------------------------------------
def _run_wsd_training_loop(
    *,
    phase: str,
    model: UniversalMorphEnhancer,
    train_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: WSDScheduler,
    sampler: SampledRootSoftmax,
    labse_table: torch.Tensor,
    shard_paths: list[Path],
    exclude_ids: list[int],
    device: torch.device,
    data_dir: str,
    ufeat_counts: Sequence[int] | np.ndarray | torch.Tensor | None,
    uslot_counts: Sequence[int] | np.ndarray | torch.Tensor | None = None,
    uord_counts: Sequence[int] | np.ndarray | torch.Tensor | None = None,
    batch_size: int,
    mask_prob: float,
    context_noise_prob: float = 0.0,
    z_loss_weight: float = 0.0,
    k_neg: int,
    grad_clip: float,
    w_root: float,
    w_upos: float,
    w_ufeat: float,
    mask_inactive_ufeat: bool = False,
    ufeat_norm: str = "mean",
    ffn_weight_decay: float | None = None,
    embed_weight_decay: float | None = None,
    attn_weight_decay: float | None = None,
    cooldown_wd_scale: float | None = None,
    schedule: str = "wsd",
    seed: int,
    py_rng: random.Random,
    start_step: int,
    start_sents: int,
    start_tokens: int = 0,
    start_epoch: int,
    start_shard_cursor: int,
    start_batch_cursor: int,
    max_sents: int | None,
    max_steps: int | None,
    milestones: list[int],
    saved_milestones: list[int],
    wsd_milestones: list[int] | None = None,
    saved_wsd_milestones: list[int] | None = None,
    out_dir: Path | None,
    out_ckpt: Path | None,
    log_every: int,
    compile_model: bool,
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not (0.0 <= mask_prob <= 1.0):
        raise ValueError(f"mask_prob={mask_prob} must be in [0, 1]")
    if not (0.0 <= context_noise_prob <= 1.0):
        raise ValueError(f"context_noise_prob={context_noise_prob} must be in [0, 1]")
    if not math.isfinite(z_loss_weight) or z_loss_weight < 0.0:
        raise ValueError(f"z_loss_weight={z_loss_weight} must be finite and >= 0")
    if schedule not in ("wsd", "cosine"):
        raise ValueError(f"invalid schedule {schedule!r}; expected 'wsd' or 'cosine'")
    if ufeat_norm not in ("mean", "sum"):
        raise ValueError(f"invalid ufeat_norm {ufeat_norm!r}; expected 'mean' or 'sum'")
    active_ufeat_mask: torch.Tensor | None = None
    if mask_inactive_ufeat and ufeat_counts is not None:
        counts_t = _normalize_counts(
            ufeat_counts, n_items=model.cfg.n_ufeat, name="ufeat_counts"
        )
        active_ufeat_mask = (counts_t > 0).to(device=device)

    is_cuda = device.type == "cuda"
    model.train()

    step = int(start_step)
    sents_seen = int(start_sents)
    tokens_seen = int(start_tokens)
    epoch = int(start_epoch)
    shard_cursor = int(start_shard_cursor)
    batch_cursor = int(start_batch_cursor)
    milestones_done = list(saved_milestones)
    milestone_paths: list[str] = []
    wsd_milestones_sorted = sorted(set(int(m) for m in (wsd_milestones or [])))
    wsd_milestones_done = list(saved_wsd_milestones or [])
    wsd_milestone_paths: list[str] = []

    steps_run = 0
    sents_run = 0
    acc_loss = torch.zeros((), dtype=torch.float32, device=device)
    acc_root = torch.zeros((), dtype=torch.float32, device=device)
    acc_upos = torch.zeros((), dtype=torch.float32, device=device)
    acc_ufeat = torch.zeros((), dtype=torch.float32, device=device)
    acc_steps = 0

    last_loss = float("nan")
    last_root = float("nan")
    last_upos = float("nan")
    last_ufeat = float("nan")
    last_lr_scale = scheduler.lr_scale()
    t0 = time.perf_counter()

    def _done() -> bool:
        if max_steps is not None and steps_run >= max_steps:
            return True
        return max_sents is not None and sents_seen >= max_sents

    empty_shards_in_pass = 0
    while not _done():
        if shard_cursor >= len(shard_paths):
            shard_cursor = 0
            batch_cursor = 0
            epoch += 1
        shard = ShardBatchDataset(shard_paths[shard_cursor])
        shard_rng = random.Random((int(seed) * 1_000_003) ^ (epoch * 10_007) ^ shard_cursor)
        batches = length_bucketed_batches(shard.sent_lens, batch_size, rng=shard_rng)
        if not batches:
            empty_shards_in_pass += 1
            if empty_shards_in_pass >= len(shard_paths):
                raise ValueError("All shards contain 0 sentences")
            shard_cursor += 1
            batch_cursor = 0
            continue
        empty_shards_in_pass = 0
        if batch_cursor >= len(batches):
            shard_cursor += 1
            batch_cursor = 0
            continue
        exhausted_shard = True
        for bi in range(batch_cursor, len(batches)):
            if _done():
                batch_cursor = bi
                exhausted_shard = False
                break
            idx_chunk = batches[bi]
            batch = shard.collate_batch(
                idx_chunk,
                device=device,
                mask_prob=mask_prob,
                context_noise_prob=context_noise_prob,
                max_seq_len=model.cfg.max_seq_len,
                py_rng=py_rng,
                pad_to_bucket=compile_model,
            )

            last_lr_scale = scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda):
                drop_mask = (
                    model.sample_delta_drop_mask(model.delta_root.size(0), device)
                    if model.delta_root is not None
                    else None
                )
                h = train_model(
                    batch["B"],
                    batch["T"],
                    batch["tok_pos"],
                    batch["tok_weights"],
                    batch["readings"],
                    labse_table,
                    valid_mask=batch["valid_mask"],
                    masked_pos=batch["masked_pos"],
                    drop_mask=drop_mask,
                    apply_bundle_flatten=True,
                )
                losses = model.compute_pretrain_loss(
                    h,
                    batch["masked_pos"],
                    batch["tgt_root_ids"],
                    batch["tgt_upos_ids"],
                    batch["tgt_ufeat"],
                    labse_table,
                    sampler,
                    exclude_ids=exclude_ids,
                    drop_mask=drop_mask,
                    k_neg=k_neg,
                    w_root=w_root,
                    w_upos=w_upos,
                    w_ufeat=w_ufeat,
                    active_ufeat_mask=active_ufeat_mask,
                    ufeat_norm=ufeat_norm,
                    z_loss_weight=z_loss_weight,
                )
                loss = losses["loss"]

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            acc_loss = acc_loss + loss.detach()
            acc_root = acc_root + losses["loss_root"].detach()
            acc_upos = acc_upos + losses["loss_upos"].detach()
            acc_ufeat = acc_ufeat + losses["loss_ufeat"].detach()
            acc_steps += 1

            step += 1
            steps_run += 1
            bs_actual = len(idx_chunk)
            sents_seen += bs_actual
            sents_run += bs_actual
            tokens_seen += sum(min(shard.sent_lens[i], model.cfg.max_seq_len) for i in idx_chunk)
            if bi == len(batches) - 1:
                next_shard_cursor = shard_cursor + 1
                next_batch_cursor = 0
            else:
                next_shard_cursor = shard_cursor
                next_batch_cursor = bi + 1

            if log_every > 0 and steps_run % log_every == 0:
                last_loss = float(acc_loss.item()) / float(acc_steps)
                last_root = float(acc_root.item()) / float(acc_steps)
                last_upos = float(acc_upos.item()) / float(acc_steps)
                last_ufeat = float(acc_ufeat.item()) / float(acc_steps)
                acc_loss.zero_()
                acc_root.zero_()
                acc_upos.zero_()
                acc_ufeat.zero_()
                acc_steps = 0
                dt = time.perf_counter() - t0
                print(
                    f"  [{phase} step={step} sents={sents_seen} ph={scheduler.phase} "
                    f"lr_sc={last_lr_scale:.4f}] loss={last_loss:.4f} "
                    f"(root={last_root:.4f} upos={last_upos:.4f} ufeat={last_ufeat:.4f}) "
                    f"({sents_run / max(dt, 1e-6):.1f} sent/s)",
                    flush=True,
                )

            if out_dir is not None and milestones:
                for m in milestones:
                    if sents_seen >= m and m not in milestones_done:
                        milestones_done.append(m)
                        mp = out_dir / f"stable_{m}.pt"
                        _save_pretrain_checkpoint(
                            mp,
                            phase=phase,
                            schedule=schedule,
                            model=model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            step=step,
                            sents_seen=sents_seen,
                            tokens_seen=tokens_seen,
                            epoch=epoch,
                            shard_cursor=next_shard_cursor,
                            batch_cursor=next_batch_cursor,
                            saved_milestones=milestones_done,
                            saved_wsd_milestones=wsd_milestones_done,
                            seed=seed,
                            py_rng=py_rng,
                            data_dir=data_dir,
                            ufeat_counts=ufeat_counts,
                            uslot_counts=uslot_counts,
                            uord_counts=uord_counts,
                            metrics={
                                "lr_scale": last_lr_scale,
                                "tokens_seen": tokens_seen,
                                "ffn_weight_decay": (
                                    None if ffn_weight_decay is None else float(ffn_weight_decay)
                                ),
                                "embed_weight_decay": (
                                    None
                                    if embed_weight_decay is None
                                    else float(embed_weight_decay)
                                ),
                                "attn_weight_decay": (
                                    None
                                    if attn_weight_decay is None
                                    else float(attn_weight_decay)
                                ),
                            },
                            extra=extra_meta,
                        )
                        milestone_paths.append(str(mp))

            if out_dir is not None and wsd_milestones_sorted:
                for tm in wsd_milestones_sorted:
                    if tokens_seen >= tm and tm not in wsd_milestones_done:
                        wsd_milestones_done.append(tm)
                        mp = out_dir / f"stable_tok_{tm}.pt"
                        _save_pretrain_checkpoint(
                            mp,
                            phase=phase,
                            schedule=schedule,
                            model=model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            step=step,
                            sents_seen=sents_seen,
                            tokens_seen=tokens_seen,
                            epoch=epoch,
                            shard_cursor=next_shard_cursor,
                            batch_cursor=next_batch_cursor,
                            saved_milestones=milestones_done,
                            saved_wsd_milestones=wsd_milestones_done,
                            seed=seed,
                            py_rng=py_rng,
                            data_dir=data_dir,
                            ufeat_counts=ufeat_counts,
                            uslot_counts=uslot_counts,
                            uord_counts=uord_counts,
                            metrics={
                                "lr_scale": last_lr_scale,
                                "tokens_seen": tokens_seen,
                                "ffn_weight_decay": (
                                    None if ffn_weight_decay is None else float(ffn_weight_decay)
                                ),
                                "embed_weight_decay": (
                                    None
                                    if embed_weight_decay is None
                                    else float(embed_weight_decay)
                                ),
                                "attn_weight_decay": (
                                    None
                                    if attn_weight_decay is None
                                    else float(attn_weight_decay)
                                ),
                            },
                            extra=extra_meta,
                        )
                        wsd_milestone_paths.append(str(mp))

        if exhausted_shard:
            shard_cursor += 1
            batch_cursor = 0

    if acc_steps > 0:
        last_loss = float(acc_loss.item()) / float(acc_steps)
        last_root = float(acc_root.item()) / float(acc_steps)
        last_upos = float(acc_upos.item()) / float(acc_steps)
        last_ufeat = float(acc_ufeat.item()) / float(acc_steps)

    wall_s = round(time.perf_counter() - t0, 3)
    metrics: dict[str, Any] = {
        "phase": phase,
        "schedule": schedule,
        "scheduler_phase": scheduler.phase,
        "step": step,
        "steps_run": steps_run,
        "sents_seen": sents_seen,
        "sents_run": sents_run,
        "tokens_seen": tokens_seen,
        "epoch": epoch,
        "shard_cursor": shard_cursor,
        "batch_cursor": batch_cursor,
        "loss": round(last_loss, 6) if math.isfinite(last_loss) else None,
        "loss_root": round(last_root, 6) if math.isfinite(last_root) else None,
        "loss_upos": round(last_upos, 6) if math.isfinite(last_upos) else None,
        "loss_ufeat": round(last_ufeat, 6) if math.isfinite(last_ufeat) else None,
        "last_lr_scale": round(last_lr_scale, 6),
        "final_lrs": [round(float(pg["lr"]), 10) for pg in optimizer.param_groups],
        "wall_s": wall_s,
        "milestones_saved": milestone_paths,
        "wsd_milestones_saved": wsd_milestone_paths,
        "has_ufeat_counts": ufeat_counts is not None,
        "has_uslot_counts": uslot_counts is not None,
        "has_uord_counts": uord_counts is not None,
        "mask_prob": float(mask_prob),
        "context_noise_prob": float(context_noise_prob),
        "z_loss_weight": float(z_loss_weight),
        "max_delta_roots": model.cfg.max_delta_roots,
        "mask_inactive_ufeat": bool(mask_inactive_ufeat),
        "ufeat_norm": ufeat_norm,
        "ffn_weight_decay": None if ffn_weight_decay is None else float(ffn_weight_decay),
        "embed_weight_decay": None if embed_weight_decay is None else float(embed_weight_decay),
        "attn_weight_decay": None if attn_weight_decay is None else float(attn_weight_decay),
        "final_weight_decays": [
            round(float(pg["weight_decay"]), 10) for pg in optimizer.param_groups
        ],
        "qk_norm": bool(model.cfg.qk_norm),
    }
    if cooldown_wd_scale is not None:
        metrics["cooldown_wd_scale"] = float(cooldown_wd_scale)

    if out_ckpt is not None:
        _save_pretrain_checkpoint(
            out_ckpt,
            phase=phase,
            schedule=schedule,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            step=step,
            sents_seen=sents_seen,
            tokens_seen=tokens_seen,
            epoch=epoch,
            shard_cursor=shard_cursor,
            batch_cursor=batch_cursor,
            saved_milestones=milestones_done,
            saved_wsd_milestones=wsd_milestones_done,
            seed=seed,
            py_rng=py_rng,
            data_dir=data_dir,
            ufeat_counts=ufeat_counts,
            uslot_counts=uslot_counts,
            uord_counts=uord_counts,
            metrics=metrics,
            extra=extra_meta,
        )
        metrics["out_ckpt"] = str(out_ckpt)

    return metrics


def run_pretrain(
    *,
    data_dir: str | Path,
    out_dir: str | Path,
    labse_table_path: str | Path | None = None,
    mock_labse: bool = False,
    resume_ckpt: str | Path | None = None,
    out_ckpt: str | Path | None = None,
    d_model: int = 192,
    n_layers: int = 4,
    n_heads: int = 6,
    d_ff: int = 512,
    sem_dim: int = 768,
    sem_bottleneck: int = 64,
    max_seq_len: int = 128,
    dropout: float = 0.1,
    delta_dropout: float = 0.30,
    delta_wd: float = 1.0,
    max_delta_roots: int | None = None,
    bundle_flatten_p: float = 0.30,
    qk_norm: bool = False,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    ffn_weight_decay: float | None = None,
    embed_weight_decay: float | None = None,
    attn_weight_decay: float | None = None,
    warmup_steps: int = 2000,
    min_lr_ratio: float = 0.08,
    schedule: str | None = None,
    batch_size: int = 64,
    mask_prob: float = 0.15,
    context_noise_prob: float = 0.0,
    z_loss_weight: float = 0.0,
    k_neg: int = 4096,
    grad_clip: float = 1.0,
    w_root: float = 1.0,
    w_upos: float = 1.0,
    w_ufeat: float = 1.0,
    mask_inactive_ufeat: bool = False,
    ufeat_norm: str = "mean",
    max_sents: int | None = None,
    max_steps: int | None = None,
    milestones: list[int] | None = None,
    wsd_milestones: Sequence[int] | None = None,
    log_every: int = 100,
    seed: int = 42,
    compile_model: bool = False,
    inductor_cache_dir: str | None = None,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Pretrain ``UniversalMorphEnhancer`` on ``PanGloss-U v2`` shards (WSD or cosine)."""
    if schedule is not None and schedule not in ("wsd", "cosine"):
        raise ValueError(f"invalid schedule {schedule!r}; expected 'wsd' or 'cosine'")
    eff_ffn_wd_arg = _validate_ffn_weight_decay(ffn_weight_decay)
    eff_embed_wd_arg = _validate_embed_weight_decay(embed_weight_decay)
    eff_attn_wd_arg = _validate_attn_weight_decay(attn_weight_decay)
    enable_fast_cuda(inductor_cache_dir=inductor_cache_dir)
    device = _resolve_device(device_str)
    is_cuda = device.type == "cuda"

    shard_paths = _list_shard_paths(data_dir)
    root_vocab = _load_root_vocab(data_dir)
    n_roots = int(root_vocab["vocab_size"])

    labse_table = _load_labse_table(
        labse_table_path, n_roots, sem_dim, device, mock_labse=mock_labse
    )
    exclude_ids = _select_special_exclude_ids(root_vocab)
    freqs = torch.tensor(root_vocab["freqs"], dtype=torch.float64, device=device)
    eff_k_neg = min(int(k_neg), max(1, n_roots - len(exclude_ids)))
    sampler = SampledRootSoftmax(
        n_roots,
        root_freqs=freqs,
        k_neg=eff_k_neg,
        exclude_ids=exclude_ids,
    ).to(device)

    out_d = Path(out_dir)
    out_d.mkdir(parents=True, exist_ok=True)
    final_ckpt = Path(out_ckpt) if out_ckpt is not None else (out_d / "stable_last.pt")

    if resume_ckpt is not None:
        model, ckpt = load_universal_checkpoint(resume_ckpt, device=device)
        if ckpt.get("phase") == "cooldown":
            raise ValueError(
                f"refusing to resume cooldown checkpoint {resume_ckpt} as stable pretraining"
            )
        if model.cfg.n_roots != n_roots:
            raise ValueError(f"checkpoint n_roots={model.cfg.n_roots} != root_vocab={n_roots}")
        eff_schedule = _infer_ckpt_schedule(ckpt) if schedule is None else schedule
        if eff_schedule not in ("wsd", "cosine"):
            raise ValueError(
                f"invalid checkpoint schedule {eff_schedule!r}; expected 'wsd' or 'cosine'"
            )
        saved_ffn_wd = _infer_ckpt_ffn_weight_decay(ckpt)
        saved_embed_wd = _infer_ckpt_embed_weight_decay(ckpt)
        saved_attn_wd = _infer_ckpt_attn_weight_decay(ckpt)
        eff_ffn_wd = saved_ffn_wd if eff_ffn_wd_arg is None else eff_ffn_wd_arg
        eff_embed_wd = saved_embed_wd if eff_embed_wd_arg is None else eff_embed_wd_arg
        eff_attn_wd = saved_attn_wd if eff_attn_wd_arg is None else eff_attn_wd_arg
        optimizer = _make_adamw(
            model.param_groups(
                lr=lr,
                weight_decay=weight_decay,
                ffn_weight_decay=eff_ffn_wd,
                embed_weight_decay=eff_embed_wd,
                attn_weight_decay=eff_attn_wd,
            ),
            is_cuda=is_cuda,
        )
        scheduler = WSDScheduler(optimizer, warmup_steps=warmup_steps, min_lr_ratio=min_lr_ratio)
        _load_optimizer_and_scheduler_state(
            optimizer,
            scheduler,
            ckpt["optimizer_state"],
            ckpt["scheduler_state"],
            model,
            saved_ffn_wd=saved_ffn_wd,
            target_lr=lr,
            target_wd=weight_decay,
            target_ffn_wd=eff_ffn_wd,
            saved_embed_wd=saved_embed_wd,
            saved_attn_wd=saved_attn_wd,
            target_embed_wd=eff_embed_wd,
            target_attn_wd=eff_attn_wd,
        )
        start_step = int(ckpt["step"])
        start_sents = int(ckpt["sents_seen"])
        start_tokens = int(ckpt.get("tokens_seen", 0))
        start_epoch = int(ckpt.get("epoch", 0))
        start_shard_cursor = int(ckpt.get("shard_cursor", 0))
        start_batch_cursor = int(ckpt.get("batch_cursor", 0))
        saved_milestones = list(ckpt.get("saved_milestones", []))
        saved_wsd_milestones = list(ckpt.get("saved_wsd_milestones", []))
        seed = int(ckpt.get("seed", seed))
        py_rng = random.Random(seed)
        if "rng_state_py" in ckpt:
            py_rng.setstate(ckpt["rng_state_py"])
        if "rng_state_torch" in ckpt:
            torch.set_rng_state(ckpt["rng_state_torch"].cpu())
        if is_cuda and "rng_state_cuda" in ckpt:
            torch.cuda.set_rng_state(ckpt["rng_state_cuda"].cpu())
        ufeat_counts = ckpt.get("ufeat_counts")
        uslot_counts = ckpt.get("uslot_counts")
        uord_counts = ckpt.get("uord_counts")
        if ufeat_counts is None or uslot_counts is None or uord_counts is None:
            computed = compute_shard_counts(
                data_dir,
                n_ufeat=model.cfg.n_ufeat,
                n_uslot=model.cfg.n_uslot,
                n_uord=model.cfg.n_uord,
            )
            if ufeat_counts is None:
                ufeat_counts = computed["ufeat_counts"]
            if uslot_counts is None:
                uslot_counts = computed["uslot_counts"]
            if uord_counts is None:
                uord_counts = computed["uord_counts"]
    else:
        eff_schedule = "wsd" if schedule is None else schedule
        torch.manual_seed(seed)
        py_rng = random.Random(seed)
        cfg = UniversalEnhancerConfig(
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            sem_dim=sem_dim,
            sem_bottleneck=sem_bottleneck,
            delta_dropout=delta_dropout,
            delta_wd=delta_wd,
            bundle_flatten_p=bundle_flatten_p,
            dropout=dropout,
            max_seq_len=max_seq_len,
            qk_norm=qk_norm,
            n_roots=n_roots,
            max_delta_roots=max_delta_roots,
        )
        eff_ffn_wd = eff_ffn_wd_arg
        eff_embed_wd = eff_embed_wd_arg
        eff_attn_wd = eff_attn_wd_arg
        model = UniversalMorphEnhancer(cfg, root_freqs=freqs).to(device)
        optimizer = _make_adamw(
            model.param_groups(
                lr=lr,
                weight_decay=weight_decay,
                ffn_weight_decay=eff_ffn_wd,
                embed_weight_decay=eff_embed_wd,
                attn_weight_decay=eff_attn_wd,
            ),
            is_cuda=is_cuda,
        )
        if eff_schedule == "cosine":
            if max_steps is not None:
                total_steps = max(1, int(max_steps))
            elif max_sents is not None:
                total_steps = max(1, int(math.ceil(int(max_sents) / max(1, int(batch_size)))))
            else:
                raise ValueError(
                    "schedule='cosine' requires max_steps or max_sents to determine decay length"
                )
            scheduler = WSDScheduler(
                optimizer,
                warmup_steps=warmup_steps,
                min_lr_ratio=min_lr_ratio,
                decay_style="cosine",
                decay_start_step=warmup_steps,
                decay_steps=max(1, total_steps - warmup_steps),
            )
        else:
            scheduler = WSDScheduler(
                optimizer,
                warmup_steps=warmup_steps,
                min_lr_ratio=min_lr_ratio,
                decay_start_step=None,
            )
        start_step = 0
        start_sents = 0
        start_tokens = 0
        start_epoch = 0
        start_shard_cursor = 0
        start_batch_cursor = 0
        saved_milestones = []
        saved_wsd_milestones = []
        computed = compute_shard_counts(
            data_dir,
            n_ufeat=model.cfg.n_ufeat,
            n_uslot=model.cfg.n_uslot,
            n_uord=model.cfg.n_uord,
        )
        ufeat_counts = computed["ufeat_counts"]
        uslot_counts = computed["uslot_counts"]
        uord_counts = computed["uord_counts"]

    train_model = maybe_compile(model, enabled=compile_model, mode="default", dynamic=True)
    return _run_wsd_training_loop(
        phase="stable",
        model=model,
        train_model=train_model,
        optimizer=optimizer,
        scheduler=scheduler,
        sampler=sampler,
        labse_table=labse_table,
        shard_paths=shard_paths,
        exclude_ids=exclude_ids,
        device=device,
        data_dir=str(data_dir),
        ufeat_counts=ufeat_counts,
        uslot_counts=uslot_counts,
        uord_counts=uord_counts,
        batch_size=batch_size,
        mask_prob=mask_prob,
        context_noise_prob=context_noise_prob,
        z_loss_weight=z_loss_weight,
        k_neg=eff_k_neg,
        grad_clip=grad_clip,
        w_root=w_root,
        w_upos=w_upos,
        w_ufeat=w_ufeat,
        mask_inactive_ufeat=mask_inactive_ufeat,
        ufeat_norm=ufeat_norm,
        ffn_weight_decay=eff_ffn_wd,
        embed_weight_decay=eff_embed_wd,
        attn_weight_decay=eff_attn_wd,
        schedule=eff_schedule,
        seed=seed,
        py_rng=py_rng,
        start_step=start_step,
        start_sents=start_sents,
        start_tokens=start_tokens,
        start_epoch=start_epoch,
        start_shard_cursor=start_shard_cursor,
        start_batch_cursor=start_batch_cursor,
        max_sents=max_sents,
        max_steps=max_steps,
        milestones=list(milestones or []),
        saved_milestones=saved_milestones,
        wsd_milestones=list(wsd_milestones or []),
        saved_wsd_milestones=saved_wsd_milestones,
        out_dir=out_d,
        out_ckpt=final_ckpt,
        log_every=log_every,
        compile_model=compile_model,
    )


def run_cooldown(
    *,
    from_ckpt: str | Path,
    out_ckpt: str | Path,
    data_dir: str | Path | None = None,
    labse_table_path: str | Path | None = None,
    mock_labse: bool = False,
    cooldown_sents: int | None = None,
    cooldown_steps: int | None = None,
    decay_style: str = "1-sqrt",
    min_lr_ratio: float = 0.08,
    batch_size: int = 64,
    mask_prob: float = 0.15,
    context_noise_prob: float = 0.0,
    z_loss_weight: float = 0.0,
    k_neg: int = 4096,
    grad_clip: float = 1.0,
    w_root: float = 1.0,
    w_upos: float = 1.0,
    w_ufeat: float = 1.0,
    mask_inactive_ufeat: bool = False,
    ufeat_norm: str = "mean",
    ffn_weight_decay: float | None = None,
    embed_weight_decay: float | None = None,
    attn_weight_decay: float | None = None,
    cooldown_wd_scale: float = 1.0,
    log_every: int = 50,
    compile_model: bool = False,
    inductor_cache_dir: str | None = None,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Branch a non-mutating WSD cooldown from a saved stable checkpoint."""
    src_p = Path(from_ckpt).resolve()
    dst_p = Path(out_ckpt).resolve()
    eff_ffn_wd_arg = _validate_ffn_weight_decay(ffn_weight_decay)
    eff_embed_wd_arg = _validate_embed_weight_decay(embed_weight_decay)
    eff_attn_wd_arg = _validate_attn_weight_decay(attn_weight_decay)
    eff_cooldown_wd_scale = _validate_cooldown_wd_scale(cooldown_wd_scale)
    if src_p == dst_p:
        raise ValueError(
            f"--out-ckpt ({dst_p}) must differ from --from-ckpt ({src_p}) "
            "so cooldown never mutates the stable checkpoint"
        )
    if not src_p.is_file():
        raise FileNotFoundError(f"missing source checkpoint: {src_p}")
    parent_sha = _sha256_file(src_p)

    enable_fast_cuda(inductor_cache_dir=inductor_cache_dir)
    device = _resolve_device(device_str)
    is_cuda = device.type == "cuda"

    model, ckpt = load_universal_checkpoint(src_p, device=device)
    ckpt_schedule = ckpt.get("schedule") or (ckpt.get("metrics") or {}).get("schedule")
    sched_state = ckpt.get("scheduler_state") or {}
    if ckpt_schedule == "cosine" or (
        ckpt_schedule is None
        and ckpt.get("phase") == "stable"
        and sched_state.get("decay_start_step") is not None
        and sched_state.get("decay_style") == "cosine"
    ):
        raise ValueError(
            f"refusing to run cooldown from schedule={ckpt_schedule or 'cosine'!r} "
            f"checkpoint {src_p}; only 'wsd' checkpoints may enter cooldown"
        )
    eff_data_dir = str(data_dir if data_dir is not None else ckpt.get("data_dir", ""))
    if not eff_data_dir:
        raise ValueError("missing --data-dir and checkpoint has no recorded data_dir")

    shard_paths = _list_shard_paths(eff_data_dir)
    root_vocab = _load_root_vocab(eff_data_dir)
    n_roots = int(root_vocab["vocab_size"])

    labse_table = _load_labse_table(
        labse_table_path, n_roots, model.cfg.sem_dim, device, mock_labse=mock_labse
    )
    exclude_ids = _select_special_exclude_ids(root_vocab)
    freqs = torch.tensor(root_vocab["freqs"], dtype=torch.float64, device=device)
    eff_k_neg = min(int(k_neg), max(1, n_roots - len(exclude_ids)))
    sampler = SampledRootSoftmax(
        n_roots,
        root_freqs=freqs,
        k_neg=eff_k_neg,
        exclude_ids=exclude_ids,
    ).to(device)

    saved_ffn_wd = _infer_ckpt_ffn_weight_decay(ckpt)
    saved_embed_wd = _infer_ckpt_embed_weight_decay(ckpt)
    saved_attn_wd = _infer_ckpt_attn_weight_decay(ckpt)
    eff_ffn_wd = saved_ffn_wd if eff_ffn_wd_arg is None else eff_ffn_wd_arg
    eff_embed_wd = saved_embed_wd if eff_embed_wd_arg is None else eff_embed_wd_arg
    eff_attn_wd = saved_attn_wd if eff_attn_wd_arg is None else eff_attn_wd_arg
    optimizer = _make_adamw(
        model.param_groups(
            lr=1e-4,
            weight_decay=0.01,
            ffn_weight_decay=eff_ffn_wd,
            embed_weight_decay=eff_embed_wd,
            attn_weight_decay=eff_attn_wd,
        ),
        is_cuda=is_cuda,
    )
    stable_sched = WSDScheduler(optimizer, warmup_steps=0, min_lr_ratio=min_lr_ratio)
    _load_optimizer_and_scheduler_state(
        optimizer,
        stable_sched,
        ckpt["optimizer_state"],
        ckpt["scheduler_state"],
        model,
        saved_ffn_wd=saved_ffn_wd,
        target_lr=1e-4,
        target_wd=0.01,
        target_ffn_wd=eff_ffn_wd,
        saved_embed_wd=saved_embed_wd,
        saved_attn_wd=saved_attn_wd,
        target_embed_wd=eff_embed_wd,
        target_attn_wd=eff_attn_wd,
    )
    if eff_cooldown_wd_scale != 1.0:
        for pg in optimizer.param_groups:
            pg["weight_decay"] = float(pg["weight_decay"]) * eff_cooldown_wd_scale
    if cooldown_steps is not None:
        decay_steps = max(1, int(cooldown_steps))
    elif cooldown_sents is not None:
        decay_steps = max(1, int(math.ceil(int(cooldown_sents) / max(1, batch_size))))
    else:
        parent_sents = max(batch_size, int(ckpt.get("sents_seen", batch_size)))
        decay_steps = max(1, int(math.ceil(0.10 * parent_sents / max(1, batch_size))))

    cool_sched = stable_sched.branch_cooldown(
        decay_steps,
        optimizer=optimizer,
        decay_style=decay_style,
        min_lr_ratio=min_lr_ratio,
    )

    seed = int(ckpt.get("seed", 42))
    py_rng = random.Random(seed)
    if "rng_state_py" in ckpt:
        py_rng.setstate(ckpt["rng_state_py"])
    if "rng_state_torch" in ckpt:
        torch.set_rng_state(ckpt["rng_state_torch"].cpu())
    if is_cuda and "rng_state_cuda" in ckpt:
        torch.cuda.set_rng_state(ckpt["rng_state_cuda"].cpu())

    ufeat_counts = ckpt.get("ufeat_counts")
    uslot_counts = ckpt.get("uslot_counts")
    uord_counts = ckpt.get("uord_counts")
    if ufeat_counts is None or uslot_counts is None or uord_counts is None:
        computed = compute_shard_counts(
            eff_data_dir,
            n_ufeat=model.cfg.n_ufeat,
            n_uslot=model.cfg.n_uslot,
            n_uord=model.cfg.n_uord,
        )
        if ufeat_counts is None:
            ufeat_counts = computed["ufeat_counts"]
        if uslot_counts is None:
            uslot_counts = computed["uslot_counts"]
        if uord_counts is None:
            uord_counts = computed["uord_counts"]

    parent_step = int(ckpt["step"])
    parent_sents_seen = int(ckpt["sents_seen"])
    extra_meta = {
        "parent_ckpt": str(src_p),
        "parent_sha256": parent_sha,
        "parent_step": parent_step,
        "parent_sents_seen": parent_sents_seen,
        "decay_style": decay_style,
        "decay_steps": decay_steps,
        "min_lr_ratio": min_lr_ratio,
        "cooldown_wd_scale": eff_cooldown_wd_scale,
    }
    train_model = maybe_compile(model, enabled=compile_model, mode="default", dynamic=True)
    res = _run_wsd_training_loop(
        phase="cooldown",
        model=model,
        train_model=train_model,
        optimizer=optimizer,
        scheduler=cool_sched,
        sampler=sampler,
        labse_table=labse_table,
        shard_paths=shard_paths,
        exclude_ids=exclude_ids,
        device=device,
        data_dir=eff_data_dir,
        ufeat_counts=ufeat_counts,
        uslot_counts=uslot_counts,
        uord_counts=uord_counts,
        batch_size=batch_size,
        mask_prob=mask_prob,
        context_noise_prob=context_noise_prob,
        z_loss_weight=z_loss_weight,
        k_neg=eff_k_neg,
        grad_clip=grad_clip,
        w_root=w_root,
        w_upos=w_upos,
        w_ufeat=w_ufeat,
        mask_inactive_ufeat=mask_inactive_ufeat,
        ufeat_norm=ufeat_norm,
        ffn_weight_decay=eff_ffn_wd,
        embed_weight_decay=eff_embed_wd,
        attn_weight_decay=eff_attn_wd,
        cooldown_wd_scale=eff_cooldown_wd_scale,
        schedule="wsd",
        seed=seed,
        py_rng=py_rng,
        start_step=parent_step,
        start_sents=parent_sents_seen,
        start_tokens=int(ckpt.get("tokens_seen", 0)),
        start_epoch=int(ckpt.get("epoch", 0)),
        start_shard_cursor=int(ckpt.get("shard_cursor", 0)),
        start_batch_cursor=int(ckpt.get("batch_cursor", 0)),
        max_sents=None,
        max_steps=decay_steps,
        milestones=[],
        saved_milestones=list(ckpt.get("saved_milestones", [])),
        wsd_milestones=[],
        saved_wsd_milestones=list(ckpt.get("saved_wsd_milestones", [])),
        out_dir=None,
        out_ckpt=dst_p,
        log_every=log_every,
        compile_model=compile_model,
        extra_meta=extra_meta,
    )
    res.update(extra_meta)
    return res


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m pangloss_transformer.train.pretrain",
        description="Universal morpheme-bundle transformer pretraining and WSD cooldown harness.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("pretrain", help="Train on PanGloss-U v2 shards (WSD warmup -> stable).")
    p_pre.add_argument(
        "--data-dir", required=True, help="Directory with shards and root_vocab.json."
    )
    p_pre.add_argument(
        "--out-dir", required=True, help="Output directory for milestone checkpoints."
    )
    p_pre.add_argument("--labse-table", default=None, help="Path to labse_table.pt [V, sem_dim].")
    p_pre.add_argument("--mock-labse", action="store_true", help="Use deterministic mock vectors.")
    p_pre.add_argument("--resume", default=None, help="Resume stable WSD checkpoint (.pt).")
    p_pre.add_argument("--out-ckpt", default=None, help="Final checkpoint path.")
    p_pre.add_argument("--d-model", type=int, default=192)
    p_pre.add_argument("--n-layers", type=int, default=4)
    p_pre.add_argument("--n-heads", type=int, default=6)
    p_pre.add_argument("--d-ff", type=int, default=512)
    p_pre.add_argument("--sem-dim", type=int, default=768)
    p_pre.add_argument("--sem-bottleneck", type=int, default=64)
    p_pre.add_argument("--max-seq-len", type=int, default=128)
    p_pre.add_argument("--dropout", type=float, default=0.1)
    p_pre.add_argument("--delta-dropout", type=float, default=0.30)
    p_pre.add_argument("--delta-wd", type=float, default=1.0)
    p_pre.add_argument("--max-delta-roots", type=int, default=None)
    p_pre.add_argument("--bundle-flatten-p", type=float, default=0.30)
    p_pre.add_argument("--qk-norm", action="store_true")
    p_pre.add_argument("--lr", type=float, default=3e-4)
    p_pre.add_argument("--weight-decay", type=float, default=0.01)
    p_pre.add_argument(
        "--ffn-weight-decay",
        type=float,
        default=None,
        help=(
            "Optional separate weight decay for 2D SwiGLU FFN weights "
            "(defaults to --weight-decay)."
        ),
    )
    p_pre.add_argument(
        "--embed-weight-decay",
        type=float,
        default=None,
        help=(
            "Optional separate decoupled weight decay for E_mask, E_upos, E_ufeat, "
            "E_uslot, E_uord, E_root_upos, W_sem_64, and W_sem_out."
        ),
    )
    p_pre.add_argument(
        "--attn-weight-decay",
        type=float,
        default=None,
        help=(
            "Optional separate decoupled weight decay for "
            "blocks.*.self_attn.{qkv,out}.weight."
        ),
    )
    p_pre.add_argument("--warmup-steps", type=int, default=2000)
    p_pre.add_argument("--min-lr-ratio", type=float, default=0.08)
    p_pre.add_argument(
        "--schedule",
        choices=["wsd", "cosine"],
        default=None,
        help="LR schedule (default: 'wsd' for fresh runs; inferred from checkpoint on --resume).",
    )
    p_pre.add_argument("--batch-size", type=int, default=64)
    p_pre.add_argument("--mask-prob", type=float, default=0.15)
    p_pre.add_argument("--context-noise-prob", type=float, default=0.0)
    p_pre.add_argument("--z-loss-weight", type=float, default=0.0)
    p_pre.add_argument("--k-neg", type=int, default=4096)
    p_pre.add_argument("--grad-clip", type=float, default=1.0)
    p_pre.add_argument("--w-root", type=float, default=1.0)
    p_pre.add_argument("--w-upos", type=float, default=1.0)
    p_pre.add_argument("--w-ufeat", type=float, default=1.0)
    p_pre.add_argument("--mask-inactive-ufeat", action="store_true")
    p_pre.add_argument("--ufeat-norm", choices=["mean", "sum"], default="mean")
    p_pre.add_argument("--max-sents", type=int, default=None)
    p_pre.add_argument("--max-steps", type=int, default=None)
    p_pre.add_argument("--milestones", type=str, default="250000,1000000,5000000")
    p_pre.add_argument("--wsd-milestones", type=str, default="")
    p_pre.add_argument("--log-every", type=int, default=100)
    p_pre.add_argument("--seed", type=int, default=42)
    p_pre.add_argument("--compile", action="store_true")
    p_pre.add_argument("--inductor-cache-dir", default=None)
    p_pre.add_argument("--device", default=None)

    p_cool = sub.add_parser("cooldown", help="Branch a non-mutating WSD cooldown.")
    p_cool.add_argument("--from-ckpt", required=True)
    p_cool.add_argument("--out-ckpt", required=True)
    p_cool.add_argument("--data-dir", default=None)
    p_cool.add_argument("--labse-table", default=None)
    p_cool.add_argument("--mock-labse", action="store_true")
    p_cool.add_argument("--cooldown-sents", type=int, default=None)
    p_cool.add_argument("--cooldown-steps", type=int, default=None)
    p_cool.add_argument("--decay-style", choices=["linear", "1-sqrt", "cosine"], default="1-sqrt")
    p_cool.add_argument("--min-lr-ratio", type=float, default=0.08)
    p_cool.add_argument("--batch-size", type=int, default=64)
    p_cool.add_argument("--mask-prob", type=float, default=0.15)
    p_cool.add_argument("--context-noise-prob", type=float, default=0.0)
    p_cool.add_argument("--z-loss-weight", type=float, default=0.0)
    p_cool.add_argument("--k-neg", type=int, default=4096)
    p_cool.add_argument("--grad-clip", type=float, default=1.0)
    p_cool.add_argument("--w-root", type=float, default=1.0)
    p_cool.add_argument("--w-upos", type=float, default=1.0)
    p_cool.add_argument("--w-ufeat", type=float, default=1.0)
    p_cool.add_argument("--mask-inactive-ufeat", action="store_true")
    p_cool.add_argument("--ufeat-norm", choices=["mean", "sum"], default="mean")
    p_cool.add_argument(
        "--ffn-weight-decay",
        type=float,
        default=None,
        help="Optional separate weight decay for 2D SwiGLU FFN weights.",
    )
    p_cool.add_argument(
        "--embed-weight-decay",
        type=float,
        default=None,
        help="Optional separate decoupled weight decay for embeddings and sem projections.",
    )
    p_cool.add_argument(
        "--attn-weight-decay",
        type=float,
        default=None,
        help="Optional separate decoupled weight decay for attention qkv/out weights.",
    )
    p_cool.add_argument(
        "--cooldown-wd-scale",
        type=float,
        default=1.0,
        help=(
            "Multiplier applied to all param-group weight decays during cooldown "
            "(e.g. 0.0 or 0.1)."
        ),
    )
    p_cool.add_argument("--log-every", type=int, default=50)
    p_cool.add_argument("--compile", action="store_true")
    p_cool.add_argument("--inductor-cache-dir", default=None)
    p_cool.add_argument("--device", default=None)

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.command == "pretrain":
        res = run_pretrain(
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            labse_table_path=args.labse_table,
            mock_labse=args.mock_labse,
            resume_ckpt=args.resume,
            out_ckpt=args.out_ckpt,
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            d_ff=args.d_ff,
            sem_dim=args.sem_dim,
            sem_bottleneck=args.sem_bottleneck,
            max_seq_len=args.max_seq_len,
            dropout=args.dropout,
            delta_dropout=args.delta_dropout,
            delta_wd=args.delta_wd,
            max_delta_roots=args.max_delta_roots,
            bundle_flatten_p=args.bundle_flatten_p,
            qk_norm=args.qk_norm,
            lr=args.lr,
            weight_decay=args.weight_decay,
            ffn_weight_decay=args.ffn_weight_decay,
            embed_weight_decay=args.embed_weight_decay,
            attn_weight_decay=args.attn_weight_decay,
            warmup_steps=args.warmup_steps,
            min_lr_ratio=args.min_lr_ratio,
            schedule=args.schedule,
            batch_size=args.batch_size,
            mask_prob=args.mask_prob,
            context_noise_prob=args.context_noise_prob,
            z_loss_weight=args.z_loss_weight,
            k_neg=args.k_neg,
            grad_clip=args.grad_clip,
            w_root=args.w_root,
            w_upos=args.w_upos,
            w_ufeat=args.w_ufeat,
            mask_inactive_ufeat=args.mask_inactive_ufeat,
            ufeat_norm=args.ufeat_norm,
            max_sents=args.max_sents,
            max_steps=args.max_steps,
            milestones=_parse_int_list(args.milestones),
            wsd_milestones=_parse_int_list(args.wsd_milestones),
            log_every=args.log_every,
            seed=args.seed,
            compile_model=args.compile,
            inductor_cache_dir=args.inductor_cache_dir,
            device_str=args.device,
        )
    elif args.command == "cooldown":
        res = run_cooldown(
            from_ckpt=args.from_ckpt,
            out_ckpt=args.out_ckpt,
            data_dir=args.data_dir,
            labse_table_path=args.labse_table,
            mock_labse=args.mock_labse,
            cooldown_sents=args.cooldown_sents,
            cooldown_steps=args.cooldown_steps,
            decay_style=args.decay_style,
            min_lr_ratio=args.min_lr_ratio,
            batch_size=args.batch_size,
            mask_prob=args.mask_prob,
            context_noise_prob=args.context_noise_prob,
            z_loss_weight=args.z_loss_weight,
            k_neg=args.k_neg,
            grad_clip=args.grad_clip,
            w_root=args.w_root,
            w_upos=args.w_upos,
            w_ufeat=args.w_ufeat,
            mask_inactive_ufeat=args.mask_inactive_ufeat,
            ufeat_norm=args.ufeat_norm,
            ffn_weight_decay=args.ffn_weight_decay,
            embed_weight_decay=args.embed_weight_decay,
            attn_weight_decay=args.attn_weight_decay,
            cooldown_wd_scale=args.cooldown_wd_scale,
            log_every=args.log_every,
            compile_model=args.compile,
            inductor_cache_dir=args.inductor_cache_dir,
            device_str=args.device,
        )
    else:
        raise ValueError(f"unknown command {args.command!r}")

    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
