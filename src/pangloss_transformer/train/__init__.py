"""Pretraining, WSD cooldown, and target-language fine-tuning modules.

Heavy submodules (which import ``torch``) are loaded lazily via ``__getattr__`` so
``pangloss_transformer.train.finetune`` can be imported without triggering circular
imports through ``models.universal_enhancer``.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, str] = {
    "CKPT_FORMAT": "pretrain",
    "MuonV2": "muon",
    "SampledRootSoftmax": "finetune",
    "ShardBatchDataset": "pretrain",
    "TargetSentenceDataset": "finetune",
    "WSDScheduler": "finetune",
    "_save_pretrain_checkpoint": "pretrain",
    "branchless_pareto_loss": "finetune",
    "build_finetune_param_groups": "finetune",
    "build_morph_anchor_weights": "finetune",
    "build_non_special_morph_mask": "finetune",
    "build_non_special_root_mask": "finetune",
    "build_root_anchor_weights": "finetune",
    "calibrate_unseen_root_bias": "finetune",
    "compute_shard_counts": "pretrain",
    "compute_shard_ufeat_counts": "pretrain",
    "compute_target_train_counts": "finetune",
    "count_frozen_unseen_rows": "finetune",
    "enable_fast_cuda": "finetune",
    "eval_unseen_root_nll": "finetune",
    "eval_verse_split": "finetune",
    "length_bucketed_batches": "finetune",
    "load_universal_checkpoint": "pretrain",
    "maybe_compile": "finetune",
    "pad_bucket_len": "finetune",
    "run_cooldown": "pretrain",
    "run_finetune": "finetune",
    "run_pretrain": "pretrain",
    "zeropower_via_newtonschulz5": "muon",
    "zeropower_via_newtonschulz5_batched": "muon",
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(f".{mod_name}", __name__)
    return getattr(mod, name)
