"""Fast exact GPU re-implementation of spaCy ``_sm`` HashEmbedCNN pipelines."""

from __future__ import annotations

import importlib
from typing import Any

from pangloss_transformer.fast_parse.mit_deriv import (
    SUPPORTED_MIT_DERIV_LANGS,
    DerivPeelResult,
    DerivRule,
    get_deriv_rules,
    peel_derivation,
)
from pangloss_transformer.fast_parse.pipeline import (
    DEFAULT_EXCLUDE_FILE,
    DEFAULT_SPACY_MODELS,
    ROOT_BOS_ID,
    ROOT_EOS_ID,
    ROOT_MASK_ID,
    ROOT_PAD_ID,
    ROOT_SPECIAL_TOKENS,
    ROOT_UNK_ID,
    ROOT_UNPARSED_ID,
    AnnotatedLangData,
    ShardBuildResult,
    UV2MorphLookupTable,
    build_morph_lookup,
    build_root_vocab,
    build_upos_lookup,
    build_uv2_shards,
    compute_root_freqs,
    compute_temperature_probs,
    interleave_language_sentences,
    resolve_default_exclude_policy,
    validate_shard_languages,
)
from pangloss_transformer.fast_parse.rust_frontend import (
    decode_token_strings,
    export_feature_overrides,
    find_pg_fast_shard,
    hash_tokens_rust,
    read_safetensors,
    read_safetensors_pure,
    split_batch_by_sentence,
    write_safetensors_pure,
)
from pangloss_transformer.fast_parse.spacy_license import (
    PROFILE_A_ALLOWED,
    PROFILE_B_EXTRA_ALLOWED,
    VALID_LICENSE_PROFILES,
    check_spacy_license,
    normalize_license_profile,
)

# Lazy exports for spacy_exact_gpu so importing fast_parse.pipeline never eagerly imports torch.
_LAZY_SPACY_EXPORTS = frozenset(
    {
        "DEFAULT_HASH_COLUMNS",
        "DEFAULT_HASH_SEEDS",
        "DEFAULT_LAYERNORM_EPS",
        "DEFAULT_MAXOUT_PIECES",
        "DEFAULT_TABLE_ROWS",
        "DEFAULT_WIDTH",
        "DEFAULT_WINDOW_SIZE",
        "FastSpacyExactGPU",
        "SpacySmWeights",
        "apply_edit_tree",
        "extract_spacy_sm_weights",
        "extract_token_features",
        "hash_features_to_indices",
        "murmur3_x64_128_u64",
        "murmurhash64a",
        "word_shape",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_SPACY_EXPORTS:
        mod = importlib.import_module("pangloss_transformer.fast_parse.spacy_exact_gpu")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_EXCLUDE_FILE",
    "DEFAULT_HASH_COLUMNS",
    "DEFAULT_HASH_SEEDS",
    "DEFAULT_LAYERNORM_EPS",
    "DEFAULT_MAXOUT_PIECES",
    "DEFAULT_SPACY_MODELS",
    "DEFAULT_TABLE_ROWS",
    "DEFAULT_WIDTH",
    "DEFAULT_WINDOW_SIZE",
    "PROFILE_A_ALLOWED",
    "PROFILE_B_EXTRA_ALLOWED",
    "ROOT_BOS_ID",
    "ROOT_EOS_ID",
    "ROOT_MASK_ID",
    "ROOT_PAD_ID",
    "ROOT_SPECIAL_TOKENS",
    "ROOT_UNK_ID",
    "ROOT_UNPARSED_ID",
    "SUPPORTED_MIT_DERIV_LANGS",
    "AnnotatedLangData",
    "DerivPeelResult",
    "DerivRule",
    "FastSpacyExactGPU",
    "ShardBuildResult",
    "SpacySmWeights",
    "UV2MorphLookupTable",
    "VALID_LICENSE_PROFILES",
    "apply_edit_tree",
    "build_morph_lookup",
    "build_root_vocab",
    "build_upos_lookup",
    "build_uv2_shards",
    "check_spacy_license",
    "compute_root_freqs",
    "compute_temperature_probs",
    "decode_token_strings",
    "export_feature_overrides",
    "extract_spacy_sm_weights",
    "extract_token_features",
    "find_pg_fast_shard",
    "get_deriv_rules",
    "hash_features_to_indices",
    "hash_tokens_rust",
    "interleave_language_sentences",
    "murmur3_x64_128_u64",
    "murmurhash64a",
    "normalize_license_profile",
    "peel_derivation",
    "read_safetensors",
    "read_safetensors_pure",
    "resolve_default_exclude_policy",
    "split_batch_by_sentence",
    "validate_shard_languages",
    "word_shape",
    "write_safetensors_pure",
]
