"""Fast exact GPU re-implementation of spaCy ``_sm`` HashEmbedCNN pipelines."""

from __future__ import annotations

from pangloss_transformer.fast_parse.spacy_exact_gpu import (
    DEFAULT_HASH_COLUMNS,
    DEFAULT_HASH_SEEDS,
    DEFAULT_LAYERNORM_EPS,
    DEFAULT_MAXOUT_PIECES,
    DEFAULT_TABLE_ROWS,
    DEFAULT_WIDTH,
    DEFAULT_WINDOW_SIZE,
    FastSpacyExactGPU,
    SpacySmWeights,
    apply_edit_tree,
    extract_spacy_sm_weights,
    extract_token_features,
    hash_features_to_indices,
    murmur3_x64_128_u64,
    murmurhash64a,
    word_shape,
)

__all__ = [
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
]
