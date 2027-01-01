"""Gloss resolution and ordered head-plus-qualifier vector encoding (torch-free)."""

from pangloss_transformer.semantics.gloss_resolver import (
    GlossSource,
    ResolvedGloss,
    clean_gloss,
    is_form_echo,
    normalize_for_echo,
    resolve_gloss,
    resolve_sense_gloss,
    split_gloss_senses,
)
from pangloss_transformer.semantics.gloss_seeding import (
    seed_root_embeddings_from_glosses,
)
from pangloss_transformer.semantics.qualifier_codec import (
    DEFAULT_EPS,
    DEFAULT_LAMBDA_DECAY,
    DEFAULT_W0,
    GlossVectorLookup,
    QualifierCodec,
    StaticGlossTable,
    combine_head_and_qualifiers,
    encode_qualified_gloss,
    film_modulate,
    parse_qualified_gloss,
)

__all__ = [
    "DEFAULT_EPS",
    "DEFAULT_LAMBDA_DECAY",
    "DEFAULT_W0",
    "GlossSource",
    "GlossVectorLookup",
    "QualifierCodec",
    "ResolvedGloss",
    "StaticGlossTable",
    "clean_gloss",
    "combine_head_and_qualifiers",
    "encode_qualified_gloss",
    "film_modulate",
    "is_form_echo",
    "normalize_for_echo",
    "parse_qualified_gloss",
    "resolve_gloss",
    "resolve_sense_gloss",
    "seed_root_embeddings_from_glosses",
    "split_gloss_senses",
]
