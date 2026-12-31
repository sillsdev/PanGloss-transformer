"""Pure-Python hash-table constants shared across ``fast_parse`` modules."""

from __future__ import annotations

DEFAULT_HASH_COLUMNS: tuple[str, ...] = ("NORM", "PREFIX", "SUFFIX", "SHAPE", "SPACY", "IS_SPACE")
DEFAULT_HASH_SEEDS: tuple[int, ...] = (8, 9, 10, 11, 12, 13)
DEFAULT_TABLE_ROWS: tuple[int, ...] = (5000, 1000, 2500, 2500, 50, 50)
