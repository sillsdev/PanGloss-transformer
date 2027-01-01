"""``MLV1`` v1 vocabulary index exporter and validator (torch-free).

Matches the exact JSON contract consumed by ``sillsdev/PanGloss``
(``pg-service/src/ranking/morphlm.rs`` ``MorphLmVocab``)::

    {
      "version": 1,
      "root_to_id": {"<PAD>": 0, ..., "<entry_guid>:<msa_guid>": 6, ...},
      "pos_to_id": {"<PAD>": 0, ..., "<pos_label>": 6, ...},
      "morph_to_id": {"<PAD>": 0, "<UNK>": 1, "<entry_guid>:<msa_guid>": 2, ...},
      "slot_to_id": {"<PAD>": 0, "<UNK>": 1, "<slot_guid>|<side>": 2, "<unslotted:suffix>": 3, ...}
    }

This module is pure Python with zero ``torch`` dependency.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..models.vocab import SPECIAL_TOKS, TOK_PAD, TOK_UNK

if TYPE_CHECKING:
    from .pgmlm1 import PGMLM1Config

MLV1_VERSION = 1

REQUIRED_MAP_KEYS: tuple[str, ...] = (
    "root_to_id",
    "pos_to_id",
    "morph_to_id",
    "slot_to_id",
)

ROOT_POS_SPECIALS: dict[str, int] = {tok: idx for idx, tok in enumerate(SPECIAL_TOKS)}
MORPH_SLOT_SPECIALS: dict[str, int] = {TOK_PAD: 0, TOK_UNK: 1}


def _extract_map(vocab: Any, name: str) -> dict[str, int]:
    if isinstance(vocab, Mapping):
        if name not in vocab:
            raise ValueError(f"vocab mapping missing required key {name!r}")
        raw = vocab[name]
    else:
        if not hasattr(vocab, name):
            raise ValueError(f"vocab object missing required attribute {name!r}")
        raw = getattr(vocab, name)
    if not isinstance(raw, Mapping):
        raise ValueError(f"{name} must be a mapping, got {type(raw).__name__}")
    out: dict[str, int] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k:
            raise ValueError(f"{name} contains invalid key {k!r}: expected non-empty string")
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f"{name}[{k!r}] must be a non-negative int, got {v!r}")
        out[k] = v
    return dict(sorted(out.items(), key=lambda item: (item[1], item[0])))


def _validate_slot_key(key: str) -> None:
    if key in MORPH_SLOT_SPECIALS:
        return
    if key.startswith("<unslotted:") and key.endswith(">"):
        inner = key[len("<unslotted:") : -1]
        if not inner:
            raise ValueError(f"slot_to_id contains empty unslotted side key: {key!r}")
        return
    if "|" not in key:
        raise ValueError(
            f"slot_to_id key {key!r} must be '<slot>|<side>' or '<unslotted:<side>>'"
        )
    slot, side = key.rsplit("|", 1)
    if not slot or not side:
        raise ValueError(
            f"slot_to_id key {key!r} must have non-empty slot and side around '|'"
        )


def _validate_id_map(
    name: str,
    mapping: Any,
    expected_specials: Mapping[str, int],
    *,
    expected_len: int | None = None,
    require_specials: bool = True,
    allow_empty_without_specials: bool = False,
) -> None:
    if not isinstance(mapping, Mapping):
        raise ValueError(f"{name} must be a mapping, got {type(mapping).__name__}")

    seen_ids: dict[int, str] = {}
    for key, val in mapping.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{name} contains invalid key {key!r}: expected non-empty string")
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"{name}[{key!r}] must be a non-negative int, got {val!r}")
        if val in seen_ids:
            raise ValueError(
                f"{name} maps duplicate id {val} to both {seen_ids[val]!r} and {key!r}"
            )
        seen_ids[val] = key
        if key in expected_specials and val != expected_specials[key]:
            raise ValueError(
                f"{name}[{key!r}] must be {expected_specials[key]}, got {val}"
            )
        if name == "slot_to_id":
            _validate_slot_key(key)

    must_check_specials = require_specials and (
        bool(mapping) or not allow_empty_without_specials
    )
    if must_check_specials:
        for tok, expected_id in expected_specials.items():
            if tok not in mapping:
                raise ValueError(f"{name} missing required special token {tok!r}")
            if mapping[tok] != expected_id:
                raise ValueError(f"{name}[{tok!r}] must be {expected_id}, got {mapping[tok]}")

    if expected_len is not None:
        is_special_only_zero = (
            allow_empty_without_specials
            and expected_len == 0
            and len(mapping) <= len(expected_specials)
            and all(k in expected_specials for k in mapping)
        )
        if not is_special_only_zero:
            if len(mapping) != expected_len:
                raise ValueError(
                    f"{name} length {len(mapping)} does not match "
                    f"PGMLM1Config expected {expected_len}"
                )
            for key, val in mapping.items():
                if val >= expected_len:
                    raise ValueError(
                        f"{name}[{key!r}] id {val} is out of bounds for length {expected_len}"
                    )


def validate_mlv1_json(
    payload: Mapping[str, Any],
    config: PGMLM1Config | None = None,
    *,
    require_specials: bool = True,
) -> None:
    """Validate an ``MLV1`` v1 JSON payload and optional ``PGMLM1Config`` table sizes."""
    if not isinstance(payload, Mapping):
        raise ValueError(f"MLV1 payload must be a mapping, got {type(payload).__name__}")

    version = payload.get("version")
    if isinstance(version, bool) or version != MLV1_VERSION:
        raise ValueError(f"unsupported MLV1 version {version!r}: expected {MLV1_VERSION}")

    for key in REQUIRED_MAP_KEYS:
        if key not in payload:
            raise ValueError(f"MLV1 payload missing required key {key!r}")

    expected_lens: dict[str, int | None]
    if config is not None:
        expected_lens = {
            "root_to_id": int(config.n_roots),
            "pos_to_id": int(config.n_pos),
            "morph_to_id": int(config.n_morph),
            "slot_to_id": int(config.n_slot),
        }
    else:
        expected_lens = {k: None for k in REQUIRED_MAP_KEYS}

    _validate_id_map(
        "root_to_id",
        payload["root_to_id"],
        ROOT_POS_SPECIALS,
        expected_len=expected_lens["root_to_id"],
        require_specials=require_specials,
        allow_empty_without_specials=False,
    )
    _validate_id_map(
        "pos_to_id",
        payload["pos_to_id"],
        ROOT_POS_SPECIALS,
        expected_len=expected_lens["pos_to_id"],
        require_specials=require_specials,
        allow_empty_without_specials=False,
    )
    _validate_id_map(
        "morph_to_id",
        payload["morph_to_id"],
        MORPH_SLOT_SPECIALS,
        expected_len=expected_lens["morph_to_id"],
        require_specials=require_specials,
        allow_empty_without_specials=True,
    )
    _validate_id_map(
        "slot_to_id",
        payload["slot_to_id"],
        MORPH_SLOT_SPECIALS,
        expected_len=expected_lens["slot_to_id"],
        require_specials=require_specials,
        allow_empty_without_specials=True,
    )


def export_mlv1_json(
    vocab: Any,
    out_path: Path | str | None = None,
    *,
    config: PGMLM1Config | None = None,
) -> dict[str, Any]:
    """Export a ``MorphVocab`` (or compatible mapping/object) to ``MLV1`` v1 JSON."""
    payload: dict[str, Any] = {
        "version": MLV1_VERSION,
        "root_to_id": _extract_map(vocab, "root_to_id"),
        "pos_to_id": _extract_map(vocab, "pos_to_id"),
        "morph_to_id": _extract_map(vocab, "morph_to_id"),
        "slot_to_id": _extract_map(vocab, "slot_to_id"),
    }
    validate_mlv1_json(payload, config=config, require_specials=True)
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return payload


def load_mlv1_json(
    path: Path | str,
    *,
    config: PGMLM1Config | None = None,
    require_specials: bool = True,
) -> dict[str, Any]:
    """Read and validate an ``MLV1`` v1 JSON file from disk."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_mlv1_json(raw, config=config, require_specials=require_specials)
    return raw


__all__ = [
    "MLV1_VERSION",
    "MORPH_SLOT_SPECIALS",
    "REQUIRED_MAP_KEYS",
    "ROOT_POS_SPECIALS",
    "export_mlv1_json",
    "load_mlv1_json",
    "validate_mlv1_json",
]
