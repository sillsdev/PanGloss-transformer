"""Programmatic license gate for spaCy pretrained models.

Enforces repository license profiles against a spaCy model's ``meta.json``
``license`` field before weights are loaded into shard-building pipelines:

- Profile ``"A"`` (MIT-safe default): allows ``MIT``, ``Apache-2.0``,
  ``BSD-2-Clause``, ``BSD-3-Clause``, ``CC0-1.0``, ``CC-BY-3.0``,
  ``CC-BY-4.0``, and ``Public Domain``. Rejects ShareAlike (``CC-BY-SA*``),
  NonCommercial (``CC-BY-NC*``), NoDerivs (``CC-BY-ND*``), copyleft
  (``GPL*``, ``AGPL*``, ``LGPL*``), and empty/unknown licenses.
- Profile ``"B"`` (opt-in research): additionally allows ``CC-BY-SA-3.0`` and
  ``CC-BY-SA-4.0``, while still strictly rejecting ``CC-BY-NC*``,
  ``CC-BY-ND*``, ``GPL*``, ``AGPL*``, ``LGPL*``, and unknown licenses
  (for example ``CC-BY-NC-SA-3.0`` models such as ``ru_core_news_sm``).

This module is pure Python (zero ``torch`` or ``spacy`` import required).
"""

from __future__ import annotations

import importlib.util
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

PROFILE_A_ALLOWED: dict[str, str] = {
    "mit": "MIT",
    "apache-2.0": "Apache-2.0",
    "bsd-2-clause": "BSD-2-Clause",
    "bsd-3-clause": "BSD-3-Clause",
    "cc0-1.0": "CC0-1.0",
    "cc-by-3.0": "CC-BY-3.0",
    "cc-by-4.0": "CC-BY-4.0",
    "public-domain": "Public Domain",
}

PROFILE_B_EXTRA_ALLOWED: dict[str, str] = {
    "cc-by-sa-3.0": "CC-BY-SA-3.0",
    "cc-by-sa-4.0": "CC-BY-SA-4.0",
}

VALID_LICENSE_PROFILES: frozenset[str] = frozenset({"A", "B"})

_WS_UNDERSCORE_RE = re.compile(r"[\s_]+")
_MULTI_DASH_RE = re.compile(r"-+")
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")

_HARD_BLOCKED_PREFIXES: tuple[str, ...] = (
    "cc-by-nc",
    "cc-by-nd",
    "gpl",
    "agpl",
    "lgpl",
)
_HARD_BLOCKED_TOKENS: frozenset[str] = frozenset(
    {
        "nc",
        "nd",
        "noncommercial",
        "noderivs",
        "gpl",
        "gplv2",
        "gplv3",
        "agpl",
        "agplv3",
        "lgpl",
        "lgplv2",
        "lgplv3",
        "proprietary",
        "unknown",
    }
)


def normalize_license_profile(profile: str) -> str:
    """Normalize and validate a license profile identifier (``"A"`` or ``"B"``)."""
    if not isinstance(profile, str):
        raise ValueError(f"license profile must be 'A' or 'B', got {profile!r}")
    norm = profile.strip().upper()
    if norm not in VALID_LICENSE_PROFILES:
        raise ValueError(f"unknown license profile {profile!r}: expected 'A' or 'B'")
    return norm


def _normalize_license_id(raw: str) -> str:
    collapsed = _WS_UNDERSCORE_RE.sub("-", raw.strip().lower())
    return _MULTI_DASH_RE.sub("-", collapsed).strip("-")


def _read_meta_json(path: Path, *, label: str) -> Mapping[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid meta.json for spaCy model {label!r}: {exc}") from exc
    if not isinstance(data, Mapping):
        raise ValueError(f"meta.json for spaCy model {label!r} must be a JSON object")
    return data


def _resolve_model_meta_from_name(model_name: str) -> Mapping[str, Any]:
    spec = None
    try:
        spec = importlib.util.find_spec(model_name)
    except (ImportError, ModuleNotFoundError, ValueError):
        spec = None

    if spec is not None and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            pkg_dir = Path(loc)
            direct_meta = pkg_dir / "meta.json"
            if direct_meta.is_file():
                return _read_meta_json(direct_meta, label=model_name)
            # Standard spaCy wheel layout stores meta.json inside <pkg>/<pkg>-<ver>/meta.json.
            for sub in sorted(pkg_dir.glob(f"{model_name}-*/meta.json")):
                if sub.is_file():
                    return _read_meta_json(sub, label=model_name)

    try:
        import spacy.util  # type: ignore[import-not-found]

        pkg_path = spacy.util.get_package_path(model_name)
        meta_file = Path(pkg_path) / "meta.json"
        if meta_file.is_file():
            return _read_meta_json(meta_file, label=model_name)
    except Exception:
        pass

    raise ValueError(
        f"cannot locate meta.json for spaCy model {model_name!r} to verify its license"
    )


def _extract_meta(meta_or_model_name: Any) -> tuple[Mapping[str, Any], str]:
    if isinstance(meta_or_model_name, Mapping):
        label = str(meta_or_model_name.get("name") or "<meta>")
        return meta_or_model_name, label
    if isinstance(meta_or_model_name, Path):
        target = meta_or_model_name / "meta.json" if meta_or_model_name.is_dir() else (
            meta_or_model_name
        )
        if not target.is_file():
            raise ValueError(f"spaCy meta.json not found at {target}")
        meta = _read_meta_json(target, label=str(meta_or_model_name))
        label = str(meta.get("name") or meta_or_model_name.name)
        return meta, label
    if hasattr(meta_or_model_name, "meta") and isinstance(meta_or_model_name.meta, Mapping):
        meta = meta_or_model_name.meta
        label = str(meta.get("name") or type(meta_or_model_name).__name__)
        return meta, label
    if isinstance(meta_or_model_name, str):
        clean = meta_or_model_name.strip()
        if not clean:
            raise ValueError("spaCy model name or meta path must not be empty")
        cand = Path(clean)
        if cand.exists():
            return _extract_meta(cand)
        meta = _resolve_model_meta_from_name(clean)
        label = str(meta.get("name") or clean)
        return meta, label
    raise TypeError(
        "meta_or_model_name must be a meta mapping, spaCy Language, Path, or model name, "
        f"got {type(meta_or_model_name).__name__}"
    )


def check_spacy_license(
    meta_or_model_name: Any,
    *,
    profile: str = "A",
) -> str:
    """Validate a spaCy model's ``meta.json`` license against ``profile``.

    Args:
        meta_or_model_name: Parsed ``meta.json`` mapping, loaded spaCy pipeline
            object with ``.meta``, path to a model directory / ``meta.json``,
            or installed spaCy model package name.
        profile: ``"A"`` (MIT-safe non-ShareAlike default) or ``"B"`` (opt-in
            research allowing ``CC-BY-SA-3.0`` / ``CC-BY-SA-4.0``).

    Returns:
        Canonical license string when allowed.

    Raises:
        ValueError: If the profile is invalid, ``meta.json`` cannot be located,
            or the model license is empty, blocked, or disallowed in ``profile``.
    """
    prof = normalize_license_profile(profile)
    meta, label = _extract_meta(meta_or_model_name)

    raw_license = meta.get("license")
    if not isinstance(raw_license, str) or not raw_license.strip():
        raise ValueError(
            f"spaCy model {label!r} has empty or missing 'license' field in meta.json "
            f"(profile {prof})"
        )

    norm = _normalize_license_id(raw_license)
    tokens = {tok for tok in _TOKEN_SPLIT_RE.split(norm) if tok}

    for prefix in _HARD_BLOCKED_PREFIXES:
        if norm.startswith(prefix):
            raise ValueError(
                f"spaCy model {label!r} license {raw_license!r} is forbidden in "
                f"both Profile A and Profile B"
            )
    bad_tokens = sorted(tokens & _HARD_BLOCKED_TOKENS)
    if bad_tokens:
        raise ValueError(
            f"spaCy model {label!r} license {raw_license!r} contains blocked term(s) "
            f"{bad_tokens} and is forbidden in both Profile A and Profile B"
        )

    if norm in PROFILE_A_ALLOWED:
        return PROFILE_A_ALLOWED[norm]

    if norm.startswith("cc-by-sa"):
        if prof == "A":
            raise ValueError(
                f"spaCy model {label!r} uses ShareAlike license {raw_license!r}, "
                f"which is rejected in Profile A (pass license_profile='B' to opt in)"
            )
        if norm in PROFILE_B_EXTRA_ALLOWED:
            return PROFILE_B_EXTRA_ALLOWED[norm]
        raise ValueError(
            f"spaCy model {label!r} uses unsupported ShareAlike license {raw_license!r} "
            f"in Profile B (allowed: CC-BY-SA-3.0, CC-BY-SA-4.0)"
        )

    raise ValueError(
        f"spaCy model {label!r} license {raw_license!r} is not on the allowlist "
        f"for Profile {prof}"
    )
