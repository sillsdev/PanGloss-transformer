"""Declarative corpus registry loader and guardrail validator."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ALLOWED_NON_SA_LICENSES: frozenset[str] = frozenset(
    {
        "cc0-1.0",
        "cc0",
        "public-domain",
        "pd",
        "mit",
        "apache-2.0",
        "bsd-2-clause",
        "bsd-3-clause",
        "cc-by-2.0",
        "cc-by-2.0-fr",
        "cc-by-3.0",
        "cc-by-4.0",
    }
)

ALLOWED_SA_LICENSES: frozenset[str] = frozenset(
    {
        "cc-by-sa-3.0",
        "cc-by-sa-4.0",
    }
)

KNOWN_HANDLERS: frozenset[str] = frozenset(
    {
        "europarl",
        "tatoeba",
        "global_voices",
        "gutenberg",
        "ud_conllu",
        "wikipedia",
        "morphynet",
    }
)

_BLOCKED_LICENSE_SEGMENTS: frozenset[str] = frozenset(
    {
        "nc",
        "nd",
        "noncommercial",
        "noderivs",
        "proprietary",
        "unknown",
    }
)

_BLOCKED_LICENSE_PHRASES: tuple[str, ...] = (
    "non-commercial",
    "no-derivs",
    "research-only",
    "all-rights-reserved",
)

_SPLIT_COMPOUND_RE = re.compile(r"[+,;/]|\band\b")
_SEGMENT_RE = re.compile(r"[^a-z0-9]+")
_MIN_SUBSTRING_RULE_LEN = 8


class CorpusConfigError(ValueError):
    """Raised when a corpus configuration violates schema or safety guardrails."""


@dataclass(frozen=True)
class ExcludePolicy:
    """Hard blocklist of excluded families, languages, licenses, and corpora."""

    excluded_families: tuple[str, ...]
    excluded_languages: frozenset[str]
    family_languages: dict[str, tuple[str, ...]]
    blocked_licenses: tuple[str, ...]
    blocked_corpus_ids: tuple[str, ...]
    flagged_corpora: dict[str, str] = field(default_factory=dict)

    def is_family_excluded(self, family: str) -> bool:
        return _normalize_id(family) in {_normalize_id(f) for f in self.excluded_families}

    def is_language_excluded(self, lang: str) -> bool:
        norm = _normalize_lang(lang)
        base = _base_lang(lang)
        return norm in self.excluded_languages or base in self.excluded_languages

    def is_corpus_blocked(self, identifier: str) -> str | None:
        """Return the matching blocked corpus rule if ``identifier`` is blocked."""
        segments = _identifier_segments(identifier)
        if not segments:
            return None
        for rule in self.blocked_corpus_ids:
            if _rule_matches_segments(rule, segments):
                return rule
        return None


def merge_exclude_policies(base: ExcludePolicy, extra: ExcludePolicy) -> ExcludePolicy:
    """Return a new ``ExcludePolicy`` equal to the union of ``base`` and ``extra``."""
    merged_family_langs: dict[str, tuple[str, ...]] = dict(base.family_languages)
    for fam, codes in extra.family_languages.items():
        existing = merged_family_langs.get(fam, ())
        merged_family_langs[fam] = tuple(dict.fromkeys((*existing, *codes)))
    merged_flagged = dict(base.flagged_corpora)
    merged_flagged.update(extra.flagged_corpora)
    return ExcludePolicy(
        excluded_families=tuple(
            dict.fromkeys((*base.excluded_families, *extra.excluded_families))
        ),
        excluded_languages=base.excluded_languages | extra.excluded_languages,
        family_languages=merged_family_langs,
        blocked_licenses=tuple(dict.fromkeys((*base.blocked_licenses, *extra.blocked_licenses))),
        blocked_corpus_ids=tuple(
            dict.fromkeys((*base.blocked_corpus_ids, *extra.blocked_corpus_ids))
        ),
        flagged_corpora=merged_flagged,
    )


@dataclass(frozen=True)
class CorpusSource:
    """Single declared corpus source inside a profile."""

    corpus_id: str
    handler: str
    source: str
    revision: str
    domain: str
    license: str
    share_alike: bool
    weight: float
    languages: tuple[str, ...]
    max_sentences_per_lang: int
    exclude_languages: tuple[str, ...] = ()
    license_note: str = ""
    opt_in: bool = False
    families: tuple[str, ...] = ()
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CorpusProfile:
    """Validated corpus profile combining sources and exclusion rules."""

    profile: str
    description: str
    share_alike: bool
    default_languages: tuple[str, ...]
    sources: tuple[CorpusSource, ...]
    exclude_policy: ExcludePolicy
    config_path: Path | None = None
    extends: tuple[str, ...] = ()
    families: tuple[str, ...] = ()

    def selected_sources(
        self,
        source_ids: Sequence[str] | None = None,
    ) -> tuple[CorpusSource, ...]:
        """Return all sources, or only those matching ``source_ids``."""
        if not source_ids:
            return self.sources
        wanted = {s.strip() for s in source_ids if s.strip()}
        available = {src.corpus_id for src in self.sources}
        missing = sorted(wanted - available)
        if missing:
            raise CorpusConfigError(
                f"Unknown source id(s) for profile {self.profile!r}: {', '.join(missing)}"
            )
        return tuple(src for src in self.sources if src.corpus_id in wanted)

    def normalized_weights(
        self,
        source_ids: Sequence[str] | None = None,
    ) -> dict[str, float]:
        """Return mixing weights normalized to sum to 1.0 across selected sources."""
        chosen = self.selected_sources(source_ids)
        total = sum(src.weight for src in chosen)
        if total <= 0:
            raise CorpusConfigError(f"Profile {self.profile!r} has non-positive total weight.")
        return {src.corpus_id: src.weight / total for src in chosen}


def _normalize_id(value: str) -> str:
    return re.sub(r"[\s_]+", "-", value.strip().lower())


def _normalize_lang(value: str) -> str:
    return value.strip().lower().replace("_", "-")


def _base_lang(value: str) -> str:
    return _normalize_lang(value).split("-", 1)[0]


def _normalize_license(value: str) -> str:
    prepared = re.sub(r"\s+and\s+", "/", value.strip(), flags=re.IGNORECASE)
    return re.sub(r"\s+", "-", prepared.lower())


def _compact(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _identifier_segments(identifier: str) -> list[str]:
    stripped = identifier.strip().lower()
    if not stripped:
        return []
    parts = [part for part in re.split(r"[/\\?#&=:\s]+", stripped) if part]
    if stripped not in parts:
        parts.append(stripped)
    return parts


def _rule_matches_segments(rule: str, segments: Sequence[str]) -> bool:
    rule_clean = rule.strip().lower()
    if not rule_clean:
        return False
    rule_parts = [part for part in rule_clean.split("/") if part]
    targets = [rule_clean]
    if rule_parts and rule_parts[-1] != rule_clean:
        targets.append(rule_parts[-1])

    for target in targets:
        target_compact = _compact(target)
        if not target_compact:
            continue
        if len(target_compact) >= _MIN_SUBSTRING_RULE_LEN:
            for seg in segments:
                if target_compact in _compact(seg):
                    return True
        else:
            for seg in segments:
                tokens = [tok for tok in _SEGMENT_RE.split(seg) if tok]
                if target_compact in tokens:
                    return True
    return False


def _iter_option_strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for k, v in value.items():
            if isinstance(k, str):
                yield k
            yield from _iter_option_strings(v)
    elif isinstance(value, list | tuple | set | frozenset):
        for item in value:
            yield from _iter_option_strings(item)


def is_license_share_alike(license_id: str) -> bool:
    """Return True if ``license_id`` carries ShareAlike or GFDL terms."""
    norm = _normalize_license(license_id)
    if "cc-by-sa" in norm or "share-alike" in norm or "sharealike" in norm:
        return True
    segments = set(_SEGMENT_RE.split(norm))
    return "sa" in segments or "gfdl" in segments


def is_license_allowed(
    license_id: str,
    policy: ExcludePolicy,
    *,
    allow_share_alike: bool,
) -> tuple[bool, str]:
    """Check whether ``license_id`` passes permissive and ShareAlike gates."""
    raw = license_id.strip()
    if not raw:
        return False, "License identifier is empty."

    norm = _normalize_license(raw)

    for phrase in _BLOCKED_LICENSE_PHRASES:
        if phrase in norm:
            return False, f"License {license_id!r} matches blocked term {phrase!r}."

    segments = [seg for seg in _SEGMENT_RE.split(norm) if seg]
    for seg in segments:
        if seg in _BLOCKED_LICENSE_SEGMENTS:
            return False, f"License {license_id!r} contains blocked component {seg!r}."

    for blocked in policy.blocked_licenses:
        blocked_norm = _normalize_license(blocked)
        if not blocked_norm:
            continue
        if norm == blocked_norm or norm.startswith(f"{blocked_norm}-") or blocked_norm in norm:
            return False, f"License {license_id!r} is blocked by policy rule {blocked!r}."

    share_alike = is_license_share_alike(raw)
    if share_alike and not allow_share_alike:
        return (
            False,
            f"ShareAlike license {license_id!r} is not allowed in a share_alike=false profile.",
        )

    parts = [p.strip(" -") for p in _SPLIT_COMPOUND_RE.split(norm) if p.strip(" -")]
    if not parts:
        return False, f"License {license_id!r} could not be parsed."

    allowed = ALLOWED_NON_SA_LICENSES | (ALLOWED_SA_LICENSES if allow_share_alike else frozenset())
    for part in parts:
        if part in allowed:
            continue
        if allow_share_alike and part == "gfdl":
            continue
        return False, f"License {license_id!r} (component {part!r}) is not on the allowlist."

    return True, "ok"


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise CorpusConfigError(f"YAML configuration file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise CorpusConfigError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, Mapping):
        raise CorpusConfigError(f"Expected a YAML mapping at root of {path}.")
    return dict(data)


def _require_str(mapping: Mapping[str, Any], key: str, ctx: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise CorpusConfigError(f"{ctx}: field {key!r} must be a non-empty string.")
    return value.strip()


def _optional_str_tuple(mapping: Mapping[str, Any], key: str, ctx: str) -> tuple[str, ...]:
    value = mapping.get(key)
    if value is None:
        return ()
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, list):
        items = value
    else:
        raise CorpusConfigError(f"{ctx}: field {key!r} must be a list of strings.")
    result: list[str] = []
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise CorpusConfigError(f"{ctx}: field {key!r} contains an invalid entry: {item!r}.")
        result.append(item.strip())
    return tuple(result)


def _require_str_tuple(mapping: Mapping[str, Any], key: str, ctx: str) -> tuple[str, ...]:
    items = _optional_str_tuple(mapping, key, ctx)
    if not items:
        raise CorpusConfigError(f"{ctx}: field {key!r} must be a non-empty list of strings.")
    return items


def load_exclude_policy(path: Path) -> ExcludePolicy:
    """Load and validate an ``exclude-families.yaml`` policy file."""
    data = _load_yaml_mapping(path)
    ctx = str(path)

    raw_families = data.get("excluded_families")
    if not isinstance(raw_families, Mapping) or not raw_families:
        raise CorpusConfigError(f"{ctx}: 'excluded_families' must be a non-empty mapping.")

    excluded_families: list[str] = []
    family_languages: dict[str, tuple[str, ...]] = {}
    excluded_langs: set[str] = set()

    for fam_name, codes in raw_families.items():
        if not isinstance(fam_name, str) or not fam_name.strip():
            raise CorpusConfigError(f"{ctx}: invalid family name {fam_name!r}.")
        if not isinstance(codes, list) or not codes:
            raise CorpusConfigError(
                f"{ctx}: excluded family {fam_name!r} must map to a non-empty list of codes."
            )
        norm_fam = _normalize_id(fam_name)
        cleaned_codes: list[str] = []
        for code in codes:
            if not isinstance(code, str) or not code.strip():
                raise CorpusConfigError(
                    f"{ctx}: excluded family {fam_name!r} contains invalid code {code!r}."
                )
            norm_code = _normalize_lang(code)
            cleaned_codes.append(norm_code)
            excluded_langs.add(norm_code)
        excluded_families.append(norm_fam)
        family_languages[norm_fam] = tuple(cleaned_codes)

    extra_excluded = _optional_str_tuple(data, "excluded_languages", ctx)
    for code in extra_excluded:
        excluded_langs.add(_normalize_lang(code))

    blocked_licenses = _require_str_tuple(data, "blocked_licenses", ctx)
    blocked_corpus_ids = _require_str_tuple(data, "blocked_corpus_ids", ctx)

    raw_flagged = data.get("flagged_corpora") or {}
    if not isinstance(raw_flagged, Mapping):
        raise CorpusConfigError(f"{ctx}: 'flagged_corpora' must be a mapping.")
    flagged_corpora = {
        str(k).strip(): str(v).strip() for k, v in raw_flagged.items() if str(k).strip()
    }

    return ExcludePolicy(
        excluded_families=tuple(excluded_families),
        excluded_languages=frozenset(excluded_langs),
        family_languages=family_languages,
        blocked_licenses=blocked_licenses,
        blocked_corpus_ids=blocked_corpus_ids,
        flagged_corpora=flagged_corpora,
    )


def _parse_source(corpus_id: str, raw: Any, ctx: str) -> CorpusSource:
    if not isinstance(raw, Mapping):
        raise CorpusConfigError(f"{ctx}: source {corpus_id!r} must be a mapping.")
    sctx = f"{ctx} [source={corpus_id}]"

    handler = _require_str(raw, "handler", sctx)
    source = _require_str(raw, "source", sctx)
    revision = _require_str(raw, "revision", sctx)
    domain = _require_str(raw, "domain", sctx)
    license_id = _require_str(raw, "license", sctx)

    share_alike = raw.get("share_alike")
    if not isinstance(share_alike, bool):
        raise CorpusConfigError(f"{sctx}: field 'share_alike' must be a boolean.")

    weight = raw.get("weight")
    if isinstance(weight, bool) or not isinstance(weight, int | float):
        raise CorpusConfigError(f"{sctx}: field 'weight' must be a positive number.")

    max_sents = raw.get("max_sentences_per_lang")
    if isinstance(max_sents, bool) or not isinstance(max_sents, int):
        raise CorpusConfigError(
            f"{sctx}: field 'max_sentences_per_lang' must be a positive integer."
        )

    languages = tuple(_normalize_lang(code) for code in _require_str_tuple(raw, "languages", sctx))
    exclude_languages = tuple(
        _normalize_lang(code) for code in _optional_str_tuple(raw, "exclude_languages", sctx)
    )

    families = _optional_str_tuple(raw, "families", sctx)
    single_family = raw.get("family")
    if isinstance(single_family, str) and single_family.strip():
        families = (*families, single_family.strip())

    opt_in = raw.get("opt_in", False)
    if not isinstance(opt_in, bool):
        raise CorpusConfigError(f"{sctx}: field 'opt_in' must be a boolean.")

    license_note = str(raw.get("license_note", "") or "").strip()
    options_raw = raw.get("options") or {}
    if not isinstance(options_raw, Mapping):
        raise CorpusConfigError(f"{sctx}: field 'options' must be a mapping.")

    return CorpusSource(
        corpus_id=corpus_id.strip(),
        handler=handler,
        source=source,
        revision=revision,
        domain=domain,
        license=license_id,
        share_alike=share_alike,
        weight=float(weight),
        languages=languages,
        max_sentences_per_lang=max_sents,
        exclude_languages=exclude_languages,
        license_note=license_note,
        opt_in=opt_in,
        families=families,
        options=dict(options_raw),
    )


def validate_source(
    source: CorpusSource,
    policy: ExcludePolicy,
    *,
    allow_share_alike: bool,
) -> None:
    """Validate a single ``CorpusSource`` against all guardrails."""
    ctx = f"source {source.corpus_id!r}"

    if not source.corpus_id.strip():
        raise CorpusConfigError("Source corpus_id must not be empty.")
    if source.handler not in KNOWN_HANDLERS:
        known = ", ".join(sorted(KNOWN_HANDLERS))
        raise CorpusConfigError(f"{ctx}: unknown handler {source.handler!r} (expected: {known}).")
    if not math.isfinite(source.weight) or source.weight <= 0:
        raise CorpusConfigError(f"{ctx}: weight must be finite and > 0, got {source.weight}.")
    if source.max_sentences_per_lang <= 0:
        raise CorpusConfigError(
            f"{ctx}: max_sentences_per_lang must be > 0, got {source.max_sentences_per_lang}."
        )
    if not source.languages:
        raise CorpusConfigError(f"{ctx}: languages must not be empty.")

    blocked_by_id = policy.is_corpus_blocked(source.corpus_id)
    if blocked_by_id is not None:
        raise CorpusConfigError(f"{ctx}: blocked corpus ID matching rule {blocked_by_id!r}.")

    blocked_by_src = policy.is_corpus_blocked(source.source)
    if blocked_by_src is not None:
        raise CorpusConfigError(
            f"{ctx}: blocked source {source.source!r} matching rule {blocked_by_src!r}."
        )

    for opt_str in _iter_option_strings(source.options):
        blocked_by_opt = policy.is_corpus_blocked(opt_str)
        if blocked_by_opt is not None:
            raise CorpusConfigError(
                f"{ctx}: blocked option value {opt_str!r} matching rule {blocked_by_opt!r}."
            )

    for fam in source.families:
        if policy.is_family_excluded(fam):
            raise CorpusConfigError(f"{ctx}: references excluded language family {fam!r}.")

    for lang in source.languages:
        if policy.is_language_excluded(lang):
            raise CorpusConfigError(
                f"{ctx}: contains excluded target language {lang!r}."
            )

    lic_is_sa = is_license_share_alike(source.license)
    if lic_is_sa and not source.share_alike:
        raise CorpusConfigError(
            f"{ctx}: license {source.license!r} is ShareAlike, so share_alike cannot be false."
        )

    ok, reason = is_license_allowed(
        source.license,
        policy,
        allow_share_alike=allow_share_alike,
    )
    if not ok:
        raise CorpusConfigError(f"{ctx}: {reason}")

    if source.share_alike and not allow_share_alike:
        raise CorpusConfigError(
            f"{ctx}: share_alike source is not permitted in a share_alike=false profile."
        )


def validate_profile(profile: CorpusProfile) -> None:
    """Validate an entire ``CorpusProfile`` and every source inside it."""
    policy = profile.exclude_policy
    if not profile.profile.strip():
        raise CorpusConfigError("Profile name must not be empty.")
    if not profile.default_languages:
        raise CorpusConfigError(f"profile {profile.profile!r}: default_languages must be set.")
    if not profile.sources:
        raise CorpusConfigError(f"profile {profile.profile!r}: must declare at least one source.")

    for fam in profile.families:
        if policy.is_family_excluded(fam):
            raise CorpusConfigError(
                f"profile {profile.profile!r}: references excluded language family {fam!r}."
            )

    for lang in profile.default_languages:
        if policy.is_language_excluded(lang):
            raise CorpusConfigError(
                f"profile {profile.profile!r}: default_languages contains excluded "
                f"target language {lang!r}."
            )

    seen_ids: set[str] = set()
    for src in profile.sources:
        if src.corpus_id in seen_ids:
            raise CorpusConfigError(
                f"profile {profile.profile!r}: duplicate corpus_id {src.corpus_id!r}."
            )
        seen_ids.add(src.corpus_id)
        validate_source(src, policy, allow_share_alike=profile.share_alike)


def _load_profile_recursive(
    path: Path,
    *,
    exclude_path: Path | None,
    visiting: set[Path],
) -> tuple[dict[str, CorpusSource], dict[str, Any], ExcludePolicy, tuple[str, ...]]:
    resolved = path.resolve()
    if resolved in visiting:
        raise CorpusConfigError(f"Cyclic 'extends' reference detected at {resolved}.")
    visiting.add(resolved)
    try:
        data = _load_yaml_mapping(resolved)
        ctx = str(path)

        extends_raw = data.get("extends")
        extends_list = _optional_str_tuple({"extends": extends_raw}, "extends", ctx)

        merged_sources: dict[str, CorpusSource] = {}
        parent_defaults: tuple[str, ...] = ()
        parent_exclude: ExcludePolicy | None = None
        seen_extends: list[str] = []

        for rel in extends_list:
            parent_path = (resolved.parent / rel).resolve()
            p_sources, p_meta, p_exclude, p_ext = _load_profile_recursive(
                parent_path,
                exclude_path=exclude_path,
                visiting=visiting,
            )
            merged_sources.update(p_sources)
            if p_meta.get("default_languages"):
                parent_defaults = p_meta["default_languages"]
            if parent_exclude is None:
                parent_exclude = p_exclude
            else:
                parent_exclude = merge_exclude_policies(parent_exclude, p_exclude)
            seen_extends.extend(p_ext)
            seen_extends.append(rel)

        # Resolve and union exclusion policies across parent(s) and child.
        local_policy: ExcludePolicy | None = None
        if data.get("exclude_file"):
            eff_exclude = (resolved.parent / _require_str(data, "exclude_file", ctx)).resolve()
            local_policy = load_exclude_policy(eff_exclude)

        policy: ExcludePolicy | None = parent_exclude
        if local_policy is not None:
            policy = (
                local_policy if policy is None else merge_exclude_policies(policy, local_policy)
            )
        if exclude_path is not None:
            override_policy = load_exclude_policy(exclude_path)
            policy = (
                override_policy
                if policy is None
                else merge_exclude_policies(policy, override_policy)
            )
        if policy is None:
            raise CorpusConfigError(
                f"{ctx}: missing 'exclude_file' and no --exclude policy supplied."
            )

        raw_sources = data.get("sources") or {}
        if not isinstance(raw_sources, Mapping):
            raise CorpusConfigError(f"{ctx}: 'sources' must be a mapping.")
        for cid, sdata in raw_sources.items():
            if not isinstance(cid, str) or not cid.strip():
                raise CorpusConfigError(f"{ctx}: invalid corpus_id key {cid!r}.")
            parsed = _parse_source(cid, sdata, ctx)
            merged_sources[parsed.corpus_id] = parsed

        raw_defaults = data.get("default_languages")
        if raw_defaults is not None:
            default_languages = tuple(
                _normalize_lang(code)
                for code in _require_str_tuple(data, "default_languages", ctx)
            )
        else:
            default_languages = parent_defaults

        profile_name = _require_str(data, "profile", ctx)
        description = str(data.get("description", "") or "").strip()
        share_alike = data.get("share_alike")
        if not isinstance(share_alike, bool):
            raise CorpusConfigError(f"{ctx}: field 'share_alike' must be a boolean.")

        families = _optional_str_tuple(data, "families", ctx)
        single_family = data.get("family")
        if isinstance(single_family, str) and single_family.strip():
            families = (*families, single_family.strip())

        meta = {
            "profile": profile_name,
            "description": description,
            "share_alike": share_alike,
            "default_languages": default_languages,
            "families": families,
        }
        return merged_sources, meta, policy, tuple(seen_extends)
    finally:
        visiting.remove(resolved)


def load_profile(path: Path, *, exclude_path: Path | None = None) -> CorpusProfile:
    """Load, merge (via ``extends``), and validate a corpus profile YAML file."""
    sources_map, meta, policy, extends = _load_profile_recursive(
        path,
        exclude_path=exclude_path,
        visiting=set(),
    )
    profile = CorpusProfile(
        profile=meta["profile"],
        description=meta["description"],
        share_alike=meta["share_alike"],
        default_languages=meta["default_languages"],
        sources=tuple(sources_map.values()),
        exclude_policy=policy,
        config_path=path,
        extends=extends,
        families=meta["families"],
    )
    validate_profile(profile)
    return profile
