"""Reproducible multi-domain corpus fetcher, normalizer, and splitter."""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import unicodedata
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .manifest import (
    CorpusManifest,
    compute_dir_sha256,
    compute_text_sha256,
    utc_now_iso,
    write_manifest,
)
from .registry import (
    CorpusConfigError,
    CorpusProfile,
    CorpusSource,
    ExcludePolicy,
    _base_lang,
    _normalize_lang,
    validate_profile,
)

_WS_RE = re.compile(r"\s+")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_GUTENBERG_START_RE = re.compile(
    r"^\s*\*{3}\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK\b.*\*{3}\s*$",
    re.IGNORECASE,
)
_GUTENBERG_END_RE = re.compile(
    r"^\s*\*{3}\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK\b.*\*{3}\s*$",
    re.IGNORECASE,
)

DEFAULT_OVERSAMPLE_FACTOR = 4
_ALLOWED_URL_SCHEMES = frozenset({"http", "https"})
_MAX_GUTENDEX_PAGES = 10

ISO1_TO_ISO3: dict[str, str] = {
    "ca": "cat",
    "cs": "ces",
    "de": "deu",
    "el": "ell",
    "en": "eng",
    "es": "spa",
    "fi": "fin",
    "fr": "fra",
    "hr": "hrv",
    "hu": "hun",
    "is": "isl",
    "it": "ita",
    "lt": "lit",
    "pl": "pol",
    "pt": "por",
    "ro": "ron",
    "ru": "rus",
    "sh": "hbs",
    "sk": "slk",
    "sv": "swe",
    "tr": "tur",
    "tur": "tur",
}

FetchHandler = Callable[[CorpusSource, str, int, Path | None], Iterable[str]]


@dataclass(frozen=True)
class FetchOptions:
    """Runtime options controlling corpus fetching and manifest emission."""

    output_dir: Path
    manifest_dir: Path
    seed: int = 42
    dry_run: bool = False
    languages: tuple[str, ...] | None = None
    sources: tuple[str, ...] | None = None
    include_opt_in: bool = False
    max_sentences_per_lang: int | None = None
    oversample_factor: int = DEFAULT_OVERSAMPLE_FACTOR
    val_ratio: float = 0.05
    test_ratio: float = 0.05
    command: str = ""
    local_fixtures_dir: Path | None = None
    created_utc: str | None = None


@dataclass(frozen=True)
class FetchResult:
    """Outcome for a single corpus source processed by ``fetch_profile``."""

    corpus_id: str
    manifest_path: Path
    manifest: CorpusManifest
    output_path: Path | None


def normalize_text(text: str) -> str:
    """Apply Unicode NFC normalization, strip control characters, and collapse whitespace."""
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = _CTRL_RE.sub("", cleaned)
    cleaned = _WS_RE.sub(" ", cleaned).strip()
    return cleaned


def deduplicate_lines(lines: Iterable[str]) -> list[str]:
    """Normalize lines and drop empties and exact duplicates while preserving order."""
    seen: set[str] = set()
    output: list[str] = []
    for raw in lines:
        norm = normalize_text(raw)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        output.append(norm)
    return output


def deterministic_sample(
    items: Sequence[str],
    max_items: int,
    *,
    seed: int,
) -> list[str]:
    """Deterministically cap ``items`` to at most ``max_items`` entries."""
    if max_items <= 0:
        return []
    if len(items) <= max_items:
        return list(items)
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(items)), max_items))
    return [items[i] for i in indices]


def deterministic_split(
    items: Sequence[str],
    *,
    val_ratio: float = 0.05,
    test_ratio: float = 0.05,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Split ``items`` deterministically into ``train``, ``val``, and ``test`` sets."""
    if val_ratio < 0 or test_ratio < 0 or val_ratio + test_ratio >= 1.0:
        raise ValueError(
            f"Invalid split ratios: val_ratio={val_ratio}, test_ratio={test_ratio}."
        )
    ordered = list(items)
    rng = random.Random(seed)
    rng.shuffle(ordered)
    total = len(ordered)
    if total == 0:
        return {"train": [], "val": [], "test": []}
    n_test = int(total * test_ratio)
    n_val = int(total * val_ratio)
    test_items = ordered[:n_test]
    val_items = ordered[n_test : n_test + n_val]
    train_items = ordered[n_test + n_val :]
    return {"train": train_items, "val": val_items, "test": test_items}


def _sorted_pair(lang: str, pivot: str = "en", *, alt_pivot: str = "de") -> str:
    """Return an alphabetically sorted translation pair key such as ``de-en`` or ``en-fi``."""
    base = _base_lang(lang)
    other = alt_pivot if base == pivot else pivot
    first, second = sorted((base, other))
    return f"{first}-{second}"


def _to_iso3(lang: str, lang_map: dict[str, str] | None = None) -> str:
    base = _base_lang(lang)
    if lang_map and base in lang_map:
        return lang_map[base].strip().lower()
    if base in ISO1_TO_ISO3:
        return ISO1_TO_ISO3[base]
    return base


def _extract_conllu_texts(lines: Iterable[str]) -> list[str]:
    """Extract sentence strings from ``# text = ...`` headers in CoNLL-U data."""
    texts: list[str] = []
    current_tokens: list[str] = []
    saw_text_comment = False

    def flush() -> None:
        nonlocal current_tokens, saw_text_comment
        if not saw_text_comment and current_tokens:
            texts.append(" ".join(current_tokens))
        current_tokens = []
        saw_text_comment = False

    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            flush()
            continue
        if line.startswith("# text = "):
            texts.append(line[len("# text = ") :].strip())
            saw_text_comment = True
            continue
        if line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) >= 2 and "-" not in cols[0] and "." not in cols[0]:
            current_tokens.append(cols[1])
    flush()
    return texts


def _extract_morphynet_entries(lines: Iterable[str]) -> list[str]:
    """Extract normalized word-form records from MorphyNet TSV lines."""
    entries: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        entries.append(line)
    return entries


def _read_local_fixture(
    source: CorpusSource,
    lang: str,
    fixtures_dir: Path,
) -> Iterable[str]:
    base_dir = fixtures_dir / source.corpus_id
    base = _base_lang(lang)
    lang3 = _to_iso3(base, source.options.get("lang_map"))
    candidates = [
        base_dir / f"{base}.txt",
        base_dir / f"{base}.conllu",
        base_dir / f"{base}.tsv",
        base_dir / f"{lang3}.tsv",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        content = path.read_text(encoding="utf-8").splitlines()
        if path.suffix == ".conllu":
            return _extract_conllu_texts(content)
        if path.suffix == ".tsv":
            return _extract_morphynet_entries(content)
        return content
    raise FileNotFoundError(
        f"Local fixture not found for corpus {source.corpus_id!r}, lang {lang!r} in {base_dir}."
    )


def _require_datasets_module() -> Any:
    try:
        import datasets  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "The optional 'datasets' package is required for remote HuggingFace fetches. "
            "Install with: uv sync --extra pretrain"
        ) from exc
    return datasets


def _validate_http_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() not in _ALLOWED_URL_SCHEMES:
        raise ValueError(
            f"Refusing URL with unsupported scheme {parsed.scheme!r}: {url!r} "
            "(only http and https are allowed)."
        )
    return url


def _http_get_lines(url: str) -> list[str]:
    safe_url = _validate_http_url(url)
    with urllib.request.urlopen(safe_url, timeout=60) as resp:  # noqa: S310
        charset = resp.headers.get_content_charset() or "utf-8"
        return resp.read().decode(charset, errors="replace").splitlines()


def _http_get_json(url: str) -> Any:
    text = "\n".join(_http_get_lines(url))
    return json.loads(text)


def _fetch_europarl(
    source: CorpusSource,
    lang: str,
    max_items: int,
    fixtures_dir: Path | None,
) -> Iterable[str]:
    if fixtures_dir is not None:
        return _read_local_fixture(source, lang, fixtures_dir)
    datasets = _require_datasets_module()
    base = _base_lang(lang)
    pair = _sorted_pair(base, pivot="en", alt_pivot="de")
    stream = datasets.load_dataset(
        source.source,
        pair,
        split="train",
        streaming=True,
        revision=source.revision,
    )
    results: list[str] = []
    for row in stream:
        translation = row.get("translation") or {}
        text = translation.get(base, "")
        if text:
            results.append(str(text))
        if len(results) >= max_items:
            break
    return results


def _fetch_tatoeba(
    source: CorpusSource,
    lang: str,
    max_items: int,
    fixtures_dir: Path | None,
) -> Iterable[str]:
    if fixtures_dir is not None:
        return _read_local_fixture(source, lang, fixtures_dir)
    datasets = _require_datasets_module()
    lang_map = source.options.get("lang_map")
    lang3 = _to_iso3(lang, lang_map)
    pair = _sorted_pair(lang3, pivot="eng", alt_pivot="deu")
    first_lang = pair.split("-", 1)[0]
    field_name = "sourceString" if lang3 == first_lang else "targetString"

    configured_split = source.options.get("split")
    splits_to_try = [str(configured_split)] if configured_split else ["train", "validation", "test"]
    stream = None
    last_err: Exception | None = None
    for split_name in splits_to_try:
        try:
            stream = datasets.load_dataset(
                source.source,
                name=pair,
                split=split_name,
                streaming=True,
                revision=source.revision,
            )
            break
        except (KeyError, ValueError) as exc:
            last_err = exc
    if stream is None:
        raise RuntimeError(
            f"Could not open Tatoeba split for pair {pair!r} in {source.source!r}: {last_err}"
        )

    results: list[str] = []
    for row in stream:
        text = row.get(field_name) or row.get("text") or ""
        if text:
            results.append(str(text))
        if len(results) >= max_items:
            break
    return results


def _fetch_global_voices(
    source: CorpusSource,
    lang: str,
    max_items: int,
    fixtures_dir: Path | None,
) -> Iterable[str]:
    if fixtures_dir is not None:
        return _read_local_fixture(source, lang, fixtures_dir)
    datasets = _require_datasets_module()
    base = _base_lang(lang)
    pair = _sorted_pair(base, pivot="en", alt_pivot="de")
    stream = datasets.load_dataset(
        source.source,
        pair,
        split="train",
        streaming=True,
        revision=source.revision,
    )
    results: list[str] = []
    for row in stream:
        translation = row.get("translation") or {}
        text = translation.get(base, "") or row.get("text", "")
        if text:
            results.append(str(text))
        if len(results) >= max_items:
            break
    return results


def _strip_gutenberg_boilerplate(lines: Sequence[str]) -> list[str]:
    """Strip standard Project Gutenberg header and footer boilerplate lines."""
    start_idx: int | None = None
    end_idx: int | None = None
    for idx, line in enumerate(lines):
        if start_idx is None and _GUTENBERG_START_RE.match(line):
            start_idx = idx + 1
            continue
        if _GUTENBERG_END_RE.match(line):
            end_idx = idx
            break
    return list(lines[start_idx:end_idx])


def _gutenberg_urls_from_catalog(
    catalog_url: str,
    lang: str,
    *,
    max_pages: int = _MAX_GUTENDEX_PAGES,
) -> list[str]:
    base = _base_lang(lang)
    sep = "&" if "?" in catalog_url else "?"
    query = urllib.parse.urlencode({"languages": base, "copyright": "false"})
    next_url: str | None = f"{catalog_url}{sep}{query}"
    urls: list[str] = []
    seen_book_urls: set[str] = set()
    seen_pages: set[str] = set()
    pages = 0

    while next_url and pages < max_pages:
        if next_url in seen_pages:
            break
        seen_pages.add(next_url)
        pages += 1
        payload = _http_get_json(next_url)
        if not isinstance(payload, dict):
            break
        for book in payload.get("results", []):
            formats = book.get("formats") or {}
            for mime, url in formats.items():
                if not isinstance(url, str):
                    continue
                if mime.startswith("text/plain"):
                    parsed = urllib.parse.urlsplit(url)
                    if parsed.scheme.lower() in _ALLOWED_URL_SCHEMES:
                        if url not in seen_book_urls:
                            seen_book_urls.add(url)
                            urls.append(url)
                        break
        raw_next = payload.get("next")
        if isinstance(raw_next, str) and raw_next.strip():
            next_url = urllib.parse.urljoin(next_url, raw_next.strip())
        else:
            next_url = None
    return urls


def _fetch_gutenberg(
    source: CorpusSource,
    lang: str,
    max_items: int,
    fixtures_dir: Path | None,
) -> Iterable[str]:
    if fixtures_dir is not None:
        return _read_local_fixture(source, lang, fixtures_dir)
    base = _base_lang(lang)
    explicit_urls = (source.options.get("urls") or {}).get(base) or []
    book_urls = [str(u) for u in explicit_urls]
    if not book_urls:
        catalog_url = str(source.options.get("catalog_url") or "https://gutendex.com/books/")
        raw_max_pages = source.options.get("max_pages")
        max_pages = (
            raw_max_pages
            if isinstance(raw_max_pages, int)
            and not isinstance(raw_max_pages, bool)
            and raw_max_pages > 0
            else _MAX_GUTENDEX_PAGES
        )
        book_urls = _gutenberg_urls_from_catalog(catalog_url, base, max_pages=max_pages)
    if not book_urls:
        raise RuntimeError(
            f"No Project Gutenberg URLs resolved for source {source.corpus_id!r}, lang {lang!r}."
        )
    results: list[str] = []
    for url in book_urls:
        for line in _strip_gutenberg_boilerplate(_http_get_lines(url)):
            if line.strip():
                results.append(line)
            if len(results) >= max_items:
                return results
    return results


def _resolve_ud_conllu_url(source: CorpusSource, lang: str) -> str:
    base = _base_lang(lang)
    direct_url = source.options.get("conllu_url")
    if direct_url:
        return str(direct_url)
    lang_urls = source.options.get("urls") or {}
    if base in lang_urls:
        return str(lang_urls[base])
    lang_files = source.options.get("files") or {}
    filename = lang_files.get(base) or source.options.get("conllu_file")
    if not filename:
        raise CorpusConfigError(
            f"UD source {source.corpus_id!r} for language {lang!r} is missing "
            "options.files.<lang>, options.conllu_file, or options.conllu_url."
        )
    return f"https://raw.githubusercontent.com/{source.source}/{source.revision}/{filename}"


def _fetch_ud_conllu(
    source: CorpusSource,
    lang: str,
    max_items: int,
    fixtures_dir: Path | None,
) -> Iterable[str]:
    if fixtures_dir is not None:
        return _read_local_fixture(source, lang, fixtures_dir)
    url = _resolve_ud_conllu_url(source, lang)
    texts = _extract_conllu_texts(_http_get_lines(url))
    return texts[:max_items]


def _fetch_wikipedia(
    source: CorpusSource,
    lang: str,
    max_items: int,
    fixtures_dir: Path | None,
) -> Iterable[str]:
    if fixtures_dir is not None:
        return _read_local_fixture(source, lang, fixtures_dir)
    datasets = _require_datasets_module()
    base = _base_lang(lang)
    subset = f"{source.revision}.{base}"
    stream = datasets.load_dataset(
        source.source,
        subset,
        split="train",
        streaming=True,
    )
    results: list[str] = []
    for row in stream:
        text = str(row.get("text", ""))
        for line in text.splitlines():
            if line.strip():
                results.append(line)
                if len(results) >= max_items:
                    return results
    return results


def _fetch_morphynet(
    source: CorpusSource,
    lang: str,
    max_items: int,
    fixtures_dir: Path | None,
) -> Iterable[str]:
    base = _base_lang(lang)
    excluded = {_base_lang(code) for code in source.exclude_languages} | {"tur", "tr"}
    if base in excluded:
        raise CorpusConfigError(
            f"MorphyNet explicitly refuses excluded language {lang!r}."
        )
    if fixtures_dir is not None:
        return _read_local_fixture(source, base, fixtures_dir)

    lang3 = _to_iso3(base, source.options.get("lang_map"))
    raw_subsets = source.options.get("subsets") or ("inflectional", "derivational")
    subsets = [str(s).strip() for s in raw_subsets if str(s).strip()]
    url_template = str(
        source.options.get(
            "url_template",
            "https://raw.githubusercontent.com/"
            "{source}/{revision}/{lang3}/{lang3}.{subset}.v1.tsv",
        )
    )
    if not subsets or max_items <= 0:
        return []
    subset_entries: list[list[str]] = []
    for subset in subsets:
        url = url_template.format(
            source=source.source,
            revision=source.revision,
            lang=base,
            lang3=lang3,
            subset=subset,
        )
        entries = _extract_morphynet_entries(_http_get_lines(url))
        subset_entries.append(entries[:max_items])

    results: list[str] = []
    idx = 0
    while len(results) < max_items:
        added = False
        for entries in subset_entries:
            if idx < len(entries):
                results.append(entries[idx])
                added = True
                if len(results) >= max_items:
                    break
        if not added:
            break
        idx += 1
    return results


FETCH_HANDLERS: dict[str, FetchHandler] = {
    "europarl": _fetch_europarl,
    "tatoeba": _fetch_tatoeba,
    "global_voices": _fetch_global_voices,
    "gutenberg": _fetch_gutenberg,
    "ud_conllu": _fetch_ud_conllu,
    "wikipedia": _fetch_wikipedia,
    "morphynet": _fetch_morphynet,
}


def _resolve_languages(
    source: CorpusSource,
    profile: CorpusProfile,
    requested: tuple[str, ...] | None,
    policy: ExcludePolicy,
) -> list[str]:
    # Per-source languages are authoritative (single-language UD treebanks can
    # extend beyond profile.default_languages).
    source_excluded = {_base_lang(lang) for lang in source.exclude_languages}
    source_langs = {_base_lang(lang) for lang in source.languages}
    if requested is not None:
        cleaned = [_normalize_lang(lang) for lang in requested if lang.strip()]
        resolved: list[str] = []
        seen: set[str] = set()
        for lang in cleaned:
            if policy.is_language_excluded(lang):
                raise CorpusConfigError(
                    f"Requested language {lang!r} is excluded by family blocklist."
                )
            base = _base_lang(lang)
            if base in source_excluded:
                raise CorpusConfigError(
                    f"Requested language {lang!r} is excluded by source {source.corpus_id!r}."
                )
            if base in source_langs and base not in seen:
                seen.add(base)
                resolved.append(base)
        return resolved
    effective: list[str] = []
    seen_effective: set[str] = set()
    for lang in source.languages:
        if policy.is_language_excluded(lang):
            continue
        base = _base_lang(lang)
        if base in source_excluded or base in seen_effective:
            continue
        seen_effective.add(base)
        effective.append(base)
    if not effective:
        raise CorpusConfigError(
            f"profile {profile.profile!r}, source {source.corpus_id!r}: "
            "no allowed languages left."
        )
    return effective


def _plan_sha256(
    profile: CorpusProfile,
    source: CorpusSource,
    languages: Sequence[str],
    options: FetchOptions,
    max_per_lang: int,
) -> str:
    payload = {
        "corpus_id": source.corpus_id,
        "default_languages": sorted(profile.default_languages),
        "domain": source.domain,
        "exclude_languages": sorted(source.exclude_languages),
        "excluded_families": sorted(profile.exclude_policy.excluded_families),
        "excluded_languages": sorted(profile.exclude_policy.excluded_languages),
        "handler": source.handler,
        "languages": list(languages),
        "license": source.license,
        "max_sentences_per_lang": max_per_lang,
        "options": source.options,
        "oversample_factor": options.oversample_factor,
        "profile": profile.profile,
        "revision": source.revision,
        "seed": options.seed,
        "share_alike": source.share_alike,
        "source": source.source,
        "test_ratio": options.test_ratio,
        "val_ratio": options.val_ratio,
    }
    return compute_text_sha256(json.dumps(payload, sort_keys=True))


def _default_command(profile: CorpusProfile, options: FetchOptions) -> str:
    cfg = profile.config_path.name if profile.config_path else f"{profile.profile}.yaml"
    parts = ["pg-transformer corpus fetch", f"--config {cfg}", f"--seed {options.seed}"]
    if options.languages:
        parts.append(f"--languages {','.join(options.languages)}")
    if options.sources:
        parts.append(f"--sources {','.join(options.sources)}")
    if options.max_sentences_per_lang is not None:
        parts.append(f"--max-sentences-per-lang {options.max_sentences_per_lang}")
    if options.include_opt_in:
        parts.append("--include-opt-in")
    if options.dry_run:
        parts.append("--dry-run")
    return " ".join(parts)


def _source_seed(base_seed: int, corpus_id: str, lang: str) -> int:
    digest = compute_text_sha256(f"{base_seed}:{corpus_id}:{lang}")
    return int(digest[:8], 16)


def fetch_profile(profile: CorpusProfile, options: FetchOptions) -> list[FetchResult]:
    """Validate and fetch (or dry-run) selected non-opt-in (or opted-in) sources."""
    validate_profile(profile)
    if options.max_sentences_per_lang is not None and options.max_sentences_per_lang <= 0:
        raise CorpusConfigError(
            f"max_sentences_per_lang must be > 0, got {options.max_sentences_per_lang}."
        )
    if options.oversample_factor <= 0:
        raise CorpusConfigError(
            f"oversample_factor must be > 0, got {options.oversample_factor}."
        )

    policy = profile.exclude_policy
    explicit_sources = bool(options.sources)
    selected = profile.selected_sources(options.sources)
    command = options.command or _default_command(profile, options)
    created_utc = options.created_utc or utc_now_iso()
    excluded_families = sorted(policy.excluded_families)

    if options.languages is not None:
        for lang in options.languages:
            norm = lang.strip().lower().replace("_", "-")
            if norm and policy.is_language_excluded(norm):
                raise CorpusConfigError(
                    f"Requested language {norm!r} is excluded by family blocklist."
                )

    results: list[FetchResult] = []
    for source in selected:
        if source.opt_in and not (explicit_sources or options.include_opt_in):
            continue

        langs = _resolve_languages(source, profile, options.languages, policy)
        if not langs:
            continue

        cap = source.max_sentences_per_lang
        if options.max_sentences_per_lang is not None:
            cap = min(cap, options.max_sentences_per_lang)

        manifest_path = options.manifest_dir / f"{source.corpus_id}.json"

        if options.dry_run:
            manifest = CorpusManifest(
                corpus_id=source.corpus_id,
                profile=profile.profile,
                source=source.source,
                revision=source.revision,
                license=source.license,
                share_alike=source.share_alike,
                languages=langs,
                excluded_families=excluded_families,
                sentence_counts={lang: 0 for lang in langs},
                sha256=_plan_sha256(profile, source, langs, options, cap),
                seed=options.seed,
                command=command,
                created_utc=created_utc,
                domain=source.domain,
                split_counts={},
                dry_run=True,
            )
            write_manifest(manifest, manifest_path)
            results.append(
                FetchResult(
                    corpus_id=source.corpus_id,
                    manifest_path=manifest_path,
                    manifest=manifest,
                    output_path=None,
                )
            )
            continue

        handler = FETCH_HANDLERS.get(source.handler)
        if handler is None:
            raise CorpusConfigError(
                f"No fetch handler registered for {source.handler!r}."
            )

        options.output_dir.mkdir(parents=True, exist_ok=True)
        corpus_out_dir = options.output_dir / source.corpus_id
        staging_dir = options.output_dir / f".{source.corpus_id}.staging-{os.getpid()}"
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        staging_dir.mkdir(parents=True, exist_ok=True)

        sentence_counts: dict[str, int] = {}
        split_counts: dict[str, dict[str, int]] = {}
        raw_limit = cap * options.oversample_factor

        try:
            for lang in langs:
                lang_seed = _source_seed(options.seed, source.corpus_id, lang)
                raw_lines = handler(source, lang, raw_limit, options.local_fixtures_dir)
                deduped = deduplicate_lines(raw_lines)
                sampled = deterministic_sample(deduped, cap, seed=lang_seed)
                splits = deterministic_split(
                    sampled,
                    val_ratio=options.val_ratio,
                    test_ratio=options.test_ratio,
                    seed=lang_seed,
                )
                lang_dir = staging_dir / lang
                lang_dir.mkdir(parents=True, exist_ok=True)
                lang_split_counts: dict[str, int] = {}
                for split_name, split_lines in sorted(splits.items()):
                    split_file = lang_dir / f"{split_name}.txt"
                    content = "\n".join(split_lines) + ("\n" if split_lines else "")
                    split_file.write_text(content, encoding="utf-8")
                    lang_split_counts[split_name] = len(split_lines)
                sentence_counts[lang] = len(sampled)
                split_counts[lang] = lang_split_counts

            digest = compute_dir_sha256(staging_dir)
            if corpus_out_dir.exists():
                shutil.rmtree(corpus_out_dir)
            staging_dir.rename(corpus_out_dir)
        except Exception:
            if staging_dir.exists():
                shutil.rmtree(staging_dir)
            raise

        manifest = CorpusManifest(
            corpus_id=source.corpus_id,
            profile=profile.profile,
            source=source.source,
            revision=source.revision,
            license=source.license,
            share_alike=source.share_alike,
            languages=langs,
            excluded_families=excluded_families,
            sentence_counts=sentence_counts,
            sha256=digest,
            seed=options.seed,
            command=command,
            created_utc=created_utc,
            domain=source.domain,
            split_counts=split_counts,
            dry_run=False,
        )
        write_manifest(manifest, manifest_path)
        results.append(
            FetchResult(
                corpus_id=source.corpus_id,
                manifest_path=manifest_path,
                manifest=manifest,
                output_path=corpus_out_dir,
            )
        )
    return results
