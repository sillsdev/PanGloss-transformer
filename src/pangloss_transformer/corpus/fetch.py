"""Reproducible multi-domain corpus fetcher, normalizer, and splitter."""

from __future__ import annotations

import json
import random
import re
import unicodedata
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
    validate_profile,
)

_WS_RE = re.compile(r"\s+")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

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
    max_sentences_per_lang: int | None = None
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
    base = fixtures_dir / source.corpus_id
    candidates = [
        base / f"{lang}.txt",
        base / f"{lang}.conllu",
        base / f"{lang}.tsv",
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
        f"Local fixture not found for corpus {source.corpus_id!r}, lang {lang!r} in {base}."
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


def _http_get_lines(url: str) -> list[str]:
    with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310
        charset = resp.headers.get_content_charset() or "utf-8"
        return resp.read().decode(charset, errors="replace").splitlines()


def _fetch_europarl(
    source: CorpusSource,
    lang: str,
    max_items: int,
    fixtures_dir: Path | None,
) -> Iterable[str]:
    if fixtures_dir is not None:
        return _read_local_fixture(source, lang, fixtures_dir)
    datasets = _require_datasets_module()
    pair = f"en-{lang}" if lang != "en" else "de-en"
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
        text = translation.get(lang, "")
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
    stream = datasets.load_dataset(
        source.source,
        name=lang,
        split="train",
        streaming=True,
        revision=source.revision,
    )
    results: list[str] = []
    for row in stream:
        text = row.get("targetString") or row.get("sourceString") or row.get("text") or ""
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
    pair = f"en-{lang}" if lang != "en" else "de-en"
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
        text = translation.get(lang, "") or row.get("text", "")
        if text:
            results.append(str(text))
        if len(results) >= max_items:
            break
    return results


def _fetch_gutenberg(
    source: CorpusSource,
    lang: str,
    max_items: int,
    fixtures_dir: Path | None,
) -> Iterable[str]:
    if fixtures_dir is not None:
        return _read_local_fixture(source, lang, fixtures_dir)
    book_urls = source.options.get("urls", {}).get(lang, [])
    if not book_urls:
        raise RuntimeError(
            f"No Project Gutenberg URLs configured for source {source.corpus_id!r}, lang {lang!r}."
        )
    results: list[str] = []
    for url in book_urls:
        for line in _http_get_lines(str(url)):
            if line.strip():
                results.append(line)
            if len(results) >= max_items:
                return results
    return results


def _fetch_ud_conllu(
    source: CorpusSource,
    lang: str,
    max_items: int,
    fixtures_dir: Path | None,
) -> Iterable[str]:
    if fixtures_dir is not None:
        return _read_local_fixture(source, lang, fixtures_dir)
    url = source.options.get("conllu_url")
    if not url:
        repo = source.source
        rev = source.revision
        url = (
            f"https://raw.githubusercontent.com/{repo}/{rev}/"
            f"{lang}-ud-train.conllu"
        )
    texts = _extract_conllu_texts(_http_get_lines(str(url)))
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
    subset = f"{source.revision}.{lang}"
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
    if lang.lower() in {"tur", "tr"} or lang.lower() in set(source.exclude_languages):
        raise CorpusConfigError(
            f"MorphyNet explicitly refuses excluded language {lang!r}."
        )
    if fixtures_dir is not None:
        return _read_local_fixture(source, lang, fixtures_dir)
    url_template = source.options.get(
        "url_template",
        "https://raw.githubusercontent.com/{source}/{revision}/{lang}/{lang}.inflectional.v1.tsv",
    )
    url = str(url_template).format(source=source.source, revision=source.revision, lang=lang)
    entries = _extract_morphynet_entries(_http_get_lines(url))
    return entries[:max_items]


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
    source_excluded = {lang.lower() for lang in source.exclude_languages}
    if requested is not None:
        cleaned = [lang.strip().lower() for lang in requested if lang.strip()]
        for lang in cleaned:
            if policy.is_language_excluded(lang):
                raise CorpusConfigError(
                    f"Requested language {lang!r} is excluded by family blocklist."
                )
            if lang in source_excluded:
                raise CorpusConfigError(
                    f"Requested language {lang!r} is excluded by source {source.corpus_id!r}."
                )
        return [lang for lang in cleaned if lang in source.languages]
    effective = [
        lang
        for lang in source.languages
        if not policy.is_language_excluded(lang) and lang not in source_excluded
    ]
    if not effective:
        raise CorpusConfigError(
            f"profile {profile.profile!r}, source {source.corpus_id!r}: no allowed languages left."
        )
    return effective


def _plan_sha256(
    profile: CorpusProfile,
    source: CorpusSource,
    languages: Sequence[str],
    seed: int,
    max_per_lang: int,
) -> str:
    payload = {
        "corpus_id": source.corpus_id,
        "domain": source.domain,
        "excluded_families": sorted(profile.exclude_policy.excluded_families),
        "handler": source.handler,
        "languages": list(languages),
        "license": source.license,
        "max_sentences_per_lang": max_per_lang,
        "profile": profile.profile,
        "revision": source.revision,
        "seed": seed,
        "share_alike": source.share_alike,
        "source": source.source,
    }
    return compute_text_sha256(json.dumps(payload, sort_keys=True))


def _default_command(profile: CorpusProfile, seed: int, dry_run: bool) -> str:
    cfg = profile.config_path.name if profile.config_path else f"{profile.profile}.yaml"
    cmd = f"pg-transformer corpus fetch --config {cfg} --seed {seed}"
    if dry_run:
        cmd += " --dry-run"
    return cmd


def _source_seed(base_seed: int, corpus_id: str, lang: str) -> int:
    digest = compute_text_sha256(f"{base_seed}:{corpus_id}:{lang}")
    return int(digest[:8], 16)


def fetch_profile(profile: CorpusProfile, options: FetchOptions) -> list[FetchResult]:
    """Validate and fetch (or dry-run) all selected sources in ``profile``."""
    validate_profile(profile)
    policy = profile.exclude_policy
    selected = profile.selected_sources(options.sources)
    command = options.command or _default_command(profile, options.seed, options.dry_run)
    created_utc = options.created_utc or utc_now_iso()
    excluded_families = list(policy.excluded_families)

    if options.languages is not None:
        for lang in options.languages:
            norm = lang.strip().lower()
            if norm and policy.is_language_excluded(norm):
                raise CorpusConfigError(
                    f"Requested language {norm!r} is excluded by family blocklist."
                )

    results: list[FetchResult] = []
    for source in selected:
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
                sha256=_plan_sha256(profile, source, langs, options.seed, cap),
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

        corpus_out_dir = options.output_dir / source.corpus_id
        corpus_out_dir.mkdir(parents=True, exist_ok=True)
        sentence_counts: dict[str, int] = {}
        split_counts: dict[str, dict[str, int]] = {}

        for lang in langs:
            lang_seed = _source_seed(options.seed, source.corpus_id, lang)
            raw_lines = handler(source, lang, cap, options.local_fixtures_dir)
            deduped = deduplicate_lines(raw_lines)
            sampled = deterministic_sample(deduped, cap, seed=lang_seed)
            splits = deterministic_split(
                sampled,
                val_ratio=options.val_ratio,
                test_ratio=options.test_ratio,
                seed=lang_seed,
            )
            lang_dir = corpus_out_dir / lang
            lang_dir.mkdir(parents=True, exist_ok=True)
            lang_split_counts: dict[str, int] = {}
            for split_name, split_lines in sorted(splits.items()):
                split_file = lang_dir / f"{split_name}.txt"
                content = "\n".join(split_lines) + ("\n" if split_lines else "")
                split_file.write_text(content, encoding="utf-8")
                lang_split_counts[split_name] = len(split_lines)
            sentence_counts[lang] = len(sampled)
            split_counts[lang] = lang_split_counts

        digest = compute_dir_sha256(corpus_out_dir)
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
