"""Pure-Python corpus quality filtering, deduplication, and decontamination.

Provides:
  * Exact normalized-sentence deduplication across sources using SHA-256 hashes.
  * Quality filtering (word count bounds and alphabetic character ratio).
  * Exact and word-level k-gram (default ``k=8`` and ``k=10``) decontamination
    against benchmark texts such as MultiBLiMP 1.0, TurBLiMP, FLORES-200
    ``dev``/``devtest``, and held-out PanGloss splits.
  * Structured stats dict suitable for recording in ``manifest.json``.

This module intentionally has zero ``torch`` imports at module top level so
corpus preparation and CI checks run in torch-free environments.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .fetch import normalize_text

BENCHMARK_SOURCES: tuple[str, ...] = (
    "multiblimp-1.0",
    "turblimp",
    "flores200-dev",
    "flores200-devtest",
    "pangloss-heldout",
)

DEFAULT_NGRAM_SIZES: tuple[int, ...] = (8, 10)
DEFAULT_MIN_WORDS: int = 4
DEFAULT_MAX_WORDS: int = 120
DEFAULT_MIN_ALPHA_RATIO: float = 0.60
DEFAULT_TEXT_FIELDS: tuple[str, ...] = (
    "text",
    "sentence",
    "sentence_good",
    "sentence_bad",
    "good",
    "bad",
)

_WS_RE = re.compile(r"\s+")


def _strip_format_and_control(text: str) -> str:
    """Strip C0/C1 control and Unicode format (Cf) chars while preserving ZWSP breaks."""
    out: list[str] = []
    for ch in text:
        if ch == "\u200b":
            # Zero-width space separates words rather than joining them.
            out.append(" ")
            continue
        cat = unicodedata.category(ch)
        if cat == "Cf":
            # Soft hyphen (U+00AD), BOM (U+FEFF), bidi controls, etc.
            continue
        if cat == "Cc" and ch not in ("\t", "\n", "\r"):
            # C0/C1 control characters (including U+0080..U+009F).
            continue
        out.append(ch)
    return "".join(out)


def _is_word_char(ch: str) -> bool:
    """Return True for Unicode letters/digits and combining marks (Mn/Mc)."""
    return ch.isalnum() or unicodedata.category(ch) in ("Mn", "Mc")


def normalize_for_match(text: str) -> str:
    """Normalize text for exact deduplication and benchmark matching.

    Applies Unicode NFC normalization, C0/C1 control and format-character
    stripping (preserving ``U+200B`` as a word boundary), Unicode case folding,
    Turkish dotted-i cleanup (``i\\u0307 -> i`` + NFC), and whitespace collapsing.
    """
    cleaned = _strip_format_and_control(normalize_text(text))
    folded = cleaned.casefold().replace("i\u0307", "i")
    recomposed = unicodedata.normalize("NFC", folded)
    return _WS_RE.sub(" ", recomposed).strip()


def tokenize_words(text: str) -> list[str]:
    """Extract lowercase Unicode word tokens keeping combining marks (Mn/Mc)."""
    norm = normalize_for_match(text)
    if not norm:
        return []
    tokens: list[str] = []
    buf: list[str] = []
    for ch in norm:
        if _is_word_char(ch):
            buf.append(ch)
        elif buf:
            tok = "".join(buf)
            if any(c.isalnum() for c in tok):
                tokens.append(tok)
            buf = []
    if buf:
        tok = "".join(buf)
        if any(c.isalnum() for c in tok):
            tokens.append(tok)
    return tokens


def _exact_match_key(text: str) -> tuple[str, list[str]]:
    """Return ``(canonical_exact_key, tokens)`` ignoring punctuation and format chars."""
    words = tokenize_words(text)
    if words:
        return " ".join(words), words
    return normalize_for_match(text), words


def hash_normalized_sentence(text: str) -> str:
    """Return the hex SHA-256 digest of the canonical exact-match sentence key."""
    key, _ = _exact_match_key(text)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _hash_ngram(tokens: Sequence[str]) -> str:
    joined = " ".join(tokens)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def alpha_char_ratio(text: str) -> float:
    """Compute the ratio of alphabetic characters among non-whitespace characters."""
    non_space = 0
    alpha = 0
    for ch in text:
        if ch.isspace():
            continue
        non_space += 1
        if ch.isalpha():
            alpha += 1
    if non_space == 0:
        return 0.0
    return alpha / non_space


def passes_quality(
    text: str,
    *,
    min_words: int = DEFAULT_MIN_WORDS,
    max_words: int = DEFAULT_MAX_WORDS,
    min_alpha_ratio: float = DEFAULT_MIN_ALPHA_RATIO,
) -> bool:
    """Return ``True`` if ``text`` satisfies word-count and alpha-ratio thresholds."""
    if min_words < 0 or max_words < min_words:
        raise ValueError(f"invalid word-count bounds: min_words={min_words}, max_words={max_words}")
    if not (0.0 <= min_alpha_ratio <= 1.0):
        raise ValueError(f"min_alpha_ratio must be in [0, 1], got {min_alpha_ratio}")
    norm = normalize_text(text)
    if not norm:
        return False
    word_count = len(norm.split())
    if word_count < min_words or word_count > max_words:
        return False
    return alpha_char_ratio(norm) >= min_alpha_ratio


def _extract_texts_from_record(
    record: Any,
    text_fields: Sequence[str],
) -> list[str]:
    out: list[str] = []
    if isinstance(record, str):
        out.append(record)
    elif isinstance(record, Mapping):
        for field_name in text_fields:
            val = record.get(field_name)
            if isinstance(val, str):
                out.append(val)
    return out


class Decontaminator:
    """Exact normalized-sentence and word-level k-gram benchmark decontaminator."""

    def __init__(self, *, ngram_sizes: Sequence[int] = DEFAULT_NGRAM_SIZES) -> None:
        sizes: list[int] = []
        for raw_k in ngram_sizes:
            k = int(raw_k)
            if k < 1:
                raise ValueError(f"ngram size must be >= 1, got {k}")
            sizes.append(k)
        self.ngram_sizes: tuple[int, ...] = tuple(sorted(set(sizes)))
        self.exact_hashes: set[str] = set()
        self.ngram_hashes: dict[int, set[str]] = {k: set() for k in self.ngram_sizes}
        self.source_counts: dict[str, int] = {}

    def add_text(self, text: str, *, source: str = "unknown") -> bool:
        """Index a single benchmark text. Returns ``False`` if empty after normalization."""
        key, words = _exact_match_key(text)
        if not key:
            return False
        self.exact_hashes.add(hashlib.sha256(key.encode("utf-8")).hexdigest())
        if self.ngram_sizes and words:
            n_words = len(words)
            for k in self.ngram_sizes:
                if n_words < k:
                    continue
                bucket = self.ngram_hashes[k]
                for i in range(n_words - k + 1):
                    bucket.add(_hash_ngram(words[i : i + k]))
        self.source_counts[source] = self.source_counts.get(source, 0) + 1
        return True

    def add_texts(self, texts: Iterable[str], *, source: str = "unknown") -> int:
        """Index an iterable of benchmark texts and return the count added."""
        added = 0
        for text in texts:
            if self.add_text(text, source=source):
                added += 1
        return added

    def add_benchmark_file(
        self,
        path: str | Path,
        *,
        source: str | None = None,
        text_fields: Sequence[str] = DEFAULT_TEXT_FIELDS,
    ) -> int:
        """Load benchmark texts from a ``.txt``, ``.jsonl``, or ``.json`` file."""
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"benchmark file not found: {file_path}")
        eff_source = source if source is not None else file_path.stem
        suffix = file_path.suffix.lower()

        if suffix == ".jsonl":
            texts: list[str] = []
            with file_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    texts.extend(_extract_texts_from_record(json.loads(stripped), text_fields))
            return self.add_texts(texts, source=eff_source)

        if suffix == ".json":
            payload = json.loads(file_path.read_text(encoding="utf-8"))
            texts = []
            if isinstance(payload, list):
                for item in payload:
                    texts.extend(_extract_texts_from_record(item, text_fields))
            elif isinstance(payload, Mapping):
                extracted = _extract_texts_from_record(payload, text_fields)
                if extracted:
                    texts.extend(extracted)
                else:
                    for val in payload.values():
                        if isinstance(val, list):
                            for item in val:
                                texts.extend(_extract_texts_from_record(item, text_fields))
            return self.add_texts(texts, source=eff_source)

        with file_path.open("r", encoding="utf-8") as fh:
            return self.add_texts(fh, source=eff_source)

    @classmethod
    def from_benchmarks(
        cls,
        benchmarks: Mapping[str, Iterable[str]] | None = None,
        *,
        ngram_sizes: Sequence[int] = DEFAULT_NGRAM_SIZES,
    ) -> Decontaminator:
        """Construct a ``Decontaminator`` populated from ``{source_name: texts}``."""
        dec = cls(ngram_sizes=ngram_sizes)
        if benchmarks:
            for source_name, texts in benchmarks.items():
                dec.add_texts(texts, source=str(source_name))
        return dec

    def check(self, text: str) -> str | None:
        """Return ``'exact'``, ``'ngram'``, or ``None`` for candidate ``text``."""
        key, words = _exact_match_key(text)
        if not key:
            return None
        sent_hash = hashlib.sha256(key.encode("utf-8")).hexdigest()
        if sent_hash in self.exact_hashes:
            return "exact"
        if self.ngram_sizes and words:
            n_words = len(words)
            for k in self.ngram_sizes:
                bucket = self.ngram_hashes[k]
                if not bucket or n_words < k:
                    continue
                for i in range(n_words - k + 1):
                    if _hash_ngram(words[i : i + k]) in bucket:
                        return "ngram"
        return None

    def is_contaminated(self, text: str) -> bool:
        """Return ``True`` if ``text`` matches any indexed benchmark sentence or k-gram."""
        return self.check(text) is not None

    def stats(self) -> dict[str, Any]:
        """Return summary statistics of indexed benchmark material."""
        return {
            "exact_count": len(self.exact_hashes),
            "ngram_sizes": list(self.ngram_sizes),
            "ngram_counts": {str(k): len(self.ngram_hashes[k]) for k in self.ngram_sizes},
            "source_counts": dict(sorted(self.source_counts.items())),
        }


def _empty_filter_stats() -> dict[str, int]:
    return {
        "total_in": 0,
        "dropped_quality": 0,
        "dropped_dedup": 0,
        "dropped_exact_decontam": 0,
        "dropped_ngram_decontam": 0,
        "kept": 0,
    }


def filter_and_decontaminate(
    lines: Iterable[str],
    *,
    decontaminator: Decontaminator | None = None,
    min_words: int = DEFAULT_MIN_WORDS,
    max_words: int = DEFAULT_MAX_WORDS,
    min_alpha_ratio: float = DEFAULT_MIN_ALPHA_RATIO,
    seen_hashes: set[str] | None = None,
) -> tuple[list[str], dict[str, int]]:
    """Apply quality filtering, exact dedup, and benchmark decontamination to ``lines``.

    Pass a shared ``seen_hashes`` set across calls to perform cross-source exact
    deduplication. Returns ``(kept_lines, stats)`` where ``stats`` contains:
    ``total_in``, ``dropped_quality``, ``dropped_dedup``,
    ``dropped_exact_decontam``, ``dropped_ngram_decontam``, and ``kept``.
    """
    if min_words < 0 or max_words < min_words:
        raise ValueError(f"invalid word-count bounds: min_words={min_words}, max_words={max_words}")
    if not (0.0 <= min_alpha_ratio <= 1.0):
        raise ValueError(f"min_alpha_ratio must be in [0, 1], got {min_alpha_ratio}")

    seen = seen_hashes if seen_hashes is not None else set()
    stats = _empty_filter_stats()
    kept: list[str] = []

    for raw in lines:
        stats["total_in"] += 1
        norm = normalize_text(raw)
        if not norm:
            stats["dropped_quality"] += 1
            continue
        word_count = len(norm.split())
        if word_count < min_words or word_count > max_words:
            stats["dropped_quality"] += 1
            continue
        if alpha_char_ratio(norm) < min_alpha_ratio:
            stats["dropped_quality"] += 1
            continue

        if decontaminator is not None:
            reason = decontaminator.check(norm)
            if reason == "exact":
                stats["dropped_exact_decontam"] += 1
                continue
            if reason == "ngram":
                stats["dropped_ngram_decontam"] += 1
                continue

        norm_hash = hash_normalized_sentence(norm)
        if norm_hash in seen:
            stats["dropped_dedup"] += 1
            continue
        seen.add(norm_hash)

        kept.append(norm)
        stats["kept"] += 1

    return kept, stats


def filter_sources(
    sources: Mapping[str, Iterable[str]],
    *,
    decontaminator: Decontaminator | None = None,
    min_words: int = DEFAULT_MIN_WORDS,
    max_words: int = DEFAULT_MAX_WORDS,
    min_alpha_ratio: float = DEFAULT_MIN_ALPHA_RATIO,
) -> tuple[dict[str, list[str]], dict[str, int]]:
    """Run quality filtering, cross-source exact dedup, and decontamination.

    Deduplication hashes are shared across all entries in ``sources`` in
    iteration order so identical normalized sentences appearing in multiple
    corpora are kept only once. Returns ``(kept_by_source, aggregate_stats)``.
    """
    seen: set[str] = set()
    total = _empty_filter_stats()
    kept_by_source: dict[str, list[str]] = {}
    for source_name, lines in sources.items():
        kept, st = filter_and_decontaminate(
            lines,
            decontaminator=decontaminator,
            min_words=min_words,
            max_words=max_words,
            min_alpha_ratio=min_alpha_ratio,
            seen_hashes=seen,
        )
        kept_by_source[str(source_name)] = kept
        for key in total:
            total[key] += st[key]
    return kept_by_source, total
