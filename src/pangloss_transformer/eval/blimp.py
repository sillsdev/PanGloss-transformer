"""Surface-only minimal-pair Pseudo-Log-Likelihood (PLL) evaluation harness.

Supports MultiBLiMP 1.0, TurBLiMP, and BabyLM BLiMP minimal-pair files in JSONL
or TSV format. Any scorer implementing ``SentenceScorer`` (for example a
morpheme-bundle universal enhancer or a size-matched BPE MLM baseline) plugs
into the exact same harness.

Pure Python stdlib module with zero top-level PyTorch dependency.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

TiePolicy = Literal["half", "strict"]
FileFormat = Literal["auto", "jsonl", "tsv"]


@dataclass(frozen=True)
class MinimalPair:
    """One grammatical/ungrammatical minimal pair."""

    sentence_good: str
    sentence_bad: str
    phenomenon: str | None = None
    language: str | None = None
    pair_id: str | None = None


@runtime_checkable
class SentenceScorer(Protocol):
    """Protocol for surface-sentence pseudo-log-likelihood scorers.

    Implementations return ``(sum_logp, n_words)`` where ``sum_logp`` is a
    finite total pseudo-log-likelihood across the scored units of ``text`` and
    ``n_words`` is the positive word count used for word-normalized PLL
    (``sum_logp / n_words``).
    """

    def score_sentence(self, text: str) -> tuple[float, int]:
        """Score a surface sentence and return ``(sum_logp, n_words)``."""
        ...


@dataclass(frozen=True)
class PairGroupMetrics:
    """Aggregated raw and word-normalized PLL accuracy for a group of pairs."""

    n_pairs: int
    raw_accuracy: float
    raw_n_correct: int
    raw_n_ties: int
    norm_accuracy: float
    norm_n_correct: int
    norm_n_ties: int
    mean_raw_margin: float
    mean_norm_margin: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize group metrics to a JSON-compatible dictionary."""
        return {
            "n_pairs": self.n_pairs,
            "raw_accuracy": self.raw_accuracy,
            "raw_n_correct": self.raw_n_correct,
            "raw_n_ties": self.raw_n_ties,
            "norm_accuracy": self.norm_accuracy,
            "norm_n_correct": self.norm_n_correct,
            "norm_n_ties": self.norm_n_ties,
            "mean_raw_margin": self.mean_raw_margin,
            "mean_norm_margin": self.mean_norm_margin,
        }


@dataclass(frozen=True)
class BlimpEvalResult:
    """Overall and grouped minimal-pair PLL evaluation results."""

    overall: PairGroupMetrics
    by_phenomenon: dict[str, PairGroupMetrics]
    by_language: dict[str, PairGroupMetrics]
    tie_policy: TiePolicy

    def to_dict(self) -> dict[str, Any]:
        """Serialize full evaluation results to a JSON-compatible dictionary."""
        return {
            "tie_policy": self.tie_policy,
            "overall": self.overall.to_dict(),
            "by_phenomenon": {k: v.to_dict() for k, v in self.by_phenomenon.items()},
            "by_language": {k: v.to_dict() for k, v in self.by_language.items()},
        }


def _detect_format(path: Path, file_format: FileFormat) -> Literal["jsonl", "tsv"]:
    if file_format in ("jsonl", "tsv"):
        return file_format
    if file_format != "auto":
        raise ValueError(
            f"unsupported file_format {file_format!r}; expected 'auto', 'jsonl', or 'tsv'"
        )
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        return "jsonl"
    if suffix in (".tsv", ".tab"):
        return "tsv"
    raise ValueError(
        f"cannot infer format from suffix {path.suffix!r} for {path.name}; "
        "pass file_format='jsonl' or file_format='tsv'"
    )


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _require_sentence(value: Any, *, field_name: str, row_idx: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"row {row_idx}: {field_name!r} must be a non-empty string")
    return value


def load_minimal_pairs(
    path: str | Path,
    *,
    file_format: FileFormat = "auto",
    good_col: str = "sentence_good",
    bad_col: str = "sentence_bad",
    phenomenon_col: str | None = "phenomenon",
    language_col: str | None = "language",
    id_col: str | None = "pair_id",
) -> list[MinimalPair]:
    """Load minimal pairs from a JSONL or TSV file.

    Args:
        path: Input file path.
        file_format: ``"auto"`` (infer from extension), ``"jsonl"``, or ``"tsv"``.
        good_col: Field/column name for the grammatical sentence.
        bad_col: Field/column name for the ungrammatical sentence.
        phenomenon_col: Optional field/column for grammatical phenomenon label.
        language_col: Optional field/column for language code/name.
        id_col: Optional field/column for pair identifier.
    """
    file_path = Path(path)
    fmt = _detect_format(file_path, file_format)
    pairs: list[MinimalPair] = []

    if fmt == "jsonl":
        with file_path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(f"line {line_no}: expected JSON object")
                if good_col not in record or bad_col not in record:
                    raise ValueError(
                        f"line {line_no}: missing required keys {good_col!r} / {bad_col!r}"
                    )
                pairs.append(
                    MinimalPair(
                        sentence_good=_require_sentence(
                            record[good_col], field_name=good_col, row_idx=line_no
                        ),
                        sentence_bad=_require_sentence(
                            record[bad_col], field_name=bad_col, row_idx=line_no
                        ),
                        phenomenon=(
                            _optional_str(record.get(phenomenon_col))
                            if phenomenon_col is not None
                            else None
                        ),
                        language=(
                            _optional_str(record.get(language_col))
                            if language_col is not None
                            else None
                        ),
                        pair_id=(
                            _optional_str(record.get(id_col)) if id_col is not None else None
                        ),
                    )
                )
        return pairs

    with file_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)
        if reader.fieldnames is None:
            return []
        fieldnames = set(reader.fieldnames)
        missing = [col for col in (good_col, bad_col) if col not in fieldnames]
        if missing:
            raise ValueError(f"TSV header missing required columns: {missing}")
        for row_idx, row in enumerate(reader, start=2):
            pairs.append(
                MinimalPair(
                    sentence_good=_require_sentence(
                        row.get(good_col), field_name=good_col, row_idx=row_idx
                    ),
                    sentence_bad=_require_sentence(
                        row.get(bad_col), field_name=bad_col, row_idx=row_idx
                    ),
                    phenomenon=(
                        _optional_str(row.get(phenomenon_col))
                        if phenomenon_col is not None
                        else None
                    ),
                    language=(
                        _optional_str(row.get(language_col))
                        if language_col is not None
                        else None
                    ),
                    pair_id=(_optional_str(row.get(id_col)) if id_col is not None else None),
                )
            )
    return pairs


def _validate_score(result: tuple[float, int], *, sentence: str) -> tuple[float, int]:
    if not isinstance(result, tuple) or len(result) != 2:
        raise ValueError(
            f"score_sentence must return a (sum_logp, n_words) 2-tuple for {sentence!r}"
        )
    sum_logp, n_words = result
    if isinstance(sum_logp, bool) or not isinstance(sum_logp, (int, float)):
        raise ValueError(f"sum_logp must be a finite float for {sentence!r}")
    sum_logp_f = float(sum_logp)
    if not math.isfinite(sum_logp_f):
        raise ValueError(f"sum_logp must be finite for {sentence!r}, got {sum_logp_f!r}")
    if isinstance(n_words, bool) or not isinstance(n_words, int) or n_words <= 0:
        raise ValueError(f"n_words must be a positive int for {sentence!r}, got {n_words!r}")
    return sum_logp_f, n_words


@dataclass
class _GroupAccumulator:
    n_pairs: int = 0
    raw_credit: float = 0.0
    raw_n_correct: int = 0
    raw_n_ties: int = 0
    norm_credit: float = 0.0
    norm_n_correct: int = 0
    norm_n_ties: int = 0
    raw_margin_sum: float = 0.0
    norm_margin_sum: float = 0.0

    def add(self, raw_margin: float, norm_margin: float, *, tie_policy: TiePolicy) -> None:
        self.n_pairs += 1
        self.raw_margin_sum += raw_margin
        self.norm_margin_sum += norm_margin

        if raw_margin > 0.0:
            self.raw_n_correct += 1
            self.raw_credit += 1.0
        elif raw_margin == 0.0:
            self.raw_n_ties += 1
            if tie_policy == "half":
                self.raw_credit += 0.5

        if norm_margin > 0.0:
            self.norm_n_correct += 1
            self.norm_credit += 1.0
        elif norm_margin == 0.0:
            self.norm_n_ties += 1
            if tie_policy == "half":
                self.norm_credit += 0.5

    def finalize(self) -> PairGroupMetrics:
        denom = float(self.n_pairs)
        return PairGroupMetrics(
            n_pairs=self.n_pairs,
            raw_accuracy=self.raw_credit / denom,
            raw_n_correct=self.raw_n_correct,
            raw_n_ties=self.raw_n_ties,
            norm_accuracy=self.norm_credit / denom,
            norm_n_correct=self.norm_n_correct,
            norm_n_ties=self.norm_n_ties,
            mean_raw_margin=self.raw_margin_sum / denom,
            mean_norm_margin=self.norm_margin_sum / denom,
        )


def evaluate_minimal_pairs(
    pairs: Sequence[MinimalPair],
    scorer: SentenceScorer,
    *,
    tie_policy: TiePolicy = "half",
    cache_scores: bool = True,
) -> BlimpEvalResult:
    """Evaluate minimal pairs using raw and word-normalized PLL accuracy.

    Computes both:
      * **Raw PLL accuracy**: compares ``sum_logp_good`` vs ``sum_logp_bad``.
      * **Word-normalized PLL accuracy**: compares
        ``sum_logp_good / n_words_good`` vs ``sum_logp_bad / n_words_bad``.

    Tie handling is deterministic and controlled by ``tie_policy``:
      * ``"half"`` (default): exact ties count as ``0.5`` (expected accuracy
        under random tie breaking for binary minimal pairs) and increment
        ``raw_n_ties`` / ``norm_n_ties``.
      * ``"strict"``: only strict ``>`` counts as correct (ties score ``0.0``)
        and ties are still counted in ``raw_n_ties`` / ``norm_n_ties``.
    """
    if tie_policy not in ("half", "strict"):
        raise ValueError(f"unsupported tie_policy {tie_policy!r}; expected 'half' or 'strict'")
    if not pairs:
        raise ValueError("pairs must not be empty")

    score_cache: dict[str, tuple[float, int]] = {}

    def _score(text: str) -> tuple[float, int]:
        if cache_scores and text in score_cache:
            return score_cache[text]
        res = _validate_score(scorer.score_sentence(text), sentence=text)
        if cache_scores:
            score_cache[text] = res
        return res

    overall = _GroupAccumulator()
    by_phenomenon: dict[str, _GroupAccumulator] = defaultdict(_GroupAccumulator)
    by_language: dict[str, _GroupAccumulator] = defaultdict(_GroupAccumulator)

    for pair in pairs:
        sum_good, n_good = _score(pair.sentence_good)
        sum_bad, n_bad = _score(pair.sentence_bad)
        raw_margin = sum_good - sum_bad
        norm_margin = (sum_good / float(n_good)) - (sum_bad / float(n_bad))

        overall.add(raw_margin, norm_margin, tie_policy=tie_policy)
        if pair.phenomenon is not None:
            by_phenomenon[pair.phenomenon].add(raw_margin, norm_margin, tie_policy=tie_policy)
        if pair.language is not None:
            by_language[pair.language].add(raw_margin, norm_margin, tie_policy=tie_policy)

    return BlimpEvalResult(
        overall=overall.finalize(),
        by_phenomenon={k: by_phenomenon[k].finalize() for k in sorted(by_phenomenon)},
        by_language={k: by_language[k].finalize() for k in sorted(by_language)},
        tie_policy=tie_policy,
    )
