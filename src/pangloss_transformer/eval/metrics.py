"""Core evaluation metrics and Paper 1 Pareto reporting utilities.

Pure NumPy/stdlib module with zero top-level PyTorch dependency.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

DEFAULT_PTQ_PARITY_THRESHOLD: float = 0.005

TiePolicy = Literal["fractional", "strict"]


@dataclass(frozen=True)
class AmbigAccuracyResult:
    """Result of contextual reading disambiguation evaluation."""

    accuracy: float
    n_items: int
    n_correct: int
    n_ties: int
    n_gold_in_tie: int
    tie_policy: TiePolicy

    def to_dict(self) -> dict[str, Any]:
        """Serialize this result to a JSON-compatible dictionary."""
        return {
            "accuracy": self.accuracy,
            "n_items": self.n_items,
            "n_correct": self.n_correct,
            "n_ties": self.n_ties,
            "n_gold_in_tie": self.n_gold_in_tie,
            "tie_policy": self.tie_policy,
        }


@dataclass(frozen=True)
class PTQParityResult:
    """Result of comparing F32 and INT8 PTQ negative log-likelihood."""

    delta: float
    threshold: float
    passed: bool
    nll_f32: float
    nll_i8: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize this result to a JSON-compatible dictionary."""
        return {
            "delta": self.delta,
            "threshold": self.threshold,
            "passed": self.passed,
            "nll_f32": self.nll_f32,
            "nll_i8": self.nll_i8,
        }


@dataclass(frozen=True)
class ParetoRow:
    """One model row in the Paper 1 size/latency/quality Pareto table."""

    name: str
    int8_bytes: int
    cpu_latency_ms: float
    held_out_nll: float | None = None
    unseen_root_nll: float | None = None
    speller_top1: float | None = None
    multiblimp: float | None = None
    babylm: float | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("ParetoRow.name must be a non-empty string")
        if (
            isinstance(self.int8_bytes, bool)
            or not isinstance(self.int8_bytes, int)
            or self.int8_bytes < 0
        ):
            raise ValueError("ParetoRow.int8_bytes must be a non-negative integer")
        if (
            isinstance(self.cpu_latency_ms, bool)
            or not math.isfinite(self.cpu_latency_ms)
            or self.cpu_latency_ms < 0.0
        ):
            raise ValueError("ParetoRow.cpu_latency_ms must be a finite non-negative float")
        for field_name in (
            "held_out_nll",
            "unseen_root_nll",
            "speller_top1",
            "multiblimp",
            "babylm",
        ):
            val = getattr(self, field_name)
            if val is None:
                continue
            if isinstance(val, bool):
                raise ValueError(f"ParetoRow.{field_name} must be a float or None")
            fval = float(val)
            if math.isinf(fval):
                raise ValueError(f"ParetoRow.{field_name} must not be infinite")

    @property
    def int8_mib(self) -> float:
        """INT8 artifact size in mebibytes (1024 * 1024 bytes)."""
        return self.int8_bytes / (1024.0 * 1024.0)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this row to strict RFC 8259 JSON values (NaN -> null)."""
        return {
            "name": self.name,
            "int8_bytes": int(self.int8_bytes),
            "int8_mib": self.int8_mib,
            "cpu_latency_ms": float(self.cpu_latency_ms),
            "held_out_nll": _json_optional_float(self.held_out_nll),
            "unseen_root_nll": _json_optional_float(self.unseen_root_nll),
            "speller_top1": _json_optional_float(self.speller_top1),
            "multiblimp": _json_optional_float(self.multiblimp),
            "babylm": _json_optional_float(self.babylm),
            "notes": self.notes,
        }


def _json_optional_float(value: float | None) -> float | None:
    if value is None:
        return None
    fval = float(value)
    if math.isnan(fval):
        return None
    return fval


def _as_1d_float_array(values: Sequence[float] | np.ndarray, *, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional, got shape {arr.shape}")
    return arr


def marginal_nll(log_probs_per_token: Sequence[float] | np.ndarray) -> float:
    """Compute mean marginal negative log-likelihood from per-token log-probabilities.

    Args:
        log_probs_per_token: 1D sequence of finite token log-probabilities.

    Returns:
        Mean negative log-likelihood ``-mean(log_probs_per_token)``.
    """
    arr = _as_1d_float_array(log_probs_per_token, name="log_probs_per_token")
    if arr.size == 0:
        raise ValueError("log_probs_per_token must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("log_probs_per_token must contain only finite values")
    return float(-np.mean(arr))


def unseen_root_nll(
    log_probs: Sequence[float] | np.ndarray,
    is_unseen_mask: Sequence[bool] | np.ndarray,
) -> float:
    """Compute mean NLL restricted to tokens whose roots are unseen in training.

    Only entries where ``is_unseen_mask`` is True are checked for finiteness, so
    masked padding positions may safely contain ``nan`` or ``-inf``. Returns
    ``float("nan")`` if no token is marked unseen.
    """
    lp = _as_1d_float_array(log_probs, name="log_probs")
    raw_mask = np.asarray(is_unseen_mask)
    if raw_mask.ndim != 1 or raw_mask.shape != lp.shape:
        raise ValueError(
            f"is_unseen_mask must be 1D with shape {lp.shape}, got {raw_mask.shape}"
        )
    if raw_mask.dtype == np.bool_:
        mask = raw_mask
    elif np.issubdtype(raw_mask.dtype, np.integer) and np.all((raw_mask == 0) | (raw_mask == 1)):
        mask = raw_mask.astype(np.bool_)
    else:
        raise ValueError("is_unseen_mask must contain booleans or 0/1 integers")

    selected = lp[mask]
    if selected.size == 0:
        return float("nan")
    if not np.all(np.isfinite(selected)):
        raise ValueError("selected unseen log_probs must contain only finite values")
    return float(-np.mean(selected))


def ambig_disambiguation_accuracy(
    reading_scores: Sequence[Sequence[float] | np.ndarray],
    gold_indices: Sequence[int],
    *,
    tie_policy: TiePolicy = "fractional",
    tie_tol: float = 0.0,
) -> AmbigAccuracyResult:
    """Compute reading disambiguation accuracy (e.g. Ambig-3L).

    Tie handling is deterministic:
      * ``"fractional"`` (default): if the gold reading is tied among ``k``
        maxima, credit ``1 / k`` (``0.5`` for a 2-way tie), matching expected
        accuracy under uniform tie breaking.
      * ``"strict"``: credit ``1.0`` only when the gold reading is the unique
        maximum.
    """
    if tie_policy not in ("fractional", "strict"):
        raise ValueError(
            f"unsupported tie_policy {tie_policy!r}; expected 'fractional' or 'strict'"
        )
    if isinstance(tie_tol, bool) or not math.isfinite(tie_tol) or tie_tol < 0.0:
        raise ValueError("tie_tol must be a finite non-negative float")
    n_items = len(reading_scores)
    if n_items != len(gold_indices):
        raise ValueError(
            f"reading_scores length ({n_items}) must match "
            f"gold_indices length ({len(gold_indices)})"
        )
    if n_items == 0:
        raise ValueError("reading_scores and gold_indices must not be empty")

    total_credit = 0.0
    n_correct = 0
    n_ties = 0
    n_gold_in_tie = 0

    for idx, (scores_raw, gold_raw) in enumerate(zip(reading_scores, gold_indices, strict=True)):
        scores = np.asarray(scores_raw, dtype=np.float64)
        if scores.ndim != 1 or scores.size == 0:
            raise ValueError(f"reading_scores[{idx}] must be a non-empty 1D sequence")
        if not np.all(np.isfinite(scores)):
            raise ValueError(f"reading_scores[{idx}] must contain only finite values")
        if isinstance(gold_raw, bool) or not isinstance(gold_raw, (int, np.integer)):
            raise ValueError(f"gold_indices[{idx}] must be an integer")
        gold = int(gold_raw)
        if gold < 0 or gold >= scores.size:
            raise ValueError(
                f"gold_indices[{idx}]={gold} out of range for {scores.size} readings"
            )

        max_score = float(np.max(scores))
        if tie_tol == 0.0:
            tied = np.flatnonzero(scores == max_score)
        else:
            tied = np.flatnonzero((max_score - scores) <= tie_tol)

        gold_is_max = bool(np.any(tied == gold))
        if tied.size > 1:
            n_ties += 1
            if gold_is_max:
                n_gold_in_tie += 1
                if tie_policy == "fractional":
                    total_credit += 1.0 / float(tied.size)
        elif gold_is_max:
            n_correct += 1
            total_credit += 1.0

    return AmbigAccuracyResult(
        accuracy=total_credit / float(n_items),
        n_items=n_items,
        n_correct=n_correct,
        n_ties=n_ties,
        n_gold_in_tie=n_gold_in_tie,
        tie_policy=tie_policy,
    )


def ptq_parity_delta(
    nll_f32: float,
    nll_i8: float,
    *,
    threshold: float = DEFAULT_PTQ_PARITY_THRESHOLD,
) -> PTQParityResult:
    """Compute absolute INT8 vs F32 NLL delta and check against threshold.

    Passes when ``abs(nll_i8 - nll_f32) <= threshold``.
    """
    for label, val in (("nll_f32", nll_f32), ("nll_i8", nll_i8)):
        if isinstance(val, bool) or not math.isfinite(val):
            raise ValueError(f"{label} must be a finite float")
    if isinstance(threshold, bool) or not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError("threshold must be a finite non-negative float")

    f32 = float(nll_f32)
    i8 = float(nll_i8)
    delta = abs(i8 - f32)
    return PTQParityResult(
        delta=delta,
        threshold=float(threshold),
        passed=delta <= float(threshold),
        nll_f32=f32,
        nll_i8=i8,
    )


def _fmt_float(value: float | None, digits: int = 4) -> str:
    if value is None or math.isnan(float(value)):
        return "-"
    return f"{float(value):.{digits}f}"


def _fmt_pct(value: float | None) -> str:
    if value is None or math.isnan(float(value)):
        return "-"
    return f"{float(value) * 100.0:.2f}%"


def _escape_md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def format_pareto_markdown(rows: Sequence[ParetoRow]) -> str:
    """Format Paper 1 Pareto rows as a GitHub-Flavored Markdown table."""
    header = (
        "| Model | INT8 (MiB) | INT8 (bytes) | CPU (ms) | Held-out NLL "
        "| Unseen-root NLL | Speller Top-1 | MultiBLiMP | BabyLM |"
    )
    sep = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines = [header, sep]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    _escape_md_cell(row.name),
                    f"{row.int8_mib:.2f}",
                    f"{row.int8_bytes:,}",
                    f"{row.cpu_latency_ms:.2f}",
                    _fmt_float(row.held_out_nll, 4),
                    _fmt_float(row.unseen_root_nll, 4),
                    _fmt_pct(row.speller_top1),
                    _fmt_pct(row.multiblimp),
                    _fmt_pct(row.babylm),
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def write_pareto_json(rows: Sequence[ParetoRow], path: str | Path) -> Path:
    """Write Paper 1 Pareto rows to a strict RFC 8259 JSON file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "pangloss_transformer.eval.pareto.v1",
        "rows": [row.to_dict() for row in rows],
    }
    out_path.write_text(
        json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return out_path
