"""Unit tests for pure-NumPy evaluation metrics and Pareto reporting."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pangloss_transformer.eval import (
    DEFAULT_PTQ_PARITY_THRESHOLD,
    ParetoRow,
    ambig_disambiguation_accuracy,
    format_pareto_markdown,
    marginal_nll,
    ptq_parity_delta,
    unseen_root_nll,
    write_pareto_json,
)


def test_eval_import_does_not_require_torch() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.modules['torch'] = None; "
                "import pangloss_transformer.eval; "
                "import pangloss_transformer.eval.metrics; "
                "assert sys.modules['torch'] is None"
            ),
        ],
        check=True,
    )


def test_marginal_nll_basic_and_numpy() -> None:
    lps = [-0.5, -1.5, -2.0]
    assert math.isclose(marginal_nll(lps), 4.0 / 3.0)
    assert math.isclose(marginal_nll(np.array(lps, dtype=np.float32)), 4.0 / 3.0, rel_tol=1e-6)


@pytest.mark.parametrize(
    "bad_input",
    [
        [],
        [[-0.5, -1.0]],
        [-0.5, float("nan")],
        [-0.5, float("-inf")],
    ],
)
def test_marginal_nll_rejects_invalid_inputs(bad_input: object) -> None:
    with pytest.raises(ValueError):
        marginal_nll(bad_input)  # type: ignore[arg-type]


def test_unseen_root_nll_masks_seen_and_ignores_masked_nonfinite() -> None:
    lps = [float("nan"), -2.0, float("-inf"), -4.0]
    mask = [False, True, False, True]
    assert math.isclose(unseen_root_nll(lps, mask), 3.0)

    # 0/1 integer masks are accepted cleanly.
    int_mask = np.array([0, 1, 0, 1], dtype=np.int64)
    assert math.isclose(unseen_root_nll(lps, int_mask), 3.0)


def test_unseen_root_nll_empty_mask_returns_nan() -> None:
    assert math.isnan(unseen_root_nll([-1.0, -2.0], [False, False]))


def test_unseen_root_nll_validation() -> None:
    with pytest.raises(ValueError):
        unseen_root_nll([-1.0, -2.0], [True])
    with pytest.raises(ValueError):
        unseen_root_nll([-1.0, -2.0], [0, 2])
    with pytest.raises(ValueError):
        unseen_root_nll([-1.0, -2.0], [0.0, 1.0])
    with pytest.raises(ValueError):
        unseen_root_nll([-1.0, float("-inf")], [False, True])


def test_ambig_disambiguation_accuracy_fractional_and_strict() -> None:
    scores = [
        [0.1, 0.9, 0.2],  # unique gold win (idx 1)
        [0.8, 0.8, 0.1],  # 2-way tie with gold (idx 0)
        [0.5, 0.5, 0.5],  # 3-way tie with gold (idx 2)
        [0.2, 0.7, 0.7],  # 2-way tie WITHOUT gold (idx 0)
        [0.9, 0.1, 0.2],  # clear miss (idx 2)
    ]
    golds = [1, 0, 2, 0, 2]

    frac = ambig_disambiguation_accuracy(scores, golds, tie_policy="fractional")
    assert frac.n_items == 5
    assert frac.n_correct == 1
    assert frac.n_ties == 3
    assert frac.n_gold_in_tie == 2
    expected_frac = (1.0 + 0.5 + (1.0 / 3.0)) / 5.0
    assert math.isclose(frac.accuracy, expected_frac)
    assert frac.to_dict()["tie_policy"] == "fractional"

    strict = ambig_disambiguation_accuracy(scores, golds, tie_policy="strict")
    assert strict.n_correct == 1
    assert strict.n_ties == 3
    assert strict.n_gold_in_tie == 2
    assert math.isclose(strict.accuracy, 1.0 / 5.0)


def test_ambig_disambiguation_accuracy_tie_tol() -> None:
    res = ambig_disambiguation_accuracy(
        [[1.0000, 1.0004, 0.2]],
        [1],
        tie_policy="fractional",
        tie_tol=1e-3,
    )
    assert res.n_ties == 1
    assert res.n_gold_in_tie == 1
    assert math.isclose(res.accuracy, 0.5)


def test_ambig_disambiguation_accuracy_validation() -> None:
    with pytest.raises(ValueError):
        ambig_disambiguation_accuracy([], [])
    with pytest.raises(ValueError):
        ambig_disambiguation_accuracy([[0.1, 0.2]], [0, 1])
    with pytest.raises(ValueError):
        ambig_disambiguation_accuracy([[0.1, 0.2]], [2])
    with pytest.raises(ValueError):
        ambig_disambiguation_accuracy([[0.1, 0.2]], [True])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        ambig_disambiguation_accuracy([[0.1, float("nan")]], [0])
    with pytest.raises(ValueError):
        ambig_disambiguation_accuracy([[0.1, 0.2]], [0], tie_policy="unknown")  # type: ignore[arg-type]


def test_ptq_parity_delta_threshold_boundary() -> None:
    assert DEFAULT_PTQ_PARITY_THRESHOLD == 0.005

    ok = ptq_parity_delta(1.250, 1.254)
    assert math.isclose(ok.delta, 0.004)
    assert ok.passed is True
    assert ok.to_dict()["passed"] is True

    exact = ptq_parity_delta(1.250, 1.245, threshold=0.005)
    assert math.isclose(exact.delta, 0.005)
    assert exact.passed is True

    fail = ptq_parity_delta(1.250, 1.256)
    assert math.isclose(fail.delta, 0.006)
    assert fail.passed is False

    with pytest.raises(ValueError):
        ptq_parity_delta(float("nan"), 1.0)
    with pytest.raises(ValueError):
        ptq_parity_delta(1.0, 1.0, threshold=-0.01)


def test_pareto_row_markdown_and_json_roundtrip(tmp_path: Path) -> None:
    rows = [
        ParetoRow(
            name="tiny | 1.2m",
            int8_bytes=1_258_291,
            cpu_latency_ms=1.42,
            held_out_nll=1.8421,
            unseen_root_nll=float("nan"),
            speller_top1=0.7123,
            multiblimp=0.685,
            babylm=None,
        ),
        ParetoRow(
            name="base-3m",
            int8_bytes=3_145_728,
            cpu_latency_ms=2.85,
            held_out_nll=1.6012,
            unseen_root_nll=2.9104,
            speller_top1=0.815,
            multiblimp=0.7425,
            babylm=0.701,
            notes="Paper 1 default",
        ),
        ParetoRow(
            name="large-7m",
            int8_bytes=7_340_032,
            cpu_latency_ms=6.10,
            held_out_nll=1.4988,
            unseen_root_nll=2.6331,
            speller_top1=0.849,
            multiblimp=0.779,
            babylm=0.736,
        ),
    ]

    md = format_pareto_markdown(rows)
    assert "| Model | INT8 (MiB) | INT8 (bytes) | CPU (ms) |" in md
    assert "tiny \\| 1.2m" in md
    assert "1,258,291" in md
    assert "71.23%" in md
    assert "| - |" in md
    assert "base-3m" in md
    assert "large-7m" in md

    out_path = tmp_path / "nested" / "pareto.json"
    written = write_pareto_json(rows, out_path)
    assert written == out_path
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["schema"] == "pangloss_transformer.eval.pareto.v1"
    assert len(payload["rows"]) == 3
    assert payload["rows"][0]["unseen_root_nll"] is None
    assert payload["rows"][0]["babylm"] is None
    assert math.isclose(payload["rows"][1]["int8_mib"], 3.0)
    assert payload["rows"][1]["notes"] == "Paper 1 default"


def test_pareto_row_validation() -> None:
    with pytest.raises(ValueError):
        ParetoRow(name="", int8_bytes=100, cpu_latency_ms=1.0)
    with pytest.raises(ValueError):
        ParetoRow(name="x", int8_bytes=-1, cpu_latency_ms=1.0)
    with pytest.raises(ValueError):
        ParetoRow(name="x", int8_bytes=1.5, cpu_latency_ms=1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ParetoRow(name="x", int8_bytes=True, cpu_latency_ms=1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ParetoRow(name="x", int8_bytes=100, cpu_latency_ms=float("inf"))
    with pytest.raises(ValueError):
        ParetoRow(name="x", int8_bytes=100, cpu_latency_ms=1.0, held_out_nll=float("inf"))
