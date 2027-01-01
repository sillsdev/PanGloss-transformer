"""Pure-Python/NumPy evaluation metrics and minimal-pair harnesses.

All exports in this package are torch-free at import time so unit tests and
CI report builders can run without installing or importing PyTorch.
"""

from .blimp import (
    BlimpEvalResult,
    MinimalPair,
    PairGroupMetrics,
    SentenceScorer,
    evaluate_minimal_pairs,
    load_minimal_pairs,
)
from .metrics import (
    DEFAULT_PTQ_PARITY_THRESHOLD,
    AmbigAccuracyResult,
    ParetoRow,
    PTQParityResult,
    ambig_disambiguation_accuracy,
    format_pareto_markdown,
    marginal_nll,
    ptq_parity_delta,
    unseen_root_nll,
    write_pareto_json,
)

__all__ = [
    "AmbigAccuracyResult",
    "BlimpEvalResult",
    "DEFAULT_PTQ_PARITY_THRESHOLD",
    "MinimalPair",
    "PTQParityResult",
    "PairGroupMetrics",
    "ParetoRow",
    "SentenceScorer",
    "ambig_disambiguation_accuracy",
    "evaluate_minimal_pairs",
    "format_pareto_markdown",
    "load_minimal_pairs",
    "marginal_nll",
    "ptq_parity_delta",
    "unseen_root_nll",
    "write_pareto_json",
]
