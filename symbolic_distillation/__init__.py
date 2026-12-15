"""Turn the neural residual into a falsifiable pathophysiology statement.

Pipeline: sample :math:`N_\\phi` on a clean state grid -> symbolic regression ->
held-out fidelity check -> clinical plausibility review.
"""

from .extract import build_distillation_dataset, evaluate_residual, sample_state_grid
from .verify import (
    FIDELITY_THRESHOLD,
    coefficient_plausibility,
    fidelity,
    r2_score,
    retains_accuracy,
)

__all__ = [
    "FIDELITY_THRESHOLD",
    "build_distillation_dataset",
    "coefficient_plausibility",
    "evaluate_residual",
    "fidelity",
    "r2_score",
    "retains_accuracy",
    "sample_state_grid",
]
