"""Symbolic regression on the learned residual.

PySR is an optional dependency (``pip install -e ".[symbolic]"``) because it pulls a
Julia runtime. The import is deferred so the rest of the project installs and tests
without it, and the failure mode is an actionable message rather than an ImportError
from three layers down.

The output that matters is not a high R^2. It is an equation a pharmacist can read
and challenge, e.g. an inflammatory resistance term of the form
``alpha * CRP / (1 + beta * antithrombin)``.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _require_pysr() -> Any:
    try:
        from pysr import PySRRegressor
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "PySR is not installed. Install the optional extra: "
            'pip install -e ".[symbolic]" (requires a Julia runtime).'
        ) from exc
    return PySRRegressor


def distill(
    features: np.ndarray,
    target: np.ndarray,
    feature_names: list[str],
    *,
    niterations: int = 40,
    maxdepth: int = 6,
    binary_operators: tuple[str, ...] = ("+", "-", "*", "/"),
    unary_operators: tuple[str, ...] = ("exp", "log", "sqrt"),
    random_state: int = 0,
) -> Any:
    """Fit a symbolic expression to ``target`` as a function of ``features``.

    Constraints reflect the known risk that symbolic regression overfits noise if
    unconstrained:

    * shallow trees (``maxdepth`` 6) and simple operators only,
    * the caller must validate on held-out hospitals, not the fitting grid,
    * the caller must check dimensional and clinical plausibility.

    Returns the fitted ``PySRRegressor``.
    """
    features = np.asarray(features, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if features.ndim != 2:
        raise ValueError("features must be 2-D")
    if target.shape[0] != features.shape[0]:
        raise ValueError("features and target must have the same number of rows")
    if len(feature_names) != features.shape[1]:
        raise ValueError("one feature name per column is required")

    PySRRegressor = _require_pysr()
    model = PySRRegressor(
        niterations=niterations,
        maxdepth=maxdepth,
        binary_operators=list(binary_operators),
        unary_operators=list(unary_operators),
        random_state=random_state,
        deterministic=True,
        parallelism="serial",
        progress=False,
    )
    model.fit(features, target, variable_names=feature_names)
    return model


def best_equation(model: Any) -> str:
    """Human-readable form of the best expression found."""
    try:
        return str(model.sympy())
    except Exception as exc:  # pragma: no cover - depends on PySR internals
        raise RuntimeError("could not extract a symbolic expression from the model") from exc
