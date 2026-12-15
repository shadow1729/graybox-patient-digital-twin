"""Baseline 2: static population PK/PD.

Pure mechanistic compartmental ODE (``f_phys`` only) with population parameters and
baseline weight / creatinine, and no online updating. This is the rung that
quantifies how badly rigid textbook pharmacology degrades in critical illness, and
it is the reference the gray-box twin must improve on before anyone cares about the
residual network.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from mechanistic_priors.solver import DoseSchedule, SolverConfig, simulate


class StaticPopulationPPK:
    """One mechanistic model with fixed population parameters.

    Args:
        model: a mechanistic model exposing the ``ODEPKModel`` interface.
        make_params: callable building the parameter vector from patient features.
        cfg: solver configuration.
    """

    name = "static_population_ppk"

    def __init__(
        self,
        model: object,
        make_params: Callable[..., object],
        cfg: SolverConfig | None = None,
    ) -> None:
        self.model = model
        self.make_params = make_params
        self.cfg = cfg or SolverConfig()

    def predict(
        self,
        schedule: DoseSchedule,
        saveat: list[float] | np.ndarray,
        **patient: object,
    ) -> np.ndarray:
        """Observed response at ``saveat`` under population parameters."""
        params = self.make_params(**patient)
        times, states = simulate(
            self.model, schedule, list(np.asarray(saveat, dtype=np.float64)), params, self.cfg
        )
        return np.asarray(self.model.observation(states, params), dtype=np.float64)

    def predict_states(
        self,
        schedule: DoseSchedule,
        saveat: list[float] | np.ndarray,
        **patient: object,
    ) -> tuple[np.ndarray, np.ndarray]:
        params = self.make_params(**patient)
        return simulate(
            self.model, schedule, list(np.asarray(saveat, dtype=np.float64)), params, self.cfg
        )
