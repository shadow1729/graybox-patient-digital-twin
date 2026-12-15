"""Dose-shift counterfactual stress test -- the decisive evaluation.

Prediction accuracy on the observed dose path is not evidence of causal
understanding: a model can fit the titration habit of one hospital perfectly and
still be worthless the moment a clinician does something different. So the primary
test is error in the 2-12 h window immediately after an abrupt intervention: a
bolus, an infusion hold, or a >=25% rate change.

This module builds those counterfactual schedules and scores them.
"""

from __future__ import annotations

import numpy as np

from mechanistic_priors.solver import DoseSchedule


def shift_schedule(schedule: DoseSchedule, pct: float) -> DoseSchedule:
    """Scale every rate and bolus by ``pct`` percent, keeping all event times.

    Timing is preserved deliberately. A counterfactual that also moves the dosing
    schedule confounds the dose effect with a timing effect, which is precisely the
    confusion this test is trying to avoid.
    """
    if pct <= -100.0:
        raise ValueError("a shift of -100% or less would give non-positive dosing")
    factor = 1.0 + pct / 100.0
    return DoseSchedule(
        breakpoints=schedule.breakpoints,
        rates=tuple(r * factor for r in schedule.rates),
        boluses=tuple((t, a * factor) for t, a in schedule.boluses),
    )


def counterfactual_schedules(
    schedule: DoseSchedule, shifts_pct: tuple[float, ...] = (-50.0, -25.0, 0.0, 25.0, 50.0)
) -> dict[float, DoseSchedule]:
    """Build the standard +/-50% / +/-25% / 0% dose grid."""
    return {pct: shift_schedule(schedule, pct) for pct in shifts_pct}


def abrupt_intervention_windows(
    schedule: DoseSchedule, min_rate_change: float = 0.25
) -> list[tuple[float, float]]:
    """Windows ``[t, t + 12h]`` starting at every abrupt dosing change.

    A change qualifies if a bolus is given, or the infusion rate changes by at least
    ``min_rate_change`` relative to the larger of the two adjacent rates.
    """
    if not 0.0 < min_rate_change < 1.0:
        raise ValueError("min_rate_change must be in (0, 1)")

    knots = schedule.breakpoints
    rates = schedule.rates
    t_end = schedule.t1
    windows: list[tuple[float, float]] = []

    for i in range(1, len(rates)):
        prev_rate, rate = rates[i - 1], rates[i]
        scale = max(abs(prev_rate), abs(rate))
        change = abs(rate - prev_rate) / scale if scale > 0 else 0.0
        if change >= min_rate_change:
            start = knots[i]
            windows.append((start, min(start + 12.0, t_end)))

    for t, _ in schedule.boluses:
        windows.append((t, min(t + 12.0, t_end)))

    # Merge overlapping windows so the same hour is not counted twice.
    if not windows:
        return []
    windows.sort()
    merged = [windows[0]]
    for start, end in windows[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def masked_error(
    predicted: np.ndarray, observed: np.ndarray, times_h: np.ndarray, windows: list[tuple[float, float]]
) -> float:
    """RMSE restricted to samples inside any of ``windows``."""
    p = np.asarray(predicted, dtype=np.float64)
    o = np.asarray(observed, dtype=np.float64)
    t = np.asarray(times_h, dtype=np.float64)
    if not (p.shape == o.shape == t.shape):
        raise ValueError("predicted, observed and times must share a shape")
    if not windows:
        raise ValueError("no intervention windows")

    mask = np.zeros(t.shape, dtype=bool)
    for start, end in windows:
        mask |= (t >= start) & (t <= end)
    if not np.any(mask):
        return float("nan")
    return float(np.sqrt(np.mean((p[mask] - o[mask]) ** 2)))
