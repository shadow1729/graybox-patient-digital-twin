"""Reconstruct exact piecewise-constant dosing from charted infusion records.

Dosing trajectories must be reconstructed as exact piecewise-constant intervals
segmented at every infusion event timestamp -- never resampled onto coarse 1-hour
grids before solving the ODE.

Nurses routinely chart a bolus and a rate step within minutes of each other. If
those collapse into one hourly bin, the solver sees a smeared ramp instead of an
impulse and the fitted clearance absorbs the error. So this module:

* splits every interval at every charted boundary,
* sums stacked infusions (two lines running at once is a real ICU state),
* separates short events as boluses,
* and refuses to produce a schedule with a zero-length segment.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from mechanistic_priors.solver import DoseSchedule

# A charted event shorter than this is treated as a bolus rather than an infusion.
DEFAULT_BOLUS_MAX_DURATION_H = 0.25


@dataclass(frozen=True)
class DoseEvent:
    """One charted dosing record, already in hours since ICU intime."""

    start_h: float
    end_h: float
    rate: float = 0.0     # drug units per hour (continuous) or amount/duration
    amount: float = 0.0   # explicit amount for boluses, if charted
    kind: str = "continuous"  # "continuous" | "bolus"

    def __post_init__(self) -> None:
        if self.end_h < self.start_h:
            raise ValueError("end_h must be >= start_h")
        if self.rate < 0 or self.amount < 0:
            raise ValueError("dosing values must be non-negative")
        if self.kind not in {"continuous", "bolus"}:
            raise ValueError(f"unknown dose kind {self.kind!r}")

    @property
    def duration_h(self) -> float:
        return self.end_h - self.start_h

    def is_bolus(self, max_duration_h: float = DEFAULT_BOLUS_MAX_DURATION_H) -> bool:
        return self.kind == "bolus" or self.duration_h <= max_duration_h

    def bolus_amount(self) -> float:
        if self.amount > 0:
            return float(self.amount)
        return float(self.rate * self.duration_h)


def _clip(events: list[DoseEvent], t0: float, t1: float) -> list[DoseEvent]:
    out = []
    for e in events:
        start = max(e.start_h, t0)
        end = min(e.end_h, t1)
        if end - start <= 0:
            continue
        out.append(
            DoseEvent(
                start_h=start,
                end_h=end,
                rate=e.rate,
                amount=e.amount,
                kind=e.kind,
            )
        )
    return out


def build_schedule(
    events: list[DoseEvent],
    t0: float,
    t1: float,
    *,
    bolus_max_duration_h: float = DEFAULT_BOLUS_MAX_DURATION_H,
) -> DoseSchedule:
    """Turn charted events into an exact piecewise-constant :class:`DoseSchedule`.

    Raises:
        ValueError: ``t1 <= t0``, or no event falls inside the window.
    """
    if t1 <= t0:
        raise ValueError("t1 must be greater than t0")

    clipped = _clip(list(events), t0, t1)
    if not clipped:
        raise ValueError("no dosing events inside the requested window")

    boluses: list[tuple[float, float]] = []
    infusions: list[DoseEvent] = []
    for e in clipped:
        if e.is_bolus(bolus_max_duration_h):
            if e.bolus_amount() > 0:
                boluses.append((float(e.start_h), float(e.bolus_amount())))
        else:
            infusions.append(e)

    boundaries = {float(t0), float(t1)}
    for e in infusions:
        boundaries.add(float(e.start_h))
        boundaries.add(float(e.end_h))
    for t, _ in boluses:
        boundaries.add(float(t))

    knots = sorted(boundaries)
    rates: list[float] = []
    for a, b in pairwise(knots):
        if b - a <= 0:
            continue
        mid = 0.5 * (a + b)
        total = sum(e.rate for e in infusions if e.start_h <= mid < e.end_h)
        rates.append(float(total))

    # Drop the duplicate knot that a zero-length interval would have produced.
    knots = _consistent_knots(knots, rates)
    return DoseSchedule(
        breakpoints=tuple(knots),
        rates=tuple(rates),
        boluses=tuple(sorted(boluses)),
    )


def _consistent_knots(knots: list[float], rates: list[float]) -> list[float]:
    if len(rates) == len(knots) - 1:
        return knots
    raise RuntimeError("internal error: knot/rate mismatch")  # pragma: no cover


def compress_equal_rates(schedule: DoseSchedule, tol: float = 1e-12) -> DoseSchedule:
    """Merge adjacent intervals that hold the same rate.

    Purely cosmetic for the solver -- identical dynamics, fewer segments -- but it
    makes reconstructed schedules readable when audited against the chart.
    """
    knots = list(schedule.breakpoints)
    rates = list(schedule.rates)
    merged_knots = [knots[0]]
    merged_rates: list[float] = []
    for rate, (_, b) in zip(rates, pairwise(knots), strict=True):
        if merged_rates and abs(merged_rates[-1] - rate) <= tol:
            merged_knots[-1] = b
        else:
            merged_rates.append(rate)
            merged_knots.append(b)
    return DoseSchedule(
        breakpoints=tuple(merged_knots),
        rates=tuple(merged_rates),
        boluses=schedule.boluses,
    )


def schedule_rate_integral(schedule: DoseSchedule) -> float:
    """Total infused amount over the window, in drug units."""
    rates = np.asarray(schedule.rates, dtype=np.float64)
    knots = np.asarray(schedule.breakpoints, dtype=np.float64)
    durations = np.diff(knots)
    return float(np.sum(rates * durations))


def schedule_total_dose(schedule: DoseSchedule) -> float:
    """Infused amount plus bolus amounts."""
    return schedule_rate_integral(schedule) + sum(a for _, a in schedule.boluses)


def summarise(schedule: DoseSchedule, dt: float = 0.25) -> dict[str, float]:
    """Auditable summary used in the CONSORT appendix."""
    return {
        "n_segments": float(len(schedule.rates)),
        "n_boluses": float(len(schedule.boluses)),
        "total_infused": schedule_rate_integral(schedule),
        "total_bolus": float(sum(a for _, a in schedule.boluses)),
        "window_h": float(schedule.t1 - schedule.t0),
        "peak_rate": float(max(schedule.rates)) if schedule.rates else 0.0,
    }
