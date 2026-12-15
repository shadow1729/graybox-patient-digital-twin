"""Continuous-time integration for stiff PK/PD systems.

This module is the numerical foundation of the project, so it encodes three
non-negotiable rules of the design:

1. **float64 everywhere.** ``jax_enable_x64`` is switched on at import, and every
   solve asserts its inputs and outputs are 64-bit. Bolus impulses make the right
   hand side nearly discontinuous; in float32 the adaptive controller accumulates
   drift and the gradients stop being trustworthy.
2. **Split the integration at every dosing event.** The solver never sees a dose
   step inside a step it is trying to control, so no event is smeared across a
   grid cell. Doses are never resampled onto a fixed hourly grid.
3. **Bolus is a state impulse.** A bolus is applied as an exact jump in the dosing
   compartment at the event time, not as a short infusion approximated on a mesh.

The public entry point is :func:`simulate`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Protocol

import jax

jax.config.update("jax_enable_x64", True)

import diffrax as dfx  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

DTYPE = jnp.float64

_METHODS = {
    "kvaerno5": dfx.Kvaerno5,
    "kvaerno3": dfx.Kvaerno3,
    "tsit5": dfx.Tsit5,
    "dopri5": dfx.Dopri5,
}


def assert_float64(*arrays: object) -> None:
    """Fail loudly if anything entering the solver is not float64.

    Silent float32 downcasting is the single most expensive bug class in this
    project, so it is an assertion rather than a comment.
    """
    for arr in arrays:
        if arr is None:
            continue
        dtype = getattr(arr, "dtype", None)
        if dtype is None:
            continue
        if not jnp.issubdtype(dtype, jnp.floating):
            raise TypeError(f"expected a floating-point array, got dtype {dtype}")
        if jnp.finfo(dtype).bits != 64:
            raise TypeError(f"expected float64, got {dtype}; call jax_enable_x64 first")


@dataclass(frozen=True)
class SolverConfig:
    """Solver tolerances. Values mirror ``configs/solver/default.yaml``."""

    method: str = "kvaerno5"
    rtol: float = 1.0e-6
    atol: float = 1.0e-8
    dt0: float = 1.0e-3
    max_steps: int = 1_000_000

    def solver(self) -> dfx.AbstractSolver:
        try:
            return _METHODS[self.method]()
        except KeyError as exc:  # pragma: no cover - config error
            raise ValueError(f"unknown solver {self.method!r}") from exc

    def controller(self) -> dfx.AbstractStepSizeController:
        return dfx.PIDController(rtol=self.rtol, atol=self.atol)


@dataclass(frozen=True)
class DoseSchedule:
    """Piecewise-constant infusion plus discrete boluses.

    ``breakpoints`` are the exact charted event times in hours, ascending, and
    ``rates[i]`` is the infusion rate held on ``[breakpoints[i], breakpoints[i+1])``.
    ``boluses`` are ``(time_hours, amount)`` pairs applied as impulses.

    The schedule is the *literal* reconstruction of the charted record. It is not
    resampled, smoothed, or snapped to a grid.
    """

    breakpoints: tuple[float, ...]
    rates: tuple[float, ...]
    boluses: tuple[tuple[float, float], ...] = field(default=())

    def __post_init__(self) -> None:
        if len(self.breakpoints) < 2:
            raise ValueError("need at least two breakpoints")
        if len(self.rates) != len(self.breakpoints) - 1:
            raise ValueError("rates must have exactly one entry per interval")
        if any(b <= a for a, b in pairwise(self.breakpoints)):
            raise ValueError("breakpoints must be strictly increasing")

    @property
    def t0(self) -> float:
        return self.breakpoints[0]

    @property
    def t1(self) -> float:
        return self.breakpoints[-1]

    def rate_at(self, t: float, tol: float = 1e-12) -> float:
        """Infusion rate on the interval containing ``t``."""
        idx = int(np.searchsorted(self.breakpoints, t, side="right")) - 1
        idx = max(0, min(idx, len(self.rates) - 1))
        return self.rates[idx]

    def is_on(self, t: float, tol: float = 1e-12) -> bool:
        return self.rate_at(t, tol) != 0.0


class ODEPKModel(Protocol):
    """Minimal interface a mechanistic PK/PD model must expose to :func:`simulate`."""

    def initial_state(self, params: object) -> jnp.ndarray: ...

    def rhs(self, t: jnp.ndarray, y: jnp.ndarray, params: object) -> jnp.ndarray: ...

    def apply_bolus(self, y: jnp.ndarray, amount: float) -> jnp.ndarray: ...

    def with_infusion(self, params: object, rate: float) -> object: ...


def solve_interval(
    model: ODEPKModel,
    y0: jnp.ndarray,
    t0: float,
    t1: float,
    ts: Sequence[float],
    params: object,
    cfg: SolverConfig,
) -> jnp.ndarray:
    """Integrate one event-free interval and return states at ``ts``.

    The interval contains no dosing discontinuity by construction; doses are
    handled by :func:`simulate`, which calls this function segment by segment.
    """
    if t1 <= t0:
        raise ValueError(f"interval must be increasing, got [{t0}, {t1}]")
    assert_float64(y0)

    ts_arr = jnp.asarray(ts, dtype=DTYPE)
    if ts_arr.ndim != 1 or ts_arr.size == 0:
        raise ValueError("ts must be a non-empty 1-D sequence")

    span = t1 - t0
    dt0 = float(min(cfg.dt0, span)) if span > 0 else cfg.dt0
    if dt0 <= 0.0:  # pragma: no cover - guarded by the interval check
        dt0 = span

    sol = dfx.diffeqsolve(
        dfx.ODETerm(lambda t, y, args: model.rhs(t, y, args)),
        cfg.solver(),
        t0=jnp.asarray(t0, dtype=DTYPE),
        t1=jnp.asarray(t1, dtype=DTYPE),
        dt0=jnp.asarray(dt0, dtype=DTYPE),
        y0=y0,
        args=params,
        saveat=dfx.SaveAt(ts=ts_arr),
        stepsize_controller=cfg.controller(),
        max_steps=cfg.max_steps,
        throw=True,
    )
    ys = sol.ys
    assert_float64(ys)
    return ys


def simulate(
    model: ODEPKModel,
    schedule: DoseSchedule,
    saveat: Sequence[float],
    params: object,
    cfg: SolverConfig = SolverConfig(),
    y0: jnp.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate ``model`` over ``schedule`` and report states at ``saveat``.

    Returns ``(times, states)`` as NumPy float64 arrays. The integration is split
    at every infusion breakpoint and every bolus time, so each call to the ODE
    solver covers a segment on which the input is constant.

    Boluses scheduled exactly at ``schedule.t0`` are applied before the first
    saved state, which is what a charted ``starttime`` means clinically.
    """
    t0, t1 = schedule.t0, schedule.t1
    saveat = np.asarray(sorted(float(t) for t in saveat), dtype=np.float64)
    if saveat.size == 0:
        raise ValueError("saveat must not be empty")
    if saveat[0] < t0 - 1e-9 or saveat[-1] > t1 + 1e-9:
        raise ValueError("saveat must lie inside the schedule window")

    knots = sorted(set([t0, t1]) | set(schedule.breakpoints) | {t for t, _ in schedule.boluses})

    y = model.initial_state(params) if y0 is None else jnp.asarray(y0, dtype=DTYPE)
    assert_float64(y)

    out_t: list[float] = []
    out_y: list[jnp.ndarray] = []

    def record(t: float, state: jnp.ndarray) -> None:
        out_t.append(float(t))
        out_y.append(jnp.array(state, dtype=DTYPE))

    def apply_boluses_at(t: float, state: jnp.ndarray) -> jnp.ndarray:
        for tb, amount in schedule.boluses:
            if abs(tb - t) <= 1e-12:
                state = model.apply_bolus(state, amount)
        return state

    for a, b in pairwise(knots):
        if b - a <= 0.0:
            continue
        y = apply_boluses_at(a, y)

        # Save points strictly inside [a, b), plus exactly a.
        inside = saveat[(saveat >= a - 1e-12) & (saveat < b - 1e-12)]
        ts = [a] + [float(t) for t in inside if t > a + 1e-12]
        ts.append(b)
        segment_params = model.with_infusion(params, schedule.rate_at(a))
        ys = solve_interval(model, y, a, b, ts, segment_params, cfg)

        if abs(ts[0] - a) <= 1e-12:
            record(a, ys[0])
        for k, t in enumerate(ts[1:-1], start=1):
            record(t, ys[k])
        y = ys[-1]

    # Final knot: apply any trailing bolus, then record if requested.
    y = apply_boluses_at(t1, y)
    record(t1, y)

    times = np.asarray(out_t, dtype=np.float64)
    states = np.asarray(jnp.stack(out_y), dtype=np.float64)

    # Keep only the requested save points (plus the exact endpoints if asked).
    wanted = {round(float(t), 12) for t in saveat}
    keep = [i for i, t in enumerate(times) if round(float(t), 12) in wanted]
    if not keep:  # pragma: no cover - impossible given the bounds check
        raise RuntimeError("no saved states")
    return times[keep], states[keep]


def constant_infusion_schedule(t1: float, rate: float, t0: float = 0.0) -> DoseSchedule:
    """Convenience schedule for a single constant infusion."""
    return DoseSchedule(breakpoints=(t0, t1), rates=(float(rate),))


def bolus_then_infusion(
    t1: float, bolus: float, rate: float, bolus_time: float = 0.0, t0: float = 0.0
) -> DoseSchedule:
    """Bolus at ``bolus_time`` followed by a constant infusion."""
    return DoseSchedule(
        breakpoints=(t0, t1),
        rates=(float(rate),),
        boluses=((float(bolus_time), float(bolus)),),
    )


def rollout(
    model: ODEPKModel,
    schedule: DoseSchedule,
    saveat: Sequence[float],
    params: object,
    cfg: SolverConfig = SolverConfig(),
) -> jnp.ndarray:
    """Differentiable trajectory with exactly the dynamics of :func:`simulate`.

    :func:`simulate` returns NumPy arrays and is used for reporting. Training needs
    gradients with respect to the parameters, so this version keeps every state as a
    JAX array and never converts to NumPy inside the loop.

    It is still event-split rather than grid-resampled, and it still applies boluses
    as exact state impulses, so a fit performed here uses the same dynamics that are
    reported later. ``saveat`` must be concrete (not traced), because the event
    structure of the rollout is static by design.
    """
    saveat_np = np.sort(np.asarray(saveat, dtype=np.float64))
    if saveat_np.size == 0:
        raise ValueError("saveat must not be empty")

    t0, t1 = schedule.t0, schedule.t1
    if saveat_np[0] < t0 - 1e-9 or saveat_np[-1] > t1 + 1e-9:
        raise ValueError("saveat must lie inside the schedule window")

    knots = sorted(set([t0, t1]) | set(schedule.breakpoints) | {t for t, _ in schedule.boluses})

    def apply_boluses_at(t: float, state: jnp.ndarray) -> jnp.ndarray:
        for tb, amount in schedule.boluses:
            if abs(tb - t) <= 1e-12:
                state = model.apply_bolus(state, amount)
        return state

    y = model.initial_state(params)
    out_t: list[float] = []
    out_y: list[jnp.ndarray] = []

    def record(t: float, state: jnp.ndarray) -> None:
        out_t.append(float(t))
        out_y.append(state)

    for a, b in pairwise(knots):
        if b - a <= 0.0:
            continue
        y = apply_boluses_at(a, y)

        inside = saveat_np[(saveat_np >= a - 1e-12) & (saveat_np < b - 1e-12)]
        ts = [a] + [float(t) for t in inside if t > a + 1e-12] + [b]
        segment_params = model.with_infusion(params, schedule.rate_at(a))
        ys = solve_interval(model, y, a, b, ts, segment_params, cfg)

        record(a, ys[0])
        for k, t in enumerate(ts[1:-1], start=1):
            record(t, ys[k])
        y = ys[-1]

    y = apply_boluses_at(t1, y)
    record(t1, y)

    wanted = {round(float(t), 12) for t in saveat_np}
    keep = [i for i, t in enumerate(out_t) if round(float(t), 12) in wanted]
    if not keep:  # pragma: no cover - guarded by the bounds check
        raise RuntimeError("no saved states")
    return jnp.stack([out_y[i] for i in keep])
