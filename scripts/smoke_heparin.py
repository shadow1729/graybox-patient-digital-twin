"""End-to-end numerical smoke test on a synthetic heparin stay.

Runs the primary pathway exactly as the numerical gate describes: a demo bolus
plus a titration schedule, integrated in float64 with event splitting, then checked
against an analytic solution and a mass-balance identity.

    python scripts/smoke_heparin.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_harmonization.infusions import DoseEvent, build_schedule, schedule_total_dose
from mechanistic_priors.analytic import one_comp_bolus_concentration, relative_error
from mechanistic_priors.heparin import HeparinModel, params_from_prior
from mechanistic_priors.solver import SolverConfig, simulate

WEIGHT_KG = 82.0


def main() -> int:
    params = params_from_prior(weight_kg=WEIGHT_KG)
    model = HeparinModel()

    bolus = 80.0 * WEIGHT_KG
    rate = 18.0 * WEIGHT_KG

    # A real titration sequence: bolus, run 6 h, hold, restart lower, step up again.
    events = [
        DoseEvent(0.0, 0.05, amount=bolus, kind="bolus"),
        DoseEvent(0.0, 6.0, rate=rate),
        DoseEvent(6.0, 8.0, rate=0.0),
        DoseEvent(8.0, 16.0, rate=0.8 * rate),
        DoseEvent(16.0, 24.0, rate=1.1 * rate),
    ]
    schedule = build_schedule(events, 0.0, 24.0)
    saveat = [0.0, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0]

    print(f"patient: {WEIGHT_KG:.0f} kg")
    print(f"bolus:   {bolus:.0f} U    starting infusion: {rate:.0f} U/h")
    print(f"schedule: {len(schedule.rates)} segments, {len(schedule.boluses)} bolus(es)")
    print(f"total delivered: {schedule_total_dose(schedule):.0f} U\n")

    times, states = simulate(model, schedule, saveat, params, SolverConfig())
    aptt = states[:, 1]

    print(f"{'t (h)':>6} {'heparin (U)':>12} {'aPTT (s)':>10}  band")
    for t, amount, value in zip(times, states[:, 0], aptt, strict=True):
        flag = "in" if 60.0 <= value <= 80.0 else "  "
        print(f"{t:6.2f} {amount:12.1f} {value:10.2f}  {flag}")

    # Analytic check for the linear part: compare the first 6 h of infusion only.
    linear = params_from_prior(weight_kg=WEIGHT_KG, vmax_u_per_h=0.0)
    schedule_linear = build_schedule(
        [DoseEvent(0.0, 0.05, amount=bolus, kind="bolus"), DoseEvent(0.0, 6.0, rate=rate)],
        0.0,
        6.0,
    )
    check_times, linear_states = simulate(model, schedule_linear, [1.0, 3.0, 6.0], linear, SolverConfig())
    vd = float(linear.vd_l)
    exact = one_comp_bolus_concentration(check_times, bolus, vd, float(linear.cl_lin)) + (
        rate / float(linear.cl_lin) * (1.0 - np.exp(-float(linear.cl_lin) / vd * check_times))
    )
    err = relative_error(linear_states[:, 0] / vd, exact)

    # Mass balance with elimination disabled.
    inert = params_from_prior(weight_kg=WEIGHT_KG, cl_lin_l_per_h=0.0, vmax_u_per_h=0.0)
    _, inert_states = simulate(model, schedule, [24.0], inert, SolverConfig())
    balance = abs(inert_states[0, 0] - schedule_total_dose(schedule))

    print(f"\nlinear-solution relative error: {err:.2e}  (gate: < 1e-6)")
    print(f"mass-balance absolute error:    {balance:.2e}  (gate: < 1e-6)")

    ok = err < 1e-6 and balance < 1e-6
    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
