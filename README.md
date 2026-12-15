# Gray-Box Patient Digital Twin

A numerically validated scaffold for gray-box pharmacokinetic/pharmacodynamic
(PK/PD) modelling of ICU patients.

The model class is a continuous-time state-space system in which a **known
mechanistic backbone** carries the physiology and a **small, constrained residual
network** learns only the patient-specific drift that the textbook equations miss:

```
dy/dt      = f_phys(y, u; theta(t)) + N_phi(y, x, u, z)
theta(t)    = theta_pop * exp(eta + g_psi(x(t)))
y_obs(t_k)  = h(y(t_k)) + eps_k,    eps_k ~ N(0, Sigma_assay)
```

> **Status: scaffold.** There are no results here, no patient data, and no clinical
> claims. This is not a medical device and must not be used to dose anyone. See
> [Intended use](#intended-use-and-limitations).

## What is implemented

| Area | State |
|---|---|
| float64 JAX/Diffrax solver, event-split integration | Implemented, tested |
| 1-compartment PK + indirect-response PD (heparin) | Implemented, tested against closed form |
| 2-compartment PK with creatinine-linked clearance (vancomycin) | Implemented, tested against closed form |
| Bolus / piecewise-constant infusion reconstruction | Implemented, tested |
| Extended Kalman filter for online state assimilation | Implemented, tested |
| Gray-box UDE with prior anchoring and residual shrinkage | Implemented, not yet fitted to data |
| Chebyshev-KAN residual | Experimental |
| Unconstrained Neural ODE | Implemented |
| Bayesian MAP population PK baseline | Implemented |
| Monotonicity, IPTW, dose-shift, conformal, sanity evaluators | Implemented |
| DuckDB/Polars harmonization layer | Skeleton; runs on open demo data only |
| GRU-D baseline | Documented stub |
| Symbolic distillation | Skeleton (PySR optional extra) |

All tests run without protected data, without a GPU, and without network access:

```bash
python -m pytest     # 91 tests
```

## What the numerical core guarantees

Four failure modes sink this class of project. Each has a guard and a test.

1. **float64 integration.** Bolus impulses create near-discontinuities; a stiff
   solver in single precision accumulates drift and unreliable gradients.
   `jax_enable_x64` is set at import and asserted on every solve.
2. **Draw-time indexing.** In MIMIC-IV, `storetime` (result posting) lags
   `charttime` (blood draw) by hours. Conditioning on posting time leaks the
   future. The loader refuses posting-time columns.
3. **No dose resampling.** A bolus and a rate change minutes apart stay separate
   events. Integration splits at every charted timestamp.
4. **No parameter stealing.** The residual is small, L1-shrunk and gradient-
   penalized; population parameters carry tight log-normal priors. Otherwise the
   network absorbs baseline clearance and counterfactual dose shifts extrapolate
   badly.

The solver reproduces analytical 1- and 2-compartment solutions to better than
1e-6 relative error, and conserves bolus mass to 1e-11 over a 24 h stay.

## Layout

```
configs/                  drug priors, solver tolerances, split seeds
data_harmonization/       DuckDB ETL, units, lab timing, CONSORT counters
mechanistic_priors/       differentiable PK/PD ODEs + EKF
models/                   gray-box UDE, KAN residual, MAP PPK, Neural ODE
causal_validation/        monotonicity, IPTW, dose-shift, conformal, sanity
symbolic_distillation/    PySR / KAN pruning to readable equations
tests/                    91 tests: mass balance, leakage, units, analytic PK
paper_artifacts/          generated figures and tables (gitignored)
docs/                     data dictionary, decision log
scripts/                  numerical smoke test
```

## Quickstart

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
python -m pytest
python scripts/smoke_heparin.py
```

The smoke script integrates a synthetic 24 h heparin stay with a bolus and three
titration steps, prints the aPTT trajectory, and checks the analytical and mass-
balance gates.

## Evaluation approach

The code is built to support a staged comparison rather than a single accuracy
number. The intended ladder is:

1. Clinical nomogram
2. Static population PK/PD
3. Bayesian MAP population PK — the established clinical benchmark
4. GRU-D / Neural CDE (black-box sequence models)
5. Unconstrained Neural ODE
6. Gray-box twin

with five reported quantities: multi-horizon trajectory error and
time-in-therapeutic-range; error after abrupt dose changes; physiological sanity
over a counterfactual dose grid; conformal interval coverage by subgroup; and the
fidelity of any distilled symbolic equation.

None of these has been run on a cohort. The modules exist so that the comparison
is specified before the data arrives, not after the results are known.

## Data

No data is included. `data/` is gitignored. The pipeline is written for the open
**MIMIC-IV Demo** and **eICU-CRD Demo** subsets, which require no credentialing.
Full MIMIC-IV and eICU-CRD access requires PhysioNet credentialing (CITI
"Data or Specimens Only Research", institutional email, named academic or clinical
reference) and a data use agreement; credentialed derivatives must never be
committed.

## Intended use and limitations

- **Research software, not a medical device.** Nothing here is validated for
  clinical decision-making, and it must not be used to select or adjust a dose.
- **Retrospective only.** No prospective evaluation has been performed.
- **No patient data.** The repository contains code and synthetic examples.
- **No claim of clinical utility.** The gray-box model has not been fitted to any
  cohort; the baselines are implementations, not published results.
- **Known gaps.** GRU-D is a stub; symbolic distillation is a skeleton; the
  harmonization layer has not been run against real files.

Anyone using this code is responsible for their own data access approvals,
validation, and regulatory obligations.

## License

Apache-2.0. See `LICENSE`.
