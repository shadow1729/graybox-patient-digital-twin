# Decision log

Append-only. Each entry says what was decided, why, and what would reverse it.
Reverse a decision by adding a new entry, never by editing an old one.

---

## D-001 -- Repository is a scaffold, not a study

**Decision.** Build the full module layout with a working numerical core and explicit
stubs, rather than implementing the whole program in one pass.

**Why.** The first gate is numerical: the solver must reproduce analytical PK before
any cohort work. That gate is cheap to reach and expensive to skip. The parts
that cannot be validated without credentialed data are marked as stubs instead of
being written speculatively.

**Reversal.** When demo-data ETL is complete, replace each stub in ladder order.

---

## D-002 -- Two drug models, heparin first

**Decision.** IV unfractionated heparin -> aPTT is the first implemented pathway;
vancomycin -> level / creatinine is the second.

**Why.** Heparin has fast closed-loop feedback (aPTT every 4-6 h), a well-described
nonlinear clearance, and a clinically named state -- heparin resistance -- that gives
a distilled equation something concrete to be checked against. Vancomycin is included
because it comes with a strong established benchmark (Bayesian MAP population PK), so
the same machinery can be compared against a well-understood method.

**Reversal.** Add or reorder pathways by editing `configs/drug/`; the models are
independent and the harmonization layer is drug-agnostic.

---

## D-003 -- Internal concentration units are per litre

**Decision.** Heparin amounts are stored in Units and concentrations in U/L; the
config files express `EC50` and `K_m` in U/mL and convert at the parameter boundary.

**Why.** It removes an implicit 1000 from every equation and makes accidental unit
mixing visible. Vancomycin is already mg with L volumes, so both models then share the
same convention: amount / volume.

**Reversal.** Only if a source dataset publishes heparin in U/mL and the conversion
proves error-prone in review.

---

## D-004 -- float64 enforced at import and by assertion

**Decision.** `jax_enable_x64` is set in `mechanistic_priors.solver`, every solve
asserts its inputs and outputs, and a test fails if the assertion is removed.

**Why.** Bolus impulses make the right-hand side nearly discontinuous. In float32 a
stiff solver either stalls or accumulates drift, and the gradients become
untrustworthy. This is the first fatal mistake in this class of project.

**Reversal.** Never. float32 is only acceptable for a throwaway timing benchmark.

---

## D-005 -- Doses are never resampled

**Decision.** Dosing is reconstructed as exact piecewise-constant segments split at
every charted boundary, with boluses applied as state impulses. Two independent
implementations exist: `simulate` (exact, NumPy output, reporting) and `rollout`
(differentiable, JAX output, training).

**Why.** Boluses and rate steps minutes apart are clinically distinct events.
Resampling to an hourly grid smears an impulse into a ramp and the fitted clearance
compensates for the artefact.

**Reversal.** Never. If compile time becomes a problem, reduce the number of segments
by merging equal adjacent rates (`compress_equal_rates`), not by resampling.

---

## D-006 -- Two rollout implementations instead of one

**Decision.** `simulate` returns NumPy and is not differentiable; `rollout` returns
JAX arrays and is differentiable. Both use the same event-split structure and the same
ODE right-hand side.

**Why.** A single implementation that writes into NumPy inside the loop cannot be
differentiated, and a single JAX-only implementation cannot report tidy arrays without
extra ceremony. Sharing the right-hand side and the segmentation logic keeps them
equivalent; a test asserts that the residual-off gray-box model reproduces the
mechanistic model exactly.

**Reversal.** If Diffrax regains a stable discontinuity API, collapse into one.

---

## D-007 -- GRU-D is a documented stub

**Decision.** `models/grude.py` raises `NotImplementedError` with the required
interface and evaluation.

**Why.** A faithful GRU-D needs observation masks, time-since-last-observation gaps and
per-variable decay, and none of it can be validated without real trajectories. A
silently wrong black-box baseline would make the entire ablation ladder
uninterpretable, which is worse than an honest gap.

**Reversal.** Implement after demo ETL, before any gray-box claim is made.

---

## D-008 -- MAP PPK is optimized with Optax, not a pharmacometric package

**Decision.** The empirical-Bayes objective is minimized with Adam over log-scale
random effects, using the same differentiable `rollout`.

**Why.** No licence, no external toolchain, and the estimate is differentiable with
respect to everything, which lets the same code path serve as a baseline and as a
warm start. The objective is written out explicitly in the module so a
pharmacometrician can audit it.

**Reversal.** If published MAP accuracy cannot be reproduced on the same cohort, add
a reference implementation and reconcile the difference before proceeding.

---

## D-009 -- Covered metrics are reported per subgroup, never pooled first

**Decision.** `causal_validation.metrics.subgroup_report` returns per-group rows.
There is no function that returns a single headline score.

**Why.** Stratified reports are required for sex, age band, renal function and
obesity. Pooling first hides exactly the failures a reviewer will look for.

**Reversal.** No.

---

## D-010 -- No protected data in the repository

**Decision.** `data/` is gitignored. `MIMIC-IV Demo` and `eICU-CRD Demo` paths are
configurable. Nothing derived from credentialed data is committed.

**Why.** MIMIC-IV and eICU-CRD are governed by a data use agreement. The open demos are
not, which is why development starts there.

**Reversal.** No. Credentialed derivatives stay outside version control and are
regenerated by the pipeline.

---

## Known gaps

Tracked in the README status table: GRU-D is a stub, symbolic distillation is a
skeleton, and the harmonization layer has not been run against real files. Open
method questions (aPTT vs anti-Xa as the response; constant vs time-varying
covariates) are recorded in issues rather than here.
