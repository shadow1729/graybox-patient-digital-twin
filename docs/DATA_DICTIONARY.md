# Data dictionary

The pipeline has exactly two on-disk representations: the raw source tables and one
canonical cohort. Everything downstream sees only the canonical form.

---

## Canonical time coordinate

`t_h` = continuous hours elapsed since ICU admission, `t_h = 0.0` at `intime`.
Sub-hour precision is preserved. Events before admission are dropped.

- MIMIC-IV: `hours_since(charttime, intime)`
- eICU-CRD: `labresultoffset / 60`, `infusionoffset / 60`

---

## `dosing` (canonical)

| Column | Type | Unit | Notes |
|---|---|---|---|
| `stay_id` | int | -- | Stable surrogate; `stay_id` for MIMIC, `patientunitstayid` for eICU |
| `t_start_h` | float | h | Interval start |
| `t_end_h` | float | h | Interval end, `>= t_start_h` |
| `rate` | float | U/h or mg/h | Zero means held/off |
| `amount` | float | U or mg | Set for boluses, otherwise 0 |
| `kind` | str | -- | `continuous` or `bolus` |

Multiple rows may overlap in time; overlapping infusions are **summed** during
schedule reconstruction. A row with `duration <= 0.25 h` is treated as a bolus.

---

## `observations` (canonical)

| Column | Type | Unit | Notes |
|---|---|---|---|
| `stay_id` | int | -- | |
| `t_h` | float | h | **Blood draw time.** Never result-posting time |
| `analyte` | str | -- | `aptt`, `anti_xa`, `vancomycin`, `creatinine`, ... |
| `value` | float | canonical unit | See below |
| `source` | str | -- | `mimic` or `eicu` |

Canonical units (from `data_harmonization.units.CANONICAL_UNITS`):

| Analyte | Unit |
|---|---|
| `aptt` | s |
| `anti_xa` | IU/mL |
| `vancomycin` | mg/L |
| `creatinine` | mg/dL |
| `crp` | mg/L |
| `fibrinogen` | mg/dL |
| `platelet` | 10^3/uL |
| `albumin` | g/dL |
| `hematocrit` | % |
| `wbc` | 10^3/uL |
| `antithrombin` | % |
| `lactate` | mmol/L |

---

## `stays` (canonical)

| Column | Type | Unit | Notes |
|---|---|---|---|
| `stay_id` | int | -- | |
| `subject_id` | int | -- | Use for grouped patient splits |
| `hospital_id` | int | -- | eICU only; required for external validation |
| `weight_kg` | float | kg | Admission or first recorded weight |
| `age_years` | float | years | `>89` mapped to 91.5 |
| `sex` | str | -- | `F`/`M` |
| `intime_h` | float | h | Always 0.0 in canonical form |
| `los_h` | float | h | Length of stay |
| `died` | bool | -- | In-hospital mortality |
| `discharged_alive` | bool | -- | Right-censoring boundary |

---

## Source-specific notes

### MIMIC-IV

- `labevents.charttime` is the draw time; `storetime` is the posting time. The gap is
  typically 1-4 h. Use `charttime` only.
- `inputevents` distinguishes continuous and bolus orders via
  `ordercategorydescription`; verify against `d_items`.
- Item identifiers must be **discovered** from `d_items`, not hard-coded.
- Ages above 89 are shifted.

### eICU-CRD

- All offsets are integer minutes relative to ICU admission.
- A missing lab or infusion row may mean the hospital had no automated interface.
  Screen hospitals on completeness; exclude whole hospitals, never impute.
- Age above 89 is the string `"> 89"`.
- Units vary by hospital; conversion is mandatory and whitelisted.

---

## What is deliberately not stored

- Any raw credentialed row.
- Any patient-identifying date.
- Any derived feature computed before the training split (leakage).
