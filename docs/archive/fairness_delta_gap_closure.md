# Fairness Delta Note (Gap-Closure Round)

This note summarizes focused fairness changes after the gap-closure implementation.

## Evidence Files

- `outputs/results_diff_prev_soft_vs_gap_closure_soft.json`
- `outputs/results_diff_prev_mi_vs_gap_closure_mi.json`
- `outputs/results_diff_gap_closure_mi_determinism.json`
- `outputs/imputer_calibration_metrics.json`

## Soft Mode Delta (previous soft vs gap-closure soft)

From `results_diff_prev_soft_vs_gap_closure_soft.json`:

- `changed_count = 12`, `added_count = 3`, `removed_count = 0`.
- Main fairness movement is concentrated in subgroup `Middle_Male`:
  - `fnr`: `0.00 -> 0.04`
  - `fpr`: `0.76 -> 0.72`
  - confusion counts shift by ±1 (`fn +1`, `fp -1`, `tn +1`, `tp -1`)
- New fairness metadata fields were added (`imputer_covariates` and MI mode entry in `mode_comparison`).

Interpretation:

- Soft mode remains stable overall, with a small trade-off in `Middle_Male` (slightly higher FNR, lower FPR).

## MI Mode Delta (previous MI vs gap-closure MI)

From `results_diff_prev_mi_vs_gap_closure_mi.json`:

- `changed_count = 136`, `added_count = 7`, `removed_count = 0`.
- Many changes are metadata-path expansions (`imputer_covariates`, `fhx_estimator`, and duplicated MI summary paths inside `mode_comparison`).
- Key top-level fairness signal changes:
  - `fnr_disparity`: `0.5333 -> 0.5493`
  - `Young_Female fnr`: `0.6053 -> 0.6133`
  - `Middle_Male fnr`: `0.1573 -> 0.1440`
  - `Senior_Mixed fnr`: `0.0747 -> 0.0667`

Interpretation:

- MI fairness moved slightly, but remains within the same qualitative regime (high disparity and failed fairness threshold).
- The largest diff volume is schema/metadata enrichment rather than unrelated pipeline drift.

## Determinism Check

From `results_diff_gap_closure_mi_determinism.json`:

- `changed_count = 0`, `added_count = 0`, `removed_count = 0`.

Interpretation:

- With fixed `mi_seed` and `mi_draws`, MI outputs remain deterministic.

## Calibration Evidence

From `imputer_calibration_metrics.json`:

- Glucose imputer: multiclass log loss and Brier-like MSE exported with reliability bins.
- FamilyHx proxy model: binary log loss and Brier score exported with reliability bins.

Interpretation:

- Probability quality is now explicitly measured and exportable for report transparency.
