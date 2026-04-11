# Results Comparison Evidence Pack

This note summarizes full-field comparison artifacts used in the report narrative.

## Artifact Files

- `outputs/results_diff_baseline_vs_current.json`
- `outputs/results_diff_prev_vs_current.json`
- `outputs/results_diff_mi_determinism_check.json`

## Baseline vs Current (MI round)

From `outputs/results_diff_baseline_vs_current.json`:

- `changed_count = 19`
- `added_count = 7`
- `removed_count = 0`
- `same_count = 607`

Interpretation:

- Most changes are concentrated in fairness fields, including subgroup confusion components and FNR/FPR rates.
- New fairness metadata was added for MI and mode reporting (`mi_config`, `mi_summary`, `mi_intervals`, `mi_draws_meta`, and mode metadata).
- No keys were removed, preserving backward compatibility for existing top-level result structure.

## Previous Round vs Current Round

From `outputs/results_diff_prev_vs_current.json`:

- `changed_count = 20`
- `added_count = 5`
- `removed_count = 0`
- `same_count = 683`

Interpretation:

- The primary change is the mode transition from `conditional_soft_impute` to `conditional_multiple_impute`.
- Added keys are MI-related reporting fields and MI mode entry in `mode_comparison`.
- Differences remain concentrated in fairness outputs rather than global pipeline metrics.

## Determinism Check (Same Seed and M)

From `outputs/results_diff_mi_determinism_check.json`:

- `changed_count = 0`
- `added_count = 0`
- `removed_count = 0`
- `same_count = 964`

Interpretation:

- With fixed `mi_seed` and `mi_draws`, MI pooled outputs are deterministic and reproducible.

## Recommended Reporting Use

- Use `conditional_soft_impute` as the primary fairness line in the main report.
- Use MI results and the evidence files above as robustness support and reproducibility proof.
