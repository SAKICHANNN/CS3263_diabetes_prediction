# Workflow Rigor Fixes (2026-04-11)

## Scope

This log records fixes applied to the currently active default workflow:

- `--fairness-mode observed_only_equalized_fnr`
- `--risk-model auto`
- default seed and split configuration

## Fixes Applied

1. **Ablation threshold alignment**
   - Updated `ablation_study()` in `src/diabetesguard/evaluation.py`.
   - Naive baseline threshold is now selected on the Pima validation split (balanced-accuracy criterion) instead of using a fixed constant.
   - This removes a threshold-policy mismatch between BN evaluation and ablation reporting.

2. **Symmetric fairness subgroup definition**
   - Updated `FAIRNESS_GROUP_SPECS` to age-based mixed-sex groups:
     - `Young_Mixed`
     - `Middle_Mixed`
     - `Senior_Mixed`
   - This avoids asymmetric subgroup construction in the default fairness audit.

3. **Pre-specified threshold strategy for seed aggregation**
   - Constrained threshold-candidate search space in `observed_only_equalized_fnr` seed aggregation:
     - aggregation candidates: mean only
     - shrinkage factors: `1.0` only
     - targeted relief candidates: none
   - Added metadata flag `multiple_candidate_search: false` and updated `selection_rule` text.
   - This removes broad candidate-family selection as a source of extra selection bias.

## Notes

- These changes are scoped to rigor and validity of the active workflow.
- Non-default fallback branches are intentionally unchanged in this patch.
