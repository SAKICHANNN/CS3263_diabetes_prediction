# Reporting Consistency Fixes (2026-04-11)

## Scope

This patch aligns reporting metadata and project documentation with the current
runtime behavior, without changing the core model narrative in the project report.

## Changes Applied

1. **Synthetic fairness fallback marked as non-reportable**
   - File: `src/diabetesguard/evaluation.py`
   - In the BRFSS-missing fallback branch:
     - switched synthetic confusion threshold from `full_bn` to `observed_only_bn`
       for better alignment with the observed-only fairness workflow.
     - changed `mode_comparison.fallback_synthetic.valid_for_reporting` to `false`.
     - added explicit `reporting_disclaimer` to prevent misinterpretation.

2. **Imputation artifact loading no longer silently retrains by default**
   - File: `src/diabetesguard/imputation.py`
   - Updated `ensure_imputers_ready()` to require explicit opt-in for auto-training:
     - new signature: `ensure_imputers_ready(allow_auto_train=False)`.
     - default behavior now raises a descriptive `FileNotFoundError` when artifacts
       are missing/invalid.
     - auto-train remains available with `allow_auto_train=True`.

3. **Net-change document old-file reference clarified**
   - File: `docs/main_to_current_net_changes.md`
   - Replaced the stale hyperlink to removed `diabetesguard.py` with text that
     explicitly states the file existed on `main` and was removed on current branch.

4. **Historical fix log supersession note added**
   - File: `docs/fix_log_2026-04-10.md`
   - Added a top-note clarifying that it is a historical log and that later
     2026-04-11 logs contain current default-workflow updates.

5. **Justification header scope updated for modular codebase**
   - File: `docs/justification.md`
   - Updated opening scope text to reference `src/diabetesguard/` and added a
     scope note that current runtime values are sourced from code and exported
     runtime metadata.

6. **JSON comparison tool made less order-sensitive for named object lists**
   - File: `tools/compare_results_json.py`
   - Added list normalization for list-of-dict structures when all elements share
     one identifier key (`id`, `name`, `label`, or `case_id`) before recursive
     comparison.

## Intent

These changes reduce reporting ambiguity and accidental workflow side effects
while preserving the existing model architecture and report-level narrative.
