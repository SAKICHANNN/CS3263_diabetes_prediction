# Fix Log - 2026-04-11 - Remove Retired Imputation From Current Pipeline

This round removes the retired imputation path from the current executable pipeline and from
current-state documentation, while intentionally preserving historical references in older logs
and archive notes.

## Scope

- Removed imputation-specific CLI entrypoints from the current runtime surface.
- Removed imputation-based fairness branches from the current evaluation path.
- Removed retired imputation artifacts and path constants from the live codebase.
- Updated current-state documents so the latest report/deployment description no longer depends on imputation wording.
- Preserved historical logs, archive notes, and older evolution records so the project history remains auditable.

## Code Changes

Files updated:

- `src/diabetesguard/__main__.py`
- `src/diabetesguard/pipeline.py`
- `src/diabetesguard/evaluation.py`
- `src/diabetesguard/paths.py`
- `src/diabetesguard/imputation.py` (deleted)

What changed:

- Removed `--train-imputers`, `--include-sensitivity-modes`, `--mi-draws`, `--mi-seed`, and temperature override flags from the CLI.
- Removed `conditional_soft_impute` and `conditional_multiple_impute` from the fairness-mode surface.
- Removed imputer loading, guardrail loading, soft-imputation scoring, and MI pooling from `fairness_analysis(...)`.
- Removed output-path constants used only by the retired imputation subsystem.

Current fairness/runtime position after this round:

- reportable fairness modes exposed at the CLI are now `observed_only` and `observed_only_equalized_fnr`
- the main reportable path remains `observed_only_equalized_fnr`
- `marginalise` remains only as an internal comparison mode, not as a current reportable runtime surface
- no current execution path requires imputation artifacts

## Current-State Documentation Changes

Files updated:

- `README.md`
- `docs/justification.md`
- `docs/report_language_pack_soft_primary.md`
- `docs/report_preparation/flow_old_vs_current.md`

What changed:

- Removed current-state wording that described imputation as an available sensitivity path in the live system.
- Kept the main wording focused on the observed-only fairness audit and scoped robustness language.
- Preserved history-oriented documents that explain how imputation appeared in earlier versions of the project.

## Rationale

The final submission no longer uses imputation in the current executable path or in the latest
reportable claim. Removing the retired subsystem from the live code and current-state wording
makes the repository align better with the actual defended pipeline:

- split-aware diagnostic routing
- observed-only scoped fairness audit
- conservative urgency-threshold policy
- representative follow-up MDP rollout

## History Preservation

This round does **not** rewrite history.

- Older fix logs that documented imputation development remain intact.
- Archive notes remain intact.
- Historical branch-era explanations remain intact where they are part of the project record.
