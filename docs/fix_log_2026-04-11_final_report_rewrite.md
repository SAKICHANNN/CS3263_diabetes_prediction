# Fix Log - 2026-04-11 - Final Report Rewrite

## Scope

This log records the full-report rewrite performed after the report-preparation scaffold was already in place. The goal of this pass was to replace the historical `main`-branch report narrative with a complete current-state report that is aligned to the code, exported metrics, and final submission claim boundaries.

## Added

- `docs/report_preparation/final_report_complete.md`
  - full end-to-end report body
  - current architecture and split-aware evaluation story
  - updated results, fairness, urgency-threshold, and demo sections
  - explicit limitations section aligned to the final branch
- `docs/report_preparation/citation_bank.md`
  - method-origin citations
  - dataset citations
  - clinical-threshold citations
  - defense notes on how to cite the project's own methods safely

## Updated

- `docs/report_preparation/report_outline.md`
  - marked as superseded by the new full report file
- `docs/report_preparation/old_report_rewrite_map.md`
  - linked forward to the completed rewrite output

## Reporting Corrections Applied

- Removed the old structure-learning / hand-built-BN narrative and replaced it with the current fitted CPT-style primary model description.
- Replaced the old imputation-first fairness framing with the current observed-only primary audit framing.
- Replaced outdated threshold and evaluation claims with current exported results from `outputs/results.json`.
- Preserved the agreed limitation wording:
  - not end-to-end jointly optimized
  - fairness audited on a scoped setting, not the full downstream stack
  - MDP is a representative trajectory, not a personalized care plan
  - external validation mainly reflects the partial-observation path
  - urgency labels are explanatory, not action classes

## Citation Work

- Added original/foundational citations for:
  - Bayesian probabilistic reasoning
  - influence diagrams
  - MDP / dynamic programming
  - reject-option abstention
  - equality-of-opportunity fairness
  - cross-validation selection bias
  - multiple imputation
  - fairness permutation tests
- Added official or canonical data / domain citations for:
  - ADA diabetes diagnostic thresholds
  - USPSTF screening-age guidance
  - CDC BMI categories
  - ACC/AHA blood-pressure categories
  - IDF diabetes burden
  - Pima, BRFSS, and Mustafa dataset provenance

## Notes

- This rewrite is a complete report body, not just a draft outline.
- It is still a markdown working version; final PDF condensation and page-budget editing may still be needed before submission.
- `flow_old_vs_current.md` was already present in the working tree and was not modified by this pass.
