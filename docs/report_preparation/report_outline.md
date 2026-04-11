# Report Outline

Superseded in full by `docs/report_preparation/final_report_complete.md`. This outline is retained as a compact structural checklist.

## 1. Problem Framing

- Goal: build a diabetes decision-support prototype that can score complete-evidence cases, handle partial-observation fallback settings, abstain when evidence is insufficient, and report a scoped fairness audit.
- The project is a decision-support prototype, not a clinical deployment system.

## 2. Final Architecture

- Diagnostic layer: `full_bn` primary path plus `observed_only_bn` fallback path.
- Decision layer: continuous expected-utility coordinator.
- Follow-up layer: case-conditioned MDP representative trajectory for `MonitorHome` cases only.
- Responsible-AI layer: observed-only fairness audit on scoped BRFSS age groups.

## 3. Data And Evaluation Protocol

- Pima:
  - train/validation for fitting and diagnostic threshold selection
  - internal holdout for reference reporting and urgency-threshold selection
- Mustafa:
  - external partial-observation validation
- BRFSS:
  - fairness auditing only

## 4. Main Results To Report

- primary external validation on Mustafa for the observed-only deployment pathway
- internal complete-evidence reference on Pima holdout
- top-level urgency thresholds selected as `[0.20, 0.40, 0.55]`
- canonical fairness field: `primary_fairness_pass`
- real-case-first walkthrough demo with explicit provenance

## 5. What To Emphasize

- split-aware methodology
- explicit abstention instead of forced diagnosis
- observed-only fairness audit rather than imputation-first fairness claim
- representative follow-up trajectory wording rather than care-plan overclaim

## 6. Required Caveats

- the system is not end-to-end jointly optimized
- fairness is audited on a scoped setup, not guaranteed for the whole downstream pipeline
- the MDP output is an illustrative policy rollout
- external validation mainly reflects the partial-observation path
- urgency labels are explanatory bins and are not identical to actions

## 7. Canonical Artifacts To Cite

- `outputs/results.json`
- `docs/justification.md`
- `docs/report_language_pack_soft_primary.md`
- `docs/report_preparation/claim_scope.md`
- `docs/report_preparation/limitations_and_safe_wording.md`
- `docs/report_preparation/old_report_rewrite_map.md`
