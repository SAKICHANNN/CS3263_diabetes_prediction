# Real-Case Demo Alignment (2026-04-11)

## Scope

This patch replaces the old hand-written walkthrough demo with a real-case-first demo policy.

## What Changed

- File: `src/diabetesguard/pipeline.py`
- Added real-case demo selection helpers that:
  - scan `PIMA_HOLDOUT_CASES` and choose representative real holdout cases for `DoNothing`, `MonitorHome`, `SeeGP`, and `SeeDoctor`
  - scan `PRIMARY_EVAL_CASES` and choose a representative real observed-only fallback case
  - keep only the abstention branch as an explicitly illustrative case because the evaluated datasets do not naturally provide a directly sampled missing-evidence row for that path

- The pipeline now prints and exports demo provenance:
  - `source_type`
  - `source_dataset`
  - `source_role`
  - `source_case_id`
  - `true_label`

## Current Demo Composition

On the current run:

- `DoNothing`, `MonitorHome`, `SeeGP`, `SeeDoctor`: real `PimaHoldout` cases
- observed-only fallback `MonitorHome`: real `Mustafa` external-validation case
- abstention: illustrative missing-evidence walkthrough case

## Why This Helps

- The demo is now aligned with the actual evidence base used for evaluation.
- The walkthrough no longer depends mainly on hand-written synthetic personas.
- The one remaining illustrative branch is now explicitly labeled as illustrative rather than quietly mixed with real evaluation cases.
