# Evaluation Protocol Fix

**Date:** 2026-04-09  
**Scope:** `src/diabetesguard/evaluation.py`, `src/diabetesguard/pipeline.py`

## Problem Summary

The previous reporting pipeline used a 120-case sample from the Pima dataset as its main
performance evaluation set, even though multiple BN parameters had already been calibrated from
Pima-derived statistics.

That made the reported headline metrics optimistic for two reasons:

- the primary evaluation source was not independent from the calibration source
- the exported results did not clearly distinguish internal sanity checks from genuine external
  validation

In practice, the system was reporting its main score on data too close to the source used to tune
important model assumptions.

## Root Cause

The old `evaluation.py` loaded a sampled Pima subset into the global evaluation set and exposed it
as the main benchmark used by `run_full_pipeline()`.

That design conflated three different roles:

- development/demo cases
- internal holdout checks
- primary validation metrics

Because those roles were not separated, the pipeline defaulted to the most convenient dataset
rather than the most defensible one.

## Fix Implemented

The evaluation protocol is now split into explicit tiers.

### 1. Primary validation now prefers an external dataset

If the Mustafa dataset is available, the main reported metrics now come from Mustafa-based cases.

These cases use:

- `BMI`
- `Age`
- hypertension-derived blood-pressure proxy

and leave:

- `Glucose = None`
- `FamilyHx = None`

This makes the primary score an external validation result instead of a same-source Pima result.

### 2. Pima is retained only as an internal holdout sanity check

Pima cases are still loaded, but they are now labelled and reported as:

- `evaluation_role = internal_holdout`
- `independent = False`

This keeps the information available for debugging and regression checks without overstating it as
an independent generalisation estimate.

### 3. Demo fallback cases are separated from scored validation sets

The old hard-coded small case list is now isolated as fallback/demo data instead of being used as
the default main benchmark.

### 4. Duplicate Mustafa reporting is avoided

If Mustafa is already serving as the primary validation set, the separate OOD section is skipped
with an explicit note instead of reporting the same dataset twice under two different headings.

## Why This Fix Is Appropriate

The main evaluation metric should come from the strongest available validation source, not from a
dataset already entangled with model calibration decisions.

The updated protocol reflects a more defensible hierarchy:

- external validation first
- internal holdout second
- demo/fallback cases only when needed

This does not magically remove every modeling limitation, but it stops the system from presenting
non-independent evidence as its headline performance result.

## Verification

After the patch:

1. `PRIMARY_EVAL_INFO` now resolves to Mustafa with `independent = True`.
2. `PIMA_HOLDOUT_INFO` is preserved separately with `independent = False`.
3. `run_full_pipeline(verbose=False)` completes successfully with both:
   - `metrics["evaluation_info"]` for the primary validation set
   - `internal_holdout_metrics["evaluation_info"]` for the Pima sanity-check set
4. When Mustafa is the primary dataset, `ood_mustafa` is skipped with a reason instead of being
   double-counted.

## Important Follow-up Note

This change fixes the reporting protocol, not the underlying feature mismatch.

The primary external evaluation still operates without observed glucose and family-history inputs,
because those fields are unavailable in Mustafa. That means the external score is more defensible
from a leakage perspective, but it also reflects a harder and partially observed deployment
setting.
