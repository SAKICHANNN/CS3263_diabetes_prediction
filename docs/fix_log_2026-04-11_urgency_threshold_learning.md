# Urgency Threshold Learning Experiment (2026-04-11)

## Scope

This experimental-branch patch replaces hardcoded-only urgency threshold usage with a
split-aware learning procedure while preserving a safe rollback path:

- the work lives on branch `experiment-learned-urgency-thresholds`
- the old default thresholds remain in code as an explicit fallback
- learned thresholds are adopted only if they pass a calibration stability guardrail

## What Changed

### 1. Coordinator now supports configurable urgency thresholds

- File: `src/diabetesguard/coordinator.py`
- Added:
  - threshold validation
  - dynamic tier boundaries and tier centres
  - threshold-aware `risk_tier`, `tier_interval`, and `within_tier_position`
- `coordinator_agent()` now accepts `thresholds` and exports the active thresholds used for the decision.

### 2. Added urgency-threshold calibration routine

- File: `src/diabetesguard/coordinator.py`
- New function: `calibrate_urgency_thresholds(score_label_pairs, fn_cost=1.0, fp_cost=1.0)`
- Candidate thresholds are searched under monotonicity and minimum-gap constraints.
- Selection rule:
  1. maximise accuracy
  2. maximise balanced accuracy
  3. minimise sensitivity-specificity gap
  4. minimise weighted escalation error cost
  5. maximise average selected decision utility

This turns the threshold question into a reproducible policy-selection problem instead of a purely hand-written choice.

### 3. Added disjoint calibration/report split for urgency thresholds

- File: `src/diabetesguard/pipeline.py`
- Added deterministic stratified splitting of `PIMA_HOLDOUT_CASES` into:
  - calibration split
  - untouched report split

Thresholds are learned only on the calibration split and evaluated separately on the report split.

### 4. Added conservative adoption guardrail

- File: `src/diabetesguard/pipeline.py`
- Learned thresholds are adopted only if they:
  - improve calibration accuracy by at least `0.03`
  - do not reduce calibration specificity by more than `0.05`

If not, the runtime falls back to the default thresholds.

## Current Experimental Result

On the current run of this branch:

- default thresholds: `[0.20, 0.40, 0.65]`
- best learned calibration candidate found: `[0.10, 0.20, 0.40]`
- adoption result: **not adopted**

Reason:

- the learned candidate was more aggressive on the calibration split
- but it did not clear the calibration guardrail strongly enough to replace the default thresholds safely
- on the untouched report split it was materially worse than the default:
  - default report accuracy/specificity: `0.75 / 0.8667`
  - candidate report accuracy/specificity: `0.65 / 0.4333`

So the pipeline currently exports:

- the learned candidate and its metrics
- the adoption decision
- the active runtime thresholds, which remain the default fallback on this run

## Why This Still Helps

Even when the learned candidate is not adopted, this experiment improves justification:

- the fixed thresholds are no longer defended only by narrative
- the repository now shows that alternative thresholds were searched, compared, and rejected under an explicit stability rule
- rollback is trivial because the default policy remains intact and the work is isolated on a dedicated experimental branch
