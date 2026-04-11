# Urgency Threshold Learning Experiment (2026-04-11)

## Scope

This experimental-branch patch replaces hardcoded-only urgency threshold usage with a
conservative baseline-aware learning procedure while preserving a safe rollback path:

- the work lives on branch `experiment-learned-urgency-thresholds`
- the old default thresholds remain in code as an explicit fallback
- learned thresholds are adopted only if they beat the default under repeated out-of-sample comparison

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
- New function: `calibrate_urgency_thresholds(score_label_pairs, baseline_thresholds=..., fn_cost=1.0, fp_cost=1.0)`
- Candidate thresholds are searched in a conservative neighbourhood around the default thresholds rather than across the whole probability range.
- Selection rule:
  1. require repeated-CV mean accuracy, balanced accuracy, and specificity to be at least as good as the default
  2. among those feasible candidates, maximise repeated-CV mean average selected decision utility
  3. break ties by staying closer to the default thresholds

This turns the threshold question into a reproducible policy-selection problem instead of a purely hand-written choice, while avoiding the earlier failure mode where a single split could prefer an over-aggressive candidate.

### 3. Replaced the single-split guardrail with repeated out-of-sample comparison

- File: `src/diabetesguard/pipeline.py`
- The pipeline now exports:
  - repeated-CV comparison between the default and the selected candidate
  - the conservative candidate space explored
  - full-holdout summaries for the default and selected thresholds

This keeps the selection baseline-aware and makes it clear why the chosen thresholds were adopted.

## Current Experimental Result

On the current run of this branch:

- default thresholds: `[0.20, 0.40, 0.65]`
- selected learned thresholds: `[0.20, 0.40, 0.55]`
- adoption result: **adopted**

Reason:

- repeated-CV mean binary escalation metrics were preserved:
  - default accuracy / balanced accuracy / specificity: `0.725 / 0.725 / 0.8167`
  - selected accuracy / balanced accuracy / specificity: `0.725 / 0.725 / 0.8167`
- repeated-CV mean selected expected utility improved:
  - default avg selected EU: `80.2763`
  - selected avg selected EU: `80.8338`
- full-holdout summary tells the same story:
  - default avg selected EU: `80.2763`
  - selected avg selected EU: `80.8338`

So the pipeline currently exports:

- the selected learned thresholds and their metrics
- the adoption decision
- the active runtime thresholds, which are now `[0.20, 0.40, 0.55]` on this run

## Why This Still Helps

This experiment improves justification in a stronger way than the earlier failed split-only version:

- the fixed thresholds are no longer defended only by narrative
- the repository now shows a conservative search space, an explicit baseline-aware selection rule, and the concrete metrics that justified the adopted thresholds
- rollback is still trivial because the work is isolated on a dedicated experimental branch
