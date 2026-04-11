# Main To Current Net Changes

This document records the **net surviving changes** from branch `main` to the current `experiment-fairness-improvement` state.

Scope rules:

- Included: changes that are still present in the current codebase, outputs layout, or documentation.
- Excluded: experiments that were later reverted, temporary fairness rules that were replaced, and intermediate implementations that do not survive in the final state.

## 1. Repository Structure

The project is no longer a single-file script. The old top-level entry script `diabetesguard.py` on `main` (removed on the current branch) has been replaced by a package layout under [src/diabetesguard](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/src/diabetesguard).

Surviving structure changes:

- Added [src/diabetesguard/bn.py](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/src/diabetesguard/bn.py)
- Added [src/diabetesguard/coordinator.py](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/src/diabetesguard/coordinator.py)
- Added [src/diabetesguard/mdp.py](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/src/diabetesguard/mdp.py)
- Added [src/diabetesguard/evaluation.py](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/src/diabetesguard/evaluation.py)
- Added [src/diabetesguard/pipeline.py](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/src/diabetesguard/pipeline.py)
- Added [src/diabetesguard/features.py](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/src/diabetesguard/features.py)
- Added [src/diabetesguard/datasets.py](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/src/diabetesguard/datasets.py)
- Added [src/diabetesguard/paths.py](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/src/diabetesguard/paths.py)
- Added [src/diabetesguard/imputation.py](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/src/diabetesguard/imputation.py)
- Added [src/diabetesguard/__main__.py](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/src/diabetesguard/__main__.py)
- Added [tools/compare_results_json.py](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/tools/compare_results_json.py)
- Added [requirements.txt](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/requirements.txt)
- Added [.gitignore](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/.gitignore)

Net effect:

- The codebase is now modular and inspectable by component rather than monolithic.

## 2. Diagnostic Architecture

The final runtime architecture is no longer a single uniform BN call path.

Surviving behavior:

- [bn.py](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/src/diabetesguard/bn.py) now supports:
  - `full_bn`: primary complete-evidence diagnostic path
  - `observed_only_bn`: fallback path for partial-observation deployment settings
  - `auto`: safety-aware routing between the two
- `auto` now abstains with `insufficient_evidence` when neither the complete-evidence path nor the fallback path can be justified.
- Partial extra evidence is no longer wasted:
  - if `BMI/Age/BP` are observed and at least one of `Glucose` or `FamilyHx` is also present, the system uses the primary BN path rather than discarding the extra signal.

Net effect:

- The final architecture is `BN-primary + observed-only fallback + abstention`, not pure BN and not imputation-first.

## 3. Model Fitting

The current implementation is data-fitted rather than hand-tuned.

Surviving behavior in [bn.py](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/src/diabetesguard/bn.py):

- `full_bn` uses fitted CPT-style risk parameters derived from Pima train/validation splits.
- `observed_only_bn` uses a fitted observed-feature scorer based on `BMI`, `Age`, and `BloodPressure`.
- Validation-selected thresholds are stored separately for each runtime variant.

Net effect:

- The current model behavior is learned and split-aware rather than fixed by hardcoded heuristic coefficients.

## 4. Evaluation Protocol

The final evaluation protocol is much stricter than `main`.

Surviving behavior in [evaluation.py](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/src/diabetesguard/evaluation.py) and [pipeline.py](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/src/diabetesguard/pipeline.py):

- Train / validation / holdout separation is explicit.
- External Mustafa validation is separated from internal Pima holdout reporting.
- A fixed [internal_complete_evidence_metrics](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/src/diabetesguard/pipeline.py) reference is exported so complete-evidence BN performance is not confused with fallback-path performance.
- Coverage-aware reporting is exported alongside scoreable-subset metrics.
- Metric interpretation notes now explicitly flag balanced case-control sample caveats.
- Mixed-route evaluation blocks include threshold interpretation notes instead of pretending a single threshold was used.

Net effect:

- Evaluation now separates complete-evidence reference performance, requested runtime-path performance, and external partial-observation validation.

## 5. Fairness Pipeline

The current fairness pipeline is no longer based on label-leaky or imputation-first shortcuts.

Surviving behavior:

- The main fairness path is `observed_only_equalized_fnr`.
- Fairness is audited on the observed-only deployment pathway because BRFSS lacks `Glucose` and `FamilyHx`.
- The audited default groups are the three BRFSS-derived age slices `Young_Mixed`, `Middle_Mixed`, and `Senior_Mixed`.
- The fairness protocol uses:
  - development splits
  - selection audit
  - untouched final audit
  - repeated seed aggregation
  - coverage guardrail
- The current top-level fairness headline is:
  - primary course-facing criterion: `FNR disparity <= 0.15`
  - plus minimum subgroup observed-feature coverage
- A stricter supplementary robustness audit is still reported:
  - parity-ratio stress testing
  - FPR reporting
  - bootstrap uncertainty
  - permutation testing

Net effect:

- The final fairness story is two-layered:
  - course-facing primary fairness pass
  - stricter supplementary robustness audit reported separately

## 6. Imputation

Imputation still exists, but it is no longer the main reportable path.

Surviving behavior in [imputation.py](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/src/diabetesguard/imputation.py):

- Imputers are trained with split-aware calibration and holdout reporting.
- Artifacts are versioned and calibration-aware.
- OOD and shift diagnostics are exported.
- `FamilyHx` handling is explicitly proxy-based.

But the surviving role is limited:

- imputation-based fairness modes are now sensitivity analysis only
- the main external validation path does not depend on imputation
- the main fairness claim does not depend on imputation

Net effect:

- Imputation is retained for robustness/sensitivity evidence, not as the primary deployment or fairness mechanism.

## 7. Decision and Planning Layers

The downstream decision-support stack survives in the final design.

Surviving behavior:

- [coordinator.py](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/src/diabetesguard/coordinator.py) maps `p_yes` into triage actions and urgency.
- Urgency thresholds are now selected from a conservative neighbourhood around the default thresholds using repeated stratified out-of-sample comparison on the Pima holdout. The current selected thresholds are `[0.20, 0.40, 0.55]`, adopted because they preserve the default binary escalation metrics while improving average selected expected utility.
- [mdp.py](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/src/diabetesguard/mdp.py) is used only for `MonitorHome` representative follow-up trajectory generation.
- The `MonitorHome` follow-up policy is now re-solved per case using upstream continuous risk position, route confidence, and user constraints rather than treating every same-tier case as identical.
- Abstention now bypasses downstream diagnosis/triage misuse and becomes `RequestMoreEvidence` at the pipeline level.
- The top-level walkthrough demo is now anchored to real evaluation cases for the main `DoNothing / MonitorHome / SeeGP / SeeDoctor` and observed-only fallback branches, with only the abstention example kept as an explicitly illustrative missing-evidence case.

Net effect:

- The final project remains a full decision-support pipeline rather than a bare classifier, but the MDP output is now explicitly framed as a representative rollout instead of a guaranteed individualized care plan.

## 8. Output and Documentation Layout

The repository now distinguishes current canonical artifacts from historical material.

Surviving layout changes:

- [outputs/results.json](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/outputs/results.json) is the main current output.
- Historical result snapshots were moved to [outputs/archive](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/outputs/archive).
- Intermediate reports and fix notes were moved to [docs/archive](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/docs/archive).
- [README.md](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/README.md) now points readers to canonical current-state artifacts first.

Net effect:

- New readers are less likely to confuse old experiments with the current project state.

## 9. Current Canonical State

If someone wants the current final state rather than the historical journey, the canonical files are:

- [README.md](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/README.md)
- [docs/justification.md](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/docs/justification.md)
- [docs/report_preparation/claim_scope.md](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/docs/report_preparation/claim_scope.md)
- [docs/report_preparation/limitations_and_safe_wording.md](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/docs/report_preparation/limitations_and_safe_wording.md)
- [docs/report_preparation/defense_qna.md](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/docs/report_preparation/defense_qna.md)
- [docs/fix_log_2026-04-11_final_submission_alignment.md](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/docs/fix_log_2026-04-11_final_submission_alignment.md)
- [docs/fix_log_2026-04-11_layer_alignment_and_standard_semantics.md](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/docs/fix_log_2026-04-11_layer_alignment_and_standard_semantics.md)
- [docs/system_evolution_log_2026-04-10.md](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/docs/system_evolution_log_2026-04-10.md)
- [docs/fix_log_2026-04-10.md](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/docs/fix_log_2026-04-10.md)
- [outputs/results.json](/c:/Users/hhvrf/Documents/3263project/CS3263_diabetes_prediction/outputs/results.json)

## 10. Commit Boundary

This net-change document was prepared against:

- base branch: `main`
- current branch: `experiment-fairness-improvement`

Useful git commands for verification:

```powershell
git diff --name-status main...HEAD
git log --oneline --no-merges main..HEAD
```
