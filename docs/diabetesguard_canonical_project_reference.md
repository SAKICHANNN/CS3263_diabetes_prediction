# DiabetesGuard Canonical Project Reference

This document is the single source of truth for the current DiabetesGuard project. It is the reference that future reports, presentations, scripts, and defense notes should inherit from. It is not a polished report chapter. Its job is to define the project accurately, completely, and consistently.

This reference is aligned to:

- `src/diabetesguard/__main__.py`
- `src/diabetesguard/pipeline.py`
- `src/diabetesguard/bn.py`
- `src/diabetesguard/coordinator.py`
- `src/diabetesguard/mdp.py`
- `src/diabetesguard/datasets.py`
- `src/diabetesguard/evaluation.py`
- `src/diabetesguard/features.py`
- `src/diabetesguard/paths.py`
- `outputs/results.json`

## 1. Project Identity

DiabetesGuard is a split-aware, multi-stage diabetes decision-support prototype. It is not a single classifier and it is not an end-to-end jointly learned policy. The current system has four layers:

1. A diagnostic layer that estimates diabetes risk from the evidence actually observed.
2. A coordinator layer that converts that risk into an immediate action using expected utility.
3. A follow-up planning layer that is only used for a narrow downstream branch and outputs a representative MDP trajectory.
4. An evaluation and Responsible-AI layer that audits diagnostic performance, threshold behavior, fairness, and walkthrough cases separately from the runtime decision logic.

The safest one-paragraph description is:

> DiabetesGuard is a split-aware multi-stage decision-support prototype. It estimates diabetes risk with a complete-evidence primary model when richer evidence is available, falls back to an observed-only scorer when only deployment-style variables are present, and abstains when neither route is justified. A continuous expected-utility coordinator maps risk into one of four immediate actions, and only `MonitorHome` cases trigger a case-conditioned MDP that produces a representative follow-up trajectory. Performance is reported separately for the external observed-only route, the internal complete-evidence reference, and a scoped observed-only fairness audit.

## 2. What The Project Is And Is Not

### 2.1 What It Is

- A multi-stage decision-support pipeline.
- A system with a complete-evidence primary path and an observed-only fallback path.
- A system that explicitly abstains under insufficient evidence.
- A coordinator that uses continuous expected utility rather than pure hard-threshold action snapping.
- A project whose MDP output is a representative follow-up trajectory for `MonitorHome` cases only.
- A project with a scoped fairness audit on the observed-only deployment pathway.

### 2.2 What It Is Not

- Not a free-form structure-learned Bayesian network.
- Not a project that uses imputation as part of the current canonical runtime.
- Not an end-to-end jointly optimized policy learner.
- Not a clinically validated personalized treatment planner.
- Not a universal fairness guarantee across all groups, populations, or downstream action layers.

These non-claims are part of the current correct project definition and should remain stable in downstream writing.

## 3. Code Map

The core code is organized as follows:

- `src/diabetesguard/__main__.py`
  - command-line entrypoint
- `src/diabetesguard/pipeline.py`
  - top-level orchestration and export assembly
- `src/diabetesguard/bn.py`
  - diagnostic model fitting, routing, inference, thresholds, local explanations
- `src/diabetesguard/coordinator.py`
  - expected-utility action selection and urgency-threshold calibration
- `src/diabetesguard/mdp.py`
  - state space, transition/reward construction, value iteration, representative trajectory extraction
- `src/diabetesguard/datasets.py`
  - dataset loading, cleaning, split logic, case construction
- `src/diabetesguard/evaluation.py`
  - primary evaluation selection, ablations, fairness analysis, reporting helpers
- `src/diabetesguard/features.py`
  - bucket definitions, proxies, representative values
- `src/diabetesguard/paths.py`
  - canonical file locations

## 4. Canonical Runtime Entry Point

The formal runtime command is:

```bash
python -m src.diabetesguard
```

The entrypoint exposes two top-level controls:

- `--risk-model`
  - `auto`
  - `full_bn`
  - `observed_only_bn`
- `--fairness-mode`
  - `observed_only`
  - `observed_only_equalized_fnr`

Defaults:

- `risk_model = auto`
- `fairness_mode = observed_only_equalized_fnr`

The program parses arguments, calls `run_full_pipeline(...)`, and writes the returned export object to `outputs/results.json`.

## 5. Datasets And Their Roles

The project uses three datasets and keeps their roles separate.

### 5.1 Pima

Path:

- `data/raw/diabetes.csv`

Role:

- train the complete-evidence diagnostic path
- train the observed-only fallback path
- select validation thresholds for both paths
- build the internal holdout reference
- select urgency thresholds for the coordinator

### 5.2 BRFSS

Path:

- `data/raw/diabetes_012_health_indicators_BRFSS2015.csv`

Role:

- fairness analysis only
- deployment-style scoreability / missingness audit for the observed-only pathway

### 5.3 Mustafa

Path:

- `data/raw/diabetes_prediction_dataset.csv`

Role:

- external validation of the observed-only pathway
- preferred primary evaluation dataset when present

The project should not describe Mustafa as full-evidence external validation, because glucose and family-history inputs are not available there.

## 6. Feature Definitions

The bucket definitions in `features.py` are fixed:

- `Glucose`
  - `<100`
  - `100-125`
  - `126-155`
  - `>=156`
- `BMI`
  - `<25`
  - `25-29.9`
  - `30-34.9`
  - `>=35`
- `Age`
  - `<35`
  - `35-49`
  - `50-64`
  - `>=65`
- `BP` (diastolic)
  - `<80`
  - `80-89`
  - `>=90`

Family history in Pima is not directly observed. The project uses a proxy:

- `DPF >= 0.5` -> `FamilyHx = 1`
- otherwise -> `FamilyHx = 0`

Observed-only blood-pressure proxy:

- `HighBP = 0` -> `68.0`
- `HighBP = 1` -> `85.0`

Representative continuous values also exist for internal explanation logic:

- Glucose: `[90.0, 112.5, 140.0, 170.0]`
- BMI: `[22.0, 27.5, 32.0, 38.0]`
- Age: `[30.0, 42.0, 57.0, 72.0]`
- BP: `[70.0, 85.0, 95.0]`

## 7. Pima Cleaning And Split Protocol

The Pima loader requires:

- `Glucose`
- `BMI`
- `BloodPressure`
- `Age`
- `DiabetesPedigreeFunction`
- `Outcome`

Rows are removed if any of the following are non-positive:

- `Glucose`
- `BMI`
- `BloodPressure`
- `Age`

The cleaned frame is enriched with:

- `label`
- `FamilyHxProxy`
- `GlucoseBucket`
- `BMIBucket`
- `AgeBucket`
- `BPBucket`
- `BPHigh`

The split seed is:

- `PIMA_SPLIT_SEED = 2025`

The split is class-balanced:

- holdout: `60` positive + `60` negative
- validation: `60` positive + `60` negative
- train: remaining rows

This means thresholded metrics are balanced-audit metrics, not prevalence estimates.

## 8. Unified Case Format

Many downstream functions use a shared tuple:

```text
(case_id, glucose, bmi, age, bp, family_hx, label)
```

Observed-only cases use the same structure but set unavailable richer fields to `None`.

## 9. Diagnostic Layer Overview

The diagnostic layer is implemented through `BayesianNetwork` in `bn.py`. It supports three runtime variants:

- `full_bn`
- `observed_only_bn`
- `auto`

The correct conceptual framing is:

- `full_bn` = complete-evidence primary path
- `observed_only_bn` = strictly observed-only fallback path
- `auto` = default routing and abstention policy

## 10. Primary Diagnostic Path: `full_bn`

`full_bn` is not a general structure-learning BN. The correct description is:

> a fitted discrete CPT-style diagnostic model with BN-style exact marginalization over missing discrete states

It uses the discrete parent variables:

- `Glucose`
- `BMI`
- `Age`
- `BP`
- `FamilyHx`

It:

1. one-hot encodes these five parent variables
2. fits logistic regression for `P(T2DM = 1 | parents)`
3. searches `FULL_C_GRID = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]`
4. chooses the regularization strength by validation AUC, then Brier, then closeness to `C = 1.0`
5. materializes a full conditional table of shape `4 x 4 x 4 x 3 x 2`

It also estimates:

- `P(Glucose)`
- `P(BMI)`
- `P(Age)`
- `P(FamilyHx)`
- `P(BP | BMI)`

At inference time it enumerates hidden discrete states, weights assignments with the learned priors and `P(BP | BMI)`, and normalizes the result to obtain the posterior.

## 11. Observed-Only Fallback Path: `observed_only_bn`

`observed_only_bn` is a continuous logistic fallback scorer, not a second discrete BN.

Inputs:

- `BMI`
- `Age`
- `BloodPressure`

It:

1. standardizes the observed-only continuous features
2. fits logistic regression
3. searches the regularization grid
4. chooses the model by validation AUC, then Brier, then closeness to `C = 1.0`

If one observed-only feature is missing inside this path, the implementation fills it with the training mean before scaling and scoring. This should not be described as a global imputation subsystem.

## 12. Validation Thresholds For The Risk Models

Both diagnostic paths choose operating thresholds on the Pima validation split.

The search includes:

- a baseline threshold of `0.40`
- each score itself
- a small epsilon-adjusted version of each score

The selector optimizes:

1. balanced accuracy
2. sensitivity
3. closeness to the baseline threshold

Current canonical validation-selected thresholds from `outputs/results.json` are:

- `full_bn = 0.398327`
- `observed_only_bn = 0.202848`

## 13. Auto Routing And Abstention

`auto` is the default runtime policy.

Routing rules:

- if `Glucose`, `BMI`, `Age`, `BP`, and `FamilyHx` are all present
  - route to `full_bn`
  - route reason: `complete_evidence_primary_path`
- if `BMI`, `Age`, and `BP` are present and at least one of `Glucose` or `FamilyHx` is also present
  - still route to `full_bn`
  - route reason: `partial_evidence_primary_path_with_observed_only_support`
- if only `BMI`, `Age`, and `BP` are available and neither `Glucose` nor `FamilyHx` is available
  - route to `observed_only_bn`
  - route reason: `partial_observation_fallback_path`
- otherwise
  - abstain

Abstention means:

- no risk probability is returned
- `status = "insufficient_evidence"`
- the system recommends additional evidence collection

The project should therefore be described as explicitly abstaining under inadequate evidence rather than forcing unsupported predictions.

## 14. Diagnostic Outputs And Explanations

Important diagnostic output fields include:

- `p_yes`
- `p_no`
- `model_variant`
- `is_fallback_variant`
- `route_reason`
- `status`
- `confidence`
- `top_drivers`

`confidence` is a coarse completeness label rather than a formal calibrated uncertainty estimate.

`top_drivers` are generated by local counterfactual comparison:

1. replace one observed feature with a lower-risk baseline value
2. re-run inference
3. measure the change in risk
4. retain the largest positive impacts

This is a local explanation mechanism. It should not be described as SHAP or causal attribution.

## 15. Coordinator Layer

The coordinator converts the diagnostic probability into one of four actions:

- `DoNothing`
- `MonitorHome`
- `SeeGP`
- `SeeDoctor`

It also uses four urgency labels:

- `Low`
- `Moderate`
- `High`
- `Critical`

Default urgency thresholds are:

- `[0.20, 0.40, 0.65]`

The utility table over the four risk tiers is:

- `DoNothing`: `[80, 45, 10, -30]`
- `MonitorHome`: `[75, 78, 50, 20]`
- `SeeGP`: `[60, 75, 80, 70]`
- `SeeDoctor`: `[40, 60, 85, 95]`

The key point is that the coordinator uses continuous expected utility, not a pure hard tier snap.

## 16. Continuous Expected-Utility Decision Logic

The coordinator:

1. locates the probability inside a risk interval
2. linearly interpolates utilities inside that interval
3. compares all four actions
4. chooses the action with the highest expected utility

This is why future writing should say:

- "continuous expected-utility coordinator"

and should not say:

- "action is directly determined by urgency label"

The coordinator output includes:

- `optimal_decision`
- `urgency`
- `eu_scores`
- `eu_optimal`
- `risk_tier`
- `risk_interval`
- `within_tier_position`

## 17. User Constraints In The Coordinator

The coordinator also supports project-defined utility adjustments:

- `cost_sensitive`
  - penalizes `SeeDoctor`
- `time_constrained`
  - penalizes `SeeGP` and `SeeDoctor`
- `low_confidence`
  - boosts `SeeGP`

These modify expected utilities directly. They do not alter the diagnostic probability.

## 18. Urgency-Threshold Learning

The pipeline does not simply keep the historical coordinator thresholds without checking them.

It:

1. searches a conservative neighborhood around the default thresholds
2. evaluates escalation behavior where `{SeeGP, SeeDoctor}` are treated as escalation decisions
3. compares candidates with the default under repeated cross-validation
4. only adopts a new threshold set if safeguard metrics are preserved and average selected expected utility improves

The repeated-CV default configuration is:

- `cv_splits = 5`
- `cv_repeats = 20`
- `cv_seed = 20260411`

A candidate threshold set is only adopted if repeated-CV mean:

- accuracy is at least baseline
- balanced accuracy is at least baseline
- specificity is at least baseline
- average selected expected utility improves by at least `0.10`

Current canonical selected urgency thresholds are:

- `[0.20, 0.40, 0.55]`

## 19. MDP Layer

The MDP in `mdp.py` is intentionally scoped and should be described carefully.

State factors:

- risk tier: `4`
- tests done: `2`
- symptoms logged: `2`
- clinician seen: `2`

Total states:

- `32`

Actions:

- `DoGlucoseTest`
- `LogSymptoms`
- `LifestyleChange`
- `BookGP`
- `SeeDoctor`
- `DoNothing`

The MDP uses value iteration with:

- `gamma = 0.90`
- `epsilon = 1e-6`

## 20. Case-Conditioned MDP Context

The MDP is rebuilt with upstream case context such as:

- `p_yes`
- `within_tier_position`
- `low_confidence`
- `cost_sensitive`
- `time_constrained`
- `tests_already_done`
- `fallback_variant`

So the follow-up layer is case-conditioned, but it is still a project-designed planning model rather than a clinically validated personalized care policy.

## 21. Representative Trajectory Semantics

The exported MDP sequence is a representative trajectory, not a stochastic rollout and not a treatment guarantee.

After solving the policy, the extractor follows the chosen action and selects a single representative next state from the transition row by favoring:

1. high transition probability
2. clinically coherent progression
3. lower-risk movement when otherwise tied

The output should therefore be described as a deterministic most-likely representative rollout.

## 22. When The MDP Runs

No MDP trajectory is generated for:

- `DoNothing`
- `RequestMoreEvidence`
- `SeeGP`
- `SeeDoctor`

The MDP only runs when:

- `decision == MonitorHome`

That branch condition is central to the current design.

## 23. Top-Level Pipeline Order

The current `run_full_pipeline(...)` order is:

1. build and solve a context-free reference MDP
2. construct `BayesianNetwork`
3. evaluate diagnosis on the primary evaluation dataset
4. evaluate diagnosis on the internal Pima holdout
5. export a fixed complete-evidence internal reference block
6. calibrate urgency thresholds on the Pima holdout
7. run the ablation study
8. run fairness analysis
9. build walkthrough cases
10. run BN -> coordinator -> conditional MDP on each walkthrough case
11. if needed, add a separate Mustafa OOD block
12. assemble and return the export object

## 24. Primary Evaluation Dataset Selection

The project prefers Mustafa for the primary evaluation block when the file exists.

- Mustafa present -> use Mustafa
- Mustafa absent -> fall back to Pima holdout

In the current canonical run, Mustafa is present and is the primary evaluation dataset.

## 25. Mustafa External Evaluation Construction

The Mustafa loader:

1. removes rows where `gender == "Other"`
2. separates positive and negative pools
3. samples `60` positives and `60` negatives
4. constructs balanced observed-only external cases
5. sets unavailable richer fields such as glucose and family history to `None`
6. uses the hypertension-derived BP proxy

This is a balanced external partial-observation audit, which is why the strongest external result belongs to the observed-only path.

## 26. Diagnostic Evaluation Blocks

Three diagnostic result blocks matter most.

### 26.1 `metrics`

This is the primary evaluation block. In the current canonical run it corresponds to the Mustafa external observed-only evaluation.

### 26.2 `internal_holdout_metrics`

This is the internal Pima holdout evaluation for the requested runtime behavior. If `risk_model` is forced, this block follows that requested path.

### 26.3 `internal_complete_evidence_metrics`

This is a fixed complete-evidence reference block built with:

- `BayesianNetwork(risk_model="full_bn")`

It remains separate so the project always retains a clean internal complete-evidence reference.

## 27. Canonical Current Performance Numbers

The current canonical run in `outputs/results.json` reports:

### 27.1 External Observed-Only Mustafa Block

- Accuracy: `0.725`
- Sensitivity: `1.000`
- Specificity: `0.450`
- AUC: `0.8729`
- PR-AUC: `0.8774`
- Brier: `0.1604`

### 27.2 Internal Complete-Evidence Pima Reference

- Accuracy: `0.650`
- Sensitivity: `0.4333`
- Specificity: `0.8667`
- AUC: `0.7701`
- PR-AUC: `0.7258`
- Brier: `0.2332`

These are the anchor numbers that future presentation and report material should inherit unless a new canonical run is deliberately adopted.

## 28. Evaluation Alignment Semantics

Because the project exports multiple diagnostic blocks, it also exports `evaluation_alignment` metadata to make the intended reading explicit:

- `metrics`
  - external partial-observation reference
- `internal_holdout_metrics`
  - internal reference for the requested runtime path
- `internal_complete_evidence_metrics`
  - internal complete-evidence reference

This separation should be preserved in future materials so internal complete-evidence performance is not confused with external observed-only validation.

## 29. Ablation Study

The pipeline also exports an ablation study, including a simpler baseline such as Naive Bayes.

Its role is secondary. It exists to show that:

- ranking performance alone is not enough
- thresholded operating behavior matters
- the current split-aware architecture yields a more usable operating trade-off than a simpler baseline

The ablation should support the mainline, not replace it.

## 30. Walkthrough Case Construction

The project no longer relies on purely handwritten personas as the main demonstration mechanism.

It builds walkthrough cases from real evaluation rows:

- four Pima holdout representative cases
  - one each for `DoNothing`, `MonitorHome`, `SeeGP`, and `SeeDoctor`
- one Mustafa observed-only representative case
- one illustrative abstention case

Within each decision branch, the selected real case is the one whose `p_yes` is closest to that branch's median probability.

## 31. Canonical Walkthrough Cases

The current representative cases are:

- `PimaHoldout#031_N`
  - `p_yes = 0.0749`
  - `Low`
  - `DoNothing`
- `PimaHoldout#073_D`
  - `p_yes = 0.2035`
  - `Moderate`
  - `MonitorHome`
- `PimaHoldout#039_N`
  - `p_yes = 0.3354`
  - `Moderate`
  - `SeeGP`
- `PimaHoldout#057_D`
  - `p_yes = 0.6305`
  - `Critical`
  - `SeeDoctor`
- `Mustafa#115_N`
  - `p_yes = 0.2155`
  - `Moderate`
  - `MonitorHome`

The abstention case remains illustrative rather than sampled from the main evaluation datasets.

## 32. Fairness Layer Overview

Fairness is implemented in `evaluation.py` and is deliberately scoped.

The correct project-level statement is:

> fairness is audited on the observed-only deployment pathway rather than across the full multi-stage decision stack

The exposed fairness modes are:

- `observed_only`
- `observed_only_equalized_fnr`

There is also an internal comparison mode:

- `marginalise`

But `marginalise` is not a valid main reporting mode.

## 33. BRFSS Fairness Preprocessing

The fairness pipeline:

1. loads BRFSS
2. removes the intermediate class where `Diabetes_012 == 1`
3. defines the label as `Diabetes_012 == 2`
4. constructs age-based groups
5. audits whether observed-only required inputs are scoreable

The observed-only scoreability requirements are:

- `BMI`
- `Age`
- `HighBP`

The current audited groups are:

- `Young_Mixed`
- `Middle_Mixed`
- `Senior_Mixed`

## 34. Fairness Modes

### 34.1 `observed_only`

This mode:

- uses the observed-only scorer
- applies a single global threshold
- reports subgroup FNR/FPR behavior

It is valid for reporting.

### 34.2 `observed_only_equalized_fnr`

This is the current main fairness mode.

It:

- still uses the observed-only scorer
- fits subgroup-specific thresholds
- evaluates a seed-aggregated nested audit
- treats the mean FNR disparity target as the primary reportable criterion

It is valid for reporting.

### 34.3 `marginalise`

This mode forces `full_bn` under observed-only evidence via marginalization-style inference. It is kept for internal comparison but is not a valid main reporting mode.

## 35. Fairness Claim Logic

The fairness logic has two layers.

### 35.1 Primary Reportable Criterion

The primary criterion is:

- `fnr_disparity <= 0.15`

This appears in the exported fairness block through:

- `primary_fnr_assessment`
- `primary_fairness_pass`

### 35.2 Supplementary Stress Test

The project also exports a stricter supplementary stress test based on:

- FNR parity ratio
- FPR parity ratio
- coverage guardrails

This appears under:

- `additional_robustness_stress_test`

It is supplementary and should not be confused with the main headline fairness claim.

## 36. Coverage Guardrail

Fairness is not reported from disparity values alone. The project also checks subgroup scoreable coverage in the deployment-style BRFSS pool.

This is why the fairness story should be framed as a scoped audit with guardrails rather than as a universal fairness statement.

## 37. Canonical Current Fairness Results

The current fairness block reports:

- `primary_fairness_pass = true`
- primary `fnr_disparity = 0.132`
- overall balanced accuracy = `0.6642`
- `additional_robustness_stress_test.pass = false`

Current subgroup thresholds:

- `Young_Mixed = 0.190173`
- `Middle_Mixed = 0.402410`
- `Senior_Mixed = 0.571394`

The correct fairness summary is:

> the scoped primary observed-only FNR-gap audit passes, while a stricter supplementary parity-ratio stress test still fails

## 38. Export Structure

The export object contains the main fields future tooling will rely on:

- `model_variant`
- `architecture`
- `evaluation_alignment`
- `risk_model_registry`
- `threshold_table`
- `metrics`
- `internal_holdout_metrics`
- `internal_complete_evidence_metrics`
- `ablation`
- `fairness`
- `reporting_policy`
- `mdp_iterations`
- `gamma`
- `ood_mustafa`
- `mdp_reference_policy_note`
- `v_star`
- `policy`
- `demo_results`

`outputs/results.json` is therefore the canonical structured project artifact rather than a simple score dump.

## 39. Canonical Mainline Branch Tree

If the runtime is described as a branch tree, the accurate structure is:

### 39.1 CLI Level

- `risk_model`
  - `auto`
  - `full_bn`
  - `observed_only_bn`
- `fairness_mode`
  - `observed_only`
  - `observed_only_equalized_fnr`

### 39.2 Diagnostic Routing Level

- `auto`
  - complete evidence -> `full_bn`
  - partial richer evidence with observed-only support -> `full_bn`
  - strictly observed-only -> `observed_only_bn`
  - insufficient evidence -> abstain
- explicit `full_bn`
  - force primary path
- explicit `observed_only_bn`
  - force fallback path

### 39.3 Coordinator Level

- `DoNothing`
- `MonitorHome`
- `SeeGP`
- `SeeDoctor`

### 39.4 Follow-Up Level

- `DoNothing` -> no MDP
- `RequestMoreEvidence` -> no MDP
- `SeeGP` -> no MDP
- `SeeDoctor` -> no MDP
- `MonitorHome` -> case-conditioned MDP

### 39.5 Fairness Level

- BRFSS missing -> synthetic fallback schema
- BRFSS present
  - `observed_only`
  - `observed_only_equalized_fnr`
  - `marginalise` internal comparison

## 40. Canonical Wording Rules For Future Materials

Prefer:

- "split-aware diagnostic pipeline"
- "complete-evidence primary path"
- "observed-only fallback path"
- "explicit abstention under insufficient evidence"
- "continuous expected-utility coordinator"
- "representative MDP follow-up trajectory"
- "scoped observed-only fairness audit"

Avoid:

- "imputation module"
- "structure-learned clinical Bayesian network"
- "fully personalized treatment planning"
- "universal fairness"
- "external full-system validation under complete evidence"

These wording rules preserve alignment with the code and exported results.

## 41. Final Canonical Summary

The current project is best understood as a carefully scoped prototype whose main strengths are:

- evidence-aware diagnostic routing
- explicit abstention
- separation of diagnosis, decision, and follow-up
- conservative threshold selection
- real-case walkthroughs
- scoped fairness auditing on the deployment-style observed-only pathway

Its main boundaries are equally important:

- external validation mainly reflects the observed-only route
- the complete-evidence path remains an internal reference
- the MDP is illustrative rather than clinical
- fairness is scoped rather than global

This file should be treated as the canonical interpretive reference for any future DiabetesGuard report, slide deck, script, or defense note built from the current codebase.
