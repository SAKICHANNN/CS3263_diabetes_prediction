# DiabetesGuard Reproducible Flow Reference

This document is not a report draft. Its purpose is to describe the current project clearly enough that another technically competent reader could reproduce the pipeline, understand every major runtime branch, and reconstruct the intended evaluation logic from the codebase.

It is aligned to the current implementation in:

- `src/diabetesguard/__main__.py`
- `src/diabetesguard/pipeline.py`
- `src/diabetesguard/bn.py`
- `src/diabetesguard/coordinator.py`
- `src/diabetesguard/mdp.py`
- `src/diabetesguard/datasets.py`
- `src/diabetesguard/evaluation.py`
- `src/diabetesguard/features.py`
- `src/diabetesguard/paths.py`

## 1. Project Purpose And Layering

DiabetesGuard is implemented as a multi-stage decision-support pipeline rather than as a single end-to-end model. The stages are:

1. Diagnostic risk inference
2. Immediate action selection
3. Conditional follow-up planning
4. Evaluation and Responsible-AI auditing

The stages are intentionally separated. The diagnostic layer estimates diabetes risk, the coordinator converts that risk into an immediate action, and the MDP is used only for a narrow follow-up scenario rather than for every case.

## 2. Command Entry Point

The project entry point is `python -m src.diabetesguard`.

`__main__.py` exposes two command-line controls:

- `--risk-model`
  - `auto`
  - `full_bn`
  - `observed_only_bn`
- `--fairness-mode`
  - `observed_only`
  - `observed_only_equalized_fnr`

Default invocation is equivalent to:

```bash
python -m src.diabetesguard --risk-model auto --fairness-mode observed_only_equalized_fnr
```

The command runs `run_full_pipeline(...)` and writes the returned export object to `outputs/results.json`.

## 3. Data Sources And Their Roles

Three datasets are used.

### 3.1 Pima

Path:

- `data/raw/diabetes.csv`

Role:

- train the primary complete-evidence diagnostic model
- train the observed-only fallback model
- select validation thresholds for both risk-model variants
- build the internal holdout reference
- select urgency thresholds for the coordinator

### 3.2 BRFSS

Path:

- `data/raw/diabetes_012_health_indicators_BRFSS2015.csv`

Role:

- fairness analysis only
- scoreability / missingness audit for the observed-only deployment path

### 3.3 Mustafa

Path:

- `data/raw/diabetes_prediction_dataset.csv`

Role:

- external partial-observation validation
- primary external evaluation set when available
- source of the real observed-only demo case

## 4. Feature Representation

The project uses both raw continuous features and bucketed features.

### 4.1 Bucket Definitions

Defined in `features.py`:

- Glucose
  - bucket 0: `<100`
  - bucket 1: `100-125`
  - bucket 2: `126-155`
  - bucket 3: `>=156`
- BMI
  - bucket 0: `<25`
  - bucket 1: `25-29.9`
  - bucket 2: `30-34.9`
  - bucket 3: `>=35`
- Age
  - bucket 0: `<35`
  - bucket 1: `35-49`
  - bucket 2: `50-64`
  - bucket 3: `>=65`
- Diastolic BP
  - bucket 0: `<80`
  - bucket 1: `80-89`
  - bucket 2: `>=90`

### 4.2 Family History Proxy

Pima does not provide direct family-history labels in the form used by the model, so the code derives a binary proxy:

- `FamilyHxProxy = 1` if `DiabetesPedigreeFunction >= 0.5`
- otherwise `0`

### 4.3 Observed-Only BP Proxy

For observed-only settings using BRFSS or Mustafa-style hypertension information:

- `HighBP = 0` maps to diastolic proxy `68.0`
- `HighBP = 1` maps to diastolic proxy `85.0`

## 5. Pima Cleaning And Split Protocol

Implemented in `datasets.py`.

### 5.1 Row Filtering

The Pima modeling frame removes rows where any of the following are non-positive:

- `Glucose`
- `BMI`
- `BloodPressure`
- `Age`

### 5.2 Derived Columns

The cleaned frame adds:

- `label`
- `FamilyHxProxy`
- `GlucoseBucket`
- `BMIBucket`
- `AgeBucket`
- `BPBucket`
- `BPHigh`

### 5.3 Split Construction

Using fixed seeds:

- `PIMA_SPLIT_SEED = 2025`
- validation positives = 60
- validation negatives = 60
- holdout positives = 60
- holdout negatives = 60

The code shuffles positive and negative pools separately, then allocates:

1. holdout per class
2. validation per class
3. remaining rows to train

The final `train`, `validation`, and `holdout` frames are each shuffled after recombining positive and negative rows.

This produces balanced validation and holdout sets. That is useful for threshold selection and comparison, but it means thresholded metrics are not prevalence-representative.

## 6. Diagnostic Layer

Implemented by `BayesianNetwork` in `bn.py`.

The class supports three runtime modes:

- `full_bn`
- `observed_only_bn`
- `auto`

### 6.1 Complete-Evidence Model (`full_bn`)

This is the primary diagnostic path.

It is not a free-form structure-learning BN. Instead, it is a fitted CPT-style model built in the following way:

1. Take Pima train/validation splits.
2. Use bucketed parent variables:
   - `Glucose`
   - `BMI`
   - `Age`
   - `BP`
   - `FamilyHx`
3. Fit a one-hot logistic regression model on the training split.
4. Search over `C in [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]`.
5. Choose the best model by:
   - highest validation AUC
   - then lowest validation Brier
   - then preference for `C` close to `1.0`
6. Enumerate all bucket combinations and materialize the fitted conditional probability table
   - `P(T2DM = 1 | Glucose, BMI, Age, BP, FamilyHx)`
7. Estimate smoothed priors for:
   - `Glucose`
   - `BMI`
   - `Age`
   - `FamilyHx`
8. Estimate smoothed `P(BP | BMI)`

At inference time, if some complete-evidence inputs are missing, the code sums over hidden bucket states using the fitted CPT and the prior tables. That is the project's exact BN-style marginalization step.

### 6.2 Observed-Only Model (`observed_only_bn`)

This is the fallback model.

It uses continuous features:

- `BMI`
- `Age`
- `BloodPressure`

Training procedure:

1. Standardize continuous features using `StandardScaler`
2. Fit logistic regression
3. Search over the same regularization grid
4. Select the model by validation AUC, then Brier, then closeness to `C=1.0`

This model is used when only observed-only features are truly available, and it is also the base scorer for the fairness audit.

## 7. Diagnostic Threshold Selection

Both risk-model variants have their own validation-selected operating thresholds.

Threshold selection logic:

1. Candidate thresholds include:
   - baseline `0.40`
   - every predicted score
   - each score minus a tiny epsilon
2. For each candidate threshold, compute:
   - sensitivity
   - specificity
   - balanced accuracy
   - accuracy
3. Choose the threshold by:
   - highest balanced accuracy
   - then highest sensitivity
   - then nearest to the baseline threshold

The selected thresholds are stored in the fitted-model metadata and exported later.

## 8. Automatic Diagnostic Routing

The most important runtime branch is in `BayesianNetwork._resolve_variant(...)`.

### 8.1 Forced Variant

If the caller explicitly requests `full_bn` or `observed_only_bn`, or the `BayesianNetwork` object is constructed with one of those values, the code bypasses auto routing and forces that path.

### 8.2 Auto Routing

Under `risk_model = auto`, routing is:

- If all complete-evidence nodes are present:
  - use `full_bn`
- Else if `BMI`, `Age`, and `BP` are all present:
  - and at least one of `Glucose` or `FamilyHx` is also present:
    - still use `full_bn`
  - and neither `Glucose` nor `FamilyHx` is present:
    - use `observed_only_bn`
- Otherwise:
  - abstain with `insufficient_evidence`

This means the fallback path is reserved for truly observed-only cases. The primary path is preferred whenever richer evidence exists.

### 8.3 Abstention

If evidence is insufficient, the model returns no probability and recommends collecting additional evidence. The project does not silently force all sparse cases through the primary model.

## 9. Diagnostic Outputs

`bn.infer(...)` returns:

- `p_yes`
- `p_no`
- `top_drivers`
- `confidence`
- `model_variant`
- `is_fallback_variant`
- `route_reason`
- `status`
- `safety_override_active`
- `safety_override_warning`

### 9.1 Confidence Label

`confidence` is based on observed-feature coverage, not on formal predictive uncertainty calibration.

### 9.2 Driver Explanation

`top_drivers` are computed by replacing each observed feature in turn with a low-risk baseline and measuring the drop in predicted probability. The system keeps the top three positive impacts.

## 10. Coordinator Layer

Implemented in `coordinator.py`.

The coordinator converts `p_yes` into one of:

- `DoNothing`
- `MonitorHome`
- `SeeGP`
- `SeeDoctor`

### 10.1 Urgency Labels

The coordinator also assigns an urgency label:

- `Low`
- `Moderate`
- `High`
- `Critical`

These labels are explanatory bins. They are not the same thing as action classes.

### 10.2 Default Urgency Thresholds

The built-in defaults are:

- `[0.20, 0.40, 0.65]`

### 10.3 Utility Table

Action utilities over the four risk tiers are:

- `DoNothing`: `[80, 45, 10, -30]`
- `MonitorHome`: `[75, 78, 50, 20]`
- `SeeGP`: `[60, 75, 80, 70]`
- `SeeDoctor`: `[40, 60, 85, 95]`

### 10.4 Continuous Expected Utility

The coordinator does not hard-snap a probability to a single tier and then read off one utility. Instead, it linearly interpolates utilities over tier centers. This makes the expected utility a continuous function of `p_yes`.

### 10.5 User Constraints

Optional constraints directly modify utilities:

- `cost_sensitive`
  - penalizes `SeeDoctor`
- `time_constrained`
  - penalizes `SeeGP` and `SeeDoctor`
- `low_confidence`
  - boosts `SeeGP`

## 11. Urgency Threshold Calibration

The project can replace the default urgency thresholds with a more conservative learned set.

This happens inside `pipeline.run_full_pipeline(...)` via:

- `_coordinator_escalation_summary(...)`
- `calibrate_urgency_thresholds(...)`

### 11.1 Selection Dataset

The calibration is performed on the Pima holdout cases.

### 11.2 Candidate Space

The search is constrained to a small neighborhood around the default thresholds. Candidates must satisfy:

- `t1 < t2 < t3`
- `t2 - t1 >= 0.05`
- `t3 - t2 >= 0.10`

### 11.3 Selection Rule

Repeated stratified CV is used.

A candidate is adopted only if its repeated-CV mean:

- accuracy is at least as good as default
- balanced accuracy is at least as good as default
- specificity is at least as good as default

and, on top of that, it improves average selected expected utility by at least the configured margin.

So urgency-threshold learning is baseline-aware and conservative, not a pure utility maximization routine.

## 12. MDP Follow-Up Layer

Implemented in `mdp.py`.

The MDP does not model the whole project. It is only used for the follow-up branch after `MonitorHome`.

### 12.1 State Space

States encode:

- risk tier: 4 levels
- whether tests have already been done: 2 levels
- whether symptoms have been logged: 2 levels
- whether a doctor has already been seen: 2 levels

Total states:

- `4 * 2 * 2 * 2 = 32`

### 12.2 Action Space

- `DoGlucoseTest`
- `LogSymptoms`
- `LifestyleChange`
- `BookGP`
- `SeeDoctor`
- `DoNothing`

### 12.3 Context-Conditioned MDP

Transition and reward tables are rebuilt per case using:

- `p_yes`
- `within_tier_position`
- `low_confidence`
- `cost_sensitive`
- `time_constrained`
- `tests_already_done`
- `fallback_variant`

So the project has:

- one context-free reference MDP solved at the top of the pipeline
- and many possible case-conditioned MDPs solved for specific demo cases

### 12.4 Absorbing Condition

If `doctor == 1`, the state becomes absorbing and all actions loop with zero reward.

### 12.5 Planning Output

The MDP uses value iteration with:

- `gamma = 0.90`
- `epsilon = 1e-6`

The exported follow-up is a deterministic representative trajectory, built by following the policy and then taking the highest-priority next state from the transition row. It is not a stochastic sample path and not a personalized clinical guarantee.

## 13. When The MDP Runs And When It Does Not

This branch is strict.

### 13.1 No MDP

If the coordinator decision is:

- `DoNothing`
- `RequestMoreEvidence`
- `SeeGP`
- `SeeDoctor`

then no MDP trajectory is generated.

### 13.2 MDP Runs

If the coordinator decision is:

- `MonitorHome`

then the project:

1. builds a case-conditioned follow-up context
2. encodes the initial state
3. rebuilds `T` and `R`
4. solves the MDP
5. extracts a representative trajectory

## 14. Evaluation Datasets Used In The Pipeline

The pipeline exports three important evaluation blocks.

### 14.1 Primary Evaluation

`PRIMARY_EVAL_CASES`

If Mustafa is available, this is a balanced external Mustafa subset:

- 60 positive
- 60 negative

This becomes the main external validation set.

### 14.2 Internal Holdout

`PIMA_HOLDOUT_CASES`

This is the internal Pima holdout.

### 14.3 Internal Complete-Evidence Reference

Even if the run forces `observed_only_bn`, the pipeline still separately evaluates:

- `BayesianNetwork(risk_model="full_bn")`

on Pima holdout to preserve a fixed complete-evidence internal reference.

## 15. External Mustafa Evaluation Construction

Mustafa evaluation cases are built as:

- `glucose = None`
- `family_hx = None`
- `bmi = actual bmi`
- `age = actual age`
- `bp = hypertension proxy`

So external Mustafa validation is inherently a partial-observation evaluation and should be interpreted that way.

## 16. Fairness Analysis Overview

The fairness subsystem is implemented in `evaluation.py`.

### 16.1 Valid Primary Modes

The function accepts:

- `observed_only`
- `observed_only_equalized_fnr`
- `marginalise`

Current CLI only exposes the first two.

### 16.2 BRFSS Absent Fallback

If BRFSS is missing, the code falls back to a tiny synthetic schema-preserving audit. That fallback is explicitly not valid for reporting.

### 16.3 BRFSS Subgroups

Current subgroup set:

- `Young_Mixed`
- `Middle_Mixed`
- `Senior_Mixed`

These are age-based groups. The current version does not use the older sex-specific subgroup design.

### 16.4 Scoreability Requirement

The fairness audit only uses BRFSS rows with observed-only required columns:

- `BMI`
- `Age`
- `HighBP`

The code separately audits how much of the subgroup deployment pool is scoreable under this rule.

## 17. Fairness Modes In Detail

### 17.1 `observed_only`

This mode:

1. scores BRFSS subgroup rows with the observed-only fallback model
2. applies a single global threshold taken from Pima validation
3. computes subgroup confusion statistics and disparity metrics

### 17.2 `observed_only_equalized_fnr`

This is the main fairness mode.

It fits subgroup-specific thresholds on BRFSS development data, freezes them, and reports a seed-aggregated final audit. It also exports additional diagnostics such as:

- threshold summaries
- seed summaries
- bootstrap confidence intervals
- permutation test
- coverage guardrail outcome
- supplementary robustness stress test

The primary headline assessment is based on mean subgroup FNR disparity against the project target.

### 17.3 `marginalise`

This mode forces fairness scoring through `full_bn` under partial evidence. It remains in the code as a comparison mode but is not considered the reportable primary path.

## 18. Fairness Target Structure

The project uses a two-layer fairness interpretation.

### 18.1 Primary Fairness Assessment

Primary target:

- mean subgroup FNR disparity `<= 0.15`

This is the course-aligned headline fairness indicator.

### 18.2 Supplementary Stress Test

The code also computes a stricter robustness bundle involving:

- FNR parity ratio
- FPR parity ratio
- lower-tail checks
- coverage guardrail

This is explicitly supplementary. It can fail even if the primary fairness target passes.

## 19. Walkthrough / Demo Case Generation

Demo cases are generated automatically in `pipeline.py`.

### 19.1 Pima Holdout Representative Cases

For each decision:

- `DoNothing`
- `MonitorHome`
- `SeeGP`
- `SeeDoctor`

the code:

1. runs all Pima holdout cases through the diagnostic and coordinator layers
2. filters cases that end in that decision
3. keeps only `full_bn` cases
4. selects the case whose probability is closest to the median probability for that decision

### 19.2 Mustafa Observed-Only Representative Case

From the primary external evaluation set, the code finds a `MonitorHome` case with `observed_only_bn` and again selects a median-probability representative.

### 19.3 Illustrative Abstention Case

One additional hand-constructed case is appended to ensure the abstention branch is always demonstrated even if no sampled evaluation row happens to trigger it cleanly.

## 20. Per-Demo Execution Flow

For each demo case the pipeline performs:

1. BN inference
2. coordinator action selection
3. conditional MDP follow-up generation

If BN abstains:

- coordinator is replaced with a `RequestMoreEvidence` placeholder
- no MDP runs

If coordinator returns `MonitorHome`:

- a case-conditioned MDP is solved
- a representative trajectory is exported

Otherwise:

- no trajectory is produced

## 21. Top-Level Export Object

The final export written to `outputs/results.json` includes:

- architecture metadata
- model registry and thresholds
- primary evaluation metrics
- internal holdout metrics
- internal complete-evidence reference metrics
- ablation results
- fairness results
- urgency-threshold policy information
- reference MDP outputs
- OOD block
- demo results

Important top-level keys include:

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
- `v_star`
- `policy`
- `demo_results`

## 22. Full Runtime Branch Summary

The main branching logic of the project is:

### 22.1 Entry Branches

- `risk_model`
  - `auto`
  - `full_bn`
  - `observed_only_bn`
- `fairness_mode`
  - `observed_only`
  - `observed_only_equalized_fnr`

### 22.2 Diagnostic Branches

- complete evidence -> `full_bn`
- observed-only plus at least one richer feature -> `full_bn`
- strictly observed-only -> `observed_only_bn`
- insufficient evidence -> abstain

### 22.3 Coordinator Branches

- `DoNothing`
- `MonitorHome`
- `SeeGP`
- `SeeDoctor`

### 22.4 Follow-Up Branches

- `MonitorHome` -> solve case-conditioned MDP
- all other actions -> no MDP trajectory

### 22.5 Evaluation Branches

- Mustafa available -> use Mustafa as primary external evaluation
- Mustafa unavailable -> fall back to Pima holdout

### 22.6 Fairness Branches

- BRFSS missing -> synthetic fallback
- BRFSS present
  - observed-only global-threshold mode
  - observed-only equalized-FNR mode
  - marginalise comparison mode

## 23. Minimal Reproduction Checklist

To reproduce the current project behaviour, a reader would need to do the following:

1. Provide the three datasets at the paths declared in `paths.py`
2. Clean Pima by removing rows with invalid zero values in Glucose, BMI, BloodPressure, and Age
3. Derive bucketed features and `FamilyHxProxy`
4. Split Pima into balanced train / validation / holdout sets using the code's fixed protocol
5. Fit:
   - a bucketed one-hot logistic model over complete-evidence parents
   - a standardized continuous logistic model over observed-only features
6. Select validation thresholds for both models
7. Build the complete-evidence CPT and auxiliary priors / `P(BP|BMI)`
8. Implement auto routing exactly as described above
9. Implement the coordinator with continuous expected-utility interpolation and optional user-constraint penalties
10. Recalibrate urgency thresholds on Pima holdout using the repeated-CV conservative adoption rule
11. Implement the 32-state, 6-action MDP with context-conditioned rewards and transitions
12. Only run the MDP when the coordinator chooses `MonitorHome`
13. Evaluate:
    - primary external set
    - internal holdout
    - fixed complete-evidence internal reference
    - ablation baseline
    - BRFSS fairness audit
    - walkthrough cases
14. Export all results into a single `results.json` object with metadata explaining which block serves which role

## 24. Final Practical Interpretation

The current project should be understood as:

- a split-aware diagnostic system
- with a fallback path for strictly observed-only cases
- an abstention policy when evidence is inadequate
- a coordinator that chooses actions by continuous expected utility
- a follow-up MDP that is only activated for `MonitorHome`
- a fairness audit that is scoped to the observed-only pathway on BRFSS-derived age groups

That combination of components is the current operational meaning of DiabetesGuard in code. Any reproduction that preserves those data roles, routing rules, threshold-selection rules, action logic, and export semantics would be reproducing the implemented project faithfully.
