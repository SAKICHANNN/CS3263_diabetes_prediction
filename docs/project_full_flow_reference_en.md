# DiabetesGuard: Full Project Flow and Branch Reference

This document is an engineering and methods reference rather than a report draft. Its purpose is to describe the current DiabetesGuard implementation precisely enough that a technically competent reader could understand, explain, and reconstruct the project's full runtime flow and its major evaluation branches.

It is aligned to the current codebase, especially:

- `src/diabetesguard/__main__.py`
- `src/diabetesguard/pipeline.py`
- `src/diabetesguard/bn.py`
- `src/diabetesguard/coordinator.py`
- `src/diabetesguard/mdp.py`
- `src/diabetesguard/datasets.py`
- `src/diabetesguard/evaluation.py`
- `src/diabetesguard/features.py`
- `src/diabetesguard/paths.py`

## 1. Project-Level Framing

DiabetesGuard is not implemented as a single monolithic model. It is a multi-stage decision-support pipeline with four conceptual layers:

1. Diagnostic layer: estimate `P(T2DM = Yes)`.
2. Decision layer: convert that probability into an immediate action.
3. Follow-up layer: only for a specific downstream branch, generate a representative MDP trajectory.
4. Responsible-AI / evaluation layer: audit performance, fairness, thresholds, and walkthrough cases separately from the runtime scoring logic.

At the code level, those layers are distributed across:

- entrypoint: `src/diabetesguard/__main__.py`
- orchestration: `src/diabetesguard/pipeline.py`
- diagnosis: `src/diabetesguard/bn.py`
- coordination: `src/diabetesguard/coordinator.py`
- follow-up planning: `src/diabetesguard/mdp.py`
- data and evaluation: `src/diabetesguard/datasets.py`, `src/diabetesguard/evaluation.py`
- feature definitions and paths: `src/diabetesguard/features.py`, `src/diabetesguard/paths.py`

## 2. Entry Point and Runtime Invocation

The project entry point is `src/diabetesguard/__main__.py`.

The command-line interface exposes two top-level controls:

- `--fairness-mode`
  - `observed_only`
  - `observed_only_equalized_fnr`
  - default: `observed_only_equalized_fnr`
- `--risk-model`
  - `full_bn`
  - `observed_only_bn`
  - `auto`
  - default: `auto`

The entrypoint does four things:

1. parse CLI arguments
2. call `run_full_pipeline(verbose=True, fairness_mode=..., risk_model=...)`
3. write the returned export object to `outputs/results.json`
4. print completion messages

So the single canonical execution path is:

```bash
python -m src.diabetesguard
```

or the corresponding parameterized variant.

## 3. Top-Level Pipeline Structure

`pipeline.run_full_pipeline(...)` is the central orchestrator.

Its high-level execution order is:

1. build and solve a context-free reference MDP
2. construct the diagnostic model object `BayesianNetwork`
3. evaluate diagnosis on the primary evaluation set
4. evaluate diagnosis on the internal Pima holdout
5. export a separate fixed complete-evidence internal reference block
6. calibrate urgency thresholds on the Pima holdout
7. run the ablation study
8. run fairness analysis
9. construct demo / walkthrough cases
10. for each demo case, run BN -> Coordinator -> conditional MDP
11. if the primary evaluation set is not already Mustafa, run an additional Mustafa OOD block
12. assemble the export object
13. return the export dictionary

That dictionary is then written to `outputs/results.json`.

## 4. Paths and External Data Sources

`paths.py` defines three raw-data paths:

- `data/raw/diabetes.csv` -> Pima
- `data/raw/diabetes_012_health_indicators_BRFSS2015.csv` -> BRFSS
- `data/raw/diabetes_prediction_dataset.csv` -> Mustafa

and one output path:

- `outputs/results.json`

The three datasets serve distinct roles:

- **Pima**
  - fit the diagnostic models
  - select diagnostic thresholds
  - provide the internal holdout reference
  - provide urgency-threshold selection data
- **BRFSS**
  - fairness analysis only
- **Mustafa**
  - external validation for the observed-only pathway
  - primary evaluation dataset when available

## 5. Feature Engineering and Discretization Rules

`features.py` defines the bucket rules, representative values, and proxy mappings used throughout the project.

### 5.1 Bucketization Rules

- `Glucose`
  - `<100` -> 0
  - `100-125` -> 1
  - `126-155` -> 2
  - `>=156` -> 3

- `BMI`
  - `<25` -> 0
  - `25-29.9` -> 1
  - `30-34.9` -> 2
  - `>=35` -> 3

- `Age`
  - `<35` -> 0
  - `35-49` -> 1
  - `50-64` -> 2
  - `>=65` -> 3

- diastolic `BP`
  - `<80` -> 0
  - `80-89` -> 1
  - `>=90` -> 2

### 5.2 Family-History Proxy

`family_history_proxy_from_dpf(dpf)` is defined as:

- `DPF >= 0.5` -> 1
- otherwise -> 0

So family history in Pima is not treated as directly observed ground truth. It is a binary proxy derived from the diabetes pedigree function.

### 5.3 Observed-Only BP Proxy

For BRFSS / Mustafa-style hypertension indicators:

- `HIGHBP_TO_DIASTOLIC_PROXY[0] = 68.0`
- `HIGHBP_TO_DIASTOLIC_PROXY[1] = 85.0`

This is how the code maps coarse hypertension information into the continuous blood-pressure input expected by the fallback scorer.

### 5.4 Representative Values for Buckets

Representative raw values are also defined:

- Glucose: `[90.0, 112.5, 140.0, 170.0]`
- BMI: `[22.0, 27.5, 32.0, 38.0]`
- Age: `[30.0, 42.0, 57.0, 72.0]`
- BP: `[70.0, 85.0, 95.0]`

These are used in two places:

- counterfactual driver calculations
- observed-only fallback inference when a raw value must be reconstructed from a bucket or proxy

## 6. Pima Data Preparation and Split Protocol

`datasets.py` defines the modeling frame and split logic.

### 6.1 Pima Cleaning

`load_pima_modeling_frame()` reads `diabetes.csv` and requires:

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

The cleaned frame then adds:

- `label = Outcome`
- `FamilyHxProxy`
- `GlucoseBucket`
- `BMIBucket`
- `AgeBucket`
- `BPBucket`
- `BPHigh`

### 6.2 Split Protocol

The split is fixed by:

- `PIMA_SPLIT_SEED = 2025`

Positive and negative pools are shuffled separately. Then each class is partitioned into:

- holdout: 60
- validation: 60
- remainder: train

Positive and negative partitions are recombined and shuffled again.

So the final:

- `train`
- `validation`
- `holdout`

are all class-balanced.

This is useful for course-project threshold selection and comparisons, but it also means thresholded metrics are not prevalence-representative.

### 6.3 Case Export Format

`pima_frame_to_cases(frame, prefix)` converts rows into case tuples of the form:

`(case_id, glucose, bmi, age, bp, family_hx, label)`

For example:

- `PimaHoldout#031_N`

## 7. Risk-Model System: `BayesianNetwork`

`bn.py` defines a single diagnostic interface, `BayesianNetwork`, with three runtime modes:

- `full_bn`
- `observed_only_bn`
- `auto`

### 7.1 Supported Node Sets

Complete-evidence parent set:

- `Glucose`
- `BMI`
- `Age`
- `BP`
- `FamilyHx`

Observed-only feature set:

- `BMI`
- `Age`
- `BP`

### 7.2 Lazy Fitted-Model Loading

`_load_fitted_risk_models()` is memoized with `@lru_cache(maxsize=1)`, so model fitting happens once per process and is then reused.

It:

1. loads Pima train and validation splits
2. fits the complete-evidence discrete model
3. fits the observed-only continuous fallback model
4. returns:
   - `FullBNParameters`
   - `ObservedOnlyParameters`

## 8. Complete-Evidence Primary Path: `full_bn`

This is the primary diagnostic path.

### 8.1 What It Is

It is not a general unrestricted structure-learning BN.

Instead, the implementation is:

- fit a one-hot logistic model over discrete parent variables
- materialize the resulting conditional table
- perform explicit summation over missing hidden discrete states at inference time

So the most accurate description is:

**a fitted CPT-style BN with exact marginalization over missing discrete parent states**

### 8.2 Training Features

The discrete training columns are renamed to:

- `Glucose`
- `BMI`
- `Age`
- `BP`
- `FamilyHx`

### 8.3 Regularization Search

The code searches:

- `FULL_C_GRID = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]`

Selection priority on the validation split is:

1. highest AUC
2. lowest Brier score
3. `C` closest to `1.0`

### 8.4 Validation Threshold Selection

After fitting, `_select_threshold(...)` is applied to validation scores.

Candidate thresholds include:

- the baseline threshold `0.40`
- each score itself
- `score - 1e-6`

The threshold objective is:

1. maximize balanced accuracy
2. break ties by higher sensitivity
3. break remaining ties by staying closest to the baseline threshold

### 8.5 CPT Construction

`_build_full_cpt(model)` enumerates all combinations:

- Glucose: 4 states
- BMI: 4 states
- Age: 4 states
- BP: 3 states
- FamilyHx: 2 states

Total combinations:

- `4 * 4 * 4 * 3 * 2 = 384`

Each combination receives a fitted probability `P(T2DM = Yes)`.

### 8.6 Additional Fitted Tables

The primary path also estimates:

- `P(Glucose)`
- `P(BMI)`
- `P(Age)`
- `P(FamilyHx)`
- `P(BP | BMI)`

The `P(BP | BMI)` table is estimated separately with Laplace smoothing.

### 8.7 Full-BN Inference Logic

`_infer_full_bn(evidence)`:

1. identifies which parent nodes are hidden
2. enumerates all possible assignments for those hidden nodes
3. computes a weight for each assignment
   - if BMI is missing, use `P(BMI)`
   - if Age is missing, use `P(Age)`
   - if Glucose is missing, use `P(Glucose)`
   - if FamilyHx is missing, use `P(FamilyHx)`
   - always multiply by `P(BP | BMI)`
4. reads `P(T2DM = Yes)` from the fitted CPT
5. accumulates weighted yes/no mass
6. normalizes to obtain the posterior probability

That is the current code's exact marginalization mechanism.

## 9. Observed-Only Fallback Model: `observed_only_bn`

This is the fallback diagnostic model.

### 9.1 Why It Exists

It exists for two main reasons:

- some deployment-style inputs only provide `BMI + Age + BP`
- the fairness audit must run on features that BRFSS actually measures

### 9.2 Training

It is a continuous logistic regression model over:

- `BMI`
- `Age`
- `BloodPressure`

Pipeline:

1. `StandardScaler`
2. logistic regression
3. search over `OBSERVED_C_GRID`
4. choose the best validation model by AUC, then Brier, then distance to `C=1.0`

### 9.3 Threshold Selection

It uses the same validation-threshold selection routine as the complete-evidence model.

### 9.4 Inference

`_infer_observed_only(evidence)`:

1. read BMI, Age, and BP raw values from evidence
2. if one is missing, substitute the corresponding training mean
3. standardize
4. apply the linear model and sigmoid
5. return a probability

### 9.5 Important Constraint

This model does not do BN-style marginalization. It is a pure continuous fallback scorer.

## 10. Automatic Routing and Abstention

The most important runtime branch in the diagnostic layer is implemented in `BayesianNetwork._resolve_variant(...)`.

### 10.1 Explicit Override Branch

If the caller provides:

- `infer(..., model_variant="full_bn")`
- or `infer(..., model_variant="observed_only_bn")`

the specified variant is forced.

Likewise, constructing the model as:

- `BayesianNetwork(risk_model="full_bn")`
- or `BayesianNetwork(risk_model="observed_only_bn")`

forces that path globally.

This bypasses the default safety-aware auto-routing policy.

### 10.2 Default `auto` Branch

Under `risk_model="auto"`:

- if complete evidence `Glucose/BMI/Age/BP/FamilyHx` is fully present
  - use `full_bn`
  - route reason: `complete_evidence_primary_path`

- if `BMI/Age/BP` are present and at least one of `Glucose` or `FamilyHx` is also present
  - still use `full_bn`
  - route reason: `partial_evidence_primary_path_with_observed_only_support`

- if only the observed-only triplet is present and both `Glucose` and `FamilyHx` are absent
  - use `observed_only_bn`
  - route reason: `partial_observation_fallback_path`

- otherwise
  - abstain
  - return `insufficient_evidence`
  - recommend collecting additional measurements

### 10.3 Abstention Semantics

Under insufficient evidence, `infer()` returns:

- `p_yes = None`
- `p_no = None`
- `status = "insufficient_evidence"`
- a next-step recommendation asking for more evidence

So the system explicitly supports abstention rather than forcing every sparse case through a model.

## 11. Diagnostic Output Structure

`infer()` returns the following core fields:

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

### 11.1 Confidence

`confidence` is an observed-feature completeness label rather than a formal probability-calibration score.

- fallback path
  - all 3 observed-only features present -> `High`
  - at least 2 -> `Medium`
  - otherwise -> `Low`

- full path
  - at least 4 relevant nodes observed -> `High`
  - at least 2 -> `Medium`
  - otherwise -> `Low`

### 11.2 Driver Calculation

`_compute_drivers(...)` works by:

1. taking each observed feature
2. replacing it with a low-risk baseline value
3. re-running inference
4. computing `baseline_p - counterfactual_p`
5. keeping features with positive impact above `0.005`
6. returning the top three

So `top_drivers` is a local counterfactual-style explanation, not SHAP and not a global causal interpretation.

## 12. Coordinator: From Probability to Action

`coordinator.py` implements the second stage.

### 12.1 Decision Set

- `DoNothing`
- `MonitorHome`
- `SeeGP`
- `SeeDoctor`

### 12.2 Urgency Labels

- `Low`
- `Moderate`
- `High`
- `Critical`

### 12.3 Default Urgency Thresholds

Initial defaults:

- `[0.20, 0.40, 0.65]`

The active thresholds may later be recalibrated to something else, such as `[0.20, 0.40, 0.55]`.

### 12.4 Utility Table

Per-action utility across the four urgency/risk tiers:

- `DoNothing`: `[80, 45, 10, -30]`
- `MonitorHome`: `[75, 78, 50, 20]`
- `SeeGP`: `[60, 75, 80, 70]`
- `SeeDoctor`: `[40, 60, 85, 95]`

### 12.5 Continuous Utility Interpolation

The coordinator does not hard-snap `p_yes` to a single tier and then use a step function. Instead, `_tier_eu(...)` linearly interpolates utilities over tier centers.

That means:

- the risk interval still matters for explanation
- but the expected utility varies continuously with `p_yes`
- threshold boundary artifacts are reduced

### 12.6 User Constraints

If user constraints are supplied, they adjust action utilities directly:

- `cost_sensitive`
  - penalizes `SeeDoctor` by `10`
- `time_constrained`
  - penalizes `SeeGP` and `SeeDoctor` by `8`
- `low_confidence`
  - boosts `SeeGP` by `12`

These are utility-layer adjustments, not probability adjustments.

### 12.7 Coordinator Output

The coordinator returns:

- `optimal_decision`
- `action`
- `urgency`
- `eu_scores`
- `eu_optimal`
- `risk_tier`
- `risk_interval`
- `within_tier_position`
- `urgency_thresholds`
- `decision_policy_type`
- `decision_policy_note`

## 13. Urgency-Threshold Learning

The pipeline does not simply hard-code the original urgency thresholds forever. It evaluates candidate threshold sets.

This logic is implemented through:

- `_coordinator_escalation_summary(...)`
- `calibrate_urgency_thresholds(...)`

### 13.1 Selection Objective

Actions are re-binarized as:

- escalation decisions: `{SeeGP, SeeDoctor}`
- non-escalation decisions: all others

For each threshold set, the code computes:

- accuracy
- sensitivity
- specificity
- balanced accuracy
- average selected expected utility
- weighted error cost

### 13.2 Candidate Space

The search is conservative and local around the default thresholds, not a global unconstrained search.

Candidates must satisfy:

- `t1 < t2 < t3`
- `t2 - t1 >= 0.05`
- `t3 - t2 >= 0.10`

### 13.3 Repeated-CV Rule

Default configuration:

- `cv_splits = 5`
- `cv_repeats = 20`
- `cv_seed = 20260411`

A candidate threshold set is adopted only if its repeated-CV mean:

- accuracy is at least as good as baseline
- balanced accuracy is at least as good as baseline
- specificity is at least as good as baseline

and

- average selected expected utility improves by at least `0.10`

### 13.4 Current Canonical Outcome

Current canonical result:

- default: `[0.20, 0.40, 0.65]`
- selected: `[0.20, 0.40, 0.55]`

This is a conservative, baseline-aware adoption rather than free-form retuning.

## 14. MDP Module

`mdp.py` implements the third stage.

### 14.1 State Space

Total states:

- `N_STATES = 32`

State factors:

- `risk`: 4 levels
- `tests`: 2 levels
- `symptoms`: 2 levels
- `doctor`: 2 levels

Hence:

- `4 * 2 * 2 * 2 = 32`

States are encoded with:

`encode_state(risk, tests, symptoms, doctor)`

### 14.2 Action Space

- `DoGlucoseTest`
- `LogSymptoms`
- `LifestyleChange`
- `BookGP`
- `SeeDoctor`
- `DoNothing`

### 14.3 Case-Conditioned Context

`build_transitions_rewards(followup_context=None)` uses upstream information to alter transitions and rewards:

- `p_yes`
- `within_tier_position`
- `low_confidence`
- `cost_sensitive`
- `time_constrained`
- `tests_already_done`
- `fallback_variant`

So this is not a single fixed MDP for all cases. It is a case-conditioned MDP.

### 14.4 Reward Shaping

It constructs context-sensitive terms such as:

- `info_acquisition_bonus`
- `escalation_bonus`
- `lifestyle_penalty`
- `do_nothing_penalty`
- `cost_penalty`
- `time_penalty`

These depend on:

- risk position
- confidence
- fallback status
- cost sensitivity
- time constraint

### 14.5 Transition and Reward Branches by Action

#### `DoGlucoseTest`

- if tests are already done
  - self-loop
  - reward `-2`
- otherwise
  - mark tests as done
  - if risk is not maximal, the test can reveal worse risk
  - reward includes information-acquisition value

#### `LogSymptoms`

- if symptoms already logged
  - self-loop
  - reward `-1`
- otherwise
  - set symptoms flag
  - reward depends on risk and low-confidence status

#### `LifestyleChange`

- if risk > 0
  - some probability of staying in the same risk state
  - some probability of improving to `risk - 1`
- if risk == 0
  - self-loop
- reward depends on risk, within-tier position, and whether information is still missing

#### `BookGP`

- if tests are already done
  - higher probability of transitioning to `doctor = 1`
- otherwise
  - probability depends more heavily on within-tier position
- reward includes escalation value and cost/time penalties

#### `SeeDoctor`

- immediately transitions to the absorbing doctor-visited state
- reward depends on risk and context

#### `DoNothing`

- if risk < 3
  - some probability of worsening to `risk + 1`
- if risk == 3
  - self-loop
- reward falls sharply with risk and inactivity penalty

### 14.6 Absorbing State

Once `doctor == 1`:

- all actions self-loop
- reward is `0`

This means planning stops once the patient has already seen a clinician.

### 14.7 Value Iteration

- `gamma = 0.90`
- `epsilon = 1e-6`
- maximum iterations `10000`

Outputs:

- `V`
- `pi`
- `iters`

### 14.8 Representative Trajectory

`extract_representative_trajectory(...)` does not sample randomly. It:

- follows the chosen policy action
- picks a representative next state from the transition row

Priority for next-state selection is:

1. highest transition probability
2. prefer `doctor visited`
3. then prefer `tests done`
4. then prefer `symptoms logged`
5. then prefer lower risk
6. then use state index as a final tie-break

So the rollout is a deterministic most-likely representative trajectory, not a stochastic simulation and not a personalized guarantee.

## 15. When the MDP Actually Runs

This is a strict branch in `build_mdp_followup_trajectory(...)`.

### 15.1 No MDP

If the coordinator decision is:

- `DoNothing`
- `RequestMoreEvidence`
- `SeeGP`
- `SeeDoctor`

then no MDP trajectory is generated.

### 15.2 MDP Runs

Only if:

- `decision == MonitorHome`

then the code:

1. builds a follow-up policy context
2. encodes the initial state using
   - `risk_tier`
   - `tests_done = 1 if glucose was observed else 0`
   - `symptoms = 0`
   - `doctor = 0`
3. rebuilds case-specific `T_case` and `R_case`
4. runs value iteration
5. exports a representative trajectory

So the project does not send every case into the MDP. The MDP is only for the `MonitorHome` branch.

## 16. Evaluation: How the Primary Evaluation Set Is Chosen

`evaluation.py` defines:

- `PIMA_HOLDOUT_CASES`
- `PIMA_HOLDOUT_INFO`
- `PRIMARY_EVAL_CASES`
- `PRIMARY_EVAL_INFO`

### 16.1 Primary-Evaluation Preference

`_select_primary_evaluation_cases()` chooses:

- Mustafa if the file exists
- otherwise Pima holdout

Under the normal canonical setup, the primary evaluation set is Mustafa.

### 16.2 Mustafa Loading

`_load_mustafa_external_cases(n_pos=60, n_neg=60, seed=99)`:

- removes `gender == "Other"`
- creates positive and negative pools
- samples 60 from each
- combines them into 120 balanced external cases
- converts them into case tuples where
  - `glucose = None`
  - `family_hx = None`
  - `bp` is constructed from hypertension proxy

So the primary Mustafa evaluation is a balanced external partial-observation case-control audit.

## 17. Diagnostic Evaluation Flow

`evaluate_bn(...)` is the core evaluation function for diagnosis.

For each case it:

1. constructs the evidence
2. calls `bn.infer(...)`
3. applies the relevant validation-selected threshold for the active model variant
4. accumulates metrics such as
   - accuracy
   - sensitivity
   - specificity
   - PPV
   - AUC
   - PR-AUC
   - Brier
   - confusion matrix
   - threshold metadata
   - coverage-adjusted metrics
   - reliability / calibration-style summaries

### Important Note on Overrides

If the risk model is forced:

- `risk_model = full_bn`
  - even Mustafa can be forced through the complete-evidence path as an override analysis
- `risk_model = observed_only_bn`
  - even Pima holdout can be forced through the fallback path
- `risk_model = auto`
  - the default safety-aware routing is used

## 18. Three Main Diagnostic Evaluation Blocks

The pipeline exports three related metric blocks.

### 18.1 `metrics`

The primary evaluation block, run on `PRIMARY_EVAL_CASES`.

Under the normal canonical setup, this is the Mustafa external observed-only evaluation block.

### 18.2 `internal_holdout_metrics`

The internal Pima holdout result under the currently requested runtime `bn`.

If `risk_model` is forced, this block changes accordingly.

### 18.3 `internal_complete_evidence_metrics`

This block is always generated using:

- `BayesianNetwork(risk_model="full_bn")`

on Pima holdout.

It is the fixed complete-evidence internal reference and is intentionally preserved even when the main run is using a different runtime path.

## 19. Evaluation-Alignment Metadata

The pipeline constructs `build_evaluation_alignment(risk_model)` to explain how to read the exported blocks.

It clarifies:

- which block is the external partial-observation reference
- which block is the fixed internal complete-evidence reference
- which block corresponds to the currently requested runtime path

This metadata is important because the project deliberately exports multiple valid metric blocks with different roles.

## 20. Ablation Branch

The pipeline also runs `ablation_study`.

In the current implementation, this includes at least a Naive Bayes-style baseline comparison.

The ablation is not intended to replace the main pipeline. Its purpose is to show how the structured primary/fallback design differs from a simpler independence-based baseline, especially in thresholded operating behavior.

## 21. Demo / Walkthrough Case Generation

`pipeline._build_demo_cases(...)` automatically constructs walkthrough cases rather than relying on handwritten personas.

### 21.1 Pima Holdout Candidates

All `PIMA_HOLDOUT_CASES` are first passed through:

- BN inference
- coordinator decision

### 21.2 Median-Probability Representative Cases

For each decision:

- `DoNothing`
- `MonitorHome`
- `SeeGP`
- `SeeDoctor`

the code:

1. filters cases with that exact coordinator decision
2. keeps only cases whose model variant is `full_bn`
3. finds the case whose `p_yes` is closest to the median `p_yes` for that decision group

### 21.3 External Observed-Only Demo Case

From `PRIMARY_EVAL_CASES`, the code selects a `MonitorHome` case with:

- `model_variant == observed_only_bn`

again using the median-probability representative rule.

### 21.4 Illustrative Abstention Case

One additional manually constructed case is always appended:

- `(130, 33.0, 40, None, True)`
- with `low_confidence = True`

This is not a sampled real evaluation case. It exists to guarantee that the abstention branch is visible in the walkthrough bundle.

## 22. Execution Flow for Each Demo Case

For each demo case, the pipeline:

1. prints name, inputs, and provenance
2. runs BN inference
3. if `status == insufficient_evidence`
   - does not run the normal probability-based coordinator logic
   - instead creates a placeholder coordinator object with
     - `optimal_decision = RequestMoreEvidence`
     - `urgency = Deferred`
4. otherwise runs `coordinator_agent(...)`
5. runs `build_mdp_followup_trajectory(...)`
6. determines whether a trajectory exists based on the decision branch
7. stores all outputs in `demo_results`

Each stored demo bundle includes:

- BN outputs
- coordinator outputs
- provenance metadata
- trajectory
- follow-up policy context
- policy iteration count

## 23. Fairness Analysis: Overall Structure

`fairness_analysis(bn, primary_mode=...)` is the most branch-heavy function in the project.

It currently recognizes three modes:

- `observed_only`
- `observed_only_equalized_fnr`
- `marginalise`

The CLI currently exposes only the first two.

### 23.1 BRFSS Missing

If the BRFSS file is absent, the code falls back to a tiny synthetic fairness pathway:

- three hand-built subgroup profile bundles
- schema continuity only
- `valid_for_reporting = False`

### 23.2 BRFSS Present

If BRFSS is available, the code enters the full fairness-audit logic.

## 24. BRFSS Fairness Data Preparation

### 24.1 Base Cleaning

The code keeps rows where:

- `Diabetes_012 != 1`

This removes the intermediate / prediabetes class from the fairness audit.

Then:

- `label = (Diabetes_012 == 2)`

### 24.2 Age Grouping

BRFSS `Age` is binned into:

- `Young`
- `Middle`
- `Senior`

### 24.3 Current Audited Subgroups

The current subgroup set is:

- `Young_Mixed`
- `Middle_Mixed`
- `Senior_Mixed`

The current version does not split these groups by sex.

### 24.4 Scoreability Audit

The fairness audit is not run over every BRFSS row. It first checks whether the observed-only required columns are present:

- `BMI`
- `Age`
- `HighBP`

This generates the deployment missingness / scoreability audit used later by the coverage guardrail.

## 25. Fairness Scoring Models and Modes

The BRFSS fairness audit uses three scoring modes.

### 25.1 `observed_only`

- uses `observed_only_bn`
- applies the global observed-only threshold selected on Pima validation

### 25.2 `observed_only_equalized_fnr`

- still uses observed-only risk scores
- but does not use one global threshold
- instead learns group-specific thresholds

### 25.3 `marginalise`

- forces `full_bn`
- supplies only observed-only evidence
- effectively uses the complete-evidence model under partial observation
- currently retained only as an internal comparison mode

## 26. Fairness Mode: `observed_only`

This is the simplest fairness mode.

Procedure:

1. score subgroup samples with the observed-only model
2. apply the single global threshold selected on Pima validation
3. compute per-group:
   - `tp`
   - `tn`
   - `fp`
   - `fn`
   - `fnr`
   - `fpr`
4. aggregate:
   - FNR disparity
   - FPR disparity
   - FNR parity ratio
   - FPR parity ratio
   - overall balanced accuracy

Its purpose is to measure fairness for the default observed-only path without subgroup threshold adjustment.

It is marked:

- `valid_for_reporting = True`

## 27. Fairness Mode: `observed_only_equalized_fnr`

This is the current primary fairness mode and the default CLI mode.

### 27.1 Not a Single-Step Procedure

It is not a single threshold-fitting call. It is implemented as a more complex seed-aggregated nested audit procedure.

Its main goals are:

- learn group-specific thresholds
- prioritize FNR/FPR parity-ratio behavior
- but keep the final headline project claim tied to mean FNR disparity

### 27.2 Core Constants

- `FAIRNESS_PRIMARY_FNR_GAP_TARGET = 0.15`
- `FAIRNESS_MIN_FNR_PARITY_RATIO = 0.80`
- `FAIRNESS_MIN_FPR_PARITY_RATIO = 0.80`
- reciprocal upper band `1.25`
- `FAIRNESS_MIN_GROUP_SCOREABLE_COVERAGE = 0.95`

### 27.3 Nested Configuration

`NESTED_OBSERVED_ONLY_FAIRNESS_CONFIG` includes:

- selection-audit positive and negative counts
- final-audit positive and negative counts
- `repeat_count = 4`
- calibration and report sizes
- `seed_count = 10`
- `seed_step = 37`

### 27.4 Internal Related Modes

Inside this branch, the code also constructs:

- `observed_only_equalized_fnr_single_split`
- `observed_only_equalized_fnr_repeated_dev`
- `observed_only_equalized_fnr_single_seed_nested`
- `observed_only_equalized_fnr` (the final seed-aggregated mode)

The final seed-aggregated mode is the main one used as the primary fairness result.

### 27.5 Threshold Optimization

`_optimise_equalized_fnr_thresholds(...)` searches for per-group thresholds using calibration scores. The optimization attempts to bring FNR/FPR parity ratios toward the desired band while still respecting balanced-accuracy considerations.

### 27.6 Seed-Aggregated Final Mode

For each seed, the code constructs:

- development repeats
- a selection audit
- a final audit

Thresholds are fitted on development/calibration data, frozen, and only then scored on the final audit.

Then, across multiple seeds, the code aggregates:

- average per-group `tp/tn/fp/fn`
- mean FNR disparity
- mean FPR disparity
- mean FNR parity ratio
- mean FPR parity ratio
- lower-tail summaries
- bootstrap confidence intervals
- permutation-test output
- pass rate
- stability diagnostics

### 27.7 Two-Layer Fairness Semantics

This mode intentionally has two different fairness verdict layers.

#### Primary Reportable Fairness Indicator

`primary_fnr_assessment`

- metric: `seed_aggregated_mean_fnr_disparity`
- target: `<= 0.15`

This is the course-aligned primary reportable fairness claim.

#### Supplementary Robustness Stress Test

`additional_robustness_stress_test`

This is stricter and includes:

- lower-tail FNR parity ratio
- lower-tail FPR parity ratio
- coverage guardrail

It is supplementary, not the primary headline criterion.

### 27.8 Why the Export Can Show Both Pass and Fail

It is possible for:

- `primary_fairness_pass = true`

while

- the supplementary robustness stress test fails

This is not a contradiction. It is a deliberate two-level audit design.

## 28. Coverage Guardrail

All fairness modes are passed through `_apply_coverage_guardrail(...)`.

This checks whether each audited subgroup has sufficient scoreable coverage in the deployment-like BRFSS pool under the observed-only feature requirement:

- `BMI + Age + HighBP`

So fairness is not judged only by disparity. It is also judged by whether the fairness result is being reported on an acceptably scoreable subset of the intended deployment population.

## 29. Final Fairness Return Structure

`fairness_analysis(...)` returns:

- the result block for the requested `primary_mode`
- `fairness_mode`
- `mode_comparison`
- `deployment_missingness_audit`

`mode_comparison` contains all computed modes and marks them with:

- `valid_for_reporting = True/False`

Current marking:

- `observed_only` -> `True`
- `observed_only_equalized_fnr` -> `True`
- `observed_only_equalized_fnr_single_seed_nested` -> `False`
- `observed_only_equalized_fnr_repeated_dev` -> `False`
- `observed_only_equalized_fnr_single_split` -> `False`
- `marginalise` -> `False`

## 30. `results.json` Export Structure

The final export assembled by the pipeline contains top-level fields including:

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

### 30.1 `architecture`

Describes:

- auto routing
- fallback semantics
- abstention behavior
- override warnings

### 30.2 `risk_model_registry`

Lists both `full_bn` and `observed_only_bn` with:

- validation threshold
- validation metrics
- runtime role
- feature set
- metadata

### 30.3 `threshold_table`

Summarizes:

- validation-selected global thresholds
- fairness thresholds
- urgency thresholds

### 30.4 `reporting_policy`

Explains how to interpret:

- external validation
- urgency policy
- fairness policy

so that exported blocks are not conflated.

### 30.5 `demo_results`

Each demo case exports:

- `p_yes`
- `model_variant`
- `is_fallback_variant`
- `route_reason`
- provenance metadata
- `urgency`
- `decision`
- `eu`
- `eu_scores`
- `initial_state`
- `followup_policy_context`
- `policy_iterations`
- `trajectory_note`
- `representative_trajectory`

## 31. Summary of Major Runtime Branches

If the full project must be remembered as a branch tree, it can be summarized as follows.

### A. Program Entry Branches

- fairness mode
  - `observed_only`
  - `observed_only_equalized_fnr`
- risk model
  - `auto`
  - `full_bn`
  - `observed_only_bn`

### B. Diagnostic Branches

- `auto`
  - complete evidence -> `full_bn`
  - observed-only support plus at least one richer feature -> `full_bn`
  - strictly observed-only -> `observed_only_bn`
  - insufficient evidence -> abstain
- `full_bn`
  - force the primary path
- `observed_only_bn`
  - force the fallback path

### C. Coordinator Branches

- `DoNothing`
- `MonitorHome`
- `SeeGP`
- `SeeDoctor`

### D. MDP Branches

- `DoNothing` -> no MDP
- `RequestMoreEvidence` -> no MDP
- `SeeGP` / `SeeDoctor` -> no MDP
- `MonitorHome` -> run a case-conditioned MDP

### E. Fairness Branches

- BRFSS missing -> synthetic fallback
- BRFSS present
  - `observed_only`
  - `observed_only_equalized_fnr`
  - `marginalise` as internal comparison
  - plus internal derivative modes:
    - single split
    - repeated dev
    - single-seed nested
    - seed-aggregated final audit

### F. Primary-Evaluation Data Branch

- Mustafa present -> use Mustafa as primary evaluation
- Mustafa absent -> fall back to Pima holdout

### G. Demo Branches

- four Pima holdout representative decision cases
- one Mustafa observed-only representative case
- one illustrative abstention case

## 32. One-Sentence Current Main-Flow Summary

If the current main runtime flow must be summarized very compactly but still accurately:

> The program loads two Pima-trained diagnostic models, uses `auto` routing by default to prefer `full_bn` when richer evidence is available and `observed_only_bn` only for strictly observed-only cases, abstains when evidence is insufficient, passes the resulting diabetes-risk probability into a continuous expected-utility coordinator, and only for the `MonitorHome` branch solves a case-conditioned MDP to generate a representative seven-day follow-up trajectory; in parallel, it exports separate diagnostic, internal-reference, fairness, ablation, and walkthrough result blocks into `outputs/results.json`.

This is the current code-accurate description of the project's operational flow.
