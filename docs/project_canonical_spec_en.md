# DiabetesGuard Canonical Specification (Single Source of Truth)

This document is the authoritative project specification for report writing, presentation preparation, and defense alignment.
If any secondary material conflicts with this file, align to this file and then verify against code and `outputs/results.json`.

---

## 1) System Identity

DiabetesGuard is a split-aware, multi-stage diabetes decision-support prototype with four layers:

1. **Diagnostic layer**: estimate diabetes risk.
2. **Decision layer**: map risk to an immediate action using expected utility.
3. **Follow-up layer**: generate a representative MDP trajectory only for a specific branch.
4. **Evaluation and fairness layer**: run separate, scoped audits and export reporting artifacts.

It is **not** a single monolithic predictor and **not** an end-to-end jointly optimized clinical policy.

---

## 2) Canonical Main Flow (What the program does)

Default run:

```bash
python -m src.diabetesguard
```

Entrypoint: `src/diabetesguard/__main__.py`  
Orchestrator: `src/diabetesguard/pipeline.py::run_full_pipeline`

Execution order:

1. Build and solve a context-free reference MDP.
2. Build diagnostic model object (`BayesianNetwork`).
3. Run primary diagnostic evaluation (`PRIMARY_EVAL_CASES`).
4. Run internal holdout diagnostic evaluation (`PIMA_HOLDOUT_CASES`).
5. Run fixed complete-evidence internal reference evaluation (`full_bn` on Pima holdout).
6. Calibrate urgency thresholds from holdout score-label pairs.
7. Run ablation study.
8. Run fairness analysis.
9. Build demo cases and execute BN -> Coordinator -> conditional MDP flow per case.
10. Run Mustafa OOD block when primary evaluation is not already Mustafa.
11. Assemble and export `outputs/results.json`.

---

## 3) Runtime Interface Contract

CLI flags (current code):

- `--fairness-mode` in `{observed_only, observed_only_equalized_fnr}`
- `--risk-model` in `{full_bn, observed_only_bn, auto}`

Defaults:

- `fairness_mode = observed_only_equalized_fnr`
- `risk_model = auto`

---

## 4) Data Role Contract

Paths are defined in `src/diabetesguard/paths.py`.

- `data/raw/diabetes.csv` (Pima)
  - model fitting and threshold selection
  - internal holdout reference
  - urgency-threshold calibration source
- `data/raw/diabetes_012_health_indicators_BRFSS2015.csv` (BRFSS)
  - fairness audit only
- `data/raw/diabetes_prediction_dataset.csv` (Mustafa)
  - external validation for partial-observation pathway
  - preferred primary evaluation source when available

This separation is part of the methodology and must be preserved in all explanations.

---

## 5) Diagnostic Layer Contract (`bn.py`)

Supported risk models (`SUPPORTED_RISK_MODELS`):

- `full_bn` (primary complete-evidence path)
- `observed_only_bn` (strict observed-only fallback path)
- `auto` (default routing policy)

### 5.1 Auto-routing policy (canonical behavior)

`auto` resolves as:

1. `full_bn` if complete evidence is available.
2. `full_bn` if `BMI/Age/BP` are present and at least one of `Glucose` or `FamilyHx` is present.
3. `observed_only_bn` only when case is strictly observed-only (`BMI/Age/BP`) without richer evidence.
4. `insufficient_evidence` otherwise (abstention).

### 5.2 Abstention contract

When insufficient evidence is detected:

- no diagnostic probability is issued
- status is `insufficient_evidence`
- recommended next step requests additional evidence collection

### 5.3 Diagnostic output contract

Normal output includes:

- `p_yes`, `p_no`
- `model_variant`
- `route_reason`
- `confidence`
- `top_drivers` (when enabled)

Threshold table includes both model variants and is exported.

---

## 6) Decision Layer Contract (`coordinator.py`)

Action set:

- `DoNothing`
- `MonitorHome`
- `SeeGP`
- `SeeDoctor`

Key semantics:

- Urgency labels (`Low/Moderate/High/Critical`) are explanatory bins.
- Actions are selected by expected utility as a **continuous** function of `p_yes`.
- Continuous expected utility uses piecewise-linear interpolation (`np.interp`) over utility table tier centers.

Default urgency thresholds:

- `[0.20, 0.40, 0.65]` (baseline in code)

Selected operational thresholds are learned by conservative repeated-CV selection and exported in `results.json`.

---

## 7) Follow-up Layer Contract (`mdp.py` + `pipeline.py`)

MDP is not universal. It is branch-conditional:

- Run MDP only when coordinator decision is `MonitorHome`.
- Do not run MDP for `DoNothing`, `SeeGP`, `SeeDoctor`, or `RequestMoreEvidence`.

MDP properties:

- fixed action space (`ACTION_NAMES`)
- value iteration with `GAMMA = 0.90`
- case-conditioned transition/reward build via follow-up context
- exported trajectory is a **representative most-likely rollout**, not a guaranteed individualized care plan

---

## 8) Evaluation and Fairness Contract (`evaluation.py`)

### 8.1 Diagnostic evaluation blocks (must stay separated)

1. `metrics` (primary evaluation block)
2. `internal_holdout_metrics` (requested runtime path on Pima holdout)
3. `internal_complete_evidence_metrics` (fixed `full_bn` reference on Pima holdout)

Never conflate these blocks in claims.

### 8.2 Ablation

`ablation_study(...)` provides comparison to a simpler baseline.
Use as supporting evidence, not as replacement for the main pipeline.

### 8.3 Fairness modes and reporting scope

Fairness core function accepts:

- `observed_only`
- `observed_only_equalized_fnr` (default and primary report mode)
- `marginalise` (internal comparison mode)

Reporting policy:

- `observed_only_equalized_fnr` is the primary fairness headline.
- Internal comparison modes are exported in `mode_comparison` and may be marked non-reportable.
- Coverage guardrails and scoped subgroup definitions are part of validity boundaries.

Primary fairness decision fields:

- `primary_fairness_pass`
- `primary_fnr_assessment`
- `additional_robustness_stress_test` (supplementary stricter check)

---

## 9) Export Contract (`outputs/results.json`)

The exported object is the canonical artifact for final numbers and claims.
Core top-level keys include:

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
- `ood_mustafa`
- `v_star`, `policy`
- `demo_results`

Any report number should be sourced from this artifact, not from memory.

---

## 10) Claim Policy (What can and cannot be claimed)

### 10.1 Defensible claims

- Split-aware diagnostic architecture with explicit abstention.
- Continuous-EU coordinator separating urgency labels from action selection.
- Case-conditioned representative MDP follow-up for `MonitorHome` branch.
- Scoped fairness audit on observed-only pathway with explicit boundaries.
- Separated evaluation roles (primary, holdout, complete-evidence reference).

### 10.2 Non-defensible claims

- End-to-end jointly optimized policy.
- Full external validation of complete-evidence path.
- Universal fairness across all populations or all downstream decisions.
- Personalized or guaranteed clinical care planning from MDP output.
- One-to-one mapping from urgency label to action.

---

## 11) Standard Language for Report and Presentation

Use:

- "split-aware multi-stage decision-support prototype"
- "observed-only fallback pathway"
- "explicit abstention under insufficient evidence"
- "continuous expected-utility action selection"
- "representative follow-up trajectory"
- "scoped fairness audit"

Avoid:

- "clinically deployed policy"
- "globally fair pipeline"
- "personalized treatment plan"
- "end-to-end optimized system"
- "`Moderate` urgency means `MonitorHome`"

---

## 12) One-Paragraph Canonical Description

DiabetesGuard is a split-aware multi-stage prototype that routes complete-evidence and observed-only cases through different diagnostic paths, abstains when evidence is insufficient, maps risk to action through continuous expected utility, and runs a case-conditioned MDP only for the `MonitorHome` branch to produce a representative trajectory. It exports separated diagnostic, holdout-reference, fairness, ablation, and walkthrough result blocks into `outputs/results.json`, and all final claims are explicitly scoped to those audited settings rather than framed as universal clinical guarantees.

---

## 13) Maintenance Rule

Whenever `__main__.py`, `pipeline.py`, `bn.py`, `coordinator.py`, `mdp.py`, or `evaluation.py` changes:

1. update this specification,
2. regenerate `outputs/results.json`,
3. re-check report/presentation wording against Sections 10 and 11.

