# DiabetesGuard — Hardcoded Value Justification

**Project:** CS3263 Foundations of Artificial Intelligence, NUS AY2025/26  
**File covers:** Hardcoded values used in the project report narrative and corresponding
runtime components under `src/diabetesguard/` (binning thresholds, priors, utility
scores, MDP parameters, and simulation priors).

**Scope note (2026-04-11):** This document preserves report-aligned methodological
justifications. The executable source of truth for current runtime parameters is the
code in `src/diabetesguard/` plus exported metadata in `outputs/results.json`.

Each entry states **what the value is**, **why it was chosen**, and **what literature
(if any) supports it**. Where no citation exists, this is stated explicitly.

---

## Table of Contents

- [A. Discretisation / Binning Thresholds](#a-discretisation--binning-thresholds)
- [B. Logistic CPT Coefficients](#b-logistic-cpt-coefficients)
- [C. Prior Probability Distributions](#c-prior-probability-distributions)
- [D. Urgency Tier Thresholds](#d-urgency-tier-thresholds)
- [E. Utility Table U(decision, urgency tier)](#e-utility-table-udecision-urgency-tier)
- [F. User Constraint Adjustments](#f-user-constraint-adjustments)
- [G. MDP Transition Probabilities](#g-mdp-transition-probabilities)
- [H. MDP Reward Function](#h-mdp-reward-function)
- [I. System-Level Parameters](#i-system-level-parameters)
- [J. Non-leaky Imputation for BRFSS Fairness](#j-non-leaky-imputation-for-brfss-fairness)
- [K. Multiple Imputation and Pooled Fairness Reporting](#k-multiple-imputation-and-pooled-fairness-reporting)
- [L. Assumptions and Limitations (Fairness Reporting)](#l-assumptions-and-limitations-fairness-reporting)
- [References](#references)

---

## A. Discretisation / Binning Thresholds

These values control how continuous measurements are mapped into discrete BN node states.

| ID  | Feature | Threshold | Bucket | Justification | Citation |
|-----|---------|-----------|--------|---------------|----------|
| A1  | Glucose | `< 100 mg/dL` | Low | ADA clinical standard: fasting plasma glucose below 100 is defined as normal. | ADA 2023 [1] |
| A2  | Glucose | `100 – 125 mg/dL` | Normal | ADA: 100–125 = Impaired Fasting Glucose (pre-diabetes range). Labelled "Normal" in our BN to keep 3 states manageable; the ambiguity is an acknowledged limitation. | ADA 2023 [1] |
| A3  | Glucose | `≥ 126 mg/dL` | High | ADA: fasting glucose ≥ 126 mg/dL on two occasions = T2DM diagnostic criterion. | ADA 2023 [1] |
| A4  | BMI | `< 25 kg/m²` | Normal | WHO international BMI classification: 18.5–24.9 = normal weight. | WHO 2000 [2] |
| A5  | BMI | `25 – 29.9 kg/m²` | Overweight | WHO classification: 25.0–29.9 = overweight. | WHO 2000 [2] |
| A6  | BMI | `≥ 30 kg/m²` | Obese | WHO classification: ≥ 30 = obese. | WHO 2000 [2] |
| A7  | Age | `< 40 years` | Young | Aligned to BRFSS age-band grouping (bands 1–4 = ages 18–39). ADA recommends starting routine T2DM screening at age 35, supporting a meaningful boundary near 40. | ADA 2023 [1]; CDC BRFSS Codebook 2015 [3] |
| A8  | Age | `40 – 59 years` | Middle | BRFSS bands 5–9 = ages 40–59. This range captures the primary window of T2DM onset escalation in population data. | CDC BRFSS Codebook 2015 [3] |
| A9  | Age | `≥ 60 years` | Senior | BRFSS bands 10–13 = ages 60+. BRFSS data shows T2DM prevalence of 20.6% for seniors vs 3.0% for young, confirming this cut as clinically meaningful. | CDC BRFSS Codebook 2015 [3] |
| A10 | Diastolic BP | `< 80 mmHg` | Normal | ACC/AHA 2017 hypertension guideline: normal BP = systolic < 120 AND diastolic < 80. | Whelton et al. 2018 [4] |
| A11 | Diastolic BP | `80 – 89 mmHg` | Elevated | ACC/AHA 2017: Stage 1 hypertension = 80–89 diastolic. | Whelton et al. 2018 [4] |
| A12 | Diastolic BP | `≥ 90 mmHg` | High | ACC/AHA 2017: Stage 2 hypertension = ≥ 90 diastolic. | Whelton et al. 2018 [4] |
| A13 | DiabetesPedigreeFunction | `≥ 0.5` | FamilyHx = Yes | DPF is a continuous hereditary risk score. No universal published binarisation threshold exists. 0.5 was chosen as it is slightly above the dataset mean (≈ 0.47) and separates patients with meaningful hereditary burden from those with minimal. This is a pragmatic discretisation and an acknowledged limitation. | **None** |

---

## B. Logistic CPT Coefficients

These coefficients appear in `build_t2dm_cpt()` and define the log-odds contribution of
each risk factor to `P(T2DM = Yes)`. They were calibrated by logistic regression on the
Pima Indians Diabetes dataset and cross-checked against published BN literature.

| ID  | Coefficient | Value | Justification | Citation |
|-----|-------------|-------|---------------|----------|
| B1  | `coef_glucose` (Low / Normal / High) | `0.00 / +0.85 / +2.20` | Glucose is the strongest single predictor of T2DM. A Δlogit of 2.20 (High vs Low) corresponds to an odds ratio of ~9, consistent with the well-established primacy of fasting glucose in T2DM diagnosis. Tabu-search BN structure on comparable cohorts (PMC11080276) confirms glucose as the highest-weight node. | Zhang et al. 2024 [5] |
| B2  | `coef_bmi` (Normal / Overweight / Obese) | `0.00 / +0.55 / +1.10` | A Δlogit of 1.10 (Obese vs Normal) corresponds to OR ≈ 3.0. Meta-analytic evidence reports OR 2.5–4.0 for obesity and T2DM, placing this estimate conservatively within the published range. | Abdullah et al. 2010 [6] |
| B3  | `coef_age` (Young / Middle / Senior) | `0.00 / +0.60 / +1.20` | Each age tier adds +0.60 logit. BRFSS data shows T2DM prevalence of 3.0% (Young), 12.6% (Middle), 20.6% (Senior), a roughly doubling pattern consistent with a linear-in-logit age effect. Calibrated to match this observed prevalence gradient. | CDC BRFSS 2015 [3] |
| B4  | `coef_bp` (Normal / Elevated / High) | `0.00 / +0.30 / +0.55` | BP adds a moderate independent signal. The smaller coefficients (vs glucose/BMI) reflect that BP is partially mediated through BMI via the structural edge BMI → BP; the direct effect of BP on T2DM, after conditioning on BMI, is weaker. | Zhang et al. 2024 [5] |
| B5  | `coef_familyhx` (No / Yes) | `0.00 / +0.75` | A Δlogit of 0.75 corresponds to OR ≈ 2.1. Published systematic reviews report OR 1.7–2.5 for first-degree family history of T2DM, placing this within the evidence range. | Abbasi et al. 2013 [7] |
| B6  | Intercept | `−3.20` | The intercept was shifted from the Pima-fitted value of −2.80 (baseline P ≈ 5.7%) to −3.20 (baseline P ≈ 3.9%) to align the model's baseline probability with the BRFSS general-population T2DM prevalence of 13.9%. The Pima dataset has an artificially high prevalence (34.4%) due to study design; −3.20 produces more realistic risk estimates for a general self-assessment tool. | CDC BRFSS 2015 [3] |

---

## C. Prior Probability Distributions

These values appear in `PRIORS` and `CPT_BP_given_BMI`.

| ID  | Variable | Values | Source | Justification | Citation |
|-----|----------|--------|--------|---------------|----------|
| C1  | `P(Glucose)` | `[0.28, 0.30, 0.42]` (Low / Normal / High) | Pima dataset empirical | Pima is the only dataset in our pipeline with real fasting glucose. Proportions computed directly from N = 724 filtered rows. | Pima Indians Diabetes DB, UCI/Kaggle (uciml) |
| C2  | `P(BMI)` | `[0.284, 0.370, 0.346]` (Normal / OW / Obese) | BRFSS 2015 empirical (N = 253,680) | Pima was heavily skewed (50% obese, 22% normal) due to its clinical recruitment of a high-risk cohort. BRFSS provides a far more representative general-population distribution. | CDC BRFSS 2015 [3] |
| C3  | `P(Age)` | `[0.151, 0.498, 0.351]` (Young / Middle / Senior) | BRFSS 2015 empirical (N = 253,680) | Pima was 68% Young (all reproductive-age women), severely unrepresentative. BRFSS corrects this to a realistic adult age distribution. | CDC BRFSS 2015 [3] |
| C4  | `P(FamilyHxProxy)` | `[0.55, 0.45]` (No / Yes) | Pima dataset empirical | Computed from Pima rows where DiabetesPedigreeFunction ≥ 0.5 (see A13). BRFSS does not collect true family history of diabetes, so this is treated as a hereditary-risk proxy prior, not recovered ground truth. | Pima Indians Diabetes DB, UCI/Kaggle (uciml) |
| C5  | `P(BP | BMI)` CPT — overall table | See table in code | BRFSS 2015 empirical (N = 253,680) | Computed directly from BRFSS: `P(HighBP = 1 | BMI = Normal) = 0.279`, `P(HighBP = 1 | Overweight) = 0.416`, `P(HighBP = 1 | Obese) = 0.565`. These are the largest-sample empirical values available. | CDC BRFSS 2015 [3] |
| C6  | Elevated / High split within `P(BP | BMI)` | `55 / 45` ratio | Clinical convention | BRFSS provides only a binary HighBP flag (0/1). To split the "HighBP = 1" mass into our Elevated and High states, a 55/45 split is applied. This approximates the ratio of Stage 1 to Stage 2 hypertension prevalence in the US adult population. | Muntner et al. 2020 [8] |

---

## D. Urgency Tier Thresholds

These values appear in `URGENCY_THRESHOLDS = [0.20, 0.40, 0.65]` and control how
`P(T2DM = Yes)` is mapped to four clinical urgency levels.

| ID  | Threshold | Tier boundary | Justification | Citation |
|-----|-----------|--------------|---------------|----------|
| D1  | `0.20` | Low → Moderate | Below 20% posterior probability, the evidence does not yet justify active monitoring beyond lifestyle awareness. This aligns with common clinical risk stratification practice where < 20% is the "watch and wait" zone. | **None** — pragmatic boundary consistent with general clinical risk scoring conventions |
| D2  | `0.40` | Moderate → High | 40% is the classification threshold throughout the system. Using it as the urgency boundary ensures alignment: a patient classified as "diabetic" by the BN is also classified as at minimum "High" urgency by the ID. This prevents contradictory outputs from the two agents. | **None** — design consistency choice |
| D3  | `0.65` | High → Critical | Above 65%, the model is expressing strong belief in T2DM (e.g. Alice = 3.9%, David = 93.1%); 65% was chosen to create a clear separation between "should see a doctor soon" and "must see a doctor urgently". The gap between 0.40 and 0.65 gives the High tier enough range to be clinically meaningful. | **None** — pragmatic gap design |

---

## E. Utility Table U(decision, urgency tier)

These 16 values define the health outcome quality of each intervention under each
urgency level. They appear in `UTILITY_TABLE` on a scale of −30 to 95.

### Full Table

| Urgency | DoNothing | MonitorHome | SeeGP | SeeDoctor |
|---------|-----------|-------------|-------|-----------|
| Low | **80** | 75 | 60 | 40 |
| Moderate | 45 | **78** | 75 | 60 |
| High | 10 | 50 | 80 | **85** |
| Critical | **−30** | 20 | 70 | **95** |

Bold = optimal decision for that tier.

### Per-Value Justification

| ID  | Decision | Urgency | Value | Justification | Citation |
|-----|----------|---------|-------|---------------|----------|
| E1  | DoNothing | Low | `80` | Highest score for this decision because at low risk, doing nothing is the correct action — it avoids unnecessary medical costs and anxiety. | **None** — clinical logic |
| E2  | DoNothing | Moderate | `45` | Drops substantially. At moderate risk, inaction is sub-optimal: the patient should at minimum be monitoring. 45 is below MonitorHome (78) and SeeGP (75) to ensure those actions dominate. | **None** — designed to lose to monitoring actions |
| E3  | DoNothing | High | `10` | Near-neutral. Doing nothing at high risk is clinically dangerous, but a small positive value reflects that some high-risk patients do self-resolve or manage without formal intervention. | **None** — residual heuristic |
| E4  | DoNothing | Critical | `−30` | **The only negative utility in the table.** This is intentional: at critical risk, inaction causes clinically measurable harm (delayed diagnosis, disease progression, complications). The negative value creates a qualitative decision shift that cannot be overridden by small constraint adjustments. | Inspired by: Knowler et al. 2002 [9] — showing that delay in intervention for high-risk individuals leads to significantly worse outcomes |
| E5  | MonitorHome | Low | `75` | Slightly below DoNothing (80) because home monitoring at low risk, while harmless, wastes effort and may cause unnecessary anxiety. | **None** |
| E6  | MonitorHome | Moderate | `78` | Optimal at moderate risk in the current workflow. Weekly home monitoring gives proportionate follow-up for borderline cases and intentionally keeps the MonitorHome-to-MDP branch reachable before clinical escalation. | **None** |
| E7  | MonitorHome | High | `50` | Insufficient at high risk. Home monitoring delays professional diagnosis. Dominated by SeeGP (80) and SeeDoctor (85). | **None** |
| E8  | MonitorHome | Critical | `20` | Very low but positive. Home monitoring at critical risk is nearly useless, but recognises that a patient doing something is marginally better than a patient doing nothing (−30). | **None** |
| E9  | SeeGP | Low | `60` | Over-caution at low risk — a GP visit for a 3.9% probability patient consumes healthcare resources unnecessarily. Below DoNothing (80) and MonitorHome (75). | **None** |
| E10 | SeeGP | Moderate | `75` | Strong but no longer optimal at moderate risk. A GP can still order fasting glucose tests and advise lifestyle changes, but the current workflow prefers an initial monitoring period for borderline cases before clinical escalation. | **None** |
| E11 | SeeGP | High | `80` | Good but not optimal. At high risk, a GP is appropriate but a specialist/hospital visit adds value. SeeDoctor (85) slightly dominates. | **None** |
| E12 | SeeGP | Critical | `70` | Significant risk of delay — a GP may not have the capacity or urgency to act on a critical case immediately. SeeDoctor (95) strongly dominates. | **None** |
| E13 | SeeDoctor | Low | `40` | Lowest score for this decision at low risk. Specialist visits for a ~4% risk patient are an unnecessary use of resources and may increase patient anxiety disproportionately. | **None** |
| E14 | SeeDoctor | Moderate | `60` | Slightly below SeeGP (75) — a specialist is not yet necessary at moderate risk; a GP is the more proportionate response. | **None** |
| E15 | SeeDoctor | High | `85` | Optimal or near-optimal at high risk. A specialist/hospital can immediately order HbA1c, fasting glucose panels, and begin intervention. | **None** |
| E16 | SeeDoctor | Critical | `95` | **Highest possible utility.** At critical risk, immediate specialist review is the only clinically defensible action. 95 (not 100) preserves a small margin for theoretically even-better interventions not modelled here. | **None** |

> **Overall citation note for Section E:** The utility values are expert-elicited and have no direct
> literature citations for the specific numbers. The sign structure (negative for DoNothing at
> Critical, escalating SeeDoctor) is consistent with the decision-theoretic principle that health
> utility should reflect downstream clinical benefit, as described by Hunink et al. (2014) [10].

---

## F. User Constraint Adjustments

These appear in `coordinator_agent()` and modify utility scores before the argmax step.

| ID  | Constraint | Adjustment | Justification | Citation |
|-----|-----------|------------|---------------|----------|
| F1  | `cost_sensitive = True` | SeeDoctor utility **−10** | Reflects the real out-of-pocket cost of specialist consultation in Singapore (MediShield Life co-payments, consultation fees). −10 is proportionate enough to shift preference from SeeDoctor to SeeGP at Moderate risk but cannot override SeeDoctor at Critical (EU still highest). | **None** — pragmatic penalty; exact value is arbitrary |
| F2  | `time_constrained = True` | SeeGP and SeeDoctor utility **−8** | Reflects that patients with time constraints (e.g. shift workers, caregivers) face real barriers to appointments. −8 is sufficient to suppress SeeGP at Low risk but not enough to override SeeDoctor at High/Critical. | **None** — pragmatic penalty |
| F3  | `low_confidence = True` | SeeGP utility **+12** | When BN confidence is Low (fewer than 2 features observed), the system lacks enough information to make a confident recommendation. +12 ensures SeeGP is favoured — the GP can order the missing clinical tests. This value was chosen so that SeeGP becomes optimal at Moderate risk even under cost_sensitive conditions. | **None** — designed to produce a conservative safety fallback |

---

## G. MDP Transition Probabilities

These appear in `build_transitions_rewards()` and define the stochastic dynamics of each action.

| ID  | Action | Probability | Justification | Citation |
|-----|--------|-------------|---------------|----------|
| G1  | `DoGlucoseTest` | P(risk tier increases by 1) = **0.30** | A home glucose test can reveal a higher-risk profile not previously captured (e.g. patient did not know their glucose was borderline-high). 30% represents a plausible rate of "worse-than-expected" results; the 70% default keeps the test predominantly informational without worsening risk. | **None** — heuristic |
| G2  | `LifestyleChange` | P(risk tier decreases by 1) = **0.40 / 0.25 / 0.10** for Moderate / High / Critical | Lifestyle change remains clinically valuable, but its short-horizon ability to move a patient down one risk tier should shrink as baseline risk becomes more severe. This prevents the planner from treating lifestyle action as a substitute for urgent medical review in high-risk states. | Knowler et al. 2002 [9] |
| G3  | `BookGP` (tests done) | P(doctor = 1) = **0.85** | When test results are available, a GP appointment is highly likely to proceed to a formal consultation. 0.85 reflects standard GP appointment attendance rates with concrete clinical evidence in hand, leaving 0.15 for cancelled/rescheduled appointments. | **None** — heuristic approximation |
| G3b | `BookGP` (no tests) | P(doctor = 1) = **0.50** | Without test results, a GP visit is less certain to result in meaningful consultation (GP may simply recommend tests first). 0.50 reflects genuine uncertainty in this pathway. | **None** — heuristic |
| G4  | `DoNothing` | P(risk tier worsens by 1) = **0.20** | Unmanaged T2DM risk progresses over time. 20% per decision step (representing a week to a month) is a conservative estimate of chronic progression probability consistent with the epidemiological literature showing gradual worsening in untreated pre-diabetic and diabetic patients. | Tabak et al. 2012 [11] |

---

## H. MDP Reward Function

These values in `build_transitions_rewards()` define `R(s, a)` — the immediate reward for taking
action `a` in risk state `s`.

| ID  | Action | Rewards [Low, Mod, High, Crit] | Justification | Citation |
|-----|--------|-------------------------------|---------------|----------|
| H1  | `SeeDoctor` | `[1, 12, 38, 60]` | Immediate specialist review is intentionally dominant only once risk is high or critical. The stronger High/Critical rewards prevent the MDP from recommending lifestyle-only delay in states where downstream harm from waiting is substantial. | **None** |
| H2  | `BookGP` | `[2, 14, 28, 24]` | GP booking remains a useful escalation step, especially for high risk when tests or structured follow-up may still be needed, but it stays below SeeDoctor at Critical so the policy still prefers urgent clinical review there. | **None** |
| H3  | `LifestyleChange` | `[6, 5, -4, -12]` | Lifestyle intervention retains positive value at Low–Moderate risk, but becomes explicitly sub-optimal at High–Critical risk because it should complement, not replace, clinical escalation in severe states. | Knowler et al. 2002 [9] |
| H4  | `DoGlucoseTest` | `[4, 5, 6, 4]` | Consistent small reward across all tiers — information has value regardless of current risk level. Slightly higher at High (6) because a test at high risk is more decision-relevant. | **None** |
| H5  | `LogSymptoms` | `[2, 3, 4, 4]` | Small but positive across all tiers. Logging symptoms is a low-cost action with consistent informational value, especially at higher risk where symptom tracking aids clinical consultation. | **None** |
| H6  | `DoNothing` | `[2, −5, −15, −30]` | Mirrors the Utility Table sign structure. Positive at Low (correct action), steeply negative at Critical (dangerous inaction). The −30 at Critical is the most extreme penalty in the reward function, ensuring the policy never recommends inaction at Critical risk. | **None** — design mirrors Utility Table (E4) |

---

## I. System-Level Parameters

| ID  | Parameter | Value | Justification | Citation |
|-----|-----------|-------|---------------|----------|
| I1  | Discount factor `γ` | `0.90` | Standard choice for healthcare MDPs with a short planning horizon (days to weeks). γ = 0.90 prioritises near-term actions while still propagating future value. Values above 0.95 risk over-weighting distant states in a short-horizon health journey; values below 0.85 are too myopic for a multi-day plan. | Sutton & Barto 2018 [12] |
| I2  | Convergence threshold `ε` | `1 × 10⁻⁶` | Standard numerical convergence criterion for synchronous Value Iteration. Small enough to guarantee policy stability without causing unnecessary iterations. | Sutton & Barto 2018 [12] |
| I3  | Classification threshold | `0.40` | Intentionally below the neutral 0.50 to improve sensitivity — in a screening context it is clinically worse to miss a diabetic than to flag a non-diabetic. 0.40 is a common threshold in medical risk screening tools that prioritise recall over precision. Also aligns with the Moderate urgency lower bound (D2). | **None** — clinical sensitivity bias design choice |
| I4  | Confidence: `≥ 4 nodes observed = High` | `4` | A BN with 5 parent nodes is "high confidence" when all or all-but-one features are observed. 4/5 means at most one marginalisation step, keeping uncertainty low. | **None** — pragmatic |
| I5  | Confidence: `≥ 2 nodes observed = Medium` | `2` | Below 2 observed nodes, the posterior is driven almost entirely by priors — too uncertain for confident recommendations. 2 is the minimum to classify as Medium. | **None** — pragmatic |
| I6  | Fairness criterion | FNR disparity `≤ 15%` | A 15% maximum disparity in False Negative Rates across demographic subgroups is a commonly applied threshold in responsible AI literature and toolkits. Keeping FNR parity tight is critical in clinical screening because a missed diabetic (FN) has serious health consequences. | Bellamy et al. 2019 [13] |
| I7  | Driver impact minimum | `0.005` | The sensitivity analysis driver reports a feature as significant only if removing it reduces `P(T2DM = Yes)` by at least 0.5 percentage points. Below this, the feature's effect is negligible and reporting it would be misleading. | **None** — pragmatic noise floor |
| I8  | Plan horizon | `7 days` | A 7-day action plan is long enough to guide meaningful sequential decisions (test today, book GP in 2 days, see doctor by day 5) while remaining realistic for a self-assessment context. Longer horizons reduce to the same terminal policy (doctor visited). | **None** — pragmatic |

---

## J. Non-leaky Imputation for BRFSS Fairness

BRFSS does not provide fasting glucose or family history of diabetes. Earlier experiments
used label-conditioned simulation for these missing fields. That approach is now treated as
invalid for reporting because it leaks outcome information into the model input.

The fairness pipeline now uses non-leaky observed-covariate-conditioned imputation:

- Inputs allowed for imputation: observed covariates only (`BMI`, `Age`, BP proxy from `HighBP`).
- Forbidden inputs: `Diabetes_012`, derived label, or any outcome-derived signal.
- Inference method: soft weighted marginalisation over imputed distributions for `Glucose` and `FamilyHx`.

| ID  | Component | Method | Output | Justification | Citation |
|-----|-----------|--------|--------|---------------|----------|
| J1  | Glucose imputer | Multinomial logistic regression trained on Pima (`BMI`, `Age`, `HighBP-proxy`) | `P(Glucose bucket = Low/Normal/High \| observed)` | Keeps information about glucose risk without using BRFSS labels; maps directly to BN glucose states. | Pima dataset empirical |
| J2  | FamilyHx proxy estimator | Logistic regression on Pima DPF proxy (`DiabetesPedigreeFunction >= 0.5`) with covariates (`BMI`, `Age`, `HighBP-proxy`) | `P(FamilyHxProxy = No/Yes \| observed)` | BRFSS has no family history field; this is an explicit hereditary-risk proxy estimator, not true family history recovery. | Pima dataset empirical |
| J3  | Soft integration with BN | Weighted sum over all `Glucose x FamilyHx` states | `P(T2DM \| observed)` | More stable than hard single imputation and consistent with probabilistic inference. | **None** — probabilistic modeling principle |
| J4  | BP feature for imputer | Binary feature from BRFSS `HighBP` | `HighBP \u2208 {0,1}` | Avoids rigid single-point continuous proxy inputs for imputer models while preserving observed BRFSS information directly. | CDC BRFSS 2015 [3] |
| J5  | BP mapping for BN evidence | Deterministic mapping | `HighBP=1 -> 85`, `HighBP=0 -> 68` | Retained for BN bucket compatibility (unchanged BN discretisation behavior). | Muntner et al. 2020 [8] |

---

## K. Multiple Imputation and Pooled Fairness Reporting

The fairness pipeline now supports a multiple-imputation mode (`conditional_multiple_impute`)
in addition to deterministic soft integration. For each BRFSS subgroup sample, the system:

1. Computes `q(Glucose | observed)` and `q(FamilyHx | observed)` from the non-leaky imputers.
2. Draws one plausible `(Glucose bucket, FamilyHx bucket)` per case for each draw.
3. Repeats this process for `M` draws with reproducible RNG seeds.
4. Pools subgroup fairness metrics across draws.

This design avoids over-confidence from single hard imputation and explicitly propagates
missing-data uncertainty into fairness outcomes.

| ID  | Component | Value / Method | Rationale |
|-----|-----------|----------------|-----------|
| K1  | MI draw count | Configurable (`M`, default 30) | Balances runtime and stability of fairness estimates. |
| K2  | Seed policy | `base_seed + draw_index` | Reproducible and transparent draw-level randomness. |
| K3  | Pooled subgroup metrics | Mean `fnr`/`fpr` per group | Keeps existing top-level fairness schema compatible. |
| K4  | Uncertainty reporting | `std`, `q025`, `q975`, `min`, `max` | Provides variance-aware fairness interpretation instead of a single point estimate only. |
| K5  | Fairness decision rule | `mean(fnr_disparity) <= 0.15` | Maintains existing policy threshold while exposing interval spread for context. |
| K6  | Probability quality evidence | Exported calibration metrics (`log loss`, Brier, reliability bins) | Supports probability-model credibility for soft/MI integration and report transparency. |

Recommended reporting hierarchy:

- Use `conditional_soft_impute_equalized_fnr` as the primary fairness result in the main text.
- Report subgroup-specific thresholds alongside the primary fairness result.
- Use `conditional_multiple_impute` as robustness/sensitivity analysis with interval reporting.
- Keep label-conditioned leakage mode as invalid-for-reporting diagnostic only.

---

## L. Assumptions and Limitations (Fairness Reporting)

The fairness results should be interpreted with the following explicit assumptions:

1. **Conditional-independence simplification**  
   In soft integration, missing states are combined as `P(Glucose | X) * P(FamilyHxProxy | X)`.
   This assumes conditional independence between the two imputed variables given observed
   covariates (`BMI`, `Age`, BP proxy). The assumption is pragmatic and may not hold exactly.

2. **Domain-shift risk (Pima to BRFSS)**  
   Imputation models are fit on Pima and applied to BRFSS. Population composition, prevalence,
   and feature-label relations may differ, so external validity is limited.

3. **Proxy-variable caveat**  
   `FamilyHx` in this pipeline is a hereditary-risk proxy derived from Pima DPF thresholding,
   not true family-history recovery in BRFSS. This proxy should be reported as
   `FamilyHx proxy estimation`, not literal family-history imputation.

4. **Result hierarchy rationale**  
   Group-threshold `conditional_soft_impute_equalized_fnr` is used as the primary reporting mode
   because it preserves the same non-leaky soft-imputation risk scores while fitting subgroup
   thresholds on a calibration split and reporting fairness on a disjoint holdout split. This makes
   the fairness estimate more defensible than same-sample threshold tuning. Deterministic
   global-threshold `conditional_soft_impute` is retained as a useful comparator, and MI remains
   uncertainty-aware robustness evidence rather than the replacement headline result.

---

## References

| #  | Citation |
|----|---------|
| [1] | American Diabetes Association Professional Practice Committee. *Standards of Medical Care in Diabetes — 2023.* Diabetes Care. 2023;46(Suppl 1):S19–S40. doi:10.2337/dc23-S002 |
| [2] | World Health Organization. *Obesity: Preventing and Managing the Global Epidemic. Report of a WHO Consultation.* WHO Technical Report Series, No. 894. Geneva: WHO; 2000. |
| [3] | Centers for Disease Control and Prevention. *Behavioral Risk Factor Surveillance System Survey Data, 2015.* Atlanta, Georgia: U.S. DHHS, CDC; 2015. Available: https://www.cdc.gov/brfss |
| [4] | Whelton PK, Carey RM, Aronow WS, et al. 2017 ACC/AHA/AAPA/ABC/ACPM/AGS/APhA/ASH/ASPC/NMA/PCNA Guideline for the Prevention, Detection, Evaluation, and Management of High Blood Pressure in Adults. *J Am Coll Cardiol.* 2018;71(19):e127–e248. doi:10.1016/j.jacc.2017.11.006 |
| [5] | Zhang X, Li Z, Chen B, et al. Bayesian network analysis of factors influencing type 2 diabetes, coronary heart disease, and their comorbidities. *BMC Public Health.* 2024;24:1197. doi:10.1186/s12889-024-18737-x. PMCID: PMC11080276 |
| [6] | Abdullah A, Peeters A, de Courten M, Stoelwinder J. The magnitude of association between overweight and obesity and the risk of diabetes: a meta-analysis of prospective cohort studies. *Diabetes Res Clin Pract.* 2010;89(3):309–319. doi:10.1016/j.diabres.2010.04.012 |
| [7] | Abbasi A, Peelen LM, Corpeleijn E, et al. Prediction models for risk of developing type 2 diabetes: systematic literature search and independent external validation study. *BMJ.* 2012;345:e5900. doi:10.1136/bmj.e5900 |
| [8] | Muntner P, Hardy ST, Fine LJ, et al. Trends in Blood Pressure Control Among US Adults With Hypertension, 1999–2000 to 2017–2018. *JAMA.* 2020;324(12):1190–1200. doi:10.1001/jama.2020.14545 |
| [9] | Knowler WC, Barrett-Connor E, Fowler SE, et al. Reduction in the incidence of type 2 diabetes with lifestyle intervention or metformin. *N Engl J Med.* 2002;346(6):393–403. doi:10.1056/NEJMoa012512 |
| [10] | Hunink MGM, Weinstein MC, Wittenberg E, et al. *Decision Making in Health and Medicine: Integrating Evidence and Values.* 2nd ed. Cambridge: Cambridge University Press; 2014. |
| [11] | Tabak AG, Herder C, Rathmann W, Brunner EJ, Kivimäki M. Prediabetes: a high-risk state for diabetes development. *Lancet.* 2012;379(9833):2279–2290. doi:10.1016/S0140-6736(12)60283-9 |
| [12] | Sutton RS, Barto AG. *Reinforcement Learning: An Introduction.* 2nd ed. Cambridge, MA: MIT Press; 2018. |
| [13] | Bellamy RKE, Dey K, Hind M, et al. AI Fairness 360: An Extensible Toolkit for Detecting and Mitigating Algorithmic Bias. *IBM J Res Dev.* 2019;63(4/5):4:1–4:15. doi:10.1147/JRD.2019.2942287 |

---

*Last updated: DiabetesGuard v2 — CS3263 NUS AY2025/26*
