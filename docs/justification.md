# DiabetesGuard Justification

**Project:** CS3263 Foundations of Artificial Intelligence, NUS AY2025/26

This document describes the current implementation on branch
`experiment-fairness-improvement`. It replaces the older hand-tuned narrative.

## 1. Scope And Source Of Truth

- The executable source of truth is the code under `src/diabetesguard/`.
- Runtime-fitted thresholds and exported fairness metadata are recorded in `outputs/results.json`.
- This document justifies the surviving design choices that are still fixed in code or fixed in the reporting protocol.
- It does not claim that every value is literature-derived. Where a value is heuristic or project-specific, that is stated explicitly.

## 2. Final System Architecture

The current final architecture is:

- `full_bn`: primary complete-evidence diagnostic path
- `observed_only_bn`: fallback path when only `BMI`, `Age`, and `HighBP/BP` are available
- `auto`: route to primary path when justified, route to fallback when only observed-only features exist, and abstain otherwise
- coordinator: convert `p_yes` into a triage action using expected utility
- MDP: generate a representative follow-up trajectory only for `MonitorHome` cases, re-solving the downstream policy using upstream risk/context

This architecture is more defensible than forcing one model to handle all evidence patterns,
because the code no longer pretends that `Glucose` and `FamilyHx` exist when they do not.

## 3. Feature Bucketing Still Fixed In Code

The BN feature buckets are still hardcoded and therefore require explicit justification.

### Glucose

- `< 100`: `Low`
- `100-125`: `Prediabetic`
- `126-155`: `High`
- `>= 156`: `VeryHigh`

Rationale:

- `100` and `126` follow standard fasting-glucose clinical cutoffs for normal and diabetes-range measurements.
- Splitting the upper diabetes range again at `156` is a project discretization choice that gives the fitted BN more resolution among clearly abnormal values. This split is heuristic rather than a formal clinical boundary.

### BMI

- `< 25`: `Normal`
- `25-29.9`: `Overweight`
- `30-34.9`: `Obese_I`
- `>= 35`: `Obese_II`

Rationale:

- `25` and `30` follow standard WHO overweight and obesity boundaries.
- `35` is a practical additional split to separate moderate from more severe obesity in the fitted BN. This extra split is a modeling choice, not a claim that BMI `35` is a universal diabetes boundary.

### Age

- `< 35`: `Young`
- `35-49`: `MidAdult`
- `50-64`: `OlderAdult`
- `>= 65`: `Senior`

Rationale:

- `35` is anchored to modern diabetes-screening practice, where screening starts around age 35 for many adults.
- `50` and `65` are project bucketing choices that create a clinically interpretable life-stage progression while keeping enough support per bucket in the fitted data.

### Blood Pressure

- `< 80`: `Normal`
- `80-89`: `Elevated`
- `>= 90`: `High`

Rationale:

- These thresholds track standard diastolic blood-pressure bands used to distinguish normal, elevated, and clearly hypertensive ranges.

### Family-History Proxy

- `DPF >= 0.5` is mapped to a binary hereditary-risk proxy

Rationale:

- BRFSS does not provide a true family-history field.
- The project therefore treats family-history handling outside Pima as proxy-based and does not claim literal recovery of true family history.
- The `0.5` cutoff is a project discretization choice, not a canonical clinical threshold.

## 4. Diagnostic Model Parameters Are Mostly Learned, Not Hand-Tuned

The previous justification narrative described hand-written logistic coefficients and a single
global threshold. That is no longer the current system.

Current state:

- `full_bn` uses fitted CPT-style parameters learned from split Pima data.
- `observed_only_bn` uses a fitted observed-feature scorer.
- Each runtime variant uses a validation-selected operating threshold.
- Exact threshold values should be read from `results.json`, not from this document.

Why this is more valid:

- train / validation / holdout separation is explicit
- runtime thresholds are chosen on held-out validation data rather than being fixed once by narrative convenience
- complete-evidence and observed-only variants are reported separately

The surviving fixed threshold in the codebase is `DEFAULT_THRESHOLD_BASELINE = 0.40`, but it is
only the baseline anchor for threshold search, not the sole runtime decision threshold.

## 5. Coordinator Design

The coordinator still contains explicit project design choices:

- the utility table over `DoNothing`, `MonitorHome`, `SeeGP`, and `SeeDoctor` is hand-designed
- user-constraint adjustments for cost, time, and low confidence are hand-designed
- urgency tier boundaries now use a conservative learned-policy design:
  - candidate thresholds are searched only in a conservative neighbourhood around the original `[0.20, 0.40, 0.65]`
  - candidates are compared against the default under repeated stratified out-of-sample evaluation on the Pima holdout
  - a learned candidate is adopted only if it matches or exceeds the default on repeated-CV mean accuracy, balanced accuracy, and specificity, and then wins on higher average selected expected utility
  - on the current run the selected thresholds are `[0.20, 0.40, 0.55]`

What is important about the current implementation:

- `risk_tier()` is now used only for the urgency label
- expected utility is not a step function at the tier boundary anymore
- the actual decision score is computed by piecewise-linear interpolation over the utility table as a continuous function of `p_yes`
- the active urgency thresholds used in a run should be read from `results.json`, not assumed from this document alone

Interpretation:

- the urgency labels are still project-policy bins rather than universal clinical cutoffs
- the utility table is still expert-designed rather than estimated from real treatment-outcome data
- but the current coordinator is methodologically stronger than the earlier hardcoded-only version because:
  - it no longer discards all probability mass near a cutoff
  - its active urgency thresholds now have to beat the default under repeated out-of-sample comparison rather than winning on a single noisy split

## 6. MDP Follow-Up Layer

The MDP remains a simplified downstream decision layer with these fixed project settings:

- discount factor `gamma = 0.90`
- horizon `7`
- action set: `DoGlucoseTest`, `LogSymptoms`, `LifestyleChange`, `BookGP`, `SeeDoctor`, `DoNothing`
- hand-designed transition and reward tables

Current justified interpretation:

- the MDP is only entered after a `MonitorHome` coordinator decision
- the downstream policy is re-solved per case using upstream `p_yes`, coordinator within-tier position, route confidence, and user constraints
- the exported output is a **representative most-likely trajectory** under that case-conditioned policy
- it is not a patient-specific guaranteed care plan and should not be described that way in the report

Why this wording matters:

- transitions are stochastic
- the export routine advances by repeatedly taking the highest-probability successor state
- the state space is still simplified, but the downstream policy now inherits more of the upstream case context instead of collapsing every `MonitorHome` case in the same tier to one shared rollout
- so the output is best understood as an illustrative rollout of the policy logic

## 7. Fairness Protocol

The current reportable fairness path is:

- mode: `observed_only_equalized_fnr`
- risk path: observed-only fallback scorer
- audited groups: BRFSS-derived `Young_Mixed`, `Middle_Mixed`, `Senior_Mixed`
- canonical course-facing pass field: `primary_fairness_pass`
- legacy alias retained for compatibility: `fair`
- primary audited pass rule: mean subgroup `FNR disparity <= 0.15`
- deployment guardrail: minimum subgroup observed-feature coverage must also pass
- stricter supplementary audit: parity-ratio stress testing and additional uncertainty summaries

Important scope limits:

- the fairness claim is only about these three audited age-group slices on the BRFSS-derived observed-feature audit setup
- it is not a blanket claim of fairness for all demographic partitions
- the audit uses balanced case-control subgroup samples for threshold fitting and final audit, so thresholded rates are not deployment-prevalence estimates

This is why the README and report must name the audited groups explicitly when presenting a fairness pass, and should prefer the term `primary_fairness_pass` over the older generic `fair` label.

## 8. Imputation Role

Imputation still exists, but only as sensitivity analysis.

Current justified role:

- `conditional_soft_impute` and `conditional_multiple_impute` remain available for robustness checks
- they are not the primary reportable fairness path
- they should not be presented as the main deployment mechanism

This change makes the project more defensible because BRFSS lacks key complete-evidence variables,
and the final reportable fairness claim no longer depends on treating imputed values as if they were observed.

## 9. Reproducibility Choices

To improve final-submission reproducibility:

- `requirements.txt` now pins `scikit-learn==1.8.0`
- exact runtime thresholds and audit metadata should be regenerated and read from `outputs/results.json`

Residual limitation:

- some outputs remain data- and split-dependent by design, so the report should cite exported run artifacts rather than paraphrasing threshold values from memory.

## 10. What We Explicitly Do Not Claim

For final submission clarity, the project should not claim that:

- fairness holds for arbitrary subgroup definitions beyond the audited BRFSS age groups
- the representative MDP trajectory is a personalized guaranteed care pathway
- family history is directly observed or fully recovered in BRFSS
- all fixed values are evidence-derived from literature

The stronger and defensible claim is:

- the final project uses a split-aware diagnostic pipeline, a continuous-EU coordinator, a case-conditioned representative follow-up MDP rollout, and a clearly scoped observed-only fairness audit with explicit caveats.

For final report drafting and defense preparation, this document should be read together with:

- `docs/report_preparation/claim_scope.md`
- `docs/report_preparation/limitations_and_safe_wording.md`
- `docs/report_preparation/defense_qna.md`

## References

1. American Diabetes Association Professional Practice Committee. Standards of Care in Diabetes.
2. World Health Organization. Obesity: Preventing and Managing the Global Epidemic.
3. Whelton PK, et al. 2017 ACC/AHA blood pressure guideline.
4. Sutton RS, Barto AG. Reinforcement Learning: An Introduction.
