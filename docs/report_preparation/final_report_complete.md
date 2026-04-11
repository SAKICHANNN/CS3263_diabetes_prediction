# DiabetesGuard: A Split-Aware Multi-Stage Diabetes Decision-Support Prototype with Abstention, Representative Follow-Up, and a Scoped Fairness Audit

**Course:** CS3263 Foundations of Artificial Intelligence, NUS AY2025/26  
**Project:** Final report rewrite aligned to the current implementation and exported run artifacts  
**Canonical run artifacts:** `outputs/results.json`, `docs/justification.md`

## Abstract

DiabetesGuard is a multi-stage diabetes decision-support prototype designed for coursework rather than clinical deployment. The final system separates three responsibilities that are often conflated in smaller class projects: diagnostic risk estimation, triage decision selection, and downstream follow-up illustration. The diagnostic layer uses a split-aware `auto` policy that routes complete-evidence cases to a bucketised fitted primary model (`full_bn`), routes strictly observed-only cases to a continuous fallback scorer (`observed_only_bn`), and abstains when neither path is justified. The coordinator then converts the diagnostic probability into an action using a continuous expected-utility policy instead of a pure hard-threshold snap. For `MonitorHome` cases only, a case-conditioned Markov decision process (MDP) produces a representative follow-up trajectory. The final Responsible-AI claim is deliberately narrower than in earlier project versions: fairness is audited only on the observed-only pathway and only on three BRFSS-derived age groups.

On the current canonical run, external validation on the observed-only Mustafa pathway achieved AUC 0.873, PR-AUC 0.877, and Brier score 0.160 on a balanced case-control sample. The fixed complete-evidence internal reference on the Pima holdout achieved AUC 0.770, PR-AUC 0.726, and specificity 0.867. Conservative repeated cross-validation selected urgency thresholds `[0.20, 0.40, 0.55]`, which preserved the default binary escalation metrics while improving average selected policy utility. The primary fairness audit passed the project criterion on the three audited BRFSS age groups with mean false-negative-rate (FNR) disparity 0.132, while a stricter supplementary parity-ratio stress test still failed. The resulting system is more methodologically defensible than the earlier branch history, but it remains a split-aware prototype rather than an end-to-end clinically validated policy learner.

## 1. Introduction

Diabetes screening and triage are uncertainty-laden decision problems. Current standards still rely heavily on glucose-based diagnostic criteria, including fasting plasma glucose thresholds of 100-125 mg/dL for prediabetes and 126 mg/dL or higher for diabetes, while modern screening recommendations increasingly emphasize earlier adult assessment around age 35 rather than waiting for advanced disease presentation [1,2]. At the same time, real deployment settings often do not provide complete evidence. A richer internal dataset may contain glucose and family-history proxies, while broader public-health or external datasets may only expose age, body-mass index (BMI), and coarse hypertension information. A defensible AI system therefore needs to handle heterogeneous evidence rather than pretending that every case arrives with the same feature set.

The current version of DiabetesGuard was built around that observation. Instead of forcing a single model to absorb every missingness pattern, we separate the complete-evidence path from the strictly observed-only path, and we preserve an explicit abstention branch when evidence is too sparse to justify either route. This is paired with a triage layer that maps diagnostic risk to action through expected utility, and with a simplified downstream planning layer that illustrates follow-up logic for non-escalated cases.

The final report makes five contributions that are specific to the current codebase rather than to the historical `main` branch:

1. A split-aware diagnostic pipeline with a complete-evidence primary path, an observed-only fallback path, and explicit abstention.
2. A continuous expected-utility coordinator whose action selection is no longer a pure hard-threshold snap.
3. A case-conditioned MDP follow-up layer that is only triggered for `MonitorHome` cases and is reported as a representative trajectory rather than a guaranteed care plan.
4. A scoped fairness audit performed on the observed-only deployment pathway, avoiding the earlier overclaim that imputed complete-evidence rows should be treated as if they were directly observed.
5. A real-case-first walkthrough demo in which the main action branches are anchored to actual evaluation cases with exported provenance.

Just as importantly, the report also states what the project is not. DiabetesGuard is not a clinical deployment system, not an end-to-end jointly optimized policy, and not a universal fairness guarantee across all demographic partitions. These limits are not afterthoughts; they are part of the final submission's validity boundary.

## 2. Literature Review

### 2.1 Probabilistic Risk Modelling Under Partial Information

Bayesian networks are a natural starting point for decision support because they make uncertainty, conditional dependence, and missing-data marginalization explicit [3]. In medical settings, that transparency is often preferable to a purely opaque score when the evidence pattern itself matters. However, a class project can easily overstate what it has built. The current system therefore does **not** claim a fully structure-learned clinical Bayesian network. Instead, it uses a bucketised fitted primary model with Bayesian-network-style marginalization over missing discrete states. The conceptual lineage remains probabilistic graphical modelling [3], but the implementation is narrower and more transparent than the older project story.

### 2.2 Decision Analysis And Influence-Diagram Thinking

Influence diagrams were originally developed as compact graphical representations for decision problems under uncertainty [4], and later work showed how such diagrams can be evaluated algorithmically while preserving the decision-maker's information structure [5]. Influence diagrams have also been explicitly discussed in medical decision modelling, where their strengths include compactness, modularity, and interpretability [6]. The coordinator in DiabetesGuard should be understood in this lineage: it is influence-diagram-style in the sense that it combines beliefs and utilities to choose actions, but it is not a full general-purpose influence-diagram solver. The distinction matters, because it lets us cite the correct foundations without falsely claiming a more general implementation than the code actually contains.

### 2.3 Sequential Follow-Up And Dynamic Programming

The planning layer in DiabetesGuard is built on standard dynamic-programming and MDP ideas [7,8]. This is appropriate when actions have sequential consequences and when the problem can be described by a compact state space. At the same time, the project deliberately avoids claiming more than the model supports. The state definition is simplified, the transition and reward tables are hand-designed, and the exported sequence is a representative most-likely rollout, not a personalized clinical treatment plan.

### 2.4 Abstention, Fairness, And Evaluation Discipline

Refusing to predict under inadequate evidence has a long history in reject-option classification [9]. For a project like this, abstention is methodologically safer than silently imputing or marginalizing through unsupported evidence patterns. On the fairness side, the reportable audit is tied to equality-of-opportunity-style thinking, because the project's primary concern is subgroup false negatives on a diagnostic risk pathway [10]. To reduce optimistic selection bias in threshold tuning, the pipeline also uses disjoint splits and repeated cross-validation, which is consistent with the long-standing warning that naive cross-validation after model selection can yield biased error estimates [11]. Imputation remains available only as sensitivity analysis, consistent with the classic view that multiple imputation is useful for missing-data uncertainty but should not erase the distinction between observed and unobserved features [12]. Finally, fairness uncertainty is supplemented with permutation-test-style inference rather than being presented as a single deterministic pass/fail statement [13].

## 3. Methodology

### 3.1 Problem Formulation And Design Principles

The final system is intentionally multi-stage:

1. **Diagnostic layer:** estimate diabetes risk under the evidence pattern that is actually observed.
2. **Decision layer:** choose an action from `DoNothing`, `MonitorHome`, `SeeGP`, or `SeeDoctor` using expected utility.
3. **Follow-up layer:** for `MonitorHome` cases only, generate a representative seven-day trajectory that illustrates downstream policy logic.
4. **Responsible-AI layer:** audit the observed-only risk pathway on a scoped subgroup setting.

Three design principles shaped the final implementation:

- **Route by evidence, not by convenience.** The system should not behave as if glucose or family history were available when they are not.
- **Separate headline claims from sensitivity analyses.** Imputation, stress tests, and archived experimental modes remain useful, but they are not allowed to quietly become the main result.
- **Prefer defensible scope over maximal claims.** Where the current data and implementation support only a scoped statement, the report keeps that narrower statement.

### 3.2 Datasets And Split Protocol

The project uses three datasets, each with a different role.

| Dataset | Role in final system | Features used in final claim | Key caveat |
|---|---|---|---|
| Pima Indians Diabetes [14] | fitting, validation-threshold selection, internal holdout reference, urgency-threshold selection | glucose, BMI, age, blood pressure, DPF-derived family-history proxy | internal only; balanced validation and holdout splits are not prevalence-representative |
| BRFSS 2015 [15] | fairness auditing only | BMI, age, `HighBP` proxy | observed-only audit only; no direct glucose or family-history observation |
| Mustafa diabetes prediction dataset [16] | external validation of the partial-observation pathway | BMI, age, hypertension-derived BP proxy | balanced external case-control audit; not full-evidence validation |

For Pima, rows with physiologically invalid zeros in glucose, BMI, blood pressure, or age are removed before modelling. The remaining rows are split reproducibly with seed 2025 into a training pool plus disjoint balanced validation and holdout sets, each containing 60 positive and 60 negative cases. This split serves two purposes: fitting and threshold selection are separated from reporting, and the final report can distinguish internal complete-evidence reference performance from external partial-observation performance.

The BRFSS dataset is not used to fit the diagnostic models. In the final submission it is used only for fairness auditing on the observed-only route. This decision is central to the final project's validity: the report no longer treats imputed glucose or family history as if BRFSS had directly measured them.

The Mustafa dataset is used as an external validation set for the observed-only pathway. Because the final sampled audit is balanced at 60 diabetes-positive and 60 diabetes-negative cases, thresholded metrics such as accuracy, PPV, sensitivity, and specificity should be read as balanced-audit metrics rather than deployment-prevalence estimates.

### 3.3 Diagnostic Layer

#### 3.3.1 Feature representation

The primary path uses discrete feature buckets for interpretability and exact marginalization. The bucket boundaries are anchored where possible to widely used clinical thresholds:

- **Glucose:** `<100`, `100-125`, `126-155`, `>=156`. The first two cut points follow current ADA fasting-glucose thresholds for normal, prediabetes, and diabetes-range screening [1]. The split at 156 is a project-specific modelling refinement within the clearly abnormal range.
- **BMI:** `<25`, `25-29.9`, `30-34.9`, `>=35`. These bins align with standard adult BMI categories for healthy weight, overweight, obesity class 1, and class 2+ [17].
- **Blood pressure:** `<80`, `80-89`, `>=90` for diastolic blood pressure, aligned to the elevated / hypertension staging logic in the ACC/AHA guideline [18].
- **Age:** `<35`, `35-49`, `50-64`, `>=65`. The lower boundary is anchored to modern adult diabetes-screening practice at around age 35 [1,2]; the upper splits are project bucket choices introduced for interpretability and data support.

Family history is not directly observed in Pima, so the project uses a binary proxy derived from the diabetes pedigree function. Outside Pima, the report does **not** claim that true family history is observed or recoverable.

#### 3.3.2 Primary complete-evidence model

The `full_bn` path is best described as a **bucketised fitted CPT-style diagnostic model with BN-style exact marginalization**. Concretely, the pipeline:

1. fits a one-hot logistic model on the five discrete parent variables (`Glucose`, `BMI`, `Age`, `BP`, `FamilyHx`) using the Pima training split,
2. chooses the regularization strength on the Pima validation split using AUC and Brier score,
3. materializes the fitted conditional probability table \( P(\text{T2DM}=1 \mid \text{Glucose}, \text{BMI}, \text{Age}, \text{BP}, \text{FamilyHx}) \) over all bucket combinations,
4. estimates priors and a conditional \( P(\text{BP}\mid \text{BMI}) \) table with Laplace smoothing, and
5. performs exact summation over missing discrete states at inference time.

This is a more accurate description than the old report's structure-learning narrative. The current implementation does not learn an unrestricted BN graph. Instead, it fixes a small interpretable dependency structure and fits its parameters on disjoint data.

#### 3.3.3 Observed-only fallback model

The `observed_only_bn` path is a continuous logistic scorer over standardized `BMI`, `Age`, and `BloodPressure`. It exists for two reasons:

- some deployment-style settings provide only these observed variables, and
- the fairness audit must operate on features that BRFSS actually measures.

Its operating threshold is chosen on the disjoint Pima validation split rather than on the external evaluation set.

#### 3.3.4 Auto-routing and abstention

The default `auto` policy resolves the diagnostic route as follows:

- use `full_bn` when complete evidence is present,
- still use the primary path when `BMI`, `Age`, and `BP` are present together with at least one of `Glucose` or `FamilyHx`,
- use `observed_only_bn` only when the case is truly observed-only, and
- abstain otherwise.

This abstention behaviour is deliberate. It follows the spirit of reject-option classification [9] and is more honest than silently forcing a prediction through an unsupported evidence pattern.

On the current canonical run, the validation-selected operating thresholds are `0.398` for `full_bn` and `0.203` for `observed_only_bn`.

### 3.4 Coordinator Layer

The coordinator converts the diagnostic probability \(p_{\text{yes}}\) into one of four actions:

- `DoNothing`
- `MonitorHome`
- `SeeGP`
- `SeeDoctor`

Earlier versions of the project directly snapped the posterior into hard urgency bins and then tied action selection to those bins too rigidly. The current coordinator is stronger in two ways.

First, urgency labels (`Low`, `Moderate`, `High`, `Critical`) are now treated as an **explanation layer**, not as action labels. Second, expected utility is evaluated as a **continuous** function of risk by piecewise-linear interpolation over the utility table rather than by a pure step function at the tier boundaries. This reduces boundary artefacts and better preserves uncertainty near thresholds.

The urgency thresholds themselves are no longer accepted purely because they were historically hard-coded. Instead, the pipeline performs a conservative, baseline-aware search in a neighbourhood around the old thresholds `[0.20, 0.40, 0.65]`. Following the logic of split-aware model selection [11], a learned candidate is adopted only if it matches or exceeds the default on repeated cross-validated mean accuracy, balanced accuracy, and specificity on the Pima holdout, and only then wins by improving average selected expected utility. The current selected thresholds are `[0.20, 0.40, 0.55]`.

This should still be described honestly. The utility table is hand-designed, so the coordinator is a project policy layer rather than a learned clinical service standard. But it is now more defensible than the earlier purely hard-coded threshold story.

### 3.5 Follow-Up MDP Layer

The MDP layer is entered only after a `MonitorHome` decision. Its state space factorizes into:

- risk tier (4 levels),
- whether a key test has already been done,
- whether symptoms have been logged, and
- whether a clinician has already been seen.

This yields 32 states in total. Actions include `DoGlucoseTest`, `LogSymptoms`, `LifestyleChange`, `BookGP`, `SeeDoctor`, and `DoNothing`. Value iteration is used with discount factor \( \gamma = 0.90 \) and a seven-step horizon [7,8].

The key wording point is the following: the exported output is a **representative trajectory**, not a personalized treatment plan. The transition and reward tables are still project-designed. However, the current implementation is better aligned than older versions because the MDP is re-solved per case using upstream context, including:

- continuous diagnostic risk,
- within-tier position,
- whether the route was fallback,
- whether glucose has already been observed, and
- user constraint flags.

This is sufficient to support an illustrative follow-up story, but not to justify a claim of individualized clinical planning.

### 3.6 Fairness Audit

The final headline fairness audit is deliberately narrower than the archived versions of the project.

#### Primary audit setting

- **risk path:** observed-only fallback scorer
- **dataset:** BRFSS observed-feature-complete subgroup rows
- **audited groups:** `Young_Mixed`, `Middle_Mixed`, `Senior_Mixed`
- **headline criterion:** mean subgroup FNR disparity \( \le 0.15 \) plus a minimum scoreable-coverage guardrail

This choice is motivated by the equality-of-opportunity view that subgroup false negatives deserve explicit scrutiny in risk screening [10]. Importantly, the current report does not present this as a universal fairness guarantee. It is a scoped audit on a specific observed-only pathway and a specific subgroup set.

#### Threshold fitting and uncertainty

For each subgroup, thresholds are learned on repeated disjoint development splits and then frozen before final auditing. Multiple seed-defined final audits are aggregated, and supplementary uncertainty summaries are exported, including bootstrap intervals and a permutation-test-style inferential summary [13]. This is methodologically stronger than a single threshold fit on the same rows that are then used for the final fairness claim.

#### Imputation role

Imputation remains in the repository only as sensitivity analysis. Because BRFSS does not directly provide glucose or family history, the final report does not rely on imputed complete-evidence rows for its primary fairness statement. This separation is consistent with classical missing-data caution [12].

### 3.7 Real-Case Walkthrough Protocol

The final walkthrough demo is no longer a set of hand-written personas. Instead:

- the main `DoNothing`, `MonitorHome`, `SeeGP`, and `SeeDoctor` cases are chosen from the Pima holdout,
- the observed-only fallback example is chosen from the Mustafa external set, and
- each real case is selected as a median-probability representative within its decision branch.

Only the abstention example remains illustrative, because the evaluated datasets do not naturally provide a directly sampled missing-evidence row that triggers the abstention path cleanly. This change matters for presentation validity: the demo is now tied to the same evidence base as the actual evaluation protocol.

## 4. Results And Analysis

### 4.1 Diagnostic Performance

Table 1 reports the main diagnostic results from the current canonical run.

| Evaluation block | Dataset / pathway | Model variant | Accuracy | Sensitivity | Specificity | AUC | PR-AUC | Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| External partial-observation validation | Mustafa balanced audit | observed-only fallback | 0.725 | 1.000 | 0.450 | 0.873 | 0.877 | 0.160 |
| Internal holdout reference | Pima balanced holdout | full-evidence primary | 0.650 | 0.433 | 0.867 | 0.770 | 0.726 | 0.233 |

Two points are crucial here.

First, the strongest external result belongs to the **observed-only** pathway, not to the full-evidence pathway. This is because the Mustafa dataset does not provide glucose or family-history inputs, so the external result should be interpreted as validation of the partial-observation deployment route rather than of the primary complete-evidence route.

Second, the internal complete-evidence reference is more specific than sensitive at its selected threshold. That behaviour is not hidden in the final report. It reflects the chosen thresholding rule on the validation split and should be read as a conservative complete-evidence operating point rather than as universally optimal clinical screening behaviour.

### 4.2 Ablation Against A Simpler Baseline

The exported Naive Bayes ablation on the primary evaluation set produced:

- accuracy `0.525`
- sensitivity `0.050`
- specificity `1.000`
- AUC `0.836`
- PR-AUC `0.810`

Compared with the current structured primary/fallback setup, this ablation shows why thresholded operating behaviour matters. The Naive Bayes baseline still attains a respectable AUC, but at its selected threshold it becomes excessively conservative, identifying very few positives. The current pipeline therefore earns its improvement less from a dramatic ranking-AUC jump and more from a better operational trade-off under the selected thresholds.

### 4.3 Urgency-Threshold Selection

The urgency-threshold search selected `[0.20, 0.40, 0.55]`, replacing the older `[0.20, 0.40, 0.65]`.

On repeated cross-validated Pima-holdout comparison:

- mean accuracy remained `0.725`
- mean balanced accuracy remained `0.725`
- mean specificity remained `0.817`
- mean average selected expected utility improved from `80.276` to `80.834`

On the full holdout summary, the binary escalation confusion counts remained unchanged, but the selected thresholds slightly reallocated action mass from `SeeGP` to `SeeDoctor` near the upper end of the moderate-to-high region. This is exactly the kind of conservative improvement the selection rule was meant to permit: keep the default binary escalation behaviour intact unless a nearby threshold set offers a utility advantage without degrading the safeguard metrics.

### 4.4 Fairness Results

The fairness results should be read in two layers: the primary project criterion and the stricter supplementary stress test.

#### Primary scoped audit

On the observed-only BRFSS audit:

- `primary_fairness_pass = true`
- mean subgroup FNR disparity = `0.132`
- overall balanced accuracy = `0.664`

Per-group summaries were:

| Group | FNR | FPR | Audit sample size |
|---|---:|---:|---:|
| Young_Mixed | 0.288 | 0.336 | 150 |
| Middle_Mixed | 0.305 | 0.315 | 150 |
| Senior_Mixed | 0.385 | 0.385 | 150 |

The frozen subgroup thresholds were:

- `Young_Mixed = 0.190`
- `Middle_Mixed = 0.402`
- `Senior_Mixed = 0.571`

These numbers support a **scoped** claim: the project's primary FNR-gap target is met on the audited observed-only BRFSS setting.

#### Supplementary robustness stress test

The stricter parity-ratio stress test did **not** pass:

- FNR parity ratio = `0.681`
- FPR parity ratio = `0.730`
- both below the 0.80 guardrail

This is not a contradiction; it is a scope distinction. The final system passes its declared primary audit target but does not satisfy the stricter supplementary robustness rule. The report therefore presents fairness as a partial, scoped success rather than as a blanket downstream guarantee.

### 4.5 Walkthrough Cases

The current walkthrough set contains five real cases plus one illustrative abstention case:

| Walkthrough case | Provenance | `p_yes` | Urgency | Decision |
|---|---|---:|---|---|
| Real Holdout Case - DoNothing (`PimaHoldout#031_N`) | Pima holdout | 0.0749 | Low | DoNothing |
| Real Holdout Case - MonitorHome (`PimaHoldout#073_D`) | Pima holdout | 0.2035 | Moderate | MonitorHome |
| Real Holdout Case - SeeGP (`PimaHoldout#039_N`) | Pima holdout | 0.3354 | Moderate | SeeGP |
| Real Holdout Case - SeeDoctor (`PimaHoldout#057_D`) | Pima holdout | 0.6305 | Critical | SeeDoctor |
| Real External Observed-Only Case (`Mustafa#115_N`) | Mustafa external | 0.2155 | Moderate | MonitorHome |
| Illustrative Abstention Case | illustrative only | - | Deferred | RequestMoreEvidence |

The most informative case is the observed-only external example. It shows why the system needs layered logic: the diagnostic route is fallback rather than primary, the coordinator still chooses `MonitorHome`, and the MDP then begins its representative trajectory by prioritizing evidence acquisition. This is more insightful than a single scalar risk score because it makes the hand-off between layers explicit.

## 5. Discussion

The final version of DiabetesGuard is substantially more defensible than the archived `main`-branch report, but that improvement comes mostly from better methodological discipline rather than from claiming a fully clinical-grade AI system.

The largest strength of the project is **scope control**. The diagnostic layer no longer conflates complete-evidence and observed-only cases. The fairness story no longer relies on imputing unobserved features and then treating them as ground truth. The follow-up layer is no longer marketed as a personalized care plan. These changes do not make the project clinically complete, but they do make it academically cleaner and easier to defend.

A second strength is the project's handling of evaluation leakage. Threshold selection, fairness threshold fitting, and final reporting are separated much more carefully than in earlier versions. The urgency-threshold change from `0.65` to `0.55` is a good example: it was not adopted because it looked nicer on a demo case, but because it preserved repeated-CV safeguard metrics while improving selected expected utility on true evaluation cases.

A third strength is the decision to keep **real-case provenance** visible. Presentation cases often become hidden sources of overclaim in student projects. By tying the main walkthrough branches to actual holdout and external rows, the current system reduces the risk that the demo tells a different story from the evaluation protocol.

That said, the project still has important boundaries. The internal complete-evidence reference remains only internal. The external Mustafa result is useful, but it primarily validates the partial-observation route. The fairness result is encouraging within the scoped BRFSS audit, yet the stricter parity-ratio stress test still fails. These are not reasons to reject the system; they are reasons to phrase the final submission responsibly.

## 6. Limitations

The final submission should explicitly retain the following limitations.

### 6.1 Not End-To-End Jointly Optimized

The pipeline is sequential, not jointly learned. The diagnostic layer, coordinator, and MDP each optimize different local criteria. The hand-offs are now much better aligned than before, but the system is still not an end-to-end unified policy learner.

### 6.2 Fairness Is Scoped, Not Global

The fairness claim is limited to the observed-only BRFSS audit on three age-based groups. It is not a guarantee for all demographic partitions, all deployment populations, or the full downstream decision stack.

### 6.3 The MDP Output Is Illustrative

The MDP produces a representative most-likely trajectory for `MonitorHome` cases under a simplified state, transition, and reward model. It should not be presented as an individualized or clinically validated care pathway.

### 6.4 External Validation Mainly Reflects The Partial-Observation Path

Because the Mustafa dataset lacks glucose and family-history inputs, the strongest external results describe the fallback deployment route rather than the full-evidence primary path. The project therefore does not claim full external validation of the entire diagnostic architecture under complete evidence.

### 6.5 Urgency Labels Are Explanatory, Not Action Classes

The urgency bins help explain risk. They are not identical to the action categories, and the report should avoid statements such as "Moderate urgency means MonitorHome." Actions are selected by the continuous expected-utility policy, not by label equivalence.

## 7. Conclusion

The final version of DiabetesGuard should be understood as a split-aware decision-support prototype that combines:

- a fitted complete-evidence primary diagnostic path,
- a continuous observed-only fallback path,
- explicit abstention under insufficient evidence,
- a continuous expected-utility coordinator,
- a case-conditioned representative follow-up MDP rollout, and
- a scoped observed-only fairness audit.

Within that scope, the project makes a credible technical contribution. It demonstrates that a student AI system can become substantially more defensible by separating data roles, separating primary claims from sensitivity analyses, and refusing to overstate what each layer actually validates. The strongest reportable results are the external observed-only AUC of `0.873`, the real-case-first walkthrough pipeline, the conservative urgency-threshold improvement to `[0.20, 0.40, 0.55]`, and the scoped BRFSS fairness pass on the primary FNR-gap criterion. The strongest caveat is equally important: these results do not add up to a clinically deployed, end-to-end, universally fair policy. Presented with that honesty, however, the project is coherent, evidence-backed, and ready for final submission and defense.

## References

1. American Diabetes Association Professional Practice Committee for Diabetes. 2. Diagnosis and classification of diabetes: Standards of Care in Diabetes-2026. Diabetes Care. 2026;49(Suppl 1):S27-S49. doi:10.2337/dc26-S002.
2. US Preventive Services Task Force. Screening for Prediabetes and Type 2 Diabetes: US Preventive Services Task Force Recommendation Statement. JAMA. 2021;326(8):736-743. doi:10.1001/jama.2021.12531.
3. Pearl J. Probabilistic reasoning in intelligent systems: networks of plausible inference. San Mateo (CA): Morgan Kaufmann; 1988.
4. Howard RA, Matheson JE. Influence diagrams. In: Howard RA, Matheson JE, editors. Readings on the Principles and Applications of Decision Analysis. Vol 2. Menlo Park (CA): Strategic Decisions Group; 1984.
5. Shachter RD. Evaluating influence diagrams. Oper Res. 1986;34(6):871-882. doi:10.1287/opre.34.6.871.
6. Owens DK, Shachter RD, Nease RF Jr. Representation and analysis of medical decision problems with influence diagrams. Med Decis Making. 1997;17(3):241-262. doi:10.1177/0272989X9701700301.
7. Bellman R. Dynamic Programming. Princeton (NJ): Princeton University Press; 1959.
8. Puterman ML. Markov Decision Processes: Discrete Stochastic Dynamic Programming. New York: John Wiley & Sons; 1994. doi:10.1002/9780470316887.
9. Chow CK. On optimum recognition error and reject tradeoff. IEEE Trans Inf Theory. 1970;16(1):41-46. doi:10.1109/TIT.1970.1054406.
10. Hardt M, Price E, Srebro N. Equality of opportunity in supervised learning. In: Proceedings of the 30th International Conference on Neural Information Processing Systems; 2016 Dec 5-10; Barcelona, Spain. p. 3323-3331.
11. Varma S, Simon R. Bias in error estimation when using cross-validation for model selection. BMC Bioinformatics. 2006;7:91. doi:10.1186/1471-2105-7-91.
12. Rubin DB. Multiple imputation for nonresponse in surveys. New York: John Wiley & Sons; 1987.
13. DiCiccio C, Vasudevan S, Basu K, Kenthapadi K, Agarwal D. Evaluating fairness using permutation tests. In: Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining; 2020 Aug 23-27; Virtual Event. p. 1467-1477. doi:10.1145/3394486.3403199.
14. Smith JW, Everhart JE, Dickson WC, Knowler WC, Johannes RS. Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. In: Proceedings of the Symposium on Computer Applications in Medical Care; 1988; Washington, DC. Los Alamitos (CA): IEEE Computer Society Press; 1988. p. 261-265.
15. Centers for Disease Control and Prevention. BRFSS Survey Data & Documentation [Internet]. Atlanta (GA): CDC; 2025 [cited 2026 Apr 11]. Available from: https://www.cdc.gov/brfss/data_documentation/index.htm
16. iammustafatz. Diabetes prediction dataset [Internet]. Kaggle; [cited 2026 Apr 11]. Available from: https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset
17. Centers for Disease Control and Prevention. Adult BMI Categories [Internet]. Atlanta (GA): CDC; 2024 [cited 2026 Apr 11]. Available from: https://www.cdc.gov/bmi/adult-calculator/bmi-categories.html
18. Whelton PK, Carey RM, Aronow WS, Casey DE Jr, Collins KJ, Dennison Himmelfarb C, et al. 2017 ACC/AHA/AAPA/ABC/ACPM/AGS/APhA/ASH/ASPC/NMA/PCNA Guideline for the Prevention, Detection, Evaluation, and Management of High Blood Pressure in Adults. J Am Coll Cardiol. 2018;71(19):e127-e248. doi:10.1016/j.jacc.2017.11.006.
19. International Diabetes Federation. IDF Diabetes Atlas 11th edition [Internet]. Brussels: International Diabetes Federation; 2025 [cited 2026 Apr 11]. Available from: https://diabetesatlas.org/resources/idf-diabetes-atlas-2025/
