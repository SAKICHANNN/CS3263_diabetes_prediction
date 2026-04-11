# DiabetesGuard Defense Reference

This document is an oral-defense companion to the canonical project reference. It is not a report chapter and not a full technical specification. Its purpose is to help the team explain the project clearly, consistently, and defensibly during presentations, demos, and Q&A.

It is aligned to the current implementation and current canonical export artifact:

- `docs/diabetesguard_canonical_project_reference.md`
- `outputs/results.json`

## 1. The 30-Second Answer

If asked what the project is in one short answer:

> DiabetesGuard is a split-aware, multi-stage diabetes decision-support prototype. It estimates diabetes risk using a complete-evidence primary model when richer clinical evidence is available, falls back to an observed-only scorer when only deployment-style variables are present, and abstains when neither route is justified. A continuous expected-utility coordinator then selects one of four immediate actions, and only `MonitorHome` cases trigger a case-conditioned MDP that produces a representative follow-up trajectory. We evaluate the system separately on external observed-only validation, internal complete-evidence reference performance, and a scoped observed-only fairness audit.

That answer is the safest concise summary and should remain stable.

## 2. The 2-Minute Story

If asked to explain the project a bit more fully:

1. The project addresses a realistic partial-information problem. Some cases have richer evidence such as glucose and family-history proxy information, while other deployment-style cases only have age, BMI, and a coarse blood-pressure proxy.
2. Instead of pretending every case has the same features, the system uses split-aware routing. Complete or near-complete evidence goes to the primary `full_bn` path, strictly observed-only cases go to the `observed_only_bn` fallback path, and unsupported evidence patterns trigger abstention.
3. The risk score is not the final output. A coordinator converts it into one of four immediate actions using continuous expected utility rather than a rigid label snap.
4. Only `MonitorHome` cases then go into a simplified case-conditioned MDP that produces a representative follow-up trajectory.
5. Evaluation is intentionally separated by role. The strongest external result is on the observed-only Mustafa pathway, the complete-evidence reference is internal on Pima, and fairness is audited only on the observed-only BRFSS pathway.

## 3. The Main Claim

If the defense needs one central project claim, use this:

> The main contribution of DiabetesGuard is not a single high-performing classifier in isolation, but a more defensible multi-stage pipeline that separates complete-evidence diagnosis, observed-only fallback, abstention, action selection, representative follow-up planning, and scoped fairness auditing.

This is stronger and safer than claiming clinical readiness or universal fairness.

## 4. The Core Architecture

The architecture can be explained in four layers:

### 4.1 Diagnostic Layer

- `full_bn`
  - primary complete-evidence path
- `observed_only_bn`
  - strictly observed-only fallback path
- `auto`
  - default routing and abstention policy

### 4.2 Coordinator Layer

- receives `P(T2DM = Yes)`
- outputs one of:
  - `DoNothing`
  - `MonitorHome`
  - `SeeGP`
  - `SeeDoctor`

### 4.3 Follow-Up Layer

- only active for `MonitorHome`
- uses a case-conditioned MDP
- outputs a representative trajectory, not a personalized treatment plan

### 4.4 Responsible-AI / Evaluation Layer

- external observed-only validation
- internal complete-evidence reference
- urgency-threshold calibration
- ablation
- scoped fairness audit
- real-case walkthroughs

## 5. What To Emphasize In The Defense

These are the strongest points to emphasize:

- The project is evidence-aware rather than feature-agnostic.
- The system explicitly abstains under insufficient evidence.
- The coordinator is a real decision layer, not just a relabeled classifier threshold.
- The MDP is scoped and honestly described as representative follow-up.
- Fairness is framed narrowly and responsibly.
- The demo cases are tied to actual evaluation rows rather than entirely handwritten personas.

## 6. What Not To Overclaim

Avoid saying:

- "We built a full clinical Bayesian network."
- "The system is externally validated end-to-end under complete evidence."
- "The MDP gives a personalized treatment plan."
- "The project is fair for all groups."
- "The fairness audit proves the whole system is fair."
- "The coordinator directly maps urgency labels to actions."

Safer alternatives:

- "fitted CPT-style BN-style primary model"
- "external validation of the observed-only pathway"
- "representative follow-up trajectory"
- "scoped observed-only fairness audit"
- "continuous expected-utility coordinator"

## 7. The Most Important Runtime Logic

If asked how the system behaves operationally:

1. The system receives a case.
2. Under `auto`, it checks the available evidence pattern.
3. If complete evidence is present, it uses `full_bn`.
4. If the case is strictly observed-only, it uses `observed_only_bn`.
5. If neither route is justified, it abstains and asks for more evidence.
6. If a probability is available, the coordinator converts it into an immediate action.
7. If the chosen action is `MonitorHome`, the MDP generates a representative follow-up trajectory.
8. Otherwise, no MDP trajectory is produced.

That is the main runtime flow.

## 8. The Most Important Numbers

The current canonical numbers from `outputs/results.json` are:

### 8.1 External Observed-Only Mustafa Validation

- Accuracy: `0.725`
- Sensitivity: `1.000`
- Specificity: `0.450`
- AUC: `0.8729`
- PR-AUC: `0.8774`
- Brier: `0.1604`

### 8.2 Internal Complete-Evidence Pima Reference

- Accuracy: `0.650`
- Sensitivity: `0.4333`
- Specificity: `0.8667`
- AUC: `0.7701`
- PR-AUC: `0.7258`
- Brier: `0.2332`

### 8.3 Urgency Thresholds

- default: `[0.20, 0.40, 0.65]`
- selected: `[0.20, 0.40, 0.55]`

### 8.4 Fairness

- `primary_fairness_pass = true`
- primary `fnr_disparity = 0.132`
- overall balanced accuracy = `0.6642`
- supplementary stress test = `fail`

These are the numbers the defense should treat as current anchors.

## 9. How To Explain The Two Diagnostic Paths

If asked why there are two risk models:

> We have two diagnostic paths because the datasets and deployment-style evidence patterns are genuinely different. The primary `full_bn` path is for richer evidence, while the observed-only fallback path exists for cases where only age, BMI, and blood-pressure-like information are available. This is methodologically safer than pretending every case has the same information.

If asked why the external result is stronger on the fallback path:

> The external Mustafa dataset only supports the observed-only path. So the strongest external result is naturally an observed-only validation result, not a full-evidence validation of the entire architecture.

## 10. How To Explain Abstention

If asked why abstention exists:

> Abstention is a safety and honesty mechanism. When the evidence pattern is insufficient for either the complete-evidence path or the strictly observed-only fallback path, the system does not force a probability. It instead recommends collecting more evidence.

If asked whether abstention hurts usability:

> It may reduce coverage in some settings, but it improves methodological defensibility by preventing unsupported inference.

## 11. How To Explain The Coordinator

If asked what the coordinator adds beyond classification:

> The coordinator turns risk into action using expected utility. That matters because the best immediate action is not always equivalent to a single hard diagnostic threshold. The same risk region can imply different actions depending on utility structure and project constraints.

If asked whether urgency labels directly determine action:

> No. Urgency labels are an explanation layer. The actual action is selected by continuous expected utility.

## 12. How To Explain The MDP

If asked what the MDP does:

> The MDP is a simplified follow-up planning layer that is only used when the coordinator chooses `MonitorHome`. It reuses upstream context and produces a representative most-likely trajectory over a short horizon.

If asked whether it is a treatment planner:

> No. It is not a clinically validated individualized treatment planner. It is an illustrative project-designed follow-up model.

If asked why only `MonitorHome` uses the MDP:

> Because the other decisions already imply either no further immediate action or immediate escalation. The MDP is only useful for the intermediate follow-up case where there is something meaningful to plan.

## 13. How To Explain The Fairness Audit

If asked what the fairness claim really is:

> The fairness claim is intentionally narrow. We audit the observed-only pathway on BRFSS-derived age groups and use subgroup false-negative behavior as the main fairness lens. We do not claim fairness for the full downstream stack or for all demographic partitions.

If asked why fairness is not global:

> Because a broader claim would not be supported by the current data or implementation. The project is stronger when it keeps a defensible scope.

If asked why fairness can both pass and fail:

> There are two levels of fairness assessment. The primary project criterion is the mean FNR-disparity target, and that passes. A stricter supplementary parity-ratio stress test still fails. Those are intentionally separate statements rather than a contradiction.

## 14. How To Explain The Walkthrough Cases

If asked why the demo is credible:

> The main walkthrough cases are selected from real evaluation rows rather than being entirely invented personas. Each branch uses a median-probability representative case, which makes the demo more aligned with actual evaluation behavior.

If asked why there is still one illustrative abstention case:

> Because the evaluated datasets do not naturally provide a clean real example of the missing-evidence abstention pattern, so that one branch is still shown with an illustrative case.

## 15. Likely Examiner Questions And Short Answers

### 15.1 "Why did you not use one model for everything?"

Because the project explicitly treats heterogeneous evidence patterns as real rather than collapsing them into a single unsupported modeling assumption.

### 15.2 "Why call it a Bayesian network at all?"

Because the primary path still uses explicit conditional structure and exact marginalization over missing discrete states, but we should describe it accurately as a fitted CPT-style BN-style model rather than a general structure-learned BN.

### 15.3 "Why is the full-evidence result only internal?"

Because the available external dataset does not contain the richer features needed for the complete-evidence path.

### 15.4 "Why is sensitivity so high and specificity lower on Mustafa?"

Because the observed-only thresholding rule chosen for that deployment-style path yields a more recall-oriented operating point on the balanced external audit.

### 15.5 "Why keep the MDP if it is not clinically validated?"

Because it still contributes a coherent follow-up-planning illustration, as long as we describe it honestly as representative and scoped rather than personalized and clinical.

### 15.6 "Why not present the stricter fairness result as the main one?"

Because the project's primary reportable criterion is the scoped FNR-gap audit. The stricter parity-ratio bundle is retained as supplementary robustness information.

## 16. Longer Defense Answers For Tougher Questions

### 16.1 On Methodological Discipline

> One of the project's main strengths is that it became more defensible by narrowing claims and separating roles. We separated complete-evidence diagnosis from observed-only fallback, separated action selection from risk scoring, and separated representative follow-up from diagnostic inference. That makes the system less flashy, but more honest and easier to defend.

### 16.2 On Why The Project Is Still Coherent

> Even though the system is multi-stage, the layers are connected in a clear way. The diagnostic model outputs a calibrated risk estimate under the observed evidence pattern, the coordinator converts that probability into an action using explicit utilities, and the MDP only engages when the coordinator selects the one branch where short-horizon follow-up planning is meaningful.

### 16.3 On Fairness Scope

> We deliberately chose a narrower fairness story because that is what the data actually supports. The observed-only pathway is the pathway most relevant to deployment-style public-health features, so that is where the fairness audit is most defensible. A broader fairness claim would sound stronger but would be less credible.

## 17. Recommended Defense Phrasing

These are good phrases to use repeatedly:

- "split-aware diagnostic routing"
- "complete-evidence primary path"
- "strictly observed-only fallback path"
- "explicit abstention under insufficient evidence"
- "continuous expected-utility coordinator"
- "representative follow-up trajectory"
- "scoped observed-only fairness audit"
- "real-case representative walkthrough"
- "defensible scope rather than maximal claim"

## 18. Phrasing To Avoid

Avoid these phrases unless carefully corrected:

- "Our Bayesian network learned the full medical structure"
- "The MDP gives the treatment plan"
- "The fairness test proves the whole project is fair"
- "We externally validated the entire architecture"
- "Urgency directly determines the action"
- "The fallback path is just a backup copy of the main model"

## 19. A Good Final Closing Statement

If a defense answer needs to end with a strong but careful close:

> The main value of DiabetesGuard is that it is more methodologically defensible than a typical single-model classroom prototype. It separates evidence-aware diagnosis, action selection, representative follow-up, and scoped fairness auditing into a coherent pipeline, while also being explicit about what the current data and implementation do not justify us claiming.

## 20. The Safest Final Takeaway

If the team must leave the audience with one message, it should be:

> DiabetesGuard is not strongest when presented as a clinically complete AI system. It is strongest when presented as a carefully scoped, split-aware decision-support prototype whose design is more defensible precisely because it refuses to overclaim.
