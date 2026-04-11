# Old Report Rewrite Map

Source reviewed:

- `docs/archive/DiabetesGuard_Project_Report_modified_v2.pdf`

Current full rewrite produced:

- `docs/report_preparation/final_report_complete.md`

High-level judgment:

- The old report structure is still usable.
- The old report content is not final-submission-safe as-is.
- The largest drifts are in methodology, evaluation protocol, fairness, urgency/coordinator semantics, MDP wording, and results.

## Sections That Can Mostly Survive In Structure

- Title page
- Team contribution page
- Table of contents
- Introduction section layout
- Literature review section layout
- Methodology section layout
- Results / Discussion / Conclusion section layout

These are still useful as a skeleton, but the content inside many subsections needs updating.

## Sections That Need Heavy Rewrite

### Abstract

Why rewrite:

- It still says evaluation used simulated patient profiles derived from Pima.
- It reports old AUC / convergence numbers and frames the MDP as long-term patient action planning.
- It does not reflect the current split-aware architecture, observed-only fallback path, abstention, scoped fairness audit, or representative-trajectory wording.

### 1. Introduction

Keep:

- motivating diabetes as an uncertainty-aware decision-support problem
- the idea that static calculators are insufficient

Rewrite:

- the bullet list about what the project contributes
- the fairness claim
- any wording that implies full clinical decision validity

### 2. Literature Review

Mostly salvageable in structure.

Update:

- references and citations that were placeholders
- claims that are tied too tightly to the earlier hand-built BN story

### 3.2 System Architecture

Must rewrite.

Old report says:

- Tabu-search-learned structure
- posterior is discretized into a risk tier
- risk tier directly initializes the planning agent

Current system should instead say:

- fitted complete-evidence primary path plus observed-only fallback path
- explicit abstention under insufficient evidence
- coordinator uses continuous expected utility
- MDP is entered only after `MonitorHome`
- MDP is re-solved per case using upstream context and exported as a representative trajectory

### 3.3 AI Techniques And Algorithms

#### Agent 1

Must rewrite.

Old report still emphasizes:

- exact variable elimination as the main story
- hand-built / old-network narrative

Current system should emphasize:

- fitted `full_bn` and `observed_only_bn`
- split-aware thresholding
- explicit route selection in `auto`
- interpretable driver reporting

#### Agent 2

Must rewrite.

Old report still says:

- posterior mapped into four urgency tiers
- utility table over tier probabilities

Current system should say:

- urgency labels are explanatory bins
- action is selected by continuous expected utility interpolation
- current urgency thresholds are conservative learned policy thresholds, exported from the run
- urgency labels are not identical to actions

#### Agent 3

Must rewrite.

Old report still frames this as a direct multi-day action plan.

Current system should say:

- case-conditioned MDP follow-up only for `MonitorHome`
- representative most-likely trajectory
- not a guaranteed individualized care plan

### 3.4 Data And Environment Setup

Must rewrite heavily.

Old report still contains:

- old logistic-coefficient/intercept story
- old CPT / prior calibration story
- older Pima/BRFSS/Mustafa relationships

Current version should align with:

- fitted risk models in code
- Pima train/validation/holdout roles
- Mustafa as external partial-observation validation
- BRFSS as fairness-audit data

### 3.5 Evaluation Design And Responsible AI

Must rewrite heavily.

Old report still contains:

- old evaluation protocol
- old subgroup definitions (`Young Female`, `Middle Male`, `Senior Mixed`)
- old BRFSS simulation fairness story
- old 15% framing without current scoped language

Current version should say:

- primary fairness mode is `observed_only_equalized_fnr`
- audited groups are `Young_Mixed`, `Middle_Mixed`, `Senior_Mixed`
- claim is scoped and should use `primary_fairness_pass`
- fairness is an audit on balanced subgroup samples, not a universal deployment guarantee

### 4. Results And Analysis

Must rewrite.

Old report still contains:

- old metric tables
- synthetic / outdated narrative
- old fairness numbers
- old demo/persona interpretation

Current report should instead draw numbers from:

- `outputs/results.json`
- current console/exported urgency thresholds
- current fairness metadata
- current real-case-first walkthrough demo

### 5. Discussion

Keep:

- high-level interpretation structure

Rewrite:

- fairness reflection
- real-world applicability language
- limitations

Current limitations should explicitly include:

- not end-to-end jointly optimized
- fairness scoped to observed-only audited setting
- MDP is illustrative representative rollout
- external validation mainly reflects partial-observation path
- urgency labels are explanatory bins, not actions

### 6. Conclusion

Must rewrite.

Old conclusion still overstates:

- synthetic evaluation
- fairness embedded directly into the assessment criteria
- closeness to practical clinical deployment

Current conclusion should be narrower and more defensible.

### 7. References

Must clean up.

The old report still contains:

- placeholder citations
- incomplete citation data
- references tied to outdated methodology framing

## Sections That Are Explicitly Unsafe To Reuse Verbatim

- old abstract
- old fairness section
- old results tables
- old subgroup definitions
- old logistic / intercept / CPT narrative
- old "multi-day action plan" wording for MDP
- any sentence claiming the model was evaluated on simulated profiles as the main result

## Recommended Rewrite Strategy

1. Reuse the old report only as a section-order template.
2. Pull current technical truth from:
   - `outputs/results.json`
   - `docs/justification.md`
   - `docs/report_language_pack_soft_primary.md`
   - `docs/report_preparation/claim_scope.md`
   - `docs/report_preparation/limitations_and_safe_wording.md`
   - `docs/report_preparation/defense_qna.md`
3. Rebuild Results, Fairness, and Discussion from current exported artifacts rather than copying any old numbers.
4. Treat the old PDF as historical scaffolding, not as a source of current claims.
