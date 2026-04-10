# DiabetesGuard System Evolution Log (2026-04-10)

## Purpose

This document consolidates the full engineering and methodology path from the original leaky BRFSS fairness simulation to the current reportable pipeline state. It is intended to serve as:

- a single audit trail across the relevant git history
- a compact map of what changed, why it changed, and what survived into `HEAD`
- a report-ready record of the literature-backed protocol decisions

This log complements, rather than replaces:

- `docs/refactor_log_2026-04-08.md`
- `docs/fix_log_2026-04-10.md`

## Final State At `HEAD`

As of commit `7517654` (`Ensemble imputers and remove leakage path`), the system state is:

- risk modeling is split into `full_bn`, `observed_only_bn`, and `auto`
- the primary fairness path is `observed_only_equalized_fnr`
- public fairness reporting no longer relies on `leakage_sim`
- fairness claims are based on separated development, selection-audit, and final-audit layers, following a nested protocol motivated by model-selection bias literature [1,2]
- the main fairness claim is supported with bootstrap confidence intervals and a permutation test [3,4]
- imputation artifacts are split-aware, calibrated, versioned, shift-diagnosed, and now ensemble-based
- imputation-driven fairness modes are retained only as sensitivity analysis, not as reportable headline modes
- the default fairness runtime no longer loads or exports sensitivity-only imputation modes unless explicitly requested

## Baseline Problems That Started The Hardening Work

Before the later audit rounds, the branch had four core weaknesses:

1. BRFSS fairness evaluation originally included a label-leaky simulation path.
2. Threshold fitting and fairness reporting were not cleanly separated.
3. The risk model relied too heavily on a single hand-tuned BN pathway and coarse discretization.
4. Imputation logic was initially under-documented, weakly calibrated, and too easy to over-interpret as if proxy quantities were observed truth.

## Full Chronological Change List

The table below follows the relevant git history from the first post-monolith refactor through the current `HEAD`. Each row documents the lasting change, not just the intermediate experiment.

| Commit | Date | Main change | What remains in `HEAD` |
| --- | --- | --- | --- |
| `e6a0238` | 2026-04-09 | Modularized the monolithic script into `src/diabetesguard/` | Current package structure, modular entrypoint, and path organization still come from this refactor. |
| `9d59cac` | 2026-04-09 | Replaced BRFSS label-leaky fairness simulation with conditional soft imputation | This was the first hard break from the original leakage path. It established the principle that missing BRFSS features should be inferred from non-label information only. |
| `a403c18` | 2026-04-09 | Added multiple-imputation fairness mode and reproducibility controls | Multiple-imputation remains available as sensitivity analysis, with explicit uncertainty reporting and seed control. |
| `cb81c07` | 2026-04-09 | Aligned report narrative with soft-primary fairness framing and proxy limitations | The project documentation now consistently distinguishes proxy features from observed truth. |
| `de36d53` | 2026-04-09 | Upgraded imputation to probabilistic `FamilyHxProxy` modeling with calibration evidence | The current imputation subsystem still uses a probabilistic proxy model plus fallback prior logic, but now with much stronger protocol hardening. |
| `be85bcf` | 2026-04-09 | Added equalized-FNR post-processing mode | Group-specific threshold post-processing remains the conceptual basis of fairness mitigation, consistent with equality-of-opportunity style post-processing [1]. |
| `51d91b2` | 2026-04-09 | Fixed MDP reward exploit semantics | The MDP no longer rewards degenerate action loops that looked numerically good but were clinically weak. |
| `816fb64` | 2026-04-09 | Fixed MDP plan stop condition | Follow-up plans now terminate more sensibly instead of drifting into artificial repetitions. |
| `8b6bc9a` | 2026-04-09 | Realigned coordinator and MDP planning | Coordinator decisions and MDP entry states now form one coherent downstream planning path. |
| `e274c06` | 2026-04-09 | Corrected evaluation protocol reporting | Metrics and policy metadata started to separate evaluation logic from decision-policy logic more explicitly. |
| `31532de` | 2026-04-10 | Fixed fairness defaults and MDP escalation behavior | This established the first clearer default-policy behavior and made severe-risk follow-up escalation more clinically believable. |
| `6fa3759` | 2026-04-10 | Reached the `MonitorHome -> MDP` branch and exported full MDP plans | The exported JSON now keeps real coordinator-to-MDP plan traces instead of dropping the follow-up plan. |
| `44d7a73` | 2026-04-10 | Introduced calibration/holdout separation for fairness thresholds | This was the first major move from optimistic fairness tuning toward reportable threshold fitting on disjoint samples [2]. |
| `40bf9be` | 2026-04-10 | Cleaned fairness metadata and wording | Current runtime text, JSON metadata, and docs now describe the same fairness protocol. |
| `17f948a` | 2026-04-10 | Tightened audit metrics and MDP state handoff | Exact pairwise AUC replaced coarse threshold-grid AUC, fallback fairness outputs became schema-consistent, and MDP start state now preserves known glucose observations. |
| `44276d0` | 2026-04-10 | Updated fix-log commit mapping | Documentation bookkeeping only; no logic change survived beyond better traceability. |
| `c48f566` | 2026-04-10 | Split the risk model into `full_bn`, `observed_only_bn`, and `auto`; expanded metrics | This remains one of the largest structural improvements: full-input and missing-feature scenarios are no longer forced through one BN path. |
| `18f5df8` | 2026-04-10 | Stabilized fairness with repeated disjoint holdouts | The fairness pipeline began moving from a single lucky split to repeated, separated development/report structure. |
| `30595d8` | 2026-04-10 | Added an untouched final fairness audit | Final fairness reporting stopped relying on data that had already been used in threshold fitting. |
| `dbc1a61` | 2026-04-10 | Added a distinct academic-style audit split | The protocol gained a clearer separation between development, protocol selection, and final reporting. |
| `85f4b0e` | 2026-04-10 | Aggregated fairness claims over audit seeds | Single-run headline fairness claims were replaced by seed-aggregated reporting to reduce over-interpretation of a lucky split. |
| `03b3184` | 2026-04-10 | Selected a fixed deployable fairness threshold vector on a separate audit layer | The system now chooses among a small family of threshold aggregators on `selection_audit`, then freezes the chosen post-processing policy for untouched final audits [1,2]. |
| `51b40d4` | 2026-04-10 | Added fairness uncertainty tests | Bootstrap confidence intervals and a permutation test now support the fairness claim instead of leaving it as a point estimate only [3,4]. |
| `41efe46` | 2026-04-10 | Hardened imputer calibration and reporting | Imputer training became split-aware, calibrated, and holdout-reported; `FamilyHxProxy` naming was standardized; public use of `leakage_sim` was blocked. |
| `67752d0` | 2026-04-10 | Hardened imputer protocol, proxy handling, and shift diagnostics | Train-only prior fitting, artifact validation, cross-domain shift diagnostics, and conservative proxy handling were added to the imputation subsystem [5,6]. |
| `35282b1` | 2026-04-10 | Audited imputer fallback logic and reporting policy | Prior-table coverage, fallback hit rates, holdout prior-only evaluation, normalized soft-imputation aggregation, and sensitivity-only guardrails were added. |
| `7517654` | 2026-04-10 | Added imputer ensembles, true temperature overrides, and removed the executable leakage path | The current `HEAD` no longer contains a live fairness execution path for `leakage_sim`; imputers are ensemble-based and their temperature controls now behave honestly. |

## What Finally Changed By Subsystem

### 1. Fairness Protocol

The fairness stack changed the most. The final protocol now does all of the following:

- rejects the original leaky BRFSS simulation as a public reporting path
- uses `observed_only_equalized_fnr` as the primary fairness mode
- treats imputation-based fairness modes as sensitivity analysis only
- separates development, threshold-family selection, and untouched final audit
- aggregates final-audit results across multiple seeds instead of trusting a single split
- adds bootstrap confidence intervals and a permutation test to support the fairness claim [1-4]

In practical terms, the fairness claim moved through four stages:

1. remove direct leakage
2. separate fit and report layers
3. stop trusting single-split results
4. add statistical uncertainty reporting

### 2. Risk Model

The risk model was no longer kept as one mostly hand-specified pathway.

Final retained changes:

- centralized bucket definitions in `features.py`
- reusable Pima train/validation/holdout loading in `datasets.py`
- `full_bn` for complete evidence
- `observed_only_bn` for cross-dataset scenarios with no glucose/family-history observations
- `auto` routing that chooses the correct path based on observed inputs
- validation-selected thresholds instead of one globally hardcoded operational threshold
- expanded exported metrics:
  - ROC-AUC
  - PR-AUC
  - Brier score
  - calibration bins
  - ECE
  - bootstrap confidence intervals
  - unique score count

These changes were motivated by the need to avoid mixing full-information and missing-feature scenarios in a single brittle pipeline, and by the general principle that model selection must be separated from final reporting [2].

### 3. Imputation

The imputation subsystem went from "usable but fragile" to "defensible but explicitly limited".

Final retained changes:

- split-aware train/validation/holdout fitting for glucose and `FamilyHxProxy`
- holdout calibration outputs, including ECE, Brier score, and reliability bins
- age- and BMI-sliced calibration reporting
- train-only prior fitting for `FamilyHxProxy` fallback tables
- artifact version/content validation in `ensure_imputers_ready()`
- cross-domain shift diagnostics from Pima-train to BRFSS
- OOD-aware probability shrinkage
- explicit `FamilyHxProxy` naming and proxy caveat surfaces
- coverage accounting and holdout evaluation for prior-table paths
- normalization and observability around conditional soft-imputation fallback behavior
- 3-member bootstrap ensemble for both imputers
- true external temperature override controls

Calibration-related changes were guided by the literature on probability calibration and post-hoc scaling [5,7,8].

### 4. MDP / Coordinator / Decision Export

Although fairness and imputation took most of the audit effort, the decision-support side also changed materially.

Final retained changes:

- rebalanced MDP rewards so severe states escalate rather than endlessly preferring lifestyle actions
- fixed plan stop conditions
- made the `MonitorHome -> MDP` branch reachable in real runs
- preserved glucose-observation state when entering the MDP
- exported the actual plan trace, not just coordinator scalars

These changes matter because a better front-end risk score is not enough if the downstream plan is structurally unreachable or clinically implausible.

### 5. Reporting And Documentation

The reporting layer is now substantially more explicit than the original branch state.

Final retained changes:

- policy metadata distinguishes validation thresholds from fairness thresholds
- fairness metadata explicitly describes balanced case-control subgroup audits rather than pretending to be deployment-prevalence estimates
- OOF metrics are marked as development-only when holdout metrics exist
- report-language docs and JSON exports now use consistent terminology
- multiple logs now exist for parity checking, audit explanation, and subsystem-specific evidence

## Final Deliverables That Exist Because Of This Work

The current repository now includes the following audit-relevant artifacts and documentation outputs:

- `outputs/results.json`
- `outputs/imputer_calibration_metrics.json`
- `docs/refactor_log_2026-04-08.md`
- `docs/fix_log_2026-04-10.md`
- `docs/fairness_delta_gap_closure.md`
- `docs/imputer_calibration_evidence.md`
- this document: `docs/system_evolution_log_2026-04-10.md`

## Things We Explicitly Chose Not To Over-Claim

The later hardening rounds fixed many protocol issues, but they did not erase the project's scientific limits.

The final codebase still explicitly acknowledges:

- `FamilyHxProxy` is a proxy target derived from pedigree information, not a recovered true family-history variable
- Pima-to-BRFSS transfer remains a domain-shifted setting, even after adding shift diagnostics and OOD-aware shrinkage [6]
- BRFSS fairness audits are balanced case-control subgroup audits, not deployment-prevalence monitoring
- male-subgroup calibration cannot be fully established from Pima because the upstream training source does not provide that evidence

## Simplification Note

After the larger hardening work was complete, the default fairness runtime was intentionally simplified without changing the headline claim:

- the primary `observed_only` fairness path no longer eagerly depends on imputer artifacts
- sensitivity-only modes are no longer included in default `mode_comparison` exports
- those modes can still be restored explicitly for diagnostics, so rollback is a flag-level choice rather than a code revert

This was done because the imputation-based modes are not part of the reportable fairness claim and therefore should not remain on the critical path of the default pipeline.

## Recommended Citation Narrative For The Report

If the project report needs a concise methodology sentence, the current implementation can be described as:

> DiabetesGuard evolved from an initially leaky subgroup-simulation audit to a nested, seed-aggregated fairness evaluation with group-threshold post-processing, uncertainty quantification, calibrated split-aware imputers, and explicit proxy/domain-shift guardrails [1-8].

## References

1. Hardt M, Price E, Srebro N. Equality of opportunity in supervised learning. In: Lee DD, Sugiyama M, Luxburg UV, Guyon I, Garnett R, editors. Advances in Neural Information Processing Systems 29. Red Hook (NY): Curran Associates; 2016. p. 3315-23. Available from: https://papers.neurips.cc/paper_files/paper/2016/file/9d2682367c3935defcb1f9e247a97c0d-Paper.pdf
2. Varma S, Simon R. Bias in error estimation when using cross-validation for model selection. BMC Bioinformatics. 2006;7:91. doi:10.1186/1471-2105-7-91
3. Efron B. Bootstrap methods: another look at the jackknife. Ann Stat. 1979;7(1):1-26. doi:10.1214/aos/1176344552
4. DiCiccio C, Vasudevan S, Basu K, Kenthapadi K, Agarwal D. Evaluating fairness using permutation tests. In: Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. New York (NY): ACM; 2020. p. 1467-77. doi:10.1145/3394486.3403199
5. Guo C, Pleiss G, Sun Y, Weinberger KQ. On calibration of modern neural networks. In: Precup D, Teh YW, editors. Proceedings of the 34th International Conference on Machine Learning. PMLR 70; 2017. p. 1321-30. Available from: https://proceedings.mlr.press/v70/guo17a.html
6. Moreno-Torres JG, Raeder T, Alaiz-Rodriguez R, Chawla NV, Herrera F. A unifying view on dataset shift in classification. Pattern Recognit. 2012;45(1):521-30. doi:10.1016/j.patcog.2011.06.019
7. Platt JC. Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In: Smola AJ, Bartlett P, Scholkopf B, Schuurmans D, editors. Advances in Large Margin Classifiers. Cambridge (MA): MIT Press; 1999. p. 61-74.
8. Niculescu-Mizil A, Caruana R. Predicting good probabilities with supervised learning. In: De Raedt L, Wrobel S, editors. Proceedings of the 22nd International Conference on Machine Learning. New York (NY): ACM; 2005. p. 625-32. doi:10.1145/1102351.1102430
