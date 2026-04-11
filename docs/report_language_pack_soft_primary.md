# Report Language Pack (Observed-Only Primary, Imputation Sensitivity)

## Method Summary (Main Text)

Because BRFSS does not provide fasting glucose or true family-history labels, the final
reportable fairness audit is no longer built on an imputation-first pathway. Instead, the
main claim is evaluated on the observed-only fallback risk model that uses only features
available in the BRFSS deployment setting. This avoids presenting imputed complete-evidence
inputs as if they were directly observed.

## Primary Result Positioning

We treat `observed_only_equalized_fnr` as the primary fairness audit on this branch. In this
mode, the observed-only risk scores are produced on BRFSS scoreable rows, subgroup-specific
thresholds are fitted on repeated disjoint development splits, a separate selection audit can
be used for policy choice, and the final course-facing claim is reported on untouched final
audits with uncertainty summaries. The audited groups are the three BRFSS-derived age slices
`Young_Mixed`, `Middle_Mixed`, and `Senior_Mixed`.

## Fairness Claim Scope

The headline fairness statement should be written narrowly. A pass means that the project's
primary audited criterion is met on these three age-based BRFSS groups: mean subgroup
`FNR disparity <= 0.15` together with the observed-feature coverage guardrail. It should not
be phrased as a universal fairness guarantee across all demographic partitions. In exported
artifacts, `primary_fairness_pass` is the canonical field; the older `fair` field is only a
compatibility alias.

## Robustness Positioning

We report the stricter parity-ratio stress test as supplementary robustness evidence rather than
the headline course-facing criterion. Imputation-based modes such as `conditional_soft_impute`
and `conditional_multiple_impute` remain sensitivity analyses only. They are useful for probing
missing-data uncertainty, but they are not the main reportable fairness path.

## Leakage Exclusion Statement

Historical label-conditioned simulation is excluded from final claims because it uses outcome
information to shape missing features. That mode can remain in the repository for diagnostic
comparison, but it should not appear as a valid final-report result.

## Assumptions And Limitations

Our final reporting interpretation depends on these explicit limits:

- fairness is audited on balanced case-control subgroup samples rather than deployment-prevalence monitoring
- subgroup thresholds are justified only for the audited BRFSS-derived subgroup distribution and should be recalibrated under material shift
- imputation-based analyses still inherit domain-shift and proxy-variable caveats from Pima-to-BRFSS transfer
- the pipeline is not end-to-end jointly optimized across BN, coordinator, and MDP
- the MDP output is an illustrative representative rollout rather than a guaranteed care plan
- external validation mainly reflects the partial-observation deployment path
- urgency labels are explanatory bins and are not identical to actions

## Conclusion Wording (Recommended)

Overall, the final pipeline improves methodological validity by separating the main reportable
fairness claim from imputation-first assumptions. We therefore present
`observed_only_equalized_fnr` as the primary fairness-audit mode, report the parity-ratio stress
test as a stricter supplementary robustness check, and retain imputation-based analyses only as
sensitivity evidence. If the audited observed-only result does not meet the project target, that
failure should be reported directly rather than framed as mitigated.

For broader final-report wording beyond fairness, use `docs/report_preparation/`.
