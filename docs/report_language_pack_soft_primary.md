# Report Language Pack (Soft Primary, MI Robustness)

## Method Summary (Main Text)

Because BRFSS does not provide fasting glucose or true family-history labels, we replaced label-conditioned simulation with a non-leaky conditional imputation strategy. Missing glucose is modeled as `P(Glucose bucket | observed covariates)` and hereditary risk is modeled as `P(FamilyHxProxy | observed covariates)`, where `FamilyHxProxy` is derived from Pima Diabetes Pedigree Function thresholding and is explicitly treated as a proxy variable rather than recovered ground truth. Bayesian-network risk is then computed by weighted integration over imputed states, ensuring that missing-data uncertainty is propagated into the final posterior instead of collapsed to a single hard-filled value.

## Primary Result Positioning

We report `conditional_soft_impute` as the primary fairness result because it provides deterministic, expectation-based inference with strong reproducibility and low run-to-run variance. This mode aligns with the probabilistic semantics of our Bayesian-network pipeline and avoids both label leakage and hard-imputation overconfidence.

## Robustness Positioning (MI)

We report `conditional_multiple_impute` as a robustness analysis. In this mode, each case receives multiple plausible imputations across `M` draws, and subgroup fairness metrics are pooled with uncertainty summaries (mean, standard deviation, and percentile interval). This analysis is used to assess sensitivity to missing-data uncertainty, not to replace the primary result hierarchy.

## Leakage Exclusion Statement

The historical label-conditioned simulation mode is retained only for diagnostic comparison and is excluded from final claims (`valid_for_reporting = false`). This prevents target leakage from inflating fairness or performance conclusions.

## Assumptions and Limitations

Our reporting interpretation depends on three explicit assumptions: (1) a simplifying conditional-independence factorization for imputed variables in soft integration, (2) transferability of imputation behavior from Pima to BRFSS despite domain shift, and (3) use of hereditary-risk proxy estimation rather than true family-history recovery. These assumptions limit external validity and should be interpreted as conservative approximations for fairness analysis under missing features.

## Conclusion Wording (Recommended)

Overall, the updated pipeline improves methodological validity by eliminating label leakage and explicitly propagating missing-data uncertainty into fairness evaluation. We therefore present `conditional_soft_impute` as the main reported result and use `conditional_multiple_impute` to confirm robustness under stochastic imputation, while transparently documenting proxy-variable and domain-shift limitations.
