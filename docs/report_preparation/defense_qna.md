# Defense Q&A

## Why is this not leakage?

Because the final reportable fairness path no longer uses the historical label-conditioned leakage simulation, and the main evaluation/fairness components are separated across fitting, selection, holdout, and final-audit roles.

## Is this one end-to-end optimized policy?

No. It is a staged architecture:
- BN for risk scoring
- coordinator for utility-based triage
- MDP for representative follow-up after `MonitorHome`

## Why is Mustafa still useful if it lacks glucose and family history?

Because it directly stress-tests the partial-observation deployment pathway, which is exactly the setting handled by `observed_only_bn`.

## Does a fairness pass mean the whole system is fair?

No. It means the scoped primary fairness criterion is met on the audited observed-only BRFSS age-group setup. It is not a blanket downstream guarantee.

## Is the MDP output a care plan?

No. It is a representative most-likely policy rollout under a simplified state model and should be described as illustrative.

## Why keep urgency separate from action?

Because urgency is an explanatory risk bin, while the action is selected by continuous expected utility. This separation preserves interpretability without forcing every case in the same label bin to receive the same action.
