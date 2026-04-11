# Limitations And Safe Wording

## Limitations To Keep

- The pipeline is not end-to-end jointly optimized.
- Fairness is audited on a scoped observed-only setting, not guaranteed for the full downstream decision stack.
- The MDP output is a representative most-likely policy rollout, not a personalized clinical care plan.
- External validation mainly reflects the partial-observation deployment path because Mustafa lacks glucose and family-history inputs.
- Urgency labels are explanatory risk bins and should not be treated as identical to action categories.

## Safe Wording

- Use: `split-aware multi-stage decision-support prototype`
- Use: `observed-only fairness audit on scoped BRFSS age groups`
- Use: `representative follow-up trajectory`
- Use: `external validation of the partial-observation pathway`
- Use: `urgency explanation layer`

## Wording To Avoid

- Avoid: `end-to-end optimized clinical policy`
- Avoid: `externally validated primary BN under full evidence`
- Avoid: `globally fair pipeline`
- Avoid: `personalized treatment plan`
- Avoid: `Moderate urgency means MonitorHome`

## Recommended Limitation Paragraph

The final system should be presented as a split-aware multi-stage prototype rather than a fully unified policy learner. Its fairness evidence is scoped to an observed-only BRFSS audit on three age-based groups, while its MDP output is an illustrative representative rollout for `MonitorHome` cases rather than a guaranteed individualized care pathway. External Mustafa validation mainly reflects the partial-observation deployment pathway, and the exported urgency labels should be interpreted as explanatory bins rather than direct action classes.
