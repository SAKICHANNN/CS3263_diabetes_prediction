# Claim Scope

## Claims We Can Defend

- The final project uses a split-aware diagnostic pipeline with:
  - a complete-evidence primary path
  - an observed-only fallback path
  - explicit abstention when neither route is justified
- The coordinator uses a continuous expected-utility policy rather than a pure hard bucket snap.
- The active urgency thresholds are selected by a conservative baseline-aware procedure and are exported in `results.json`.
- The walkthrough demo is now anchored to real evaluation cases for the main action branches, with provenance exported.
- The primary fairness claim is scoped to the observed-only BRFSS audit on `Young_Mixed`, `Middle_Mixed`, and `Senior_Mixed`.

## Claims We Should Avoid

- The system is an end-to-end jointly optimized policy.
- External Mustafa validation proves the primary complete-evidence path under independent full-feature evaluation.
- A fairness pass means the entire multi-stage pipeline is fair across all demographic partitions.
- The MDP output is an individualized or guaranteed care plan.
- Urgency labels are action labels.

## Recommended Core Summary

The final project combines a split-aware diabetes risk pipeline, a continuous expected-utility coordinator, a case-conditioned representative follow-up MDP rollout, and a clearly scoped observed-only fairness audit. The strongest claims should be limited to the evaluated data settings and the exported run artifacts.
