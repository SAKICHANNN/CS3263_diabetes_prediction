# Layer Alignment And Standard Semantics Fixes (2026-04-11)

## Scope

This round addressed two remaining final-submission risks:

1. the `BN -> Coordinator -> MDP` stack was still too loosely coupled
2. some exported standard labels were more general or more specific than the
   underlying evidence justified

## Fixes Applied

### 1. Coordinator-to-MDP handoff now keeps more upstream information

- File: `src/diabetesguard/coordinator.py`
- Added:
  - `tier_interval(p_yes)`
  - `within_tier_position(p_yes)`
- `coordinator_agent()` now exports:
  - `p_yes`
  - `risk_interval`
  - `within_tier_position`
  - explicit policy-type metadata

This means the downstream layer no longer receives only a coarse risk tier label.

### 2. MDP policy is now re-solved per case instead of shared as one same-tier template

- File: `src/diabetesguard/mdp.py`
- `build_transitions_rewards()` now accepts a `followup_context` payload.
- The context conditions the downstream policy on:
  - upstream continuous risk estimate
  - within-tier risk position
  - route confidence / fallback usage
  - cost sensitivity
  - time constraint
  - whether glucose testing has already been done

- File: `src/diabetesguard/pipeline.py`
- `build_mdp_followup_trajectory()` now builds a patient-specific follow-up context,
  re-solves the MDP for that case, and exports:
  - `followup_policy_context`
  - `policy_iterations`

This does not make the MDP a clinically validated personalized planner, but it removes
the earlier mismatch where many distinct upstream cases collapsed into the same downstream
trajectory merely because they shared a risk tier.

An explicit demo case was also added on the observed-only fallback path so the exported
results now show the intended distinction:

- complete-evidence `MonitorHome` cases can still remain lifestyle-oriented
- observed-only `MonitorHome` cases can now prioritize information-gathering actions such as
  `DoGlucoseTest` and `LogSymptoms` before settling into later self-management steps

### 3. Coordinator action wording no longer over-claims timing precision

- File: `src/diabetesguard/coordinator.py`
- Replaced more specific timing promises such as:
  - `within 2 weeks`
  - `within 3-5 days`
- with more defensible wording such as:
  - `routine GP review`
  - `prompt in-person clinical review`

This keeps the coordinator as a project triage layer rather than implying externally
validated service-level timing guarantees.

### 4. Fairness export semantics now foreground the defensible field name

- File: `src/diabetesguard/evaluation.py`
- `fair_semantics` now explicitly records:
  - canonical field: `primary_fairness_pass`
  - legacy alias: `fair`

- Files updated:
  - `README.md`
  - `docs/justification.md`
  - `docs/report_language_pack_soft_primary.md`

These documents now recommend using `primary_fairness_pass` in the final report rather
than leaning on the older generic `fair` label.

## Result

After this patch:

- the three-layer stack is more internally aligned
- the MDP inherits more upstream evidence and constraints
- coordinator action language is less over-specific
- fairness standard wording is more scoped and defensible

Residual limitation:

- the stack is still not a single jointly learned end-to-end optimization model
- the fairness target remains a project operational audit target rather than a universal external standard
