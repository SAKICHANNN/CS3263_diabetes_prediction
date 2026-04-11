# Coordinator-MDP Alignment Fix

**Date:** 2026-04-09  
**Scope:** `src/diabetesguard/pipeline.py`

## Problem Summary

The three-stage pipeline was not actually chained together.

After the Bayesian Network produced a risk score and the coordinator selected an immediate
decision, the MDP planner was still always started from:

- the same `risk_tier`
- `tests=0`
- `symptoms=0`
- `doctor=0`

This ignored what the coordinator had just decided.

As a result, the system could produce contradictory outputs such as:

- coordinator: `DoNothing`
- MDP: start Day 1 with `DoGlucoseTest`

That made the final recommendation difficult to trust because Agent 2 and Agent 3 were solving
different problems from different starting assumptions.

## Root Cause

The MDP entry point was hard-coded as a fresh untreated state:

- `encode_state(coord["risk_tier"], 0, 0, 0)`

This design treated the coordinator's decision as display-only instead of as an actual input to
the next planning stage.

## Fix Implemented

A new helper, `build_mdp_followup_plan()`, now decides whether an MDP plan should exist at all,
and if so, which state it should start from.

The new behavior is:

### 1. `DoNothing` is treated as the final recommendation

If the coordinator chooses `DoNothing`:

- no MDP follow-up plan is generated
- the pipeline records an explicit note explaining why

This prevents low-risk patients from receiving an immediate contradictory action plan.

### 2. `SeeGP` and `SeeDoctor` are treated as immediate clinical escalation decisions

If the coordinator chooses `SeeGP` or `SeeDoctor`:

- no MDP follow-up plan is generated
- the escalation decision stands as the authoritative next step

This prevents the planner from diluting or replacing the coordinator's urgent clinical advice.

### 3. Only `MonitorHome` produces an MDP follow-up plan

If the coordinator chooses `MonitorHome`, the MDP is used for follow-up self-management planning.

The current post-decision starting state is:

- same `risk_tier`
- `tests=0`
- `symptoms=1`
- `doctor=0`

This encodes that home monitoring has already begun, while still allowing the MDP to plan later
non-clinician actions.

## Why This Fix Is Appropriate

The coordinator and MDP play different roles:

- the coordinator chooses the immediate action
- the MDP should only plan what happens after that action, if follow-up planning is still needed

Without that separation, the system produces internally inconsistent recommendations. The updated
pipeline makes Agent 3 subordinate to Agent 2 instead of letting both compete for the same first
decision.

## Verification

Targeted checks after the patch showed:

1. Alice (`P(T2DM)=0.0392`) now receives `DoNothing` with an empty MDP follow-up plan.
2. `SeeDoctor` cases now return no contradictory day-by-day self-management plan.
3. The `MonitorHome` branch still produces a valid MDP follow-up plan when invoked.
4. `run_full_pipeline(verbose=False)` still executes successfully end-to-end.

## Important Follow-up Note

Under the current utility table, `MonitorHome` is not the coordinator's optimal action for any of
the four risk tiers, so the new follow-up branch is presently a valid but rarely exercised path.

That is not caused by this fix. It is a separate modeling issue in the coordinator utility design
and should be evaluated independently.
