# MDP Plan Stop Condition Fix

**Date:** 2026-04-09  
**Scope:** `src/diabetesguard/mdp.py`

## Problem Summary

`extract_plan()` had an off-by-one stop-condition bug.

The function decoded the current state, appended the day's action, transitioned to the next
state, and then decided whether to stop using the **pre-transition** value of `doctor`.

That meant a plan could still emit one extra day after the action that actually completed the
care pathway.

The clearest example was:

- Day 1: `SeeDoctor`
- Day 2: another action still appears in the plan

In the original system, this commonly surfaced as a duplicated Day 2 `SeeDoctor`.

## Root Cause

The termination check was attached to the wrong state snapshot.

- `doctor` was decoded from the state at the start of the loop
- the transition to the next state happened afterward
- the `break` condition still used the stale `doctor` value

So the code was effectively asking whether the patient had already seen a doctor **before**
today's action, instead of whether today's action had just caused the patient to reach a
terminal state.

## Fix Implemented

`extract_plan()` now applies two explicit termination checks:

1. It exits immediately if the current state is already terminal (`doctor == 1`).
2. After taking the action and transitioning, it decodes the **next** state and stops if
   `next_doctor == 1`.

This keeps the function aligned with the intended workflow:

- terminal states are not expanded further
- the action that causes consultation is included exactly once
- no extra day is appended after entering the doctor-visited state

## Why This Fix Is Appropriate

The planner should record the clinically meaningful action that ends the care pathway, but it
should not continue emitting actions after that terminal event has occurred.

The updated logic preserves that behavior exactly:

- entering a terminal state due to today's action still records today's action
- starting from an already terminal state yields an empty remaining plan

This is the expected interpretation for a sequential care plan generator.

## Verification

Two targeted checks were used:

1. A forced policy that chooses `SeeDoctor` on Day 1 now produces a one-step plan only.
2. Calling `extract_plan()` from an initial state with `doctor=1` now returns `[]`.

These checks confirm that the extra post-consultation day has been removed.

## Important Follow-up Note

This change fixes only the plan extraction bug.

It does not address:

- whether the MDP's current optimal policy chooses clinically appropriate actions
- whether the coordinator and MDP are consistent with each other

Those remain separate issues and should stay in separate commits.
