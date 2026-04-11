# Final Submission Alignment Fixes (2026-04-11)

## Scope

This round closed the remaining final-submission issues that were still making the
repository hard to defend at wrap-up time. The focus was not new modeling gains; it
was alignment, rigor, and clearer claim boundaries.

Branch: `experiment-fairness-improvement`

---

## Fixes Applied

### 1. Replaced outdated justification narrative

- Rewrote `docs/justification.md` so it now describes the current implementation rather
  than the older hand-tuned system.
- Removed stale claims about:
  - 3-bucket feature discretization
  - handwritten logistic CPT coefficients
  - a universal runtime `0.40` decision threshold
  - `conditional_soft_impute_equalized_fnr` as the main fairness mode
- Added current-scope explanations for:
  - fitted diagnostic variants
  - observed-only primary fairness auditing
  - representative MDP trajectory semantics
  - explicit non-claims and caveats

### 2. Narrowed README fairness wording to the actual audited scope

- Updated `README.md` so the top-level fairness explanation now explicitly refers to the
  audited BRFSS age groups `Young_Mixed`, `Middle_Mixed`, and `Senior_Mixed`.
- Clarified that `fair = true` is the project's course-facing audited result, not a
  universal fairness guarantee over arbitrary subgroup definitions.
- Clarified that diagnostic thresholds are validation-selected per variant rather than a
  single global hardcoded threshold.

### 3. Reframed MDP output as a representative trajectory

- Added `extract_representative_trajectory()` in `src/diabetesguard/mdp.py`.
- Updated `src/diabetesguard/pipeline.py` to describe Agent 3 output as a
  representative follow-up trajectory rather than a guaranteed individualized care plan.
- Export now includes:
  - `representative_trajectory`
  - `trajectory_note`
- Legacy `plan` and `plan_note` keys are still emitted as backward-compatible aliases.

This does not change the underlying policy logic. It changes the exported semantics so the
repository no longer over-claims what that MDP output means.

### 4. Aligned report language pack to the current fairness hierarchy

- Rewrote `docs/report_language_pack_soft_primary.md` to position
  `observed_only_equalized_fnr` as the primary reportable fairness mode.
- Recast imputation-based modes as sensitivity analyses only.

### 5. Improved reproducibility

- Pinned `scikit-learn==1.8.0` in `requirements.txt`.

This reduces environment drift risk for the final submitted code.

### 6. Updated surviving net-change documentation

- Updated `docs/main_to_current_net_changes.md` so the MDP section now describes
  representative trajectory generation rather than over-stating the output as a direct care plan.
- Added this log to the canonical current-state document list.

---

## Resulting Submission Position

After this round, the remaining story is tighter:

- code and justification are aligned again
- fairness claims are scoped to the actual audited groups
- MDP output is described honestly
- dependency reproducibility is better

Residual limitations still remain and should be stated plainly in the report:

- fairness is still an audited BRFSS subgroup protocol, not universal deployment fairness
- the MDP remains a simplified downstream policy model with hand-designed transitions and rewards
- imputation analyses still carry domain-shift and proxy-variable caveats and should stay secondary
