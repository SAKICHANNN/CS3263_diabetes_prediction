# Code Review Fixes (2026-04-11)

## Scope

Fixes identified through a full project code review covering all five source
modules.  Changes address dead code, algorithmic incorrectness, crash risks,
and redundant computation.  No documentation changes are included.

Code fixes commit: `d2af21c`  
Log file commit: `3628e7e`  
Branch: `experiment-fairness-improvement`

---

## Fixes Applied

### bn.py

1. **Dead if/else in `_infer_full_bn` (lines 421-424)**
   - Both branches of `if "BP" not in evidence / else` executed the identical
     statement `weight *= model.bp_given_bmi[full["BP"], full["BMI"]]`.
   - Collapsed to a single unconditional multiply.
   - Behaviour is unchanged; the dead branch was never reachable.

---

### coordinator.py

2. **EU computed from a point-estimate tier rather than over p_yes**
   - `coordinator_agent` previously mapped `p_yes` to a single tier via
     `risk_tier()` and read one utility cell, discarding all probability mass
     near tier boundaries.
   - Replaced with `_tier_eu(decision, p_yes)`: piecewise-linear interpolation
     of the utility table over the four tier-centre points
     `[0.10, 0.30, 0.525, 0.825]`.  EU is now a continuous, monotone function
     of `p_yes` with no step discontinuities.
   - `risk_tier()` is retained for the `urgency` label only.
   - Added `import numpy as np` required by `np.interp`.

---

### datasets.py

3. **`pima_frame_to_cases` used raw DataFrame index for case naming**
   - `for i, row in frame.iterrows()` used the original index `i` to build
     `f"{prefix}#{i:03d}_..."`.  If the caller passed a non-reset frame the
     names would be non-sequential and potentially non-unique.
   - Added `frame = frame.reset_index(drop=True)` at the top of the function.

---

### evaluation.py

4. **`_parity_ratio` returned 0 when any group achieved a zero error rate**
   - `min_val / max_val` equals 0 whenever one group has FNR (or FPR) = 0.
     This caused the function to signal catastrophic disparity for the
     *best-performing* group, which is semantically inverted.
   - New behaviour: when at least one group has a zero rate, the ratio is
     computed only among the non-zero groups.  A zero-rate group is treated as
     not disadvantaged.  If all groups are zero the function returns 1.0.

5. **`_load_mustafa_external_cases` crashed with opaque error on small datasets**
   - `df.sample(n, ...)` raises a bare pandas `ValueError` if the pool has
     fewer than `n` rows.
   - Added an explicit pre-check that raises a descriptive `ValueError` before
     calling `.sample()`.

---

### imputation.py

6. **`_oof_multiclass_probs` IndexError when class labels are not 0-contiguous**
   - `oof_probs` was allocated with `len(np.unique(y))` columns.  If `y`
     contained classes `{0, 1, 3}` (skipping 2), writing to column index 3
     would raise an IndexError.
   - Changed allocation to `int(np.max(y)) + 1` columns so column indices
     always match class label values.

7. **Multiclass temperature scaling used `log(softmax)` as pseudo-logit**
   - `train_glucose_imputer_artifact` computed
     `validation_logits = log(clip(ensemble_probs, 1e-8, 1))` and passed these
     to `_select_multiclass_temperature`.
   - Because `_multiclass_probs_from_logits` applies `exp(logit/T)`, the
     effective calibration was `p_i^(1/T)` (power-law scaling) rather than
     true temperature scaling of the pre-softmax logits.
   - Added `_multiclass_member_logits(member, x)` which returns the raw linear
     logits reordered to columns 0-3, and `_ensemble_multiclass_logits(members, x)`
     which averages them across ensemble members.
   - `train_glucose_imputer_artifact` now calls `_ensemble_multiclass_logits`
     for temperature search instead of logging the averaged probabilities.
   - The binary path in `train_fhx_imputer_artifact` was already correct
     (used log-odds) and is unchanged.

8. **`FamilyHxPrior` validated `bp_high_flag` twice per public method call**
   - `predict_proba` called `self._unconditional_probs(...)` (which calls
     `_validate_bp_high_flag` internally via `_base_key`) and then called
     `_validate_bp_high_flag` again explicitly.
   - `predict_proba_given_glucose` had the same pattern.
   - Fixed by validating once at method entry and passing the validated value
     (`bp_high`) to all downstream calls.

9. **`FamilyHxProxyModel` same redundant double-validation**
   - `predict_proba` and `predict_proba_given_glucose` had the same double-call
     pattern as `FamilyHxPrior`.
   - Applied the same single-validation-at-entry fix.

---

## Notes

- Issues 5 and 6 in `bn.py` (independent marginals for correlated hidden
  features) and `pipeline.py` (dead `RequestMoreEvidence` branch) were
  noted in the review but not changed: the former requires a non-trivial
  model restructure; the latter is harmless dead code with no correctness
  impact.
