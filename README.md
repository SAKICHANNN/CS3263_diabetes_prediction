# CS3263_diabetes_prediction

DiabetesGuard is a multi-stage diabetes decision-support prototype built for CS3263.
The final reportable architecture on this branch uses:

- `full_bn` as the primary complete-evidence diagnostic path
- `observed_only_bn` as the fallback path when `Glucose` and `FamilyHx` are unavailable
- an influence-diagram-style coordinator for triage action selection
- an MDP representative follow-up trajectory generator for `MonitorHome` cases that is re-solved using upstream risk/context
- a Responsible-AI fairness audit on the observed-only deployment pathway

Imputation-based analyses remain in the repository only as sensitivity checks. They are
not the main reportable fairness or deployment path.

## Project Structure

- `src/diabetesguard/`
  - `paths.py`: centralized data/output path definitions
  - `features.py`: feature bucket definitions and representative values
  - `bn.py`: fitted complete-evidence BN plus observed-only fallback scorer
  - `coordinator.py`: urgency mapping and expected-utility triage logic
  - `mdp.py`: MDP transitions, value iteration, and representative trajectory extraction
  - `evaluation.py`: validation, fairness, and robustness audit utilities
  - `imputation.py`: non-leaky sensitivity-only imputation artifacts
  - `pipeline.py`: end-to-end orchestration and export
  - `__main__.py`: CLI entrypoint
- `data/raw/`
  - input datasets (`diabetes.csv`, `diabetes_012_health_indicators_BRFSS2015.csv`, `diabetes_prediction_dataset.csv`)
- `outputs/`
  - generated artifacts for the current canonical run
  - `results.json`: current reportable pipeline output
  - `archive/`: historical comparison snapshots and intermediate experiment outputs
- `docs/`
  - `justification.md`: current implementation-facing justification
  - `main_to_current_net_changes.md`: surviving net changes from `main` to this branch
  - `system_evolution_log_2026-04-10.md`: historical evolution log
  - `fix_log_2026-04-10.md`: historical fix log
  - `fix_log_2026-04-11_code_review_fixes.md`: earlier code-review fixes on this branch
  - `fix_log_2026-04-11_final_submission_alignment.md`: final submission alignment fixes
  - `fix_log_2026-04-11_layer_alignment_and_standard_semantics.md`: layer-alignment and semantics fixes
  - `fix_log_2026-04-11_urgency_threshold_learning.md`: conservative learned urgency-threshold selection and adopted threshold update
  - `fix_log_2026-04-11_real_case_demo_alignment.md`: real-case-first walkthrough demo alignment
  - `report_preparation/`: final report and defense wording prep
  - `report_language_pack_soft_primary.md`: report wording aligned to the current fairness framing

## Current Canonical Artifacts

Read these first if you want the final current-state story rather than historical experiments:

- `outputs/results.json`
- `docs/justification.md`
- `docs/main_to_current_net_changes.md`
- `docs/fix_log_2026-04-11_final_submission_alignment.md`
- `docs/fix_log_2026-04-11_layer_alignment_and_standard_semantics.md`
- `docs/fix_log_2026-04-11_urgency_threshold_learning.md`
- `docs/fix_log_2026-04-11_real_case_demo_alignment.md`
- `docs/report_preparation/claim_scope.md`
- `docs/report_preparation/limitations_and_safe_wording.md`
- `docs/report_preparation/defense_qna.md`
- `docs/report_preparation/old_report_rewrite_map.md`
- `docs/system_evolution_log_2026-04-10.md`

## Interpretation Notes

- The main deployment architecture is `auto = full_bn primary path + observed_only_bn fallback path + abstention when neither route is justified`.
- External Mustafa validation primarily exercises the observed-only deployment pathway because `Glucose` and `FamilyHx` are unavailable there.
- Complete-evidence reference performance is exported separately in `internal_complete_evidence_metrics` and should not be conflated with external partial-observation results.
- Runtime classification thresholds are not a single universal hardcoded `0.40`. Each diagnostic variant uses a validation-selected threshold exported in `results.json`.
- Urgency tier thresholds are now treated as learned project-policy thresholds with conservative baseline-aware selection. The pipeline searches a conservative neighbourhood around `[0.20, 0.40, 0.65]`, compares candidates against the default under repeated stratified out-of-sample evaluation on the Pima holdout, and only adopts a learned candidate if it preserves the default binary escalation metrics while improving average selected policy utility. The current selected thresholds are `[0.20, 0.40, 0.55]` in `results.json`.
- The walkthrough demo is now real-case-first: `DoNothing / MonitorHome / SeeGP / SeeDoctor` come from real `PimaHoldout` cases, the observed-only fallback example comes from a real `Mustafa` external case, and only the abstention branch remains an explicitly illustrative case because the evaluated datasets do not naturally provide that missing-evidence path as a directly sampled demo row.
- `primary_fairness_pass` is the canonical course-facing fairness field in `results.json`. The older `fair` field is retained as a backward-compatible alias.
- `primary_fairness_pass` means the project's audited BRFSS age-group criterion is met on `Young_Mixed`, `Middle_Mixed`, and `Senior_Mixed`: mean subgroup `FNR disparity <= 0.15` plus the minimum observed-feature coverage guardrail.
- `additional_robustness_stress_test` is stricter than the headline fairness field. It reports supplementary parity-ratio stress testing and may fail even when top-level `fair = true`.
- The MDP output is a representative most-likely policy trajectory for `MonitorHome` cases. It is re-solved per case using the upstream continuous risk estimate, route confidence, and user constraints, but it is still an illustrative downstream rollout rather than an individualized guaranteed care plan.
- For final write-up and presentation wording, use the report-preparation pack under `docs/report_preparation/` as the canonical source for claim scope, limitations, and defense framing.

## Setup (Windows PowerShell)

Create a virtual environment if needed:

```powershell
py -m venv .venv
```

Install dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the full pipeline:

```powershell
.\.venv\Scripts\python.exe -m src.diabetesguard
```

Run with explicit primary-path override:

```powershell
.\.venv\Scripts\python.exe -m src.diabetesguard --risk-model full_bn
```

Run with explicit observed-only fallback override:

```powershell
.\.venv\Scripts\python.exe -m src.diabetesguard --risk-model observed_only_bn
```

Run with the default reportable fairness mode explicitly:

```powershell
.\.venv\Scripts\python.exe -m src.diabetesguard --fairness-mode observed_only_equalized_fnr
```

Include sensitivity-only fairness modes in the exported comparison block:

```powershell
.\.venv\Scripts\python.exe -m src.diabetesguard --include-sensitivity-modes
```

Train non-leaky imputer artifacts only:

```powershell
.\.venv\Scripts\python.exe -m src.diabetesguard --train-imputers
```

## Fairness Scope

The default fairness mode on this branch is `observed_only_equalized_fnr`.

This mode:

- evaluates fairness on the observed-feature fallback risk path
- audits three BRFSS-derived age groups only: `Young_Mixed`, `Middle_Mixed`, `Senior_Mixed`
- fits group-specific thresholds on repeated disjoint development splits
- optionally checks policy choice on a separate selection audit
- reports the final project claim on untouched final-audit splits with uncertainty metadata

Imputation-based fairness modes remain available only as robustness/sensitivity analyses.

## Refactor Note

- Refactor date: `2026-04-08`
- Main change: split the old monolithic script into `src/diabetesguard/` modules
- Compatibility note: later branches changed methodology and reporting rigor beyond simple refactoring; use the canonical artifacts above for the final submission state
