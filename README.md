# CS3263_diabetes_prediction

DiabetesGuard is a multi-stage diabetes decision-support prototype built for CS3263. The current final architecture uses:

- `full_bn` as the primary complete-evidence diagnostic path
- `observed_only_bn` as the fallback path when `Glucose` and `FamilyHx` are unavailable
- an Influence-Diagram-style coordinator for action selection
- an MDP follow-up planner for `MonitorHome` cases
- a Responsible-AI fairness audit on the observed-only deployment pathway

The codebase no longer treats imputation as the main reportable path. Imputation-based modes are retained only for sensitivity analysis.

## Project Structure

- `src/diabetesguard/`
  - `paths.py`: centralized data/output path definitions.
  - `bn.py`: primary complete-evidence BN path plus observed-only fallback routing.
  - `coordinator.py`: Influence Diagram coordinator logic.
  - `mdp.py`: MDP model, value iteration, and plan extraction.
  - `evaluation.py`: test loading and evaluation utilities.
  - `pipeline.py`: end-to-end orchestration and export.
  - `__main__.py`: modular entrypoint.
- `data/raw/`
  - Input datasets (`diabetes.csv`, `diabetes_012_health_indicators_BRFSS2015.csv`, `diabetes_prediction_dataset.csv`).
- `outputs/`
  - Generated artifacts for the current canonical run.
  - `results.json`: current reportable pipeline output.
  - imputer artifacts: retained for sensitivity analysis and calibration evidence, not for the main reportable fairness path.
  - `archive/`: historical comparison snapshots and intermediate experiment outputs.
- `docs/`
  - Project documentation and report assets.
  - `justification.md`: hardcoded value justification.
  - `system_evolution_log_2026-04-10.md`: consolidated end-to-end change history from the original leakage-era fairness setup to the current reportable pipeline.
  - `fix_log_2026-04-10.md`: post-review fix log for MDP and fairness default corrections.
  - `report_language_pack_soft_primary.md`: ready-to-paste report wording for the current framing.
  - `archive/`: older reports, intermediate fix notes, and historical evidence write-ups that are kept for traceability but are not the canonical project narrative.
- `requirements.txt`
  - Python dependencies.
- `.venv/`
  - Local virtual environment (not committed).

## Current Canonical Artifacts

Read these first if you want the final state of the project rather than historical experiments:

- `outputs/results.json`
- `docs/justification.md`
- `docs/main_to_current_net_changes.md`
- `docs/system_evolution_log_2026-04-10.md`
- `docs/fix_log_2026-04-10.md`

Important interpretation notes:

- The main deployment architecture is `auto = full_bn primary path + observed_only_bn fallback path`.
- External Mustafa validation and the main fairness audit primarily exercise the observed-only deployment path because Glucose and FamilyHx are unavailable there.
- Top-level `fair` in `results.json` means the primary course-facing fairness criterion is met: subgroup `FNR disparity <= 0.15` plus the coverage guardrail.
- `additional_robustness_stress_test` is stricter than the headline fairness field. It reports supplementary parity-ratio stress testing and may still fail even when top-level `fair = true`.
- Historical snapshots and intermediate reports have been moved under `docs/archive/` and `outputs/archive/` to reduce confusion about which artifacts are current.

## Setup (Windows PowerShell)

Create venv (if not already present):

```powershell
py -m venv .venv
```

Install dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run:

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

Run with multiple-imputation sensitivity mode:

```powershell
.\.venv\Scripts\python.exe -m src.diabetesguard --fairness-mode conditional_multiple_impute --mi-draws 30 --mi-seed 4242
```

Run with group-threshold equalized-FNR fairness mode:

```powershell
.\.venv\Scripts\python.exe -m src.diabetesguard --fairness-mode observed_only_equalized_fnr
```

Include sensitivity-only fairness modes in the exported comparison block:

```powershell
.\.venv\Scripts\python.exe -m src.diabetesguard --include-sensitivity-modes
```

The CLI default fairness mode on this experimental branch is `observed_only_equalized_fnr`.
This mode evaluates fairness on the observed-feature risk path, fits subgroup-specific post-processing
thresholds on repeated disjoint BRFSS development splits, uses a separate selection audit to choose a
fixed deployable threshold policy, and reports the claim on untouched final-audit splits with explicit
uncertainty metadata. The imputation-based fairness modes remain available for sensitivity analysis,
but they are not the primary reportable path.

The default fairness headline is intentionally course-aligned:

- primary fairness indicator: subgroup `FNR disparity <= 0.15`
- deployment precondition: minimum subgroup observed-feature coverage guardrail
- supplementary robustness analysis: parity-ratio stress testing

Train BRFSS non-leaky imputers only:

```powershell
.\.venv\Scripts\python.exe -m src.diabetesguard --train-imputers
```

This produces:

- `outputs/imputer_glucose_logreg.json`
- `outputs/imputer_fhx_logreg.json`
- `outputs/imputer_fhx_prior.json` (fallback)
- `outputs/imputer_calibration_metrics.json`

Use these only when you explicitly want the imputation sensitivity layer. They are not required for the main reportable evaluation path.

## Refactor Notes

- Refactor date: `2026-04-08`
- Main change: split monolithic script into `src/diabetesguard/` modules.
- Compatibility: business logic and default I/O paths preserved during refactor.
