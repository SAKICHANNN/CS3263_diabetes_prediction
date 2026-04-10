# CS3263_diabetes_prediction

## Project Structure

- `src/diabetesguard/`
  - `paths.py`: centralized data/output path definitions.
  - `bn.py`: Bayesian Network model and inference.
  - `coordinator.py`: Influence Diagram coordinator logic.
  - `mdp.py`: MDP model, value iteration, and plan extraction.
  - `evaluation.py`: test loading and evaluation utilities.
  - `pipeline.py`: end-to-end orchestration and export.
  - `__main__.py`: modular entrypoint.
- `data/raw/`
  - Input datasets (`diabetes.csv`, `diabetes_012_health_indicators_BRFSS2015.csv`, `diabetes_prediction_dataset.csv`).
- `outputs/`
  - Generated artifacts (`results.json`, imputation artifacts, calibration metrics, and comparison outputs).
- `docs/`
  - Project documentation and report assets.
  - `justification.md`: hardcoded value justification.
  - `refactor_log_2026-04-08.md`: refactor record and parity verification.
  - `system_evolution_log_2026-04-10.md`: consolidated end-to-end change history from the original leakage-era fairness setup to the current reportable pipeline.
  - `report_language_pack_soft_primary.md`: ready-to-paste report wording for soft-primary framing.
  - `results_comparison_evidence.md`: concise evidence summary for output-diff based reporting.
  - `imputer_calibration_evidence.md`: probability-quality evidence summary for imputer calibration.
  - `fairness_delta_gap_closure.md`: focused fairness delta summary for the gap-closure round.
  - `fix_log_2026-04-10.md`: post-review fix log for MDP and fairness default corrections.
- `requirements.txt`
  - Python dependencies.
- `.venv/`
  - Local virtual environment (not committed).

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

Run with multiple-imputation fairness mode:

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

Train BRFSS non-leaky imputers only:

```powershell
.\.venv\Scripts\python.exe -m src.diabetesguard --train-imputers
```

This produces:

- `outputs/imputer_glucose_logreg.json`
- `outputs/imputer_fhx_logreg.json`
- `outputs/imputer_fhx_prior.json` (fallback)
- `outputs/imputer_calibration_metrics.json`

## Output Comparison Workflow

Compare two pipeline outputs with a stable full-field diff:

```powershell
.\.venv\Scripts\python.exe tools\compare_results_json.py --baseline outputs\results_baseline_before_conditional_imputation.json --current outputs\results.json --out outputs\results_diff_baseline_vs_current.json
```

Compare previous round vs current round:

```powershell
.\.venv\Scripts\python.exe tools\compare_results_json.py --baseline outputs\results_refactor_conditional_imputation.json --current outputs\results.json --out outputs\results_diff_prev_vs_current.json
```

## Refactor Notes

- Refactor date: `2026-04-08`
- Main change: split monolithic script into `src/diabetesguard/` modules.
- Compatibility: business logic and default I/O paths preserved during refactor.
