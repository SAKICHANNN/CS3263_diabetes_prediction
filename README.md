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
  - Generated artifacts (`results.json`, imputation artifacts, and comparison outputs).
- `docs/`
  - Project documentation and report assets.
  - `justification.md`: hardcoded value justification.
  - `refactor_log_2026-04-08.md`: refactor record and parity verification.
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

Train BRFSS non-leaky imputers only:

```powershell
.\.venv\Scripts\python.exe -m src.diabetesguard --train-imputers
```

## Refactor Notes

- Refactor date: `2026-04-08`
- Main change: split monolithic script into `src/diabetesguard/` modules.
- Compatibility: business logic and default I/O paths preserved during refactor.

