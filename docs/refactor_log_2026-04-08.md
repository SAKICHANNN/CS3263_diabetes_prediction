# Refactor Log (2026-04-08)

## Scope

This refactor split the previous monolithic `diabetesguard.py` into a modular package under `src/diabetesguard/` without changing business logic behavior.

## Goals

- Improve maintainability by separating BN, coordinator, MDP, evaluation, and pipeline orchestration.
- Keep default runtime behavior unchanged:
  - default input datasets in `data/raw/`
  - default output at `outputs/results.json`
- Preserve output schema and values for the same data and random seeds.

## New Module Layout

- `src/diabetesguard/paths.py`
  - Centralized project/data/output paths.
- `src/diabetesguard/bn.py`
  - Bayesian Network constants, CPT construction, and `BayesianNetwork`.
- `src/diabetesguard/coordinator.py`
  - Influence Diagram urgency tiers and utility-based action selection.
- `src/diabetesguard/mdp.py`
  - MDP state/action definitions, transition/reward matrices, value iteration, and plan extraction.
- `src/diabetesguard/evaluation.py`
  - Pima test case loading, BN metrics, ablation, fairness analysis, and Mustafa OOD evaluation.
- `src/diabetesguard/pipeline.py`
  - Full end-to-end pipeline orchestration and JSON export writing.
- `src/diabetesguard/__main__.py`
  - Module entrypoint for `python -m src.diabetesguard`.

## Compatibility Decisions

- Kept a top-level `diabetesguard.py` compatibility entrypoint.
- Added modular entrypoint (`python -m src.diabetesguard`) for standardized structure.
- Kept deterministic seeds and thresholds unchanged.

## Verification Notes

Behavior consistency was validated by running both entrypoints and comparing outputs:

1. Legacy entrypoint: `python diabetesguard.py`
2. Modular entrypoint: `python -m src.diabetesguard`
3. Compared generated JSON snapshots:
   - `outputs/results_legacy_refactor_check.json`
   - `outputs/results_module_refactor_check.json`
4. SHA256 hashes were identical, confirming output parity.

## Follow-up Recommendations

- In future iterations, convert top-level `diabetesguard.py` into a thin wrapper that delegates directly to `src/diabetesguard` to avoid dual-maintenance drift.
- Add lightweight tests for key invariants (metrics schema, MDP iteration count stability, fairness output keys).

