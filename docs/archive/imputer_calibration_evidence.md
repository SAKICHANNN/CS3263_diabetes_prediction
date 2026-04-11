# Imputer Calibration Evidence

This note documents probability-quality evidence exported by the imputer training pipeline.

## Artifact

- `outputs/imputer_calibration_metrics.json`

## Included Metrics

- Glucose multiclass model:
  - multiclass `log_loss`
  - multiclass Brier-like MSE
  - reliability bins for `P(Glucose=High)`
- FamilyHx proxy model:
  - binary `log_loss`
  - binary `brier_score`
  - reliability bins for `P(FamilyHxProxy=Yes)`

## Purpose

These metrics do not prove external validity by themselves, but they provide transparent
evidence that imputer probabilities are quantitatively assessed before being propagated to
soft integration and multiple-imputation fairness analysis.
