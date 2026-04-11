from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .datasets import split_pima_train_validation_holdout
from .features import (
    FAMILY_HX_LABELS,
    FEATURE_BUCKET_LABELS,
    HIGHBP_TO_DIASTOLIC_PROXY,
    bucket_age,
    bucket_bmi,
    bucket_bp,
    bucket_glucose,
    feature_label,
    feature_state_size,
    low_risk_raw_value,
    representative_value,
)


DATASET_STATS = {
    "pima_split_seed": 2025,
    "pima_validation_per_class": 60,
    "pima_holdout_per_class": 60,
}

FULL_PARENT_NODES = ("Glucose", "BMI", "Age", "BP", "FamilyHx")
OBSERVED_ONLY_NODES = ("BMI", "Age", "BP")
SUPPORTED_RISK_MODELS = ("full_bn", "observed_only_bn", "auto")
PRIMARY_DIAGNOSTIC_VARIANT = "full_bn"
FALLBACK_DIAGNOSTIC_VARIANT = "observed_only_bn"
INSUFFICIENT_EVIDENCE_VARIANT = "insufficient_evidence"

NODES = {
    "Glucose": FEATURE_BUCKET_LABELS["Glucose"],
    "BMI": FEATURE_BUCKET_LABELS["BMI"],
    "Age": FEATURE_BUCKET_LABELS["Age"],
    "BP": FEATURE_BUCKET_LABELS["BP"],
    "FamilyHx": FAMILY_HX_LABELS,
    "T2DM": ["No", "Yes"],
}

DEFAULT_THRESHOLD_BASELINE = 0.40
FULL_C_GRID = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
OBSERVED_C_GRID = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]


@dataclass(frozen=True)
class FullBNParameters:
    cpt_t2dm: np.ndarray
    priors: dict
    bp_given_bmi: np.ndarray
    validation_threshold: float
    validation_metrics: dict
    metadata: dict


@dataclass(frozen=True)
class ObservedOnlyParameters:
    coef: np.ndarray
    intercept: float
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    validation_threshold: float
    validation_metrics: dict
    feature_means: dict
    metadata: dict


def _pairwise_auc(y_true, y_score):
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    pos_scores = y_score[y_true == 1]
    neg_scores = y_score[y_true == 0]
    if pos_scores.size == 0 or neg_scores.size == 0:
        return 0.0
    wins = np.sum(pos_scores[:, None] > neg_scores[None, :])
    ties = np.sum(pos_scores[:, None] == neg_scores[None, :])
    total_pairs = pos_scores.size * neg_scores.size
    return float((wins + 0.5 * ties) / total_pairs)


def _candidate_thresholds(scores, baseline_threshold=DEFAULT_THRESHOLD_BASELINE):
    candidates = {round(float(baseline_threshold), 6)}
    for score in scores:
        val = round(float(score), 6)
        candidates.add(val)
        candidates.add(round(max(0.0, float(score) - 1e-6), 6))
    return sorted(candidates)


def _select_threshold(y_true, y_prob, baseline_threshold=DEFAULT_THRESHOLD_BASELINE):
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    best = None
    best_threshold = baseline_threshold
    best_metrics = None
    for threshold in _candidate_thresholds(y_prob, baseline_threshold=baseline_threshold):
        pred = (y_prob >= threshold).astype(int)
        tp = int(np.sum((pred == 1) & (y_true == 1)))
        tn = int(np.sum((pred == 0) & (y_true == 0)))
        fp = int(np.sum((pred == 1) & (y_true == 0)))
        fn = int(np.sum((pred == 0) & (y_true == 1)))
        sensitivity = tp / max(tp + fn, 1)
        specificity = tn / max(tn + fp, 1)
        balanced_accuracy = (sensitivity + specificity) / 2.0
        objective = (-balanced_accuracy, -sensitivity, abs(float(threshold) - float(baseline_threshold)))
        if best is None or objective < best:
            best = objective
            best_threshold = float(threshold)
            best_metrics = {
                "balanced_accuracy": round(float(balanced_accuracy), 4),
                "sensitivity": round(float(sensitivity), 4),
                "specificity": round(float(specificity), 4),
                "accuracy": round(float((tp + tn) / max(len(y_true), 1)), 4),
            }
    return best_threshold, best_metrics or {}


def _fit_discrete_bucket_model(train_df, validation_df, feature_names):
    best = None
    best_model = None
    best_scores = None
    for c_value in FULL_C_GRID:
        model = Pipeline(
            [
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
                ("lr", LogisticRegression(max_iter=5000, solver="lbfgs", C=c_value, random_state=42)),
            ]
        )
        model.fit(train_df[list(feature_names)], train_df["label"])
        val_scores = model.predict_proba(validation_df[list(feature_names)])[:, 1]
        auc = _pairwise_auc(validation_df["label"].to_numpy(dtype=int), val_scores)
        brier = float(brier_score_loss(validation_df["label"], val_scores))
        objective = (-auc, brier, abs(float(c_value) - 1.0))
        if best is None or objective < best:
            best = objective
            best_model = model
            best_scores = val_scores

    threshold, threshold_metrics = _select_threshold(validation_df["label"], best_scores)
    return best_model, np.asarray(best_scores, dtype=float), threshold, threshold_metrics


def _fit_observed_continuous_model(train_df, validation_df):
    best = None
    best_model = None
    best_scores = None
    feature_names = ["BMI", "Age", "BloodPressure"]
    for c_value in OBSERVED_C_GRID:
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(max_iter=5000, solver="lbfgs", C=c_value, random_state=42)),
            ]
        )
        model.fit(train_df[feature_names], train_df["label"])
        val_scores = model.predict_proba(validation_df[feature_names])[:, 1]
        auc = _pairwise_auc(validation_df["label"].to_numpy(dtype=int), val_scores)
        brier = float(brier_score_loss(validation_df["label"], val_scores))
        objective = (-auc, brier, abs(float(c_value) - 1.0))
        if best is None or objective < best:
            best = objective
            best_model = model
            best_scores = val_scores

    threshold, threshold_metrics = _select_threshold(validation_df["label"], best_scores)
    scaler = best_model.named_steps["scaler"]
    lr = best_model.named_steps["lr"]
    return (
        scaler.mean_.astype(float),
        scaler.scale_.astype(float),
        lr.coef_[0].astype(float),
        float(lr.intercept_[0]),
        np.asarray(best_scores, dtype=float),
        threshold,
        threshold_metrics,
        {name: float(train_df[name].mean()) for name in feature_names},
    )


def _smoothed_probs(series, n_states, laplace_alpha=1.0):
    counts = np.bincount(series.to_numpy(dtype=int), minlength=n_states).astype(float)
    counts += float(laplace_alpha)
    return counts / counts.sum()


def _estimate_bp_given_bmi(train_df, laplace_alpha=1.0):
    table = np.zeros((feature_state_size("BP"), feature_state_size("BMI")), dtype=float)
    for bmi_bucket in range(feature_state_size("BMI")):
        subset = train_df[train_df["BMIBucket"] == bmi_bucket]
        counts = np.bincount(subset["BPBucket"].to_numpy(dtype=int), minlength=feature_state_size("BP")).astype(float)
        counts += float(laplace_alpha)
        table[:, bmi_bucket] = counts / counts.sum()
    return table


def _build_full_cpt(model):
    feature_order = list(model.named_steps["encoder"].feature_names_in_)
    rows = []
    for g, bmi_bucket, age_bucket, bp_bucket, family_hx in product(
        range(feature_state_size("Glucose")),
        range(feature_state_size("BMI")),
        range(feature_state_size("Age")),
        range(feature_state_size("BP")),
        range(feature_state_size("FamilyHx")),
    ):
        rows.append({"Glucose": g, "BMI": bmi_bucket, "Age": age_bucket, "BP": bp_bucket, "FamilyHx": family_hx})

    df = pd.DataFrame(rows)
    probs = model.predict_proba(df[feature_order])[:, 1]
    cpt = np.zeros(
        (
            feature_state_size("Glucose"),
            feature_state_size("BMI"),
            feature_state_size("Age"),
            feature_state_size("BP"),
            feature_state_size("FamilyHx"),
        ),
        dtype=float,
    )
    for idx, row in enumerate(rows):
        combo = (row["Glucose"], row["BMI"], row["Age"], row["BP"], row["FamilyHx"])
        cpt[combo] = float(probs[idx])
    return cpt


@lru_cache(maxsize=1)
def _load_fitted_risk_models():
    splits = split_pima_train_validation_holdout()
    train_df = splits["train"]
    validation_df = splits["validation"]

    full_features = ["GlucoseBucket", "BMIBucket", "AgeBucket", "BPBucket", "FamilyHxProxy"]
    full_train = train_df.rename(
        columns={
            "GlucoseBucket": "Glucose",
            "BMIBucket": "BMI",
            "AgeBucket": "Age",
            "BPBucket": "BP",
            "FamilyHxProxy": "FamilyHx",
        }
    )
    full_validation = validation_df.rename(
        columns={
            "GlucoseBucket": "Glucose",
            "BMIBucket": "BMI",
            "AgeBucket": "Age",
            "BPBucket": "BP",
            "FamilyHxProxy": "FamilyHx",
        }
    )
    full_model, full_val_scores, full_threshold, full_threshold_metrics = _fit_discrete_bucket_model(full_train, full_validation, FULL_PARENT_NODES)
    full_cpt = _build_full_cpt(full_model)
    full_priors = {
        "Glucose": _smoothed_probs(train_df["GlucoseBucket"], feature_state_size("Glucose")),
        "BMI": _smoothed_probs(train_df["BMIBucket"], feature_state_size("BMI")),
        "Age": _smoothed_probs(train_df["AgeBucket"], feature_state_size("Age")),
        "FamilyHx": _smoothed_probs(train_df["FamilyHxProxy"], feature_state_size("FamilyHx")),
    }
    bp_given_bmi = _estimate_bp_given_bmi(train_df)
    full_params = FullBNParameters(
        cpt_t2dm=full_cpt,
        priors=full_priors,
        bp_given_bmi=bp_given_bmi,
        validation_threshold=float(full_threshold),
        validation_metrics={
            "auc": round(float(_pairwise_auc(validation_df["label"], full_val_scores)), 4),
            "brier": round(float(brier_score_loss(validation_df["label"], full_val_scores)), 4),
            "selected_threshold": round(float(full_threshold), 6),
            **full_threshold_metrics,
        },
        metadata={
            "variant_type": "fitted_discrete_bn",
            "runtime_role": "primary_complete_evidence_diagnostic_path",
            "inference_style": "fixed_cpt_bn_inference",
            "feature_set": list(FULL_PARENT_NODES),
            "training_rows": int(len(train_df)),
            "validation_rows": int(len(validation_df)),
            "cpt_shape": list(full_cpt.shape),
        },
    )

    scaler_mean, scaler_scale, coef, intercept, observed_val_scores, observed_threshold, observed_threshold_metrics, feature_means = _fit_observed_continuous_model(train_df, validation_df)
    observed_params = ObservedOnlyParameters(
        coef=coef,
        intercept=intercept,
        scaler_mean=scaler_mean,
        scaler_scale=scaler_scale,
        validation_threshold=float(observed_threshold),
        validation_metrics={
            "auc": round(float(_pairwise_auc(validation_df["label"], observed_val_scores)), 4),
            "brier": round(float(brier_score_loss(validation_df["label"], observed_val_scores)), 4),
            "selected_threshold": round(float(observed_threshold), 6),
            **observed_threshold_metrics,
        },
        feature_means=feature_means,
        metadata={
            "variant_type": "observed_only_continuous_logistic",
            "runtime_role": "partial_observation_fallback_path",
            "inference_style": "continuous_observed_feature_fallback",
            "feature_set": list(OBSERVED_ONLY_NODES),
            "training_rows": int(len(train_df)),
            "validation_rows": int(len(validation_df)),
        },
    )

    return {"full_bn": full_params, "observed_only_bn": observed_params}


class BayesianNetwork:
    def __init__(self, risk_model="auto"):
        if risk_model not in SUPPORTED_RISK_MODELS:
            raise ValueError(f"Unsupported risk model: {risk_model}")
        self.risk_model = risk_model
        self.fitted_models = _load_fitted_risk_models()

    def discretise(self, glucose=None, bmi=None, age=None, bp_diastolic=None, family_hx=None):
        evidence = {}
        if glucose is not None:
            evidence["Glucose"] = bucket_glucose(float(glucose))
            evidence["_raw_glucose"] = float(glucose)
        if bmi is not None:
            evidence["BMI"] = bucket_bmi(float(bmi))
            evidence["_raw_bmi"] = float(bmi)
        if age is not None:
            evidence["Age"] = bucket_age(float(age))
            evidence["_raw_age"] = float(age)
        if bp_diastolic is not None:
            evidence["BP"] = bucket_bp(float(bp_diastolic))
            evidence["_raw_bp"] = float(bp_diastolic)
        if family_hx is not None:
            evidence["FamilyHx"] = 1 if family_hx else 0
            evidence["_raw_family_hx"] = 1 if family_hx else 0
        return evidence

    def get_validation_threshold(self, model_variant):
        return float(self.fitted_models[model_variant].validation_threshold)

    def get_threshold_table(self):
        return {variant: round(self.get_validation_threshold(variant), 6) for variant in ("full_bn", "observed_only_bn")}

    def get_model_registry(self):
        registry = {}
        for variant, model in self.fitted_models.items():
            registry[variant] = {
                "validation_threshold": round(float(model.validation_threshold), 6),
                "validation_metrics": model.validation_metrics,
                **model.metadata,
            }
        return registry

    def get_architecture_profile(self):
        profile = {
            "primary_diagnostic_variant": PRIMARY_DIAGNOSTIC_VARIANT,
            "fallback_diagnostic_variant": FALLBACK_DIAGNOSTIC_VARIANT,
            "requested_risk_model": self.risk_model,
            "insufficient_evidence_behavior": {
                "auto_route": "abstain_and_recommend_additional_measurement",
                "note": "When evidence is insufficient for either the complete-evidence BN path or the observed-only fallback path, the auto policy abstains instead of silently marginalising through the primary model.",
            },
            "auto_routing_policy": {
                "uses_primary_when": "All complete-evidence BN inputs are observed",
                "uses_primary_partial_evidence_when": "BMI/Age/BP are observed and at least one of Glucose or FamilyHx is also observed",
                "uses_fallback_when": "Only BMI/Age/BP are observed and neither Glucose nor FamilyHx is available",
                "fallback_note": "The observed-only path is a robustness fallback for strictly observed-only settings and fairness auditing, not the primary path when any higher-value clinical evidence is already present.",
            },
        }
        if self.risk_model != "auto":
            profile["explicit_risk_model_override"] = {
                "active": True,
                "warning": "Explicit risk-model selection bypasses the auto abstention/route-selection safety policy. Reported metrics should be interpreted as forced-path analyses rather than the default safety-aware deployment policy.",
            }
        return profile

    def _resolve_variant(self, evidence, override=None):
        if override in {PRIMARY_DIAGNOSTIC_VARIANT, FALLBACK_DIAGNOSTIC_VARIANT}:
            return override, "explicit_model_variant_override"
        if self.risk_model in {PRIMARY_DIAGNOSTIC_VARIANT, FALLBACK_DIAGNOSTIC_VARIANT}:
            return self.risk_model, "explicit_risk_model_selection"

        has_complete_evidence = all(node in evidence for node in FULL_PARENT_NODES)
        has_observed_only_features = all(node in evidence for node in OBSERVED_ONLY_NODES)
        if has_complete_evidence:
            return PRIMARY_DIAGNOSTIC_VARIANT, "complete_evidence_primary_path"
        if has_observed_only_features:
            if any(node in evidence for node in ("Glucose", "FamilyHx")):
                return PRIMARY_DIAGNOSTIC_VARIANT, "partial_evidence_primary_path_with_observed_only_support"
            return FALLBACK_DIAGNOSTIC_VARIANT, "partial_observation_fallback_path"
        return INSUFFICIENT_EVIDENCE_VARIANT, "insufficient_evidence_requires_additional_measurement"

    def _infer_full_bn(self, evidence):
        model = self.fitted_models["full_bn"]
        hidden_nodes = [node for node in FULL_PARENT_NODES if node not in evidence]
        sizes = {feature: feature_state_size(feature) for feature in FULL_PARENT_NODES}

        p_yes_total = 0.0
        p_no_total = 0.0
        for hidden_values in product(*[range(sizes[node]) for node in hidden_nodes]):
            hidden_evidence = dict(zip(hidden_nodes, hidden_values))
            full = {**evidence, **hidden_evidence}

            weight = 1.0
            if "BMI" not in evidence:
                weight *= model.priors["BMI"][full["BMI"]]
            if "Age" not in evidence:
                weight *= model.priors["Age"][full["Age"]]
            if "Glucose" not in evidence:
                weight *= model.priors["Glucose"][full["Glucose"]]
            if "FamilyHx" not in evidence:
                weight *= model.priors["FamilyHx"][full["FamilyHx"]]
            if "BP" not in evidence:
                weight *= model.bp_given_bmi[full["BP"], full["BMI"]]
            else:
                weight *= model.bp_given_bmi[full["BP"], full["BMI"]]

            p_yes = model.cpt_t2dm[full["Glucose"], full["BMI"], full["Age"], full["BP"], full["FamilyHx"]]
            p_yes_total += weight * p_yes
            p_no_total += weight * (1.0 - p_yes)

        total = p_yes_total + p_no_total
        if total <= 0:
            return 0.35
        return float(p_yes_total / total)

    def _extract_observed_feature(self, evidence, feature_name):
        raw_key = f"_raw_{feature_name.lower()}"
        if raw_key in evidence:
            return float(evidence[raw_key])
        if feature_name in evidence:
            return representative_value(feature_name, int(evidence[feature_name]))
        if feature_name == "BP" and "HighBP" in evidence:
            return float(HIGHBP_TO_DIASTOLIC_PROXY[int(evidence["HighBP"])])
        return None

    def _infer_observed_only(self, evidence):
        model = self.fitted_models["observed_only_bn"]
        bmi_value = self._extract_observed_feature(evidence, "BMI")
        age_value = self._extract_observed_feature(evidence, "Age")
        bp_value = self._extract_observed_feature(evidence, "BP")

        x = np.array(
            [
                [
                    float(model.feature_means["BMI"] if bmi_value is None else bmi_value),
                    float(model.feature_means["Age"] if age_value is None else age_value),
                    float(model.feature_means["BloodPressure"] if bp_value is None else bp_value),
                ]
            ],
            dtype=float,
        )
        x_scaled = (x - model.scaler_mean) / np.maximum(model.scaler_scale, 1e-6)
        logit = float((x_scaled @ model.coef.reshape(-1, 1) + model.intercept).ravel()[0])
        return float(1.0 / (1.0 + np.exp(-logit)))

    def infer(self, evidence: dict, compute_drivers: bool = True, model_variant=None) -> dict:
        bucket_evidence = {key: value for key, value in evidence.items() if not key.startswith("_")}
        selected_variant, route_reason = self._resolve_variant(bucket_evidence, override=model_variant)
        if selected_variant == INSUFFICIENT_EVIDENCE_VARIANT:
            return {
                "p_yes": None,
                "p_no": None,
                "top_drivers": [],
                "confidence": "Insufficient",
                "model_variant": selected_variant,
                "is_fallback_variant": False,
                "route_reason": route_reason,
                "status": "insufficient_evidence",
                "recommended_next_step": "Collect missing glucose, family-history, or blood-pressure evidence before issuing a diagnostic probability under the auto policy.",
            }
        if selected_variant == FALLBACK_DIAGNOSTIC_VARIANT:
            p_yes = self._infer_observed_only(evidence)
            relevant_nodes = OBSERVED_ONLY_NODES
        else:
            p_yes = self._infer_full_bn(bucket_evidence)
            relevant_nodes = FULL_PARENT_NODES

        p_no = 1.0 - p_yes
        top_drivers = self._compute_drivers(evidence, p_yes, selected_variant) if compute_drivers else []
        observed_count = sum(1 for node in relevant_nodes if node in bucket_evidence)
        if selected_variant == "observed_only_bn":
            confidence = "High" if observed_count == 3 else ("Medium" if observed_count >= 2 else "Low")
        else:
            confidence = "High" if observed_count >= 4 else ("Medium" if observed_count >= 2 else "Low")

        return {
            "p_yes": round(float(p_yes), 4),
            "p_no": round(float(p_no), 4),
            "top_drivers": top_drivers,
            "confidence": confidence,
            "model_variant": selected_variant,
            "is_fallback_variant": selected_variant == FALLBACK_DIAGNOSTIC_VARIANT,
            "route_reason": route_reason,
            "status": "ok",
            "safety_override_active": self.risk_model != "auto",
            "safety_override_warning": (
                "Explicit risk-model selection bypasses the auto abstention/route-selection safety policy."
                if self.risk_model != "auto"
                else None
            ),
        }

    def _compute_drivers(self, evidence: dict, baseline_p: float, selected_variant: str) -> list:
        relevant_nodes = OBSERVED_ONLY_NODES if selected_variant == "observed_only_bn" else FULL_PARENT_NODES
        label_map = {
            "Glucose": [f"{label} glucose" for label in FEATURE_BUCKET_LABELS["Glucose"]],
            "BMI": [f"{label} BMI" for label in FEATURE_BUCKET_LABELS["BMI"]],
            "Age": [f"{label} age" for label in FEATURE_BUCKET_LABELS["Age"]],
            "BP": [f"{label} BP" for label in FEATURE_BUCKET_LABELS["BP"]],
            "FamilyHx": ["No family history", "Positive family history"],
        }

        drivers = []
        for node in relevant_nodes:
            if node not in evidence:
                continue
            counterfactual = dict(evidence)
            counterfactual[node] = 0
            raw_key = f"_raw_{node.lower()}"
            if raw_key in counterfactual and node != "FamilyHx":
                counterfactual[raw_key] = low_risk_raw_value(node)
            if node == "FamilyHx":
                counterfactual["_raw_family_hx"] = 0
            cf_p = self.infer(counterfactual, compute_drivers=False, model_variant=selected_variant)["p_yes"]
            if cf_p is None:
                continue
            impact = float(baseline_p) - float(cf_p)
            if impact > 0.005:
                drivers.append(
                    {
                        "feature": label_map[node][int(evidence[node])],
                        "impact": round(float(impact), 4),
                        "direction": "increases risk",
                    }
                )
        drivers.sort(key=lambda item: item["impact"], reverse=True)
        return drivers[:3]
