from __future__ import annotations

import json
import os
from datetime import datetime
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .datasets import PIMA_SPLIT_SEED, load_pima_modeling_frame, split_pima_train_validation_holdout
from .features import AGE_BUCKET_LABELS, bucket_age, bucket_bmi, bucket_bp
from .paths import FHX_IMPUTER_PATH, FHX_MODEL_PATH, GLUCOSE_IMPUTER_PATH, IMPUTER_METRICS_PATH, OUTPUTS_DIR, PIMA_PATH


ARTIFACT_METADATA_VERSION = "imputer_metrics_v2"
TEMPERATURE_GRID = [0.7, 0.85, 1.0, 1.15, 1.35, 1.6, 2.0]


def _normalise_probs(values):
    arr = np.array(values, dtype=float)
    arr = np.clip(arr, 0.0, None)
    total = float(arr.sum())
    if total <= 0:
        return np.ones_like(arr) / len(arr)
    return arr / total


def _softmax(logits):
    shifted = logits - np.max(logits)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)


@dataclass
class GlucoseImputer:
    classes: np.ndarray
    coef: np.ndarray
    intercept: np.ndarray
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    temperature: float = 1.0

    def predict_proba(self, bmi, age, bp_high_flag):
        x = np.array([[float(bmi), float(age), float(bp_high_flag)]], dtype=float)
        x_scaled = (x - self.scaler_mean) / np.maximum(self.scaler_scale, 1e-6)
        logits = (x_scaled @ self.coef.T + self.intercept) / max(float(self.temperature), 1e-6)
        probs_raw = _softmax(logits[0])

        probs = np.zeros(4, dtype=float)
        for idx, cls in enumerate(self.classes.astype(int)):
            probs[cls] = probs_raw[idx]
        return _normalise_probs(probs)


@dataclass
class FamilyHxPrior:
    table: dict
    fallback: np.ndarray

    def predict_proba(self, bmi, age, bp_high_flag):
        bp_val = 85.0 if int(bp_high_flag) == 1 else 68.0
        key = f"b{bucket_bmi(float(bmi))}_a{bucket_age(float(age))}_bp{bucket_bp(bp_val)}"
        probs = self.table.get(key, self.fallback.tolist())
        return _normalise_probs(probs)


@dataclass
class FamilyHxProxyModel:
    coef: np.ndarray
    intercept: np.ndarray
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    temperature: float = 1.0

    def predict_proba(self, bmi, age, bp_high_flag):
        x = np.array([[float(bmi), float(age), float(bp_high_flag)]], dtype=float)
        x_scaled = (x - self.scaler_mean) / np.maximum(self.scaler_scale, 1e-6)
        logits = ((x_scaled @ self.coef.T) + self.intercept) / max(float(self.temperature), 1e-6)
        p_yes = 1.0 / (1.0 + np.exp(-logits[0, 0]))
        probs = np.array([1.0 - p_yes, p_yes], dtype=float)
        return _normalise_probs(probs)


def _reliability_bins_binary(y_true, y_prob, n_bins=10):
    y_true = np.array(y_true, dtype=float)
    y_prob = np.array(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    for i in range(n_bins):
        lo = float(edges[i])
        hi = float(edges[i + 1])
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        bins.append(
            {
                "bin": i,
                "lower": round(lo, 4),
                "upper": round(hi, 4),
                "count": count,
                "mean_pred": round(float(np.mean(y_prob[mask])), 6),
                "empirical_pos_rate": round(float(np.mean(y_true[mask])), 6),
            }
        )
    return bins


def _expected_calibration_error_binary(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_true.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo = float(edges[i])
        hi = float(edges[i + 1])
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if not np.any(mask):
            continue
        gap = abs(float(np.mean(y_prob[mask])) - float(np.mean(y_true[mask])))
        ece += gap * (np.sum(mask) / len(y_true))
    return round(float(ece), 6)


def _binary_calibration_block(y_true, y_prob):
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    return {
        "count": int(len(y_true)),
        "log_loss": round(float(log_loss(y_true, np.column_stack([1.0 - y_prob, y_prob]), labels=[0, 1])), 6),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 6),
        "ece": _expected_calibration_error_binary(y_true, y_prob),
        "reliability_bins": _reliability_bins_binary(y_true, y_prob),
    }


def _multiclass_probs_from_logits(logits, temperature, classes):
    probs = np.zeros((logits.shape[0], 4), dtype=float)
    scaled_logits = logits / max(float(temperature), 1e-6)
    shifted = scaled_logits - np.max(scaled_logits, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    probs_raw = exp_vals / np.sum(exp_vals, axis=1, keepdims=True)
    for idx, cls in enumerate(np.asarray(classes, dtype=int)):
        probs[:, int(cls)] = probs_raw[:, idx]
    probs = np.clip(probs, 1e-8, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    return probs


def _binary_probs_from_logits(logits, temperature):
    scaled = np.asarray(logits, dtype=float) / max(float(temperature), 1e-6)
    probs = 1.0 / (1.0 + np.exp(-scaled))
    return np.clip(probs, 1e-8, 1.0 - 1e-8)


def _select_multiclass_temperature(validation_logits, y_true, classes):
    best = None
    best_temp = 1.0
    for temperature in TEMPERATURE_GRID:
        probs = _multiclass_probs_from_logits(validation_logits, temperature, classes)
        objective = float(log_loss(y_true, probs, labels=[0, 1, 2, 3]))
        if best is None or objective < best:
            best = objective
            best_temp = float(temperature)
    return best_temp


def _select_binary_temperature(validation_logits, y_true):
    best = None
    best_temp = 1.0
    for temperature in TEMPERATURE_GRID:
        probs = _binary_probs_from_logits(validation_logits, temperature)
        objective = float(log_loss(y_true, np.column_stack([1.0 - probs, probs]), labels=[0, 1]))
        if best is None or objective < best:
            best = objective
            best_temp = float(temperature)
    return best_temp


def _build_group_calibration(y_true, y_prob, group_values, label_lookup):
    group_metrics = {}
    group_values = np.asarray(group_values, dtype=int)
    for group_idx, group_label in label_lookup.items():
        mask = group_values == int(group_idx)
        if int(np.sum(mask)) == 0:
            continue
        group_metrics[str(group_label)] = _binary_calibration_block(np.asarray(y_true)[mask], np.asarray(y_prob)[mask])
    return group_metrics


def _artifact_metrics_path(output_path):
    return os.path.join(os.path.dirname(output_path), os.path.basename(IMPUTER_METRICS_PATH))


def _save_calibration_metrics(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _load_or_create_metrics(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _update_metrics(path, section_name, metrics):
    payload = _load_or_create_metrics(path)
    payload[section_name] = metrics
    _save_calibration_metrics(path, payload)


def _as_binary_coef(model):
    if model.coef_.shape[0] == 1:
        return model.coef_
    return model.coef_[1:2, :]


def _as_binary_intercept(model):
    if model.intercept_.shape[0] == 1:
        return model.intercept_
    return model.intercept_[1:2]


def _fit_multiclass_logistic(train_x, train_y):
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(train_x)
    model = LogisticRegression(max_iter=2000, solver="lbfgs", random_state=42)
    model.fit(x_scaled, train_y)
    return scaler, model


def _fit_binary_logistic(train_x, train_y):
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(train_x)
    model = LogisticRegression(max_iter=2000, solver="lbfgs", random_state=42)
    model.fit(x_scaled, train_y)
    return scaler, model


def _build_artifact_metadata(train_df, validation_df, holdout_df, calibration_method, temperature, target_name, feature_order):
    return {
        "artifact_metadata_version": ARTIFACT_METADATA_VERSION,
        "created_at_utc": datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
        "dataset": "Pima_Indians_Diabetes",
        "split_protocol": "train_validation_holdout_case_control",
        "split_seed": int(PIMA_SPLIT_SEED),
        "feature_order": list(feature_order),
        "target": target_name,
        "calibration_method": calibration_method,
        "selected_temperature": round(float(temperature), 6),
        "temperature_candidates": [float(val) for val in TEMPERATURE_GRID],
        "split_sizes": {
            "train": int(len(train_df)),
            "validation": int(len(validation_df)),
            "holdout": int(len(holdout_df)),
        },
    }


def _prepare_pima_for_imputation(pima_path=PIMA_PATH):
    df = load_pima_modeling_frame(pima_path)
    return _rename_imputation_frame(df)


def _rename_imputation_frame(df):
    return df.rename(
        columns={
            "GlucoseBucket": "glucose_bucket",
            "BMIBucket": "bmi_bucket",
            "AgeBucket": "age_bucket",
            "BPBucket": "bp_bucket",
            "BPHigh": "bp_high",
            "FamilyHxProxy": "family_hx_proxy",
        }
    )


def _fallback_fhx_prior_for_model(df, laplace_alpha=1.0):
    grouped = df.groupby(["bmi_bucket", "age_bucket", "bp_bucket"])["family_hx_proxy"]
    table = {}
    for (b, a, bp), series in grouped:
        yes_count = float(series.sum())
        total = float(len(series))
        p_yes = (yes_count + laplace_alpha) / (total + 2.0 * laplace_alpha)
        key = f"b{int(b)}_a{int(a)}_bp{int(bp)}"
        table[key] = [round(1.0 - p_yes, 8), round(p_yes, 8)]
    global_yes = float(df["family_hx_proxy"].mean())
    fallback = [round(1.0 - global_yes, 8), round(global_yes, 8)]
    return {"table": table, "fallback": fallback}


def _oof_multiclass_probs(x, y):
    oof_probs = np.zeros((len(y), len(np.unique(y))), dtype=float)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for train_idx, test_idx in splitter.split(x, y):
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x[train_idx])
        x_test = scaler.transform(x[test_idx])
        model = LogisticRegression(max_iter=2000, solver="lbfgs", random_state=42)
        model.fit(x_train, y[train_idx])
        probs = model.predict_proba(x_test)
        for class_idx, class_label in enumerate(model.classes_.astype(int)):
            oof_probs[test_idx, class_label] = probs[:, class_idx]
    return oof_probs


def _oof_binary_probs(x, y):
    oof_probs = np.zeros(len(y), dtype=float)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for train_idx, test_idx in splitter.split(x, y):
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x[train_idx])
        x_test = scaler.transform(x[test_idx])
        model = LogisticRegression(max_iter=2000, solver="lbfgs", random_state=42)
        model.fit(x_train, y[train_idx])
        probs = model.predict_proba(x_test)[:, 1]
        oof_probs[test_idx] = probs
    return oof_probs


def train_glucose_imputer_artifact(pima_path=PIMA_PATH, output_path=GLUCOSE_IMPUTER_PATH, temperature=1.0):
    split_frames = split_pima_train_validation_holdout(pima_path)
    train_df = _rename_imputation_frame(split_frames["train"].copy())
    validation_df = _rename_imputation_frame(split_frames["validation"].copy())
    holdout_df = _rename_imputation_frame(split_frames["holdout"].copy())

    feature_order = ["BMI", "Age", "BPHigh"]
    train_x = train_df[["BMI", "Age", "bp_high"]].to_numpy(dtype=float)
    train_y = train_df["glucose_bucket"].to_numpy(dtype=int)
    validation_x = validation_df[["BMI", "Age", "bp_high"]].to_numpy(dtype=float)
    validation_y = validation_df["glucose_bucket"].to_numpy(dtype=int)
    holdout_x = holdout_df[["BMI", "Age", "bp_high"]].to_numpy(dtype=float)
    holdout_y = holdout_df["glucose_bucket"].to_numpy(dtype=int)

    scaler, model = _fit_multiclass_logistic(train_x, train_y)
    validation_logits = scaler.transform(validation_x) @ model.coef_.T + model.intercept_
    selected_temperature = _select_multiclass_temperature(validation_logits, validation_y, model.classes_)

    holdout_logits = scaler.transform(holdout_x) @ model.coef_.T + model.intercept_
    holdout_probs = _multiclass_probs_from_logits(holdout_logits, selected_temperature, model.classes_)
    holdout_high_glucose = holdout_probs[:, 2] + holdout_probs[:, 3]

    train_oof_probs = _oof_multiclass_probs(train_x, train_y)
    train_oof_high_glucose = train_oof_probs[:, 2] + train_oof_probs[:, 3]

    one_hot_holdout = np.eye(4)[holdout_y]
    imputer_metrics = {
        "target": "GlucoseBucket4",
        "feature_order": feature_order,
        "calibration_method": "temperature_scaling",
        "selected_temperature": round(float(selected_temperature), 6),
        "evaluation_protocol": "train_fit_validation_temperature_holdout_report",
        "oof_training_metrics": {
            "evaluation_protocol": "5-fold_stratified_oof_on_train_split",
            "log_loss": round(float(log_loss(train_y, train_oof_probs, labels=[0, 1, 2, 3])), 6),
            "brier_multiclass_mse": round(float(np.mean((np.eye(4)[train_y] - train_oof_probs) ** 2)), 6),
            "high_glucose_ovr_auc": round(float(roc_auc_score((train_y >= 2).astype(int), train_oof_high_glucose)), 6),
        },
        "holdout_metrics": {
            "multiclass_log_loss": round(float(log_loss(holdout_y, holdout_probs, labels=[0, 1, 2, 3])), 6),
            "multiclass_brier_mse": round(float(np.mean((one_hot_holdout - holdout_probs) ** 2)), 6),
            "high_glucose_ovr_auc": round(float(roc_auc_score((holdout_y >= 2).astype(int), holdout_high_glucose)), 6),
        },
        "imputer_calibration_overall": {
            **_binary_calibration_block((holdout_y >= 2).astype(int), holdout_high_glucose),
            "metric_target": "HighGlucoseOrVeryHigh",
        },
        "imputer_calibration_by_group": _build_group_calibration(
            (holdout_y >= 2).astype(int),
            holdout_high_glucose,
            holdout_df["age_bucket"].to_numpy(dtype=int),
            {idx: label for idx, label in enumerate(AGE_BUCKET_LABELS)},
        ),
        "artifact_metadata": _build_artifact_metadata(
            train_df,
            validation_df,
            holdout_df,
            calibration_method="temperature_scaling",
            temperature=selected_temperature,
            target_name="GlucoseBucket4",
            feature_order=feature_order,
        ),
    }

    artifact = {
        "artifact_metadata_version": ARTIFACT_METADATA_VERSION,
        "feature_order": feature_order,
        "classes": model.classes_.astype(int).tolist(),
        "coef": model.coef_.tolist(),
        "intercept": model.intercept_.tolist(),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "temperature": float(selected_temperature),
        "artifact_metadata": imputer_metrics["artifact_metadata"],
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)
    return artifact, imputer_metrics


def train_fhx_prior_artifact(pima_path=PIMA_PATH, output_path=FHX_IMPUTER_PATH, laplace_alpha=1.0):
    df = _prepare_pima_for_imputation(pima_path)
    grouped = df.groupby(["bmi_bucket", "age_bucket", "bp_bucket"])["family_hx_proxy"]

    table = {}
    for (b, a, bp), series in grouped:
        yes_count = float(series.sum())
        total = float(len(series))
        p_yes = (yes_count + laplace_alpha) / (total + 2.0 * laplace_alpha)
        key = f"b{int(b)}_a{int(a)}_bp{int(bp)}"
        table[key] = [round(1.0 - p_yes, 8), round(p_yes, 8)]

    global_yes = float(df["family_hx_proxy"].mean())
    fallback = [round(1.0 - global_yes, 8), round(global_yes, 8)]

    artifact = {
        "artifact_metadata_version": ARTIFACT_METADATA_VERSION,
        "feature_key": "BMI_bucket,Age_bucket,BP_bucket",
        "laplace_alpha": float(laplace_alpha),
        "fallback": fallback,
        "table": table,
        "target": "FamilyHxProxy",
        "note": "Fallback prior for FamilyHxProxy; not the primary calibrated model artifact.",
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)
    return artifact


def train_fhx_model_artifact(
    pima_path=PIMA_PATH,
    output_path=FHX_MODEL_PATH,
    temperature=1.0,
    fallback_prior_output_path=FHX_IMPUTER_PATH,
):
    split_frames = split_pima_train_validation_holdout(pima_path)
    train_df = _rename_imputation_frame(split_frames["train"].copy())
    validation_df = _rename_imputation_frame(split_frames["validation"].copy())
    holdout_df = _rename_imputation_frame(split_frames["holdout"].copy())

    feature_order = ["BMI", "Age", "BPHigh"]
    train_x = train_df[["BMI", "Age", "bp_high"]].to_numpy(dtype=float)
    train_y = train_df["family_hx_proxy"].to_numpy(dtype=int)
    validation_x = validation_df[["BMI", "Age", "bp_high"]].to_numpy(dtype=float)
    validation_y = validation_df["family_hx_proxy"].to_numpy(dtype=int)
    holdout_x = holdout_df[["BMI", "Age", "bp_high"]].to_numpy(dtype=float)
    holdout_y = holdout_df["family_hx_proxy"].to_numpy(dtype=int)

    scaler, model = _fit_binary_logistic(train_x, train_y)
    validation_logits = (scaler.transform(validation_x) @ _as_binary_coef(model).T + _as_binary_intercept(model)).ravel()
    selected_temperature = _select_binary_temperature(validation_logits, validation_y)
    holdout_logits = (scaler.transform(holdout_x) @ _as_binary_coef(model).T + _as_binary_intercept(model)).ravel()
    holdout_probs = _binary_probs_from_logits(holdout_logits, selected_temperature)
    train_oof_probs = _oof_binary_probs(train_x, train_y)

    imputer_metrics = {
        "feature_order": feature_order,
        "target": "FamilyHxProxy",
        "evaluation_protocol": "train_fit_validation_temperature_holdout_report",
        "calibration_method": "temperature_scaling",
        "selected_temperature": round(float(selected_temperature), 6),
        "note": "FamilyHxProxy is derived from DiabetesPedigreeFunction >= 0.5 and is not true recovered family history.",
        "oof_training_metrics": {
            "evaluation_protocol": "5-fold_stratified_oof_on_train_split",
            "log_loss": round(float(log_loss(train_y, np.column_stack([1.0 - train_oof_probs, train_oof_probs]), labels=[0, 1])), 6),
            "brier_binary": round(float(brier_score_loss(train_y, train_oof_probs)), 6),
            "roc_auc": round(float(roc_auc_score(train_y, train_oof_probs)), 6),
        },
        "holdout_metrics": {
            "log_loss": round(float(log_loss(holdout_y, np.column_stack([1.0 - holdout_probs, holdout_probs]), labels=[0, 1])), 6),
            "brier_binary": round(float(brier_score_loss(holdout_y, holdout_probs)), 6),
            "roc_auc": round(float(roc_auc_score(holdout_y, holdout_probs)), 6),
        },
        "imputer_calibration_overall": {
            **_binary_calibration_block(holdout_y, holdout_probs),
            "metric_target": "FamilyHxProxyYes",
        },
        "imputer_calibration_by_group": _build_group_calibration(
            holdout_y,
            holdout_probs,
            holdout_df["age_bucket"].to_numpy(dtype=int),
            {idx: label for idx, label in enumerate(AGE_BUCKET_LABELS)},
        ),
        "artifact_metadata": _build_artifact_metadata(
            train_df,
            validation_df,
            holdout_df,
            calibration_method="temperature_scaling",
            temperature=selected_temperature,
            target_name="FamilyHxProxy",
            feature_order=feature_order,
        ),
    }

    artifact = {
        "artifact_metadata_version": ARTIFACT_METADATA_VERSION,
        "feature_order": feature_order,
        "coef": _as_binary_coef(model).tolist(),
        "intercept": _as_binary_intercept(model).tolist(),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "temperature": float(selected_temperature),
        "target": "FamilyHxProxy",
        "artifact_metadata": imputer_metrics["artifact_metadata"],
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)

    if not os.path.exists(fallback_prior_output_path):
        prior_payload = _fallback_fhx_prior_for_model(df)
        with open(fallback_prior_output_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "feature_key": "BMI_bucket,Age_bucket,BP_bucket",
                    "laplace_alpha": 1.0,
                    "fallback": prior_payload["fallback"],
                    "table": prior_payload["table"],
                    "target": "FamilyHxProxy",
                    "note": "Fallback prior for the FamilyHxProxy model.",
                },
                f,
                indent=2,
            )
    return artifact, imputer_metrics


def train_and_save_imputation_artifacts(
    pima_path=PIMA_PATH,
    glucose_output_path=GLUCOSE_IMPUTER_PATH,
    fhx_output_path=FHX_IMPUTER_PATH,
    fhx_model_output_path=FHX_MODEL_PATH,
    metrics_output_path=IMPUTER_METRICS_PATH,
    glucose_temperature=1.0,
    fhx_temperature=1.0,
):
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    glucose_artifact, glucose_metrics = train_glucose_imputer_artifact(
        pima_path=pima_path,
        output_path=glucose_output_path,
        temperature=glucose_temperature,
    )
    fhx_model_artifact, fhx_metrics = train_fhx_model_artifact(
        pima_path=pima_path,
        output_path=fhx_model_output_path,
        temperature=fhx_temperature,
        fallback_prior_output_path=fhx_output_path,
    )
    fhx_artifact = train_fhx_prior_artifact(pima_path=pima_path, output_path=fhx_output_path)
    metrics_payload = {
        "artifact_metadata_version": ARTIFACT_METADATA_VERSION,
        "generated_at_utc": datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
        "training_data": {
            "dataset": "Pima_Indians_Diabetes",
            "split_protocol": "train_validation_holdout_case_control",
            "split_seed": int(PIMA_SPLIT_SEED),
            "groups_reported": {"age_bucket": list(AGE_BUCKET_LABELS)},
            "sex_group_available": False,
        },
        "glucose": glucose_metrics,
        "family_hx_proxy": fhx_metrics,
    }
    _save_calibration_metrics(metrics_output_path, metrics_payload)
    return {"glucose": glucose_artifact, "family_hx_proxy_model": fhx_model_artifact, "family_hx_prior": fhx_artifact}


def load_glucose_imputer(path=GLUCOSE_IMPUTER_PATH):
    with open(path, "r", encoding="utf-8") as f:
        art = json.load(f)
    return GlucoseImputer(
        classes=np.array(art["classes"], dtype=int),
        coef=np.array(art["coef"], dtype=float),
        intercept=np.array(art["intercept"], dtype=float),
        scaler_mean=np.array(art["scaler_mean"], dtype=float),
        scaler_scale=np.array(art["scaler_scale"], dtype=float),
        temperature=float(art.get("temperature", 1.0)),
    )


def load_fhx_prior(path=FHX_IMPUTER_PATH):
    with open(path, "r", encoding="utf-8") as f:
        art = json.load(f)
    return FamilyHxPrior(table=art.get("table", {}), fallback=np.array(art.get("fallback", [0.55, 0.45]), dtype=float))


def load_fhx_model(path=FHX_MODEL_PATH):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        art = json.load(f)
    return FamilyHxProxyModel(
        coef=np.array(art["coef"], dtype=float),
        intercept=np.array(art["intercept"], dtype=float),
        scaler_mean=np.array(art["scaler_mean"], dtype=float),
        scaler_scale=np.array(art["scaler_scale"], dtype=float),
        temperature=float(art.get("temperature", 1.0)),
    )


def ensure_imputers_ready():
    needs_train = (
        (not os.path.exists(GLUCOSE_IMPUTER_PATH))
        or (not os.path.exists(FHX_MODEL_PATH))
        or (not os.path.exists(FHX_IMPUTER_PATH))
        or (not os.path.exists(IMPUTER_METRICS_PATH))
    )
    if needs_train:
        train_and_save_imputation_artifacts()
    glucose_imputer = load_glucose_imputer()
    fhx_model = load_fhx_model()
    fhx_prior = load_fhx_prior()
    return glucose_imputer, fhx_model, fhx_prior
