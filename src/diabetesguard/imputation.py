import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler

from .paths import FHX_IMPUTER_PATH, FHX_MODEL_PATH, GLUCOSE_IMPUTER_PATH, IMPUTER_METRICS_PATH, OUTPUTS_DIR, PIMA_PATH


def _bmi_bucket(bmi):
    return 0 if bmi < 25 else (1 if bmi < 30 else 2)


def _age_bucket(age):
    return 0 if age < 40 else (1 if age < 60 else 2)


def _bp_bucket(bp_diastolic):
    return 0 if bp_diastolic < 80 else (1 if bp_diastolic < 90 else 2)


def _bp_high(bp_diastolic):
    return 1 if bp_diastolic >= 80 else 0


def _glucose_bucket(glucose):
    return 0 if glucose < 100 else (1 if glucose < 126 else 2)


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
        x_scaled = (x - self.scaler_mean) / self.scaler_scale
        logits = (x_scaled @ self.coef.T + self.intercept) / max(float(self.temperature), 1e-6)
        probs_raw = _softmax(logits[0])

        probs = np.zeros(3, dtype=float)
        for idx, cls in enumerate(self.classes.astype(int)):
            probs[cls] = probs_raw[idx]
        return _normalise_probs(probs)


@dataclass
class FamilyHxPrior:
    table: dict
    fallback: np.ndarray

    def predict_proba(self, bmi, age, bp_high_flag):
        bp_val = 85.0 if int(bp_high_flag) == 1 else 68.0
        key = f"b{_bmi_bucket(float(bmi))}_a{_age_bucket(float(age))}_bp{_bp_bucket(bp_val)}"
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
        x_scaled = (x - self.scaler_mean) / self.scaler_scale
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


def _as_binary_coef(model):
    if model.coef_.shape[0] == 1:
        return model.coef_
    return model.coef_[1:2, :]


def _as_binary_intercept(model):
    if model.intercept_.shape[0] == 1:
        return model.intercept_
    return model.intercept_[1:2]


def _update_metrics(path, section_name, metrics):
    payload = _load_or_create_metrics(path)
    payload[section_name] = metrics
    _save_calibration_metrics(path, payload)


def _fallback_fhx_prior_for_model(df, laplace_alpha=1.0):
    grouped = df.groupby(["bmi_bucket", "age_bucket", "bp_bucket"])["family_hx_proxy"]
    table = {}
    for (b, a, bp), s in grouped:
        yes_count = float(s.sum())
        total = float(len(s))
        p_yes = (yes_count + laplace_alpha) / (total + 2.0 * laplace_alpha)
        key = f"b{int(b)}_a{int(a)}_bp{int(bp)}"
        table[key] = [round(1.0 - p_yes, 8), round(p_yes, 8)]
    global_yes = float(df["family_hx_proxy"].mean())
    fallback = [round(1.0 - global_yes, 8), round(global_yes, 8)]
    return {"table": table, "fallback": fallback}


def _prepare_pima_for_imputation(pima_path=PIMA_PATH):
    if not os.path.exists(pima_path):
        raise FileNotFoundError(f"Pima dataset not found: {pima_path}")

    df = pd.read_csv(pima_path)
    req_cols = ["Glucose", "BMI", "BloodPressure", "Age", "DiabetesPedigreeFunction"]
    missing_cols = [c for c in req_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Pima missing required columns: {missing_cols}")

    df = df[(df["Glucose"] > 0) & (df["BMI"] > 0) & (df["BloodPressure"] > 0) & (df["Age"] > 0)].copy()
    df["glucose_bucket"] = df["Glucose"].apply(_glucose_bucket).astype(int)
    df["bmi_bucket"] = df["BMI"].apply(_bmi_bucket).astype(int)
    df["age_bucket"] = df["Age"].apply(_age_bucket).astype(int)
    df["bp_bucket"] = df["BloodPressure"].apply(_bp_bucket).astype(int)
    df["bp_high"] = df["BloodPressure"].apply(_bp_high).astype(int)
    df["family_hx_proxy"] = (df["DiabetesPedigreeFunction"] >= 0.5).astype(int)
    return df


def train_glucose_imputer_artifact(pima_path=PIMA_PATH, output_path=GLUCOSE_IMPUTER_PATH, temperature=1.0):
    df = _prepare_pima_for_imputation(pima_path)
    x = df[["BMI", "Age", "bp_high"]].to_numpy(dtype=float)
    y = df["glucose_bucket"].to_numpy(dtype=int)

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    model = LogisticRegression(
        max_iter=2000,
        solver="lbfgs",
        random_state=42,
    )
    model.fit(x_scaled, y)

    probs = model.predict_proba(x_scaled)
    one_hot = np.eye(3)[y]
    metrics = {
        "feature_order": ["BMI", "Age", "BPHigh"],
        "log_loss": round(float(log_loss(y, probs, labels=[0, 1, 2])), 6),
        "brier_multiclass_mse": round(float(np.mean((one_hot - probs) ** 2)), 6),
        "reliability_high_glucose": _reliability_bins_binary((y == 2).astype(int), probs[:, 2]),
    }
    _update_metrics(_artifact_metrics_path(output_path), "glucose", metrics)

    artifact = {
        "feature_order": ["BMI", "Age", "BPHigh"],
        "classes": model.classes_.astype(int).tolist(),
        "coef": model.coef_.tolist(),
        "intercept": model.intercept_.tolist(),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "temperature": float(temperature),
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)
    return artifact


def train_fhx_prior_artifact(pima_path=PIMA_PATH, output_path=FHX_IMPUTER_PATH, laplace_alpha=1.0):
    df = _prepare_pima_for_imputation(pima_path)
    grouped = df.groupby(["bmi_bucket", "age_bucket", "bp_bucket"])["family_hx_proxy"]

    table = {}
    for (b, a, bp), s in grouped:
        yes_count = float(s.sum())
        total = float(len(s))
        p_yes = (yes_count + laplace_alpha) / (total + 2.0 * laplace_alpha)
        key = f"b{int(b)}_a{int(a)}_bp{int(bp)}"
        table[key] = [round(1.0 - p_yes, 8), round(p_yes, 8)]

    global_yes = float(df["family_hx_proxy"].mean())
    fallback = [round(1.0 - global_yes, 8), round(global_yes, 8)]

    artifact = {
        "feature_key": "BMI_bucket,Age_bucket,BP_bucket",
        "laplace_alpha": float(laplace_alpha),
        "fallback": fallback,
        "table": table,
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
    df = _prepare_pima_for_imputation(pima_path)
    x = df[["BMI", "Age", "bp_high"]].to_numpy(dtype=float)
    y = df["family_hx_proxy"].to_numpy(dtype=int)

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    model = LogisticRegression(max_iter=2000, solver="lbfgs", random_state=42)
    model.fit(x_scaled, y)

    probs = model.predict_proba(x_scaled)
    p_yes = probs[:, 1]
    metrics = {
        "feature_order": ["BMI", "Age", "BPHigh"],
        "log_loss": round(float(log_loss(y, probs, labels=[0, 1])), 6),
        "brier_binary": round(float(brier_score_loss(y, p_yes)), 6),
        "reliability_yes": _reliability_bins_binary(y, p_yes),
    }
    _update_metrics(_artifact_metrics_path(output_path), "family_hx_proxy", metrics)

    artifact = {
        "feature_order": ["BMI", "Age", "BPHigh"],
        "coef": _as_binary_coef(model).tolist(),
        "intercept": _as_binary_intercept(model).tolist(),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "temperature": float(temperature),
        "target": "FamilyHxProxy",
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)

    # Keep prior artifact as compatibility fallback.
    if not os.path.exists(fallback_prior_output_path):
        prior_payload = _fallback_fhx_prior_for_model(df)
        with open(fallback_prior_output_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "feature_key": "BMI_bucket,Age_bucket,BP_bucket",
                    "laplace_alpha": 1.0,
                    "fallback": prior_payload["fallback"],
                    "table": prior_payload["table"],
                    "note": "Fallback prior for FamilyHxProxyModel",
                },
                f,
                indent=2,
            )
    return artifact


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
    _save_calibration_metrics(metrics_output_path, {})
    glucose_artifact = train_glucose_imputer_artifact(
        pima_path=pima_path,
        output_path=glucose_output_path,
        temperature=glucose_temperature,
    )
    fhx_model_artifact = train_fhx_model_artifact(
        pima_path=pima_path,
        output_path=fhx_model_output_path,
        temperature=fhx_temperature,
        fallback_prior_output_path=fhx_output_path,
    )
    fhx_artifact = train_fhx_prior_artifact(pima_path=pima_path, output_path=fhx_output_path)
    if metrics_output_path != _artifact_metrics_path(glucose_output_path):
        payload = _load_or_create_metrics(_artifact_metrics_path(glucose_output_path))
        _save_calibration_metrics(metrics_output_path, payload)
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
    return FamilyHxPrior(
        table=art.get("table", {}),
        fallback=np.array(art.get("fallback", [0.55, 0.45]), dtype=float),
    )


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
