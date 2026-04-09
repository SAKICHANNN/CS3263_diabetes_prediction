import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .paths import GLUCOSE_IMPUTER_PATH, FHX_IMPUTER_PATH, OUTPUTS_DIR, PIMA_PATH


def _bmi_bucket(bmi):
    return 0 if bmi < 25 else (1 if bmi < 30 else 2)


def _age_bucket(age):
    return 0 if age < 40 else (1 if age < 60 else 2)


def _bp_bucket(bp_diastolic):
    return 0 if bp_diastolic < 80 else (1 if bp_diastolic < 90 else 2)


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

    def predict_proba(self, bmi, age, bp_diastolic):
        x = np.array([[float(bmi), float(age), float(bp_diastolic)]], dtype=float)
        x_scaled = (x - self.scaler_mean) / self.scaler_scale
        logits = x_scaled @ self.coef.T + self.intercept
        probs_raw = _softmax(logits[0])

        probs = np.zeros(3, dtype=float)
        for idx, cls in enumerate(self.classes.astype(int)):
            probs[cls] = probs_raw[idx]
        return _normalise_probs(probs)


@dataclass
class FamilyHxPrior:
    table: dict
    fallback: np.ndarray

    def predict_proba(self, bmi, age, bp_diastolic, sex=None):
        key = f"b{_bmi_bucket(float(bmi))}_a{_age_bucket(float(age))}_bp{_bp_bucket(float(bp_diastolic))}"
        probs = self.table.get(key, self.fallback.tolist())
        return _normalise_probs(probs)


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
    df["family_hx_proxy"] = (df["DiabetesPedigreeFunction"] >= 0.5).astype(int)
    return df


def train_glucose_imputer_artifact(pima_path=PIMA_PATH, output_path=GLUCOSE_IMPUTER_PATH):
    df = _prepare_pima_for_imputation(pima_path)
    x = df[["BMI", "Age", "BloodPressure"]].to_numpy(dtype=float)
    y = df["glucose_bucket"].to_numpy(dtype=int)

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    model = LogisticRegression(
        max_iter=2000,
        solver="lbfgs",
        random_state=42,
    )
    model.fit(x_scaled, y)

    artifact = {
        "feature_order": ["BMI", "Age", "BloodPressure"],
        "classes": model.classes_.astype(int).tolist(),
        "coef": model.coef_.tolist(),
        "intercept": model.intercept_.tolist(),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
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


def train_and_save_imputation_artifacts(
    pima_path=PIMA_PATH,
    glucose_output_path=GLUCOSE_IMPUTER_PATH,
    fhx_output_path=FHX_IMPUTER_PATH,
):
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    glucose_artifact = train_glucose_imputer_artifact(pima_path=pima_path, output_path=glucose_output_path)
    fhx_artifact = train_fhx_prior_artifact(pima_path=pima_path, output_path=fhx_output_path)
    return {"glucose": glucose_artifact, "family_hx": fhx_artifact}


def load_glucose_imputer(path=GLUCOSE_IMPUTER_PATH):
    with open(path, "r", encoding="utf-8") as f:
        art = json.load(f)
    return GlucoseImputer(
        classes=np.array(art["classes"], dtype=int),
        coef=np.array(art["coef"], dtype=float),
        intercept=np.array(art["intercept"], dtype=float),
        scaler_mean=np.array(art["scaler_mean"], dtype=float),
        scaler_scale=np.array(art["scaler_scale"], dtype=float),
    )


def load_fhx_prior(path=FHX_IMPUTER_PATH):
    with open(path, "r", encoding="utf-8") as f:
        art = json.load(f)
    return FamilyHxPrior(
        table=art.get("table", {}),
        fallback=np.array(art.get("fallback", [0.55, 0.45]), dtype=float),
    )


def ensure_imputers_ready():
    needs_train = (not os.path.exists(GLUCOSE_IMPUTER_PATH)) or (not os.path.exists(FHX_IMPUTER_PATH))
    if needs_train:
        train_and_save_imputation_artifacts()
    glucose_imputer = load_glucose_imputer()
    fhx_prior = load_fhx_prior()
    return glucose_imputer, fhx_prior
