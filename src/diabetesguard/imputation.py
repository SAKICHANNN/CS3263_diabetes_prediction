from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .datasets import PIMA_SPLIT_SEED, load_pima_modeling_frame, split_pima_train_validation_holdout
from .features import AGE_BUCKET_LABELS, BMI_BUCKET_LABELS, BRFSS_AGE_MIDPOINT, bucket_age, bucket_bmi
from .paths import BRFSS_PATH, FHX_IMPUTER_PATH, FHX_MODEL_PATH, GLUCOSE_IMPUTER_PATH, IMPUTER_METRICS_PATH, OUTPUTS_DIR, PIMA_PATH


ARTIFACT_METADATA_VERSION = "imputer_metrics_v5"
IMPUTER_FEATURE_COLUMNS = ["BMI", "Age", "BPHigh"]
TEMPERATURE_GRID = [round(float(val), 2) for val in np.linspace(0.6, 2.4, 19)]
ENSEMBLE_SEEDS = [42, 43, 44]
PROXY_UNCERTAINTY_SHRINK = 0.25
MODEL_PRIOR_BLEND = 0.30
CONDITIONAL_PRIOR_BLEND = 0.60
OOD_BASE_MIX = 0.20
OOD_MAX_MIX = 0.65
OOD_TAIL_SCALE = 0.15


def _now_utc_iso():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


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


def _safe_std(value):
    return max(float(value), 1e-6)


def _validate_bp_high_flag(bp_high_flag):
    value = float(bp_high_flag)
    if value not in {0.0, 1.0}:
        raise ValueError(f"bp_high_flag must be binary 0/1, got {bp_high_flag!r}")
    return int(value)


def _mix_prob_sources(prob_sources, fallback):
    fallback = _normalise_probs(fallback)
    total_weight = 0.0
    blended = np.zeros_like(fallback, dtype=float)
    applied_weights = {}
    for name, (weight, probs) in prob_sources.items():
        applied_weight = min(max(float(weight), 0.0), 1.0)
        if applied_weight <= 0:
            continue
        blended += applied_weight * _normalise_probs(probs)
        total_weight += applied_weight
        applied_weights[name] = round(applied_weight, 6)
    residual = max(0.0, 1.0 - total_weight)
    blended += residual * fallback
    applied_weights["fallback"] = round(float(residual), 6)
    return _normalise_probs(blended), applied_weights


def _build_feature_profile(df):
    profile = {}
    for column in IMPUTER_FEATURE_COLUMNS:
        arr = df[column].to_numpy(dtype=float)
        quantiles = [round(float(np.quantile(arr, q)), 6) for q in np.linspace(0.0, 1.0, 11)]
        profile[column] = {
            "min": round(float(np.min(arr)), 6),
            "max": round(float(np.max(arr)), 6),
            "mean": round(float(np.mean(arr)), 6),
            "std": round(float(np.std(arr, ddof=0)), 6),
            "q10": round(float(np.quantile(arr, 0.10)), 6),
            "q25": round(float(np.quantile(arr, 0.25)), 6),
            "q75": round(float(np.quantile(arr, 0.75)), 6),
            "q90": round(float(np.quantile(arr, 0.90)), 6),
            "quantiles": quantiles,
        }
    return profile


def _ood_guard_diagnostics(feature_values, feature_profile):
    outside_support = {}
    tail_scores = {}
    outside_count = 0
    max_tail_score = 0.0
    for column, value in feature_values.items():
        stats = feature_profile[column]
        outside = bool(float(value) < float(stats["min"]) or float(value) > float(stats["max"]))
        outside_support[column] = outside
        outside_count += int(outside)
        if column == "BPHigh":
            tail_score = 0.0
        else:
            central_span = max(float(stats["q90"]) - float(stats["q10"]), 1e-6)
            if float(value) < float(stats["q10"]):
                tail_score = (float(stats["q10"]) - float(value)) / central_span
            elif float(value) > float(stats["q90"]):
                tail_score = (float(value) - float(stats["q90"])) / central_span
            else:
                tail_score = 0.0
        tail_scores[column] = round(float(tail_score), 6)
        max_tail_score = max(max_tail_score, float(tail_score))
    mix = 0.0
    if outside_count > 0:
        mix += min(OOD_BASE_MIX * outside_count, 0.45)
    if max_tail_score > 0.0:
        mix += min(OOD_TAIL_SCALE * max_tail_score, 0.20)
    return {
        "outside_support": outside_support,
        "tail_scores": tail_scores,
        "outside_support_count": int(outside_count),
        "max_tail_score": round(float(max_tail_score), 6),
        "mix_weight": round(float(min(mix, OOD_MAX_MIX)), 6),
        "method": "support_plus_quantile_tail_guard",
    }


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
    class_indices = np.asarray(classes, dtype=int)
    for idx, cls in enumerate(class_indices):
        probs[:, int(cls)] = probs_raw[:, idx]
    # Clip only columns that were actually populated.  Applying clip to all 4
    # columns would give a nonzero floor to classes absent from this model
    # member (e.g. a bootstrap sample that never saw class 3), which is wrong.
    probs[:, class_indices] = np.clip(probs[:, class_indices], 1e-8, 1.0)
    probs = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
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


def _build_slice_calibration(df, y_true, y_prob):
    return {
        "age_bucket": _build_group_calibration(
            y_true,
            y_prob,
            df["age_bucket"].to_numpy(dtype=int),
            {idx: label for idx, label in enumerate(AGE_BUCKET_LABELS)},
        ),
        "bmi_bucket": _build_group_calibration(
            y_true,
            y_prob,
            df["bmi_bucket"].to_numpy(dtype=int),
            {idx: label for idx, label in enumerate(BMI_BUCKET_LABELS)},
        ),
    }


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


def _bootstrap_sample(x, y, seed):
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(y), size=len(y))
    return x[indices], y[indices]


def _fit_multiclass_ensemble(train_x, train_y, seeds):
    members = []
    for seed in seeds:
        boot_x, boot_y = _bootstrap_sample(train_x, train_y, seed)
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(boot_x)
        model = LogisticRegression(max_iter=2000, solver="lbfgs", random_state=int(seed))
        model.fit(x_scaled, boot_y)
        members.append(
            {
                "seed": int(seed),
                "classes": model.classes_.astype(int).tolist(),
                "coef": model.coef_.tolist(),
                "intercept": model.intercept_.tolist(),
                "scaler_mean": scaler.mean_.tolist(),
                "scaler_scale": scaler.scale_.tolist(),
            }
        )
    return members


def _fit_binary_ensemble(train_x, train_y, seeds):
    members = []
    for seed in seeds:
        boot_x, boot_y = _bootstrap_sample(train_x, train_y, seed)
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(boot_x)
        model = LogisticRegression(max_iter=2000, solver="lbfgs", random_state=int(seed))
        model.fit(x_scaled, boot_y)
        members.append(
            {
                "seed": int(seed),
                "coef": _as_binary_coef(model).tolist(),
                "intercept": _as_binary_intercept(model).tolist(),
                "scaler_mean": scaler.mean_.tolist(),
                "scaler_scale": scaler.scale_.tolist(),
            }
        )
    return members


def _multiclass_member_probs(member, x, temperature):
    coef = np.asarray(member["coef"], dtype=float)
    intercept = np.asarray(member["intercept"], dtype=float)
    scaler_mean = np.asarray(member["scaler_mean"], dtype=float)
    scaler_scale = np.asarray(member["scaler_scale"], dtype=float)
    classes = np.asarray(member["classes"], dtype=int)
    logits = (x - scaler_mean) / np.maximum(scaler_scale, 1e-6)
    logits = logits @ coef.T + intercept
    return _multiclass_probs_from_logits(logits, temperature, classes)


def _binary_member_probs(member, x, temperature):
    coef = np.asarray(member["coef"], dtype=float)
    intercept = np.asarray(member["intercept"], dtype=float)
    scaler_mean = np.asarray(member["scaler_mean"], dtype=float)
    scaler_scale = np.asarray(member["scaler_scale"], dtype=float)
    logits = (x - scaler_mean) / np.maximum(scaler_scale, 1e-6)
    logits = (logits @ coef.T + intercept).ravel()
    return _binary_probs_from_logits(logits, temperature)


def _ensemble_multiclass_probs(members, x, temperature):
    member_probs = [_multiclass_member_probs(member, x, temperature) for member in members]
    return np.mean(member_probs, axis=0)


def _multiclass_member_logits(member, x):
    """Return raw pre-softmax logits for one ensemble member, ordered as columns 0..3."""
    coef = np.asarray(member["coef"], dtype=float)
    intercept = np.asarray(member["intercept"], dtype=float)
    scaler_mean = np.asarray(member["scaler_mean"], dtype=float)
    scaler_scale = np.asarray(member["scaler_scale"], dtype=float)
    classes = np.asarray(member["classes"], dtype=int)
    x_scaled = (x - scaler_mean) / np.maximum(scaler_scale, 1e-6)
    raw = x_scaled @ coef.T + intercept  # shape (n_samples, n_model_classes)
    ordered = np.zeros((x.shape[0], 4), dtype=float)
    for idx, cls in enumerate(classes):
        ordered[:, int(cls)] = raw[:, idx]
    return ordered


def _ensemble_multiclass_logits(members, x):
    """Average raw logits across ensemble members before temperature scaling.

    Using log(softmax) as a pseudo-logit (the previous approach) is equivalent
    to power-law scaling (p_i^(1/T)) rather than true temperature scaling.
    Averaging the raw linear logits and then dividing by temperature is the
    standard, mathematically correct formulation.
    """
    return np.mean([_multiclass_member_logits(m, x) for m in members], axis=0)


def _ensemble_binary_probs(members, x, temperature):
    member_probs = [_binary_member_probs(member, x, temperature) for member in members]
    return np.mean(member_probs, axis=0)


def _rename_imputation_frame(df):
    return df.rename(
        columns={
            "GlucoseBucket": "glucose_bucket",
            "BMIBucket": "bmi_bucket",
            "AgeBucket": "age_bucket",
            "BPBucket": "bp_bucket",
            "FamilyHxProxy": "family_hx_proxy",
        }
    )


def _prepare_pima_for_imputation(pima_path=PIMA_PATH):
    return _rename_imputation_frame(load_pima_modeling_frame(pima_path))


def _build_fhx_prior_tables(df, laplace_alpha=1.0):
    unconditional_grouped = df.groupby(["bmi_bucket", "age_bucket", "BPHigh"])["family_hx_proxy"]
    conditional_grouped = df.groupby(["glucose_bucket", "bmi_bucket", "age_bucket", "BPHigh"])["family_hx_proxy"]
    glucose_grouped = df.groupby("glucose_bucket")["family_hx_proxy"]

    unconditional_table = {}
    for (bmi_bucket, age_bucket, bp_high), series in unconditional_grouped:
        yes_count = float(series.sum())
        total = float(len(series))
        p_yes = (yes_count + laplace_alpha) / (total + 2.0 * laplace_alpha)
        key = f"b{int(bmi_bucket)}_a{int(age_bucket)}_h{int(bp_high)}"
        unconditional_table[key] = [round(1.0 - p_yes, 8), round(p_yes, 8)]

    conditional_table = {}
    for (glucose_bucket, bmi_bucket, age_bucket, bp_high), series in conditional_grouped:
        yes_count = float(series.sum())
        total = float(len(series))
        p_yes = (yes_count + laplace_alpha) / (total + 2.0 * laplace_alpha)
        key = f"g{int(glucose_bucket)}_b{int(bmi_bucket)}_a{int(age_bucket)}_h{int(bp_high)}"
        conditional_table[key] = [round(1.0 - p_yes, 8), round(p_yes, 8)]

    glucose_fallbacks = {}
    for glucose_bucket, series in glucose_grouped:
        yes_count = float(series.sum())
        total = float(len(series))
        p_yes = (yes_count + laplace_alpha) / (total + 2.0 * laplace_alpha)
        glucose_fallbacks[str(int(glucose_bucket))] = [round(1.0 - p_yes, 8), round(p_yes, 8)]

    global_yes = float(df["family_hx_proxy"].mean())
    fallback = [round(1.0 - global_yes, 8), round(global_yes, 8)]
    unconditional_total_cells = len(BMI_BUCKET_LABELS) * len(AGE_BUCKET_LABELS) * 2
    conditional_total_cells = 4 * len(BMI_BUCKET_LABELS) * len(AGE_BUCKET_LABELS) * 2
    return {
        "table": unconditional_table,
        "conditional_table": conditional_table,
        "glucose_fallbacks": glucose_fallbacks,
        "fallback": fallback,
        "coverage": {
            "unconditional_cells_observed": int(len(unconditional_table)),
            "unconditional_cells_total": int(unconditional_total_cells),
            "unconditional_coverage_rate": round(float(len(unconditional_table) / unconditional_total_cells), 6),
            "conditional_cells_observed": int(len(conditional_table)),
            "conditional_cells_total": int(conditional_total_cells),
            "conditional_coverage_rate": round(float(len(conditional_table) / conditional_total_cells), 6),
            "glucose_fallback_cells_observed": int(len(glucose_fallbacks)),
            "glucose_fallback_cells_total": 4,
            "glucose_fallback_coverage_rate": round(float(len(glucose_fallbacks) / 4.0), 6),
        },
    }


def _oof_multiclass_probs(x, y):
    n_classes = int(np.max(y)) + 1
    oof_probs = np.zeros((len(y), n_classes), dtype=float)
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


def _load_brfss_imputation_reference():
    if not os.path.exists(BRFSS_PATH):
        return None
    df = pd.read_csv(BRFSS_PATH, usecols=["BMI", "Age", "HighBP"])
    df = df.dropna().copy()
    df["Age"] = df["Age"].astype(int).map(BRFSS_AGE_MIDPOINT)
    df = df.dropna().copy()
    df["Age"] = df["Age"].astype(float)
    df["BMI"] = df["BMI"].astype(float)
    df["BPHigh"] = df["HighBP"].astype(int)
    return df[IMPUTER_FEATURE_COLUMNS].copy()


def _psi_from_hist(expected, actual):
    expected = np.clip(np.asarray(expected, dtype=float), 1e-8, None)
    actual = np.clip(np.asarray(actual, dtype=float), 1e-8, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def _feature_shift_summary(train_values, ref_values, is_binary=False):
    train_values = np.asarray(train_values, dtype=float)
    ref_values = np.asarray(ref_values, dtype=float)
    if is_binary:
        bins = np.array([-0.5, 0.5, 1.5], dtype=float)
    else:
        quantiles = np.unique(np.quantile(train_values, np.linspace(0.0, 1.0, 11)))
        if quantiles.size < 3:
            quantiles = np.array([np.min(train_values), np.median(train_values), np.max(train_values)], dtype=float)
        bins = quantiles.copy()
        bins[0] = min(bins[0], float(np.min(ref_values))) - 1e-6
        bins[-1] = max(bins[-1], float(np.max(ref_values))) + 1e-6
    train_hist, _ = np.histogram(train_values, bins=bins)
    ref_hist, _ = np.histogram(ref_values, bins=bins)
    train_prop = train_hist / max(np.sum(train_hist), 1)
    ref_prop = ref_hist / max(np.sum(ref_hist), 1)
    support_violation = float(np.mean((ref_values < float(np.min(train_values))) | (ref_values > float(np.max(train_values)))))
    return {
        "psi": round(_psi_from_hist(train_prop, ref_prop), 6),
        "train_mean": round(float(np.mean(train_values)), 6),
        "reference_mean": round(float(np.mean(ref_values)), 6),
        "train_std": round(float(np.std(train_values, ddof=0)), 6),
        "reference_std": round(float(np.std(ref_values, ddof=0)), 6),
        "support_violation_rate": round(support_violation, 6),
    }


def _cross_domain_shift_diagnostics(train_df):
    reference = _load_brfss_imputation_reference()
    if reference is None:
        return {"BRFSS_2015": {"available": False, "reason": "reference_dataset_not_found"}}
    diagnostics = {}
    for column in IMPUTER_FEATURE_COLUMNS:
        diagnostics[column] = _feature_shift_summary(
            train_df[column].to_numpy(dtype=float),
            reference[column].to_numpy(dtype=float),
            is_binary=(column == "BPHigh"),
        )
    max_psi = max(item["psi"] for item in diagnostics.values())
    max_support = max(item["support_violation_rate"] for item in diagnostics.values())
    return {
        "BRFSS_2015": {
            "available": True,
            "reference_rows": int(len(reference)),
            "diagnostics": diagnostics,
            "warning": bool(max_psi >= 0.20 or max_support >= 0.05),
            "warning_thresholds": {"psi": 0.20, "support_violation_rate": 0.05},
        }
    }


def _fhx_unconditional_lookup(prior_payload, bmi_bucket, age_bucket, bp_high_flag):
    bp_high = _validate_bp_high_flag(bp_high_flag)
    key = f"b{int(bmi_bucket)}_a{int(age_bucket)}_h{bp_high}"
    if key in prior_payload["table"]:
        return _normalise_probs(prior_payload["table"][key]), "direct_unconditional"
    return _normalise_probs(prior_payload["fallback"]), "global_fallback"


def _fhx_conditional_lookup(prior_payload, glucose_bucket, bmi_bucket, age_bucket, bp_high_flag):
    bp_high = _validate_bp_high_flag(bp_high_flag)
    conditional_key = f"g{int(glucose_bucket)}_b{int(bmi_bucket)}_a{int(age_bucket)}_h{bp_high}"
    if conditional_key in prior_payload["conditional_table"]:
        return _normalise_probs(prior_payload["conditional_table"][conditional_key]), "direct_conditional"
    glucose_key = str(int(glucose_bucket))
    if glucose_key in prior_payload["glucose_fallbacks"]:
        return _normalise_probs(prior_payload["glucose_fallbacks"][glucose_key]), "glucose_fallback"
    probs, _ = _fhx_unconditional_lookup(prior_payload, bmi_bucket, age_bucket, bp_high)
    return probs, "unconditional_fallback"


def _safe_binary_auc(y_true, y_prob):
    y_true = np.asarray(y_true, dtype=int)
    if np.unique(y_true).size < 2:
        return None
    return round(float(roc_auc_score(y_true, y_prob)), 6)


def _evaluate_fhx_prior_tables(prior_payload, holdout_df):
    unconditional_probs = []
    conditional_probs = []
    y_true = holdout_df["family_hx_proxy"].to_numpy(dtype=int)
    source_counter = {"direct_conditional": 0, "glucose_fallback": 0, "unconditional_fallback": 0}
    unconditional_source_counter = {"direct_unconditional": 0, "global_fallback": 0}
    for _, row in holdout_df.iterrows():
        unconditional_prob, unconditional_source = _fhx_unconditional_lookup(
            prior_payload,
            bmi_bucket=int(row["bmi_bucket"]),
            age_bucket=int(row["age_bucket"]),
            bp_high_flag=int(row["BPHigh"]),
        )
        conditional_prob, source = _fhx_conditional_lookup(
            prior_payload,
            glucose_bucket=int(row["glucose_bucket"]),
            bmi_bucket=int(row["bmi_bucket"]),
            age_bucket=int(row["age_bucket"]),
            bp_high_flag=int(row["BPHigh"]),
        )
        unconditional_probs.append(float(unconditional_prob[1]))
        conditional_probs.append(float(conditional_prob[1]))
        unconditional_source_counter[unconditional_source] += 1
        source_counter[source] += 1

    unconditional_probs = np.asarray(unconditional_probs, dtype=float)
    conditional_probs = np.asarray(conditional_probs, dtype=float)
    n_rows = max(len(holdout_df), 1)
    return {
        "holdout_prior_metrics": {
            "unconditional_prior": {
                "log_loss": round(float(log_loss(y_true, np.column_stack([1.0 - unconditional_probs, unconditional_probs]), labels=[0, 1])), 6),
                "brier_binary": round(float(brier_score_loss(y_true, unconditional_probs)), 6),
                "roc_auc": _safe_binary_auc(y_true, unconditional_probs),
            },
            "conditional_prior": {
                "log_loss": round(float(log_loss(y_true, np.column_stack([1.0 - conditional_probs, conditional_probs]), labels=[0, 1])), 6),
                "brier_binary": round(float(brier_score_loss(y_true, conditional_probs)), 6),
                "roc_auc": _safe_binary_auc(y_true, conditional_probs),
            },
        },
        "holdout_lookup_usage": {
            "conditional_sources": {
                key: {"count": int(value), "rate": round(float(value / n_rows), 6)} for key, value in source_counter.items()
            },
            "unconditional_sources": {
                key: {"count": int(value), "rate": round(float(value / n_rows), 6)} for key, value in unconditional_source_counter.items()
            },
            "warning": bool(source_counter["direct_conditional"] / n_rows < 0.5),
            "warning_reason": "conditional_table_direct_hit_rate_below_50pct" if source_counter["direct_conditional"] / n_rows < 0.5 else None,
        },
    }


def _build_artifact_metadata(
    train_df,
    validation_df,
    holdout_df,
    calibration_method,
    temperature,
    target_name,
    feature_order,
    feature_profile,
    ensemble_seeds,
    temperature_selection_mode,
):
    return {
        "artifact_metadata_version": ARTIFACT_METADATA_VERSION,
        "created_at_utc": _now_utc_iso(),
        "dataset": "Pima_Indians_Diabetes",
        "split_protocol": "train_validation_holdout_case_control",
        "split_seed": int(PIMA_SPLIT_SEED),
        "feature_order": list(feature_order),
        "target": target_name,
        "calibration_method": calibration_method,
        "selected_temperature": round(float(temperature), 6),
        "temperature_selection_mode": str(temperature_selection_mode),
        "temperature_candidates": [float(val) for val in TEMPERATURE_GRID],
        "ensemble_seeds": [int(seed) for seed in ensemble_seeds],
        "ensemble_seed_count": int(len(ensemble_seeds)),
        "split_sizes": {
            "train": int(len(train_df)),
            "validation": int(len(validation_df)),
            "holdout": int(len(holdout_df)),
        },
        "feature_profile": feature_profile,
        "metric_priority": {"primary": "holdout_metrics", "secondary": "oof_training_metrics"},
    }


def _required_keys(kind):
    if kind == "glucose":
        return {"artifact_metadata_version", "classes", "ensemble_members", "temperature", "fallback_probs", "feature_profile", "artifact_metadata"}
    if kind == "fhx_model":
        return {
            "artifact_metadata_version",
            "ensemble_members",
            "temperature",
            "fallback",
            "feature_profile",
            "conditional_table",
            "table",
            "glucose_fallbacks",
            "coverage",
            "holdout_evaluation",
            "proxy_uncertainty_shrink",
            "artifact_metadata",
        }
    if kind == "fhx_prior":
        return {
            "artifact_metadata_version",
            "feature_key",
            "fallback",
            "table",
            "conditional_table",
            "glucose_fallbacks",
            "coverage",
            "holdout_evaluation",
            "feature_profile",
            "proxy_uncertainty_shrink",
            "artifact_metadata",
        }
    if kind == "metrics":
        return {"artifact_metadata_version", "generated_at_utc", "training_data", "glucose", "family_hx_proxy", "cross_domain_shift_diagnostics", "reporting_guardrails"}
    raise ValueError(f"Unknown artifact kind: {kind}")


def _validate_payload(kind, payload):
    missing = sorted(_required_keys(kind) - set(payload.keys()))
    if missing:
        raise ValueError(f"{kind} artifact missing keys: {missing}")
    if payload.get("artifact_metadata_version") != ARTIFACT_METADATA_VERSION:
        raise ValueError(
            f"{kind} artifact version mismatch: expected {ARTIFACT_METADATA_VERSION}, got {payload.get('artifact_metadata_version')}"
        )


def _load_json_checked(path, kind):
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    _validate_payload(kind, payload)
    return payload


@dataclass
class GlucoseImputer:
    classes: np.ndarray
    ensemble_members: list
    fallback_probs: np.ndarray
    feature_profile: dict
    temperature: float = 1.0

    def predict_proba(self, bmi, age, bp_high_flag):
        bp_high = _validate_bp_high_flag(bp_high_flag)
        x = np.array([[float(bmi), float(age), float(bp_high)]], dtype=float)
        probs = _ensemble_multiclass_probs(self.ensemble_members, x, self.temperature)[0]
        diagnostics = _ood_guard_diagnostics({"BMI": float(bmi), "Age": float(age), "BPHigh": float(bp_high)}, self.feature_profile)
        blended, _ = _mix_prob_sources({"model": (1.0 - diagnostics["mix_weight"], probs)}, self.fallback_probs)
        return blended


@dataclass
class FamilyHxPrior:
    table: dict
    conditional_table: dict
    glucose_fallbacks: dict
    fallback: np.ndarray
    feature_profile: dict
    proxy_uncertainty_shrink: float = PROXY_UNCERTAINTY_SHRINK

    def _base_key(self, bmi, age, bp_high_flag):
        bp_high = _validate_bp_high_flag(bp_high_flag)
        return f"b{bucket_bmi(float(bmi))}_a{bucket_age(float(age))}_h{bp_high}"

    def _conditional_key(self, glucose_bucket, bmi, age, bp_high_flag):
        return f"g{int(glucose_bucket)}_{self._base_key(bmi, age, bp_high_flag)}"

    def _unconditional_probs(self, bmi, age, bp_high_flag):
        key = self._base_key(bmi, age, bp_high_flag)
        return _normalise_probs(self.table.get(key, self.fallback.tolist()))

    def predict_proba(self, bmi, age, bp_high_flag):
        bp_high = _validate_bp_high_flag(bp_high_flag)
        probs = self._unconditional_probs(bmi, age, bp_high)
        diagnostics = _ood_guard_diagnostics({"BMI": float(bmi), "Age": float(age), "BPHigh": float(bp_high)}, self.feature_profile)
        blended, _ = _mix_prob_sources({"unconditional_prior": (1.0 - diagnostics["mix_weight"], probs)}, self.fallback)
        return blended

    def predict_proba_given_glucose(self, bmi, age, bp_high_flag, glucose_bucket):
        bp_high = _validate_bp_high_flag(bp_high_flag)
        conditional_key = self._conditional_key(glucose_bucket, bmi, age, bp_high)
        conditional_probs = self.conditional_table.get(
            conditional_key,
            self.glucose_fallbacks.get(str(int(glucose_bucket)), self._unconditional_probs(bmi, age, bp_high).tolist()),
        )
        unconditional_probs = self._unconditional_probs(bmi, age, bp_high)
        diagnostics = _ood_guard_diagnostics({"BMI": float(bmi), "Age": float(age), "BPHigh": float(bp_high)}, self.feature_profile)
        probs, _ = _mix_prob_sources(
            {
                "conditional_prior": (1.0 - self.proxy_uncertainty_shrink - diagnostics["mix_weight"], conditional_probs),
                "unconditional_prior": (self.proxy_uncertainty_shrink, unconditional_probs),
            },
            self.fallback,
        )
        return probs


@dataclass
class FamilyHxProxyModel:
    ensemble_members: list
    fallback: np.ndarray
    feature_profile: dict
    table: dict
    conditional_table: dict
    glucose_fallbacks: dict
    proxy_uncertainty_shrink: float = PROXY_UNCERTAINTY_SHRINK
    temperature: float = 1.0

    def _base_key(self, bmi, age, bp_high_flag):
        bp_high = _validate_bp_high_flag(bp_high_flag)
        return f"b{bucket_bmi(float(bmi))}_a{bucket_age(float(age))}_h{bp_high}"

    def _conditional_key(self, glucose_bucket, bmi, age, bp_high_flag):
        return f"g{int(glucose_bucket)}_{self._base_key(bmi, age, bp_high_flag)}"

    def _raw_model_probs(self, bmi, age, bp_high_flag):
        bp_high = _validate_bp_high_flag(bp_high_flag)
        x = np.array([[float(bmi), float(age), float(bp_high)]], dtype=float)
        p_yes = _ensemble_binary_probs(self.ensemble_members, x, self.temperature)[0]
        return _normalise_probs(np.array([1.0 - p_yes, p_yes], dtype=float))

    def _lookup_unconditional(self, bmi, age, bp_high_flag):
        key = self._base_key(bmi, age, bp_high_flag)
        return _normalise_probs(self.table.get(key, self.fallback.tolist()))

    def _lookup_conditional(self, bmi, age, bp_high_flag, glucose_bucket):
        key = self._conditional_key(glucose_bucket, bmi, age, bp_high_flag)
        if key in self.conditional_table:
            return _normalise_probs(self.conditional_table[key])
        if str(int(glucose_bucket)) in self.glucose_fallbacks:
            return _normalise_probs(self.glucose_fallbacks[str(int(glucose_bucket))])
        return self._lookup_unconditional(bmi, age, bp_high_flag)

    def predict_proba(self, bmi, age, bp_high_flag):
        bp_high = _validate_bp_high_flag(bp_high_flag)
        base_probs = self._raw_model_probs(bmi, age, bp_high)
        lookup_probs = self._lookup_unconditional(bmi, age, bp_high)
        diagnostics = _ood_guard_diagnostics({"BMI": float(bmi), "Age": float(age), "BPHigh": float(bp_high)}, self.feature_profile)
        probs, _ = _mix_prob_sources(
            {
                "model": (1.0 - MODEL_PRIOR_BLEND - self.proxy_uncertainty_shrink - diagnostics["mix_weight"], base_probs),
                "unconditional_prior": (MODEL_PRIOR_BLEND + self.proxy_uncertainty_shrink, lookup_probs),
            },
            self.fallback,
        )
        return probs

    def predict_proba_given_glucose(self, bmi, age, bp_high_flag, glucose_bucket):
        bp_high = _validate_bp_high_flag(bp_high_flag)
        base_probs = self._raw_model_probs(bmi, age, bp_high)
        conditional_probs = self._lookup_conditional(bmi, age, bp_high, glucose_bucket)
        unconditional_probs = self._lookup_unconditional(bmi, age, bp_high)
        diagnostics = _ood_guard_diagnostics({"BMI": float(bmi), "Age": float(age), "BPHigh": float(bp_high)}, self.feature_profile)
        probs, _ = _mix_prob_sources(
            {
                "model": (1.0 - CONDITIONAL_PRIOR_BLEND - self.proxy_uncertainty_shrink - diagnostics["mix_weight"], base_probs),
                "conditional_prior": (CONDITIONAL_PRIOR_BLEND, conditional_probs),
                "unconditional_prior": (self.proxy_uncertainty_shrink, unconditional_probs),
            },
            self.fallback,
        )
        return probs


def train_glucose_imputer_artifact(pima_path=PIMA_PATH, output_path=GLUCOSE_IMPUTER_PATH, temperature=None):
    split_frames = split_pima_train_validation_holdout(pima_path)
    train_df = _rename_imputation_frame(split_frames["train"].copy())
    validation_df = _rename_imputation_frame(split_frames["validation"].copy())
    holdout_df = _rename_imputation_frame(split_frames["holdout"].copy())
    feature_profile = _build_feature_profile(train_df)

    feature_order = list(IMPUTER_FEATURE_COLUMNS)
    train_x = train_df[IMPUTER_FEATURE_COLUMNS].to_numpy(dtype=float)
    train_y = train_df["glucose_bucket"].to_numpy(dtype=int)
    validation_x = validation_df[IMPUTER_FEATURE_COLUMNS].to_numpy(dtype=float)
    validation_y = validation_df["glucose_bucket"].to_numpy(dtype=int)
    holdout_x = holdout_df[IMPUTER_FEATURE_COLUMNS].to_numpy(dtype=float)
    holdout_y = holdout_df["glucose_bucket"].to_numpy(dtype=int)

    ensemble_members = _fit_multiclass_ensemble(train_x, train_y, ENSEMBLE_SEEDS)
    classes = np.array(ensemble_members[0]["classes"], dtype=int)
    if temperature is None:
        validation_logits = _ensemble_multiclass_logits(ensemble_members, validation_x)
        selected_temperature = _select_multiclass_temperature(validation_logits, validation_y, classes)
        temperature_selection_mode = "validation_search"
    else:
        selected_temperature = float(temperature)
        temperature_selection_mode = "fixed_override"

    holdout_probs = _ensemble_multiclass_probs(ensemble_members, holdout_x, selected_temperature)
    holdout_high_glucose = holdout_probs[:, 2] + holdout_probs[:, 3]

    train_oof_probs = _oof_multiclass_probs(train_x, train_y)
    train_oof_high_glucose = train_oof_probs[:, 2] + train_oof_probs[:, 3]
    fallback_probs = (np.bincount(train_y, minlength=4) / max(len(train_y), 1)).astype(float)

    one_hot_holdout = np.eye(4)[holdout_y]
    imputer_metrics = {
        "target": "GlucoseBucket4",
        "feature_order": feature_order,
        "calibration_method": "temperature_scaling",
        "selected_temperature": round(float(selected_temperature), 6),
        "temperature_selection_mode": temperature_selection_mode,
        "ensemble_seed_count": int(len(ENSEMBLE_SEEDS)),
        "ensemble_seeds": [int(seed) for seed in ENSEMBLE_SEEDS],
        "evaluation_protocol": "train_fit_validation_temperature_holdout_report",
        "metric_priority": {"primary": "holdout_metrics", "secondary": "oof_training_metrics"},
        "oof_training_metrics": {
            "evaluation_protocol": "5-fold_stratified_oof_on_train_split",
            "development_only": True,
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
        "imputer_calibration_by_group": _build_slice_calibration(holdout_df, (holdout_y >= 2).astype(int), holdout_high_glucose),
        "artifact_metadata": _build_artifact_metadata(
            train_df,
            validation_df,
            holdout_df,
            calibration_method="temperature_scaling",
            temperature=selected_temperature,
            target_name="GlucoseBucket4",
            feature_order=feature_order,
            feature_profile=feature_profile,
            ensemble_seeds=ENSEMBLE_SEEDS,
            temperature_selection_mode=temperature_selection_mode,
        ),
    }

    artifact = {
        "artifact_metadata_version": ARTIFACT_METADATA_VERSION,
        "feature_order": feature_order,
        "classes": classes.tolist(),
        "ensemble_members": ensemble_members,
        "temperature": float(selected_temperature),
        "fallback_probs": fallback_probs.tolist(),
        "feature_profile": feature_profile,
        "artifact_metadata": imputer_metrics["artifact_metadata"],
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)
    return artifact, imputer_metrics


def train_fhx_prior_artifact(pima_path=PIMA_PATH, output_path=FHX_IMPUTER_PATH, laplace_alpha=1.0):
    split_frames = split_pima_train_validation_holdout(pima_path)
    train_df = _rename_imputation_frame(split_frames["train"].copy())
    validation_df = _rename_imputation_frame(split_frames["validation"].copy())
    holdout_df = _rename_imputation_frame(split_frames["holdout"].copy())
    feature_profile = _build_feature_profile(train_df)
    prior_payload = _build_fhx_prior_tables(train_df, laplace_alpha=laplace_alpha)
    prior_holdout_eval = _evaluate_fhx_prior_tables(prior_payload, holdout_df)

    artifact = {
        "artifact_metadata_version": ARTIFACT_METADATA_VERSION,
        "feature_key": "BMI_bucket,Age_bucket,BPHigh",
        "laplace_alpha": float(laplace_alpha),
        "fallback": prior_payload["fallback"],
        "table": prior_payload["table"],
        "conditional_table": prior_payload["conditional_table"],
        "glucose_fallbacks": prior_payload["glucose_fallbacks"],
        "coverage": prior_payload["coverage"],
        "holdout_evaluation": prior_holdout_eval,
        "feature_profile": feature_profile,
        "proxy_uncertainty_shrink": float(PROXY_UNCERTAINTY_SHRINK),
        "target": "FamilyHxProxy",
        "note": "Fallback prior for FamilyHxProxy; train-split only and glucose-conditional for soft imputation paths.",
        "artifact_metadata": _build_artifact_metadata(
            train_df,
            validation_df,
            holdout_df,
            calibration_method="laplace_smoothed_prior",
            temperature=1.0,
            target_name="FamilyHxProxy",
            feature_order=list(IMPUTER_FEATURE_COLUMNS),
            feature_profile=feature_profile,
            ensemble_seeds=[],
            temperature_selection_mode="not_applicable",
        ),
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)
    return artifact


def train_fhx_model_artifact(
    pima_path=PIMA_PATH,
    output_path=FHX_MODEL_PATH,
    temperature=None,
    fallback_prior_output_path=FHX_IMPUTER_PATH,
):
    split_frames = split_pima_train_validation_holdout(pima_path)
    train_df = _rename_imputation_frame(split_frames["train"].copy())
    validation_df = _rename_imputation_frame(split_frames["validation"].copy())
    holdout_df = _rename_imputation_frame(split_frames["holdout"].copy())
    feature_profile = _build_feature_profile(train_df)
    prior_payload = _build_fhx_prior_tables(train_df, laplace_alpha=1.0)
    prior_holdout_eval = _evaluate_fhx_prior_tables(prior_payload, holdout_df)

    feature_order = list(IMPUTER_FEATURE_COLUMNS)
    train_x = train_df[IMPUTER_FEATURE_COLUMNS].to_numpy(dtype=float)
    train_y = train_df["family_hx_proxy"].to_numpy(dtype=int)
    validation_x = validation_df[IMPUTER_FEATURE_COLUMNS].to_numpy(dtype=float)
    validation_y = validation_df["family_hx_proxy"].to_numpy(dtype=int)
    holdout_x = holdout_df[IMPUTER_FEATURE_COLUMNS].to_numpy(dtype=float)
    holdout_y = holdout_df["family_hx_proxy"].to_numpy(dtype=int)

    ensemble_members = _fit_binary_ensemble(train_x, train_y, ENSEMBLE_SEEDS)
    validation_probs_uncal = _ensemble_binary_probs(ensemble_members, validation_x, 1.0)
    if temperature is None:
        validation_logits = np.log(np.clip(validation_probs_uncal, 1e-8, 1.0) / np.clip(1.0 - validation_probs_uncal, 1e-8, 1.0))
        selected_temperature = _select_binary_temperature(validation_logits, validation_y)
        temperature_selection_mode = "validation_search"
    else:
        selected_temperature = float(temperature)
        temperature_selection_mode = "fixed_override"
    holdout_probs = _ensemble_binary_probs(ensemble_members, holdout_x, selected_temperature)
    train_oof_probs = _oof_binary_probs(train_x, train_y)

    imputer_metrics = {
        "feature_order": feature_order,
        "target": "FamilyHxProxy",
        "evaluation_protocol": "train_fit_validation_temperature_holdout_report",
        "calibration_method": "temperature_scaling",
        "selected_temperature": round(float(selected_temperature), 6),
        "temperature_selection_mode": temperature_selection_mode,
        "ensemble_seed_count": int(len(ENSEMBLE_SEEDS)),
        "ensemble_seeds": [int(seed) for seed in ENSEMBLE_SEEDS],
        "metric_priority": {"primary": "holdout_metrics", "secondary": "oof_training_metrics"},
        "note": "FamilyHxProxy is derived from DiabetesPedigreeFunction >= 0.5 and is not true recovered family history.",
        "proxy_handling": {
            "target_type": "proxy_not_observed_truth",
            "runtime_policy": "probabilities are shrunk toward train-split prior and glucose-conditional lookup before downstream use",
            "proxy_uncertainty_shrink": float(PROXY_UNCERTAINTY_SHRINK),
        },
        "prior_table_coverage": prior_payload["coverage"],
        "prior_table_holdout_evaluation": prior_holdout_eval,
        "oof_training_metrics": {
            "evaluation_protocol": "5-fold_stratified_oof_on_train_split",
            "development_only": True,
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
        "imputer_calibration_by_group": _build_slice_calibration(holdout_df, holdout_y, holdout_probs),
        "artifact_metadata": _build_artifact_metadata(
            train_df,
            validation_df,
            holdout_df,
            calibration_method="temperature_scaling",
            temperature=selected_temperature,
            target_name="FamilyHxProxy",
            feature_order=feature_order,
            feature_profile=feature_profile,
            ensemble_seeds=ENSEMBLE_SEEDS,
            temperature_selection_mode=temperature_selection_mode,
        ),
    }

    artifact = {
        "artifact_metadata_version": ARTIFACT_METADATA_VERSION,
        "feature_order": feature_order,
        "ensemble_members": ensemble_members,
        "temperature": float(selected_temperature),
        "target": "FamilyHxProxy",
        "fallback": prior_payload["fallback"],
        "table": prior_payload["table"],
        "conditional_table": prior_payload["conditional_table"],
        "glucose_fallbacks": prior_payload["glucose_fallbacks"],
        "coverage": prior_payload["coverage"],
        "holdout_evaluation": prior_holdout_eval,
        "feature_profile": feature_profile,
        "proxy_uncertainty_shrink": float(PROXY_UNCERTAINTY_SHRINK),
        "artifact_metadata": imputer_metrics["artifact_metadata"],
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)

    if not os.path.exists(fallback_prior_output_path):
        with open(fallback_prior_output_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "artifact_metadata_version": ARTIFACT_METADATA_VERSION,
                    "feature_key": "BMI_bucket,Age_bucket,BPHigh",
                    "laplace_alpha": 1.0,
                    "fallback": prior_payload["fallback"],
                    "table": prior_payload["table"],
                    "conditional_table": prior_payload["conditional_table"],
                    "glucose_fallbacks": prior_payload["glucose_fallbacks"],
                    "coverage": prior_payload["coverage"],
                    "holdout_evaluation": prior_holdout_eval,
                    "feature_profile": feature_profile,
                    "proxy_uncertainty_shrink": float(PROXY_UNCERTAINTY_SHRINK),
                    "target": "FamilyHxProxy",
                    "note": "Fallback prior for the FamilyHxProxy model.",
                    "artifact_metadata": imputer_metrics["artifact_metadata"],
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
    glucose_temperature=None,
    fhx_temperature=None,
):
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    glucose_artifact, glucose_metrics = train_glucose_imputer_artifact(
        pima_path=pima_path,
        output_path=glucose_output_path,
        temperature=glucose_temperature,
    )
    fhx_artifact = train_fhx_prior_artifact(pima_path=pima_path, output_path=fhx_output_path)
    fhx_model_artifact, fhx_metrics = train_fhx_model_artifact(
        pima_path=pima_path,
        output_path=fhx_model_output_path,
        temperature=fhx_temperature,
        fallback_prior_output_path=fhx_output_path,
    )
    train_df = _rename_imputation_frame(split_pima_train_validation_holdout(pima_path)["train"].copy())
    metrics_payload = {
        "artifact_metadata_version": ARTIFACT_METADATA_VERSION,
        "generated_at_utc": _now_utc_iso(),
        "training_data": {
            "dataset": "Pima_Indians_Diabetes",
            "split_protocol": "train_validation_holdout_case_control",
            "split_seed": int(PIMA_SPLIT_SEED),
            "groups_reported": {"age_bucket": list(AGE_BUCKET_LABELS), "bmi_bucket": list(BMI_BUCKET_LABELS)},
            "sex_group_available": False,
            "sex_group_unavailable_reason": "Pima training data does not contain a stable male/female covariate for subgroup calibration.",
        },
        "cross_domain_shift_diagnostics": _cross_domain_shift_diagnostics(train_df),
        "reporting_guardrails": {
            "conditional_imputation_modes_are_sensitivity_only": True,
            "male_subgroup_imputation_is_unsupported_for_calibration_claims": True,
        },
        "glucose": glucose_metrics,
        "family_hx_proxy": fhx_metrics,
    }
    with open(metrics_output_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    return {"glucose": glucose_artifact, "family_hx_proxy_model": fhx_model_artifact, "family_hx_prior": fhx_artifact}


def load_glucose_imputer(path=GLUCOSE_IMPUTER_PATH):
    art = _load_json_checked(path, "glucose")
    return GlucoseImputer(
        classes=np.array(art["classes"], dtype=int),
        ensemble_members=art["ensemble_members"],
        fallback_probs=np.array(art["fallback_probs"], dtype=float),
        feature_profile=art["feature_profile"],
        temperature=float(art.get("temperature", 1.0)),
    )


def load_fhx_prior(path=FHX_IMPUTER_PATH):
    art = _load_json_checked(path, "fhx_prior")
    return FamilyHxPrior(
        table=art.get("table", {}),
        conditional_table=art.get("conditional_table", {}),
        glucose_fallbacks=art.get("glucose_fallbacks", {}),
        fallback=np.array(art.get("fallback", [0.55, 0.45]), dtype=float),
        feature_profile=art["feature_profile"],
        proxy_uncertainty_shrink=float(art.get("proxy_uncertainty_shrink", PROXY_UNCERTAINTY_SHRINK)),
    )


def load_fhx_model(path=FHX_MODEL_PATH):
    if not os.path.exists(path):
        return None
    art = _load_json_checked(path, "fhx_model")
    return FamilyHxProxyModel(
        ensemble_members=art["ensemble_members"],
        fallback=np.array(art["fallback"], dtype=float),
        feature_profile=art["feature_profile"],
        table=art.get("table", {}),
        conditional_table=art.get("conditional_table", {}),
        glucose_fallbacks=art.get("glucose_fallbacks", {}),
        proxy_uncertainty_shrink=float(art.get("proxy_uncertainty_shrink", PROXY_UNCERTAINTY_SHRINK)),
        temperature=float(art.get("temperature", 1.0)),
    )


def _artifacts_need_refresh():
    required = {
        GLUCOSE_IMPUTER_PATH: "glucose",
        FHX_MODEL_PATH: "fhx_model",
        FHX_IMPUTER_PATH: "fhx_prior",
        IMPUTER_METRICS_PATH: "metrics",
    }
    for path, kind in required.items():
        if not os.path.exists(path):
            return True
        try:
            _load_json_checked(path, kind)
        except Exception:
            return True
    return False


def ensure_imputers_ready(allow_auto_train=False):
    if _artifacts_need_refresh():
        if not allow_auto_train:
            raise FileNotFoundError(
                "Imputation artifacts are missing or invalid. Run with --train-imputers first "
                "or call ensure_imputers_ready(allow_auto_train=True)."
            )
        train_and_save_imputation_artifacts()
    glucose_imputer = load_glucose_imputer()
    fhx_model = load_fhx_model()
    fhx_prior = load_fhx_prior()
    return glucose_imputer, fhx_model, fhx_prior
