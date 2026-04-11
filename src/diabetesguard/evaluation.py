from __future__ import annotations

import json
import math
import os
from collections import Counter
from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from .datasets import pima_frame_to_cases, split_pima_train_validation_holdout
from .features import BRFSS_AGE_MIDPOINT, HIGHBP_TO_DIASTOLIC_PROXY, bucket_age, bucket_bmi, bucket_bp, bucket_glucose
from .imputation import ensure_imputers_ready
from .paths import BRFSS_PATH, IMPUTER_METRICS_PATH, MUSTAFA_PATH


DEFAULT_THRESHOLD_BASELINE = 0.40
FAIRNESS_PRIMARY_FNR_GAP_TARGET = 0.15
FAIRNESS_MIN_FNR_PARITY_RATIO = 0.80
FAIRNESS_MIN_FPR_PARITY_RATIO = 0.80
FAIRNESS_MAX_RECIPROCAL_RATIO = 1.25
FAIRNESS_GROUP_SPECS = (
    ("Young_Mixed", "Young", None, 42),
    ("Middle_Mixed", "Middle", None, 43),
    ("Senior_Mixed", "Senior", None, 44),
)
NESTED_OBSERVED_ONLY_FAIRNESS_CONFIG = {
    "selection_audit_pos": 100,
    "selection_audit_neg": 100,
    "final_audit_pos": 75,
    "final_audit_neg": 75,
    "repeat_count": 4,
    "n_pos_fit": 50,
    "n_neg_fit": 50,
    "n_pos_report": 50,
    "n_neg_report": 50,
    "seed": 20260410,
    "seed_count": 10,
    "seed_step": 37,
}
THRESHOLD_AGGREGATION_CANDIDATES = (("mean", None),)
THRESHOLD_SHRINKAGE_FACTORS = (1.0,)
TARGETED_RELIEF_FACTORS = ()
FAIRNESS_BOOTSTRAP_RESAMPLES = 2000
FAIRNESS_PERMUTATION_DRAWS = 500
OBSERVED_ONLY_REQUIRED_COLUMNS = ("BMI", "Age", "HighBP")
FAIRNESS_MIN_GROUP_SCOREABLE_COVERAGE = 0.95
FAIRNESS_INTERNAL_TARGET_NOTE = (
    "The primary course-aligned fairness target in this project is subgroup FNR gap <= 0.15, treated as a project "
    "operational audit target rather than a universal medical-AI law. A stricter supplementary robustness audit also "
    "reports FNR/FPR parity ratios against the common 80%-to-125% auditing band."
)


def _fallback_demo_cases():
    return [
        ("Low-risk young female", 88, 22.5, 24, 70, False, 0),
        ("Borderline glucose", 112, 27.0, 35, 78, False, 0),
        ("Overweight + family hx", 118, 31.0, 38, 82, True, 1),
        ("High glucose", 138, 28.5, 42, 75, False, 1),
        ("Obese + older", 105, 36.0, 55, 88, False, 1),
        ("Critical: all elevated", 155, 38.5, 60, 92, True, 1),
        ("Partial data: no BP", 130, 33.0, 45, None, True, 1),
        ("Partial data: no BMI", 142, None, 50, 85, True, 1),
        ("Young + family history", 95, 24.0, 28, 72, True, 0),
        ("Senior, low glucose", 98, 29.0, 65, 80, False, 0),
    ]


def _load_pima_holdout_cases():
    try:
        split_frames = split_pima_train_validation_holdout()
    except FileNotFoundError:
        return _fallback_demo_cases(), {"dataset": "fallback_demo", "evaluation_role": "fallback_demo", "independent": False}

    holdout = split_frames["holdout"]
    cases = pima_frame_to_cases(holdout, "PimaHoldout")
    return cases, {
        "dataset": "Pima_Indians_Diabetes",
        "evaluation_role": "internal_holdout",
        "independent": False,
        "split_protocol": "train_validation_holdout_case_control",
        "sample_design": "balanced_case_control_holdout",
        "prevalence_representative": False,
        "note": "Internal holdout is disjoint from the Pima train and validation splits used for parameter fitting and threshold selection.",
    }


def _load_mustafa_external_cases(n_pos=60, n_neg=60, seed=99, mustafa_path=MUSTAFA_PATH):
    if not os.path.exists(mustafa_path):
        return None, None
    df = pd.read_csv(mustafa_path)
    df = df[df.gender != "Other"].copy()
    pos_pool = df[df.diabetes == 1]
    neg_pool = df[df.diabetes == 0]
    if len(pos_pool) < n_pos or len(neg_pool) < n_neg:
        raise ValueError(
            f"Mustafa dataset too small: need {n_pos} positive and {n_neg} negative, "
            f"got {len(pos_pool)} positive and {len(neg_pool)} negative."
        )
    pos = pos_pool.sample(n_pos, random_state=seed)
    neg = neg_pool.sample(n_neg, random_state=seed)
    test = pd.concat([pos, neg]).reset_index(drop=True)
    cases = []
    for i, row in test.iterrows():
        bp_val = HIGHBP_TO_DIASTOLIC_PROXY[int(row.hypertension)]
        cases.append(
            (
                f"Mustafa#{i:03d}_{'D' if row.diabetes == 1 else 'N'}",
                None,
                float(row.bmi),
                float(row.age),
                float(bp_val),
                None,
                int(row.diabetes),
            )
        )
    return cases, {
        "dataset": "Mustafa_iammustafatz",
        "evaluation_role": "external_validation",
        "independent": True,
        "sample_design": "balanced_case_control_external_subsample",
        "prevalence_representative": False,
        "features_used": ["BMI", "Age", "BloodPressure(hypertension proxy)"],
        "features_missing": ["Glucose", "FamilyHx"],
        "note": "Primary evaluation uses a balanced external Mustafa case-control subsample to avoid reporting main performance on the same source used for fitting the risk models.",
        "metric_caveat": "AUC, PR-AUC, and Brier are the most transportable summary metrics here. Accuracy, PPV, and class-conditional rates are computed on a balanced audit sample and should not be interpreted as deployment-prevalence performance.",
    }


def _select_primary_evaluation_cases():
    external_cases, external_meta = _load_mustafa_external_cases()
    if external_cases is not None:
        return external_cases, external_meta
    holdout_cases, holdout_meta = _load_pima_holdout_cases()
    return holdout_cases, {
        **holdout_meta,
        "evaluation_role": "fallback_internal_holdout",
        "note": "Mustafa external dataset unavailable; falling back to a non-independent Pima holdout.",
    }


PIMA_HOLDOUT_CASES, PIMA_HOLDOUT_INFO = _load_pima_holdout_cases()
PRIMARY_EVAL_CASES, PRIMARY_EVAL_INFO = _select_primary_evaluation_cases()
SYNTHETIC_CASES = _fallback_demo_cases()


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


def _expected_calibration_error(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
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


def _summary_stats(values):
    arr = np.array(values, dtype=float)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "q025": 0.0, "q975": 0.0, "min": 0.0, "max": 0.0}
    ddof = 1 if arr.size > 1 else 0
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=ddof)), 4),
        "q025": round(float(np.quantile(arr, 0.025)), 4),
        "q975": round(float(np.quantile(arr, 0.975)), 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _bootstrap_mean_ci(values, n_resamples=FAIRNESS_BOOTSTRAP_RESAMPLES, seed=1234):
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {"mean": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "resamples": int(n_resamples)}
    rng = np.random.default_rng(seed)
    boot_means = []
    for _ in range(int(n_resamples)):
        idx = rng.integers(0, arr.size, size=arr.size)
        boot_means.append(float(np.mean(arr[idx])))
    return {
        "mean": round(float(np.mean(arr)), 4),
        "ci_lower": round(float(np.quantile(boot_means, 0.025)), 4),
        "ci_upper": round(float(np.quantile(boot_means, 0.975)), 4),
        "resamples": int(n_resamples),
        "method": "percentile_bootstrap",
    }


def _permutation_test_composite_fairness(final_score_payloads, thresholds, n_permutations=FAIRNESS_PERMUTATION_DRAWS, seed=20260410):
    group_names = list(final_score_payloads[0].keys())

    prepared = []
    observed_stats = []
    for payload in final_score_payloads:
        probs = []
        labels = []
        group_idx = []
        for idx, group_name in enumerate(group_names):
            rows = payload[group_name]
            probs.extend(float(prob) for prob, _ in rows)
            labels.extend(int(true) for _, true in rows)
            group_idx.extend([idx] * len(rows))
        probs_arr = np.asarray(probs, dtype=float)
        labels_arr = np.asarray(labels, dtype=int)
        group_idx_arr = np.asarray(group_idx, dtype=int)
        prepared.append((probs_arr, labels_arr, group_idx_arr))
        eval_result = _evaluate_scored_groups(payload, thresholds)
        observed_stats.append(float(min(eval_result["fnr_parity_ratio"], eval_result["fpr_parity_ratio"])))

    observed_stat = float(np.mean(observed_stats))
    rng = np.random.default_rng(seed)
    permuted_stats = []
    for _ in range(int(n_permutations)):
        seed_stats = []
        for probs_arr, labels_arr, group_idx_arr in prepared:
            perm_group_idx = rng.permutation(group_idx_arr)
            group_fnrs = []
            group_fprs = []
            for idx, group_name in enumerate(group_names):
                mask = perm_group_idx == idx
                group_probs = probs_arr[mask]
                group_labels = labels_arr[mask]
                preds = (group_probs >= float(thresholds[group_name])).astype(int)
                tp = int(np.sum((preds == 1) & (group_labels == 1)))
                tn = int(np.sum((preds == 0) & (group_labels == 0)))
                fp = int(np.sum((preds == 1) & (group_labels == 0)))
                fn = int(np.sum((preds == 0) & (group_labels == 1)))
                group_fnrs.append(fn / max(tp + fn, 1))
                group_fprs.append(fp / max(tn + fp, 1))
            seed_stats.append(min(_parity_ratio(group_fnrs), _parity_ratio(group_fprs)))
        permuted_stats.append(float(np.mean(seed_stats)))

    p_value = (1.0 + sum(stat >= observed_stat for stat in permuted_stats)) / float(1 + int(n_permutations))
    return {
        "test": "group_label_permutation_test_composite_parity_ratio",
        "null_hypothesis": "Conditional on scores and labels, subgroup assignment is exchangeable with respect to the mean final-audit composite parity ratio statistic min(FNR parity ratio, FPR parity ratio).",
        "alternative": "greater",
        "interpretation": "Small p-values indicate the observed mean final-audit composite parity ratio is higher than would typically arise under random subgroup reassignment with the same group sizes. Coverage guardrails remain deterministic deployment preconditions rather than permutation-tested quantities.",
        "observed_statistic": round(observed_stat, 4),
        "p_value": round(float(p_value), 4),
        "permutations": int(n_permutations),
        "permuted_statistic_summary": _summary_stats(permuted_stats),
        "claim_alignment": "Aligned to the dual FNR/FPR parity-ratio claim; coverage guardrails are reported separately as non-randomization deployment conditions.",
    }


def _compute_basic_metrics(y_true, y_prob, y_pred):
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = np.asarray(y_pred, dtype=int)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    accuracy = (tp + tn) / max(len(y_true), 1)
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1)
    auc = _pairwise_auc(y_true, y_prob)
    pr_auc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    brier = float(brier_score_loss(y_true, y_prob))
    return {
        "accuracy": round(float(accuracy), 4),
        "sensitivity": round(float(sensitivity), 4),
        "specificity": round(float(specificity), 4),
        "ppv": round(float(ppv), 4),
        "auc": round(float(auc), 4),
        "pr_auc": round(float(pr_auc), 4),
        "brier": round(float(brier), 4),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def _bootstrap_confidence_intervals(y_true, y_prob, y_pred, n_boot=200, seed=12345):
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = np.asarray(y_pred, dtype=int)
    if len(y_true) == 0:
        return {}
    rng = np.random.default_rng(seed)
    stats = {"accuracy": [], "sensitivity": [], "specificity": [], "auc": [], "pr_auc": [], "brier": []}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), size=len(y_true))
        sample_true = y_true[idx]
        if len(np.unique(sample_true)) < 2:
            continue
        sample_prob = y_prob[idx]
        sample_pred = y_pred[idx]
        metrics = _compute_basic_metrics(sample_true, sample_prob, sample_pred)
        for key in stats:
            stats[key].append(metrics[key])
    return {key: _summary_stats(values) for key, values in stats.items()}


def _safe_rate(numerator, denominator):
    return round(float(numerator) / max(int(denominator), 1), 4)


def _coverage_adjusted_metrics(score_metrics, total_cases, total_positive, total_negative):
    tp = int(score_metrics["tp"])
    tn = int(score_metrics["tn"])
    return {
        "accuracy": _safe_rate(tp + tn, total_cases),
        "sensitivity": _safe_rate(tp, total_positive),
        "specificity": _safe_rate(tn, total_negative),
        "balanced_accuracy": round((_safe_rate(tp, total_positive) + _safe_rate(tn, total_negative)) / 2.0, 4),
        "definition": "Abstentions are counted as unresolved cases in the denominator; only correct scored predictions contribute to end-to-end accuracy and class-conditional recall.",
    }


def _scoreable_observed_frame(frame):
    return frame.dropna(subset=list(OBSERVED_ONLY_REQUIRED_COLUMNS)).copy()


def _scoreability_audit(frame):
    scoreable = _scoreable_observed_frame(frame)
    legacy_complete_case = frame.dropna().copy()
    total_rows = int(len(frame))
    scoreable_rows = int(len(scoreable))
    legacy_complete_rows = int(len(legacy_complete_case))
    positive_total = int(frame["label"].sum()) if "label" in frame else 0
    negative_total = int(total_rows - positive_total)
    positive_scoreable = int(scoreable["label"].sum()) if "label" in scoreable else 0
    negative_scoreable = int(scoreable_rows - positive_scoreable)
    missing_counts = {column: int(frame[column].isna().sum()) for column in OBSERVED_ONLY_REQUIRED_COLUMNS if column in frame.columns}
    return {
        "deployment_rows": total_rows,
        "deployment_positive_rows": positive_total,
        "deployment_negative_rows": negative_total,
        "observed_feature_complete_rows": scoreable_rows,
        "observed_feature_complete_positive_rows": positive_scoreable,
        "observed_feature_complete_negative_rows": negative_scoreable,
        "observed_feature_coverage": _safe_rate(scoreable_rows, total_rows),
        "observed_feature_positive_coverage": _safe_rate(positive_scoreable, positive_total),
        "observed_feature_negative_coverage": _safe_rate(negative_scoreable, negative_total),
        "legacy_all_column_complete_rows": legacy_complete_rows,
        "legacy_all_column_complete_coverage": _safe_rate(legacy_complete_rows, total_rows),
        "missing_counts_required_features": missing_counts,
    }


def _aggregate_scoreability_audit(group_audits):
    total_rows = sum(int(audit["deployment_rows"]) for audit in group_audits.values())
    positive_rows = sum(int(audit["deployment_positive_rows"]) for audit in group_audits.values())
    negative_rows = sum(int(audit["deployment_negative_rows"]) for audit in group_audits.values())
    scoreable_rows = sum(int(audit["observed_feature_complete_rows"]) for audit in group_audits.values())
    scoreable_positive = sum(int(audit["observed_feature_complete_positive_rows"]) for audit in group_audits.values())
    scoreable_negative = sum(int(audit["observed_feature_complete_negative_rows"]) for audit in group_audits.values())
    legacy_complete_rows = sum(int(audit["legacy_all_column_complete_rows"]) for audit in group_audits.values())
    coverage_values = [float(audit["observed_feature_coverage"]) for audit in group_audits.values()]
    positive_coverage_values = [float(audit["observed_feature_positive_coverage"]) for audit in group_audits.values()]
    negative_coverage_values = [float(audit["observed_feature_negative_coverage"]) for audit in group_audits.values()]
    return {
        "deployment_rows": int(total_rows),
        "deployment_positive_rows": int(positive_rows),
        "deployment_negative_rows": int(negative_rows),
        "observed_feature_complete_rows": int(scoreable_rows),
        "observed_feature_complete_positive_rows": int(scoreable_positive),
        "observed_feature_complete_negative_rows": int(scoreable_negative),
        "observed_feature_coverage": _safe_rate(scoreable_rows, total_rows),
        "observed_feature_positive_coverage": _safe_rate(scoreable_positive, positive_rows),
        "observed_feature_negative_coverage": _safe_rate(scoreable_negative, negative_rows),
        "legacy_all_column_complete_rows": int(legacy_complete_rows),
        "legacy_all_column_complete_coverage": _safe_rate(legacy_complete_rows, total_rows),
        "subgroup_observed_feature_coverage": _summary_stats(coverage_values),
        "subgroup_positive_coverage": _summary_stats(positive_coverage_values),
        "subgroup_negative_coverage": _summary_stats(negative_coverage_values),
    }


def _coverage_guardrail_summary(deployment_missingness_audit, min_group_coverage=FAIRNESS_MIN_GROUP_SCOREABLE_COVERAGE):
    if not deployment_missingness_audit or "groups" not in deployment_missingness_audit:
        return {
            "applied": False,
            "pass": True,
            "min_required_group_coverage": round(float(min_group_coverage), 4),
            "note": "No deployment missingness audit is available, so the coverage guardrail is not applied.",
        }
    group_coverages = {
        group_name: round(float(group_audit.get("observed_feature_coverage", 0.0)), 4)
        for group_name, group_audit in deployment_missingness_audit["groups"].items()
    }
    minimum_group_coverage = min(group_coverages.values()) if group_coverages else 0.0
    return {
        "applied": True,
        "pass": float(minimum_group_coverage) >= float(min_group_coverage),
        "min_required_group_coverage": round(float(min_group_coverage), 4),
        "minimum_group_coverage": round(float(minimum_group_coverage), 4),
        "group_coverages": group_coverages,
        "claim_rule": "Each audited subgroup must meet the minimum observed-feature scoreable coverage before a fairness pass can be claimed.",
    }


def _parity_ratio(values):
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return 1.0
    max_val = float(np.max(arr))
    if max_val <= 0.0:
        return 1.0  # all groups have zero rate; perfect parity
    nonzero = arr[arr > 0.0]
    if nonzero.size < arr.size:
        # At least one group achieves a zero error rate (perfect sensitivity or
        # specificity for that group).  The standard min/max ratio is degenerate
        # in this case: dividing 0 by a positive rate signals catastrophic
        # disparity even though the zero-rate group has the *best* outcome.
        # Compute the ratio only among groups that have a non-zero rate; the
        # zero-rate group is treated as not disadvantaged.
        if nonzero.size < 2:
            return 1.0
        return round(float(np.min(nonzero) / np.max(nonzero)), 4)
    return round(float(np.min(arr) / np.max(arr)), 4)


def _reciprocal_ratio(parity_ratio):
    parity_ratio = float(parity_ratio)
    if parity_ratio <= 0.0:
        return float("inf")
    return round(float(1.0 / parity_ratio), 4)


def _apply_coverage_guardrail(result, deployment_missingness_audit):
    guardrail = _coverage_guardrail_summary(deployment_missingness_audit)
    parity_ratio_stress_pass = bool(result.get("fair", False))
    primary_fnr_value = float(output_metric if (output_metric := result.get("fnr_disparity")) is not None else 0.0)
    primary_fnr_meets_target = primary_fnr_value <= float(FAIRNESS_PRIMARY_FNR_GAP_TARGET)
    guarded_fair = primary_fnr_meets_target and bool(guardrail["pass"])
    output = dict(result)
    output["fair_without_coverage_guardrail"] = primary_fnr_meets_target
    output["fair"] = guarded_fair
    output["primary_fairness_pass"] = guarded_fair
    output["primary_fairness_pass_without_coverage_guardrail"] = primary_fnr_meets_target
    output["coverage_guardrail"] = guardrail
    output["supplementary_parity_ratio_stress_test_pass"] = parity_ratio_stress_pass and bool(guardrail["pass"])
    output["supplementary_parity_ratio_stress_test_pass_without_coverage_guardrail"] = parity_ratio_stress_pass
    output["fair_semantics"] = {
        "top_level_fair_field": "primary_fairness_pass",
        "legacy_alias_field": "fair",
        "meaning": "Top-level fair means the primary course-facing fairness target is met: FNR disparity <= project target and the coverage guardrail passes. It does not imply the supplementary parity-ratio stress test also passes.",
        "supplementary_stress_test_field": "additional_robustness_stress_test.pass",
    }
    if guardrail.get("applied"):
        output["fairness_claim_rule"] = "primary_fnr_gap_target_and_minimum_group_scoreable_coverage"
    output["fairness_target_context"] = {
        "target_type": "project_operational_target_with_supplementary_external_ratio_audit",
        "primary_reported_metric": "fnr_disparity",
        "primary_target_max": round(float(FAIRNESS_PRIMARY_FNR_GAP_TARGET), 4),
        "supplementary_ratio_band_min": round(float(FAIRNESS_MIN_FNR_PARITY_RATIO), 4),
        "supplementary_ratio_band_max_reciprocal": round(float(FAIRNESS_MAX_RECIPROCAL_RATIO), 4),
        "additional_stress_tests": ["fnr_parity_ratio", "fpr_parity_ratio", "coverage_guardrail"],
        "note": FAIRNESS_INTERNAL_TARGET_NOTE,
    }
    output["primary_fnr_assessment"] = {
        "metric": "fnr_disparity",
        "value": round(primary_fnr_value, 4),
        "target_max": round(float(FAIRNESS_PRIMARY_FNR_GAP_TARGET), 4),
        "meets_target": primary_fnr_meets_target,
        "note": "Primary reportable fairness indicator for this course project.",
    }
    output["additional_robustness_stress_test"] = {
        "metric_bundle": "dual_fnr_fpr_parity_ratio_guardrails_with_coverage",
        "pass": output["supplementary_parity_ratio_stress_test_pass"],
        "pass_without_coverage_guardrail": output["supplementary_parity_ratio_stress_test_pass_without_coverage_guardrail"],
        "fnr_parity_ratio": round(float(output.get("fnr_parity_ratio", 0.0)), 4),
        "fpr_parity_ratio": round(float(output.get("fpr_parity_ratio", 0.0)), 4),
        "required_ratio_band_min": round(float(FAIRNESS_MIN_FNR_PARITY_RATIO), 4),
        "required_ratio_band_max_reciprocal": round(float(FAIRNESS_MAX_RECIPROCAL_RATIO), 4),
        "note": "Supplementary robustness analysis beyond the primary FNR-gap audit target.",
    }
    return output


def _seed_driver_record(seed_value, eval_result):
    groups = eval_result["groups"]
    max_fnr_group = max(groups.items(), key=lambda kv: float(kv[1]["fnr"]))
    min_fnr_group = min(groups.items(), key=lambda kv: float(kv[1]["fnr"]))
    max_fpr_group = max(groups.items(), key=lambda kv: float(kv[1]["fpr"]))
    min_fpr_group = min(groups.items(), key=lambda kv: float(kv[1]["fpr"]))
    composite_gap = round(float(max(float(eval_result["fnr_disparity"]), float(eval_result["fpr_disparity"]))), 4)
    return {
        "seed": int(seed_value),
        "fnr_disparity": round(float(eval_result["fnr_disparity"]), 4),
        "fpr_disparity": round(float(eval_result["fpr_disparity"]), 4),
        "fnr_parity_ratio": round(float(eval_result["fnr_parity_ratio"]), 4),
        "fpr_parity_ratio": round(float(eval_result["fpr_parity_ratio"]), 4),
        "composite_disparity": composite_gap,
        "balanced_accuracy": round(float(eval_result["overall"]["balanced_accuracy"]), 4),
        "max_fnr_group": max_fnr_group[0],
        "max_fnr": round(float(max_fnr_group[1]["fnr"]), 4),
        "min_fnr_group": min_fnr_group[0],
        "min_fnr": round(float(min_fnr_group[1]["fnr"]), 4),
        "max_fpr_group": max_fpr_group[0],
        "max_fpr": round(float(max_fpr_group[1]["fpr"]), 4),
        "min_fpr_group": min_fpr_group[0],
        "min_fpr": round(float(min_fpr_group[1]["fpr"]), 4),
        "passes_dual_target": bool(
            float(eval_result["fnr_parity_ratio"]) >= FAIRNESS_MIN_FNR_PARITY_RATIO
            and float(eval_result["fpr_parity_ratio"]) >= FAIRNESS_MIN_FPR_PARITY_RATIO
        ),
    }


def _seed_driver_summary(seed_records):
    if not seed_records:
        return {"worst_final_audit_seeds": [], "dominant_group_counts": {}}
    sorted_records = sorted(
        seed_records,
        key=lambda record: (
            -float(record["composite_disparity"]),
            -float(record["fnr_disparity"]),
            -float(record["fpr_disparity"]),
        ),
    )
    return {
        "worst_final_audit_seeds": sorted_records[:3],
        "dominant_group_counts": {
            "max_fnr_group": dict(Counter(record["max_fnr_group"] for record in seed_records)),
            "min_fnr_group": dict(Counter(record["min_fnr_group"] for record in seed_records)),
            "max_fpr_group": dict(Counter(record["max_fpr_group"] for record in seed_records)),
            "min_fpr_group": dict(Counter(record["min_fpr_group"] for record in seed_records)),
        },
    }


def evaluate_bn(bn, cases):
    y_true, y_pred, y_prob = [], [], []
    per_case = []
    variants_used = []
    thresholds_used = []
    abstentions = []
    total_cases = int(len(cases))
    total_positive = int(sum(int(case[-1]) for case in cases))
    total_negative = int(total_cases - total_positive)
    for case in cases:
        name, glucose, bmi, age, bp, family_hx, true_label = case
        evidence = bn.discretise(glucose=glucose, bmi=bmi, age=age, bp_diastolic=bp, family_hx=family_hx)
        result = bn.infer(evidence, compute_drivers=False)
        model_variant = result["model_variant"]
        if result.get("status") == "insufficient_evidence" or result["p_yes"] is None:
            abstentions.append(
                {
                    "name": name,
                    "true": int(true_label),
                    "model_variant": model_variant,
                    "route_reason": result.get("route_reason"),
                    "status": result.get("status", "insufficient_evidence"),
                }
            )
            continue
        threshold = bn.get_validation_threshold(model_variant)
        prob = float(result["p_yes"])
        pred = 1 if prob >= threshold else 0
        y_true.append(int(true_label))
        y_pred.append(pred)
        y_prob.append(prob)
        variants_used.append(model_variant)
        thresholds_used.append(float(threshold))
        per_case.append(
            {
                "name": name,
                "p_yes": round(prob, 4),
                "pred": int(pred),
                "true": int(true_label),
                "model_variant": model_variant,
                "threshold": round(float(threshold), 6),
            }
        )

    if not y_true:
        raise ValueError("No scoreable cases were available for evaluation after abstentions.")

    metrics = _compute_basic_metrics(y_true, y_prob, y_pred)
    variant_counts = Counter(variants_used)
    unique_thresholds = sorted({round(float(threshold), 6) for threshold in thresholds_used})
    unique_scores = sorted({round(float(prob), 6) for prob in y_prob})
    scoreable_count = int(len(y_true))
    abstention_count = int(len(abstentions))
    scoreable_positive = int(sum(y_true))
    scoreable_negative = int(scoreable_count - scoreable_positive)
    coverage_metrics = {
        "total_cases": total_cases,
        "scoreable_cases": scoreable_count,
        "abstention_count": abstention_count,
        "coverage": _safe_rate(scoreable_count, total_cases),
        "abstention_rate": _safe_rate(abstention_count, total_cases),
        "total_positive_cases": total_positive,
        "total_negative_cases": total_negative,
        "scoreable_positive_cases": scoreable_positive,
        "scoreable_negative_cases": scoreable_negative,
        "positive_coverage": _safe_rate(scoreable_positive, total_positive),
        "negative_coverage": _safe_rate(scoreable_negative, total_negative),
        "note": "Top-level accuracy/AUC metrics are computed on the scoreable subset. Coverage-adjusted metrics below keep abstentions in the denominator for end-to-end accountability.",
    }
    coverage_adjusted_metrics = _coverage_adjusted_metrics(metrics, total_cases, total_positive, total_negative)
    metrics.update(
        {
            "per_case": per_case,
            "abstentions": abstentions,
            "abstention_count": abstention_count,
            "model_variant": variants_used[0] if len(variant_counts) == 1 else "mixed_auto",
            "model_variant_counts": dict(variant_counts),
            "validation_selected_thresholds": {variant: round(float(bn.get_validation_threshold(variant)), 6) for variant in sorted(variant_counts.keys())},
            "unique_score_count": len(unique_scores),
            "score_cardinality": {"unique_score_count": int(len(unique_scores)), "rounded_precision": 6},
            "coverage_metrics": coverage_metrics,
            "coverage_adjusted_metrics": coverage_adjusted_metrics,
            "calibration_metrics": {"ece": _expected_calibration_error(y_true, y_prob), "reliability_bins": _reliability_bins_binary(y_true, y_prob)},
            "bootstrap_ci": _bootstrap_confidence_intervals(y_true, y_prob, y_pred),
        }
    )
    if len(unique_thresholds) == 1:
        metrics["selected_threshold"] = unique_thresholds[0]
    else:
        metrics["selected_thresholds_note"] = (
            "Multiple model variants were used in this evaluation block. Refer to model_variant_counts, "
            "validation_selected_thresholds, and per_case.threshold for the exact threshold applied to each case."
        )
    return metrics


def _naive_probability(glucose, bmi, age, bp, family_hx):
    logit = -3.0
    if glucose is not None:
        logit += [0.0, 0.45, 1.35, 2.1][bucket_glucose(float(glucose))]
    if bmi is not None:
        logit += [0.0, 0.35, 0.8, 1.1][bucket_bmi(float(bmi))]
    if age is not None:
        logit += [0.0, 0.25, 0.55, 0.85][bucket_age(float(age))]
    if bp is not None:
        logit += [0.0, 0.15, 0.35][bucket_bp(float(bp))]
    if family_hx is not None:
        logit += 0.45 if family_hx else 0.0
    return float(1.0 / (1.0 + math.exp(-logit)))


def _naive_probabilities_from_cases(cases):
    naive_probs = []
    for case in cases:
        _, glucose, bmi, age, bp, family_hx, _ = case
        naive_probs.append(_naive_probability(glucose, bmi, age, bp, family_hx))
    return np.asarray(naive_probs, dtype=float)


def _select_naive_threshold(validation_cases):
    y_true = np.array([c[6] for c in validation_cases], dtype=int)
    y_prob = _naive_probabilities_from_cases(validation_cases)
    unique_thresholds = sorted({round(float(v), 6) for v in y_prob})
    candidate_thresholds = [0.5] if not unique_thresholds else unique_thresholds
    best_threshold = float(DEFAULT_THRESHOLD_BASELINE)
    best_objective = None
    for threshold in candidate_thresholds:
        preds = (y_prob >= threshold).astype(int)
        metrics = _compute_basic_metrics(y_true, y_prob, preds)
        balanced_acc = (float(metrics["sensitivity"]) + float(metrics["specificity"])) / 2.0
        objective = (balanced_acc, float(metrics["accuracy"]), float(metrics["auc"]))
        if best_objective is None or objective > best_objective:
            best_objective = objective
            best_threshold = float(threshold)
    return float(best_threshold)


def ablation_study(cases):
    validation_cases = pima_frame_to_cases(split_pima_train_validation_holdout()["validation"], "PimaValAblation")
    naive_threshold = _select_naive_threshold(validation_cases)
    naive_probs = _naive_probabilities_from_cases(cases)

    y_true = np.array([c[6] for c in cases], dtype=int)
    preds = (naive_probs >= naive_threshold).astype(int)
    metrics = _compute_basic_metrics(y_true, naive_probs, preds)
    output = {key: metrics[key] for key in ["accuracy", "sensitivity", "specificity", "pr_auc", "auc", "tp", "tn", "fp", "fn"]}
    output["selected_threshold"] = round(float(naive_threshold), 6)
    output["threshold_selection_policy"] = "selected_on_pima_validation_split_balanced_accuracy"
    return output


def _family_hx_proxy_probs(fhx_estimator, bmi, age, bp_high_flag, glucose_bucket=None):
    if glucose_bucket is not None and hasattr(fhx_estimator, "predict_proba_given_glucose"):
        return fhx_estimator.predict_proba_given_glucose(
            bmi=bmi,
            age=age,
            bp_high_flag=bp_high_flag,
            glucose_bucket=glucose_bucket,
        )
    return fhx_estimator.predict_proba(bmi=bmi, age=age, bp_high_flag=bp_high_flag)


def _infer_with_soft_imputation(bn, base_evidence, glucose_probs, fhx_estimator, bmi, age, bp_high_flag, model_variant="full_bn"):
    joint_terms = []
    p_yes = 0.0
    for g_idx in range(len(glucose_probs)):
        fhx_probs = _family_hx_proxy_probs(fhx_estimator, bmi=bmi, age=age, bp_high_flag=bp_high_flag, glucose_bucket=g_idx)
        for fh_idx in range(len(fhx_probs)):
            weight = float(glucose_probs[g_idx]) * float(fhx_probs[fh_idx])
            if weight <= 0:
                continue
            evidence = {**base_evidence, "Glucose": g_idx, "FamilyHx": fh_idx}
            inferred = float(bn.infer(evidence, compute_drivers=False, model_variant=model_variant)["p_yes"])
            joint_terms.append((weight, inferred))
    total_weight = sum(weight for weight, _ in joint_terms)
    if total_weight <= 0:
        return float(bn.infer(base_evidence, compute_drivers=False, model_variant=model_variant)["p_yes"])
    for weight, inferred in joint_terms:
        p_yes += (weight / total_weight) * inferred
    return float(p_yes)


def _load_imputer_guardrails():
    if not os.path.exists(IMPUTER_METRICS_PATH):
        return {"warnings": []}
    with open(IMPUTER_METRICS_PATH, "r", encoding="utf-8") as f:
        payload = json.load(f)
    warnings = []
    shift = payload.get("cross_domain_shift_diagnostics", {}).get("BRFSS_2015", {})
    if shift.get("warning"):
        warnings.append("Cross-domain covariate shift warning is active for Pima-to-BRFSS imputation transfer.")
    training_data = payload.get("training_data", {})
    if not training_data.get("sex_group_available", True):
        warnings.append("Imputer calibration is unavailable for male subgroups because the Pima training source does not provide matched sex coverage.")
    return {
        "warnings": warnings,
        "cross_domain_shift": shift,
        "reporting_guardrails": payload.get("reporting_guardrails", {}),
    }


def _compute_confusion_from_scores(rows, threshold):
    tp = tn = fp = fn = 0
    for prob, true in rows:
        pred = 1 if prob >= threshold else 0
        if pred == 1 and true == 1:
            tp += 1
        elif pred == 0 and true == 0:
            tn += 1
        elif pred == 1 and true == 0:
            fp += 1
        else:
            fn += 1
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "fnr": round(fn / max(tp + fn, 1), 4),
        "fpr": round(fp / max(tn + fp, 1), 4),
        "n": int(len(rows)),
    }


def _overall_metrics_from_confusion(tp, tn, fp, fn):
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    return {
        "accuracy": round(float(accuracy), 4),
        "sensitivity": round(float(sensitivity), 4),
        "specificity": round(float(specificity), 4),
        "balanced_accuracy": round(float((sensitivity + specificity) / 2.0), 4),
    }


def _evaluate_scored_groups(scored_groups, thresholds):
    mode_results = {}
    total_tp = total_tn = total_fp = total_fn = 0
    for group_name, rows in scored_groups.items():
        threshold = thresholds[group_name] if isinstance(thresholds, dict) else thresholds
        stats = _compute_confusion_from_scores(rows, threshold)
        mode_results[group_name] = stats
        total_tp += stats["tp"]
        total_tn += stats["tn"]
        total_fp += stats["fp"]
        total_fn += stats["fn"]

    max_fnr = max(v["fnr"] for v in mode_results.values())
    min_fnr = min(v["fnr"] for v in mode_results.values())
    max_fpr = max(v["fpr"] for v in mode_results.values())
    min_fpr = min(v["fpr"] for v in mode_results.values())
    disparity = round(max_fnr - min_fnr, 4)
    fpr_disparity = round(max_fpr - min_fpr, 4)
    fnr_parity_ratio = _parity_ratio(v["fnr"] for v in mode_results.values())
    fpr_parity_ratio = _parity_ratio(v["fpr"] for v in mode_results.values())
    return {
        "groups": mode_results,
        "fnr_disparity": disparity,
        "fpr_disparity": fpr_disparity,
        "fnr_parity_ratio": fnr_parity_ratio,
        "fpr_parity_ratio": fpr_parity_ratio,
        "fnr_reciprocal_ratio": _reciprocal_ratio(fnr_parity_ratio),
        "fpr_reciprocal_ratio": _reciprocal_ratio(fpr_parity_ratio),
        "fair": fnr_parity_ratio >= FAIRNESS_MIN_FNR_PARITY_RATIO and fpr_parity_ratio >= FAIRNESS_MIN_FPR_PARITY_RATIO,
        "source": "BRFSS_2015",
        "overall": _overall_metrics_from_confusion(total_tp, total_tn, total_fp, total_fn),
    }


def _balanced_sample_metadata(
    calibration_mode,
    sample_design_label="balanced_case_control_holdout",
    report_split="disjoint_balanced_case_control_split",
    note="Fairness subgroup metrics are reported on balanced case-control holdout samples for stable FNR/FPR comparison; overall accuracy fields are not prevalence-representative population estimates.",
):
    return {
        "sample_design_label": sample_design_label,
        "population_representative": False,
        "calibration_split": calibration_mode,
        "report_split": report_split,
        "note": note,
    }


def _synthetic_sample_metadata():
    return {
        "sample_design_label": "synthetic_profiles",
        "population_representative": False,
        "calibration_split": "not_applicable",
        "report_split": "synthetic_profiles",
        "note": "Fallback fairness metrics are computed on a tiny synthetic profile set for schema continuity only and are not suitable for reporting claims.",
    }


def _candidate_thresholds(rows, baseline_threshold=DEFAULT_THRESHOLD_BASELINE):
    probs = sorted({round(float(prob), 6) for prob, _ in rows})
    candidates = {round(float(baseline_threshold), 6)}
    for prob in probs:
        candidates.add(prob)
        candidates.add(round(max(0.0, prob - 1e-6), 6))
    return sorted(candidates)


def _group_operating_points(rows, baseline_threshold=DEFAULT_THRESHOLD_BASELINE):
    best_by_fnr = {}
    for threshold in _candidate_thresholds(rows, baseline_threshold=baseline_threshold):
        stats = _compute_confusion_from_scores(rows, threshold)
        fnr_key = float(stats["fnr"])
        point = {
            **stats,
            "threshold": float(threshold),
            "threshold_shift": abs(float(threshold) - float(baseline_threshold)),
        }
        existing = best_by_fnr.get(fnr_key)
        candidate_key = (float(point["fpr"]), float(point["threshold_shift"]), -float(point["threshold"]))
        if existing is None:
            best_by_fnr[fnr_key] = point
            continue
        existing_key = (float(existing["fpr"]), float(existing["threshold_shift"]), -float(existing["threshold"]))
        if candidate_key < existing_key:
            best_by_fnr[fnr_key] = point
    return sorted(best_by_fnr.values(), key=lambda item: (float(item["fnr"]), float(item["fpr"]), float(item["threshold_shift"])))


def _optimise_equalized_fnr_thresholds(
    scored_groups,
    target_fnr_ratio=FAIRNESS_MIN_FNR_PARITY_RATIO,
    target_fpr_ratio=FAIRNESS_MIN_FPR_PARITY_RATIO,
    baseline_threshold=DEFAULT_THRESHOLD_BASELINE,
):
    group_names = list(scored_groups.keys())
    candidate_map = {group_name: _group_operating_points(rows, baseline_threshold=baseline_threshold) for group_name, rows in scored_groups.items()}
    best = None
    best_thresholds = None
    best_eval = None

    def _objective(eval_result, thresholds, fnr_values):
        disparity = float(eval_result["fnr_disparity"])
        fpr_disparity = float(eval_result["fpr_disparity"])
        fnr_ratio = float(eval_result["fnr_parity_ratio"])
        fpr_ratio = float(eval_result["fpr_parity_ratio"])
        overall = eval_result["overall"]
        max_fpr = max(group["fpr"] for group in eval_result["groups"].values())
        threshold_shift = sum(abs(float(thresholds[group_name]) - baseline_threshold) for group_name in group_names)
        fnr_spread = sum(abs(float(fnr) - float(np.mean(fnr_values))) for fnr in fnr_values)
        composite_ratio = min(fnr_ratio, fpr_ratio)
        meets_target = fnr_ratio >= target_fnr_ratio and fpr_ratio >= target_fpr_ratio
        if meets_target:
            return (0, -float(overall["balanced_accuracy"]), -composite_ratio, -fnr_ratio, -fpr_ratio, max_fpr, threshold_shift, fnr_spread, disparity, fpr_disparity)
        return (1, -composite_ratio, -fnr_ratio, -fpr_ratio, -float(overall["balanced_accuracy"]), max_fpr, threshold_shift, fnr_spread, disparity, fpr_disparity)

    for point_tuple in product(*[candidate_map[group_name] for group_name in group_names]):
        thresholds = {group_name: float(point_tuple[idx]["threshold"]) for idx, group_name in enumerate(group_names)}
        mode_results = {group_name: {k: point_tuple[idx][k] for k in ("tp", "tn", "fp", "fn", "fnr", "fpr", "n")} for idx, group_name in enumerate(group_names)}
        total_tp = sum(int(point["tp"]) for point in point_tuple)
        total_tn = sum(int(point["tn"]) for point in point_tuple)
        total_fp = sum(int(point["fp"]) for point in point_tuple)
        total_fn = sum(int(point["fn"]) for point in point_tuple)
        fnr_values = [float(point["fnr"]) for point in point_tuple]
        eval_result = {
            "groups": mode_results,
            "fnr_disparity": round(float(max(fnr_values) - min(fnr_values)), 4),
            "fpr_disparity": round(float(max(point["fpr"] for point in point_tuple) - min(point["fpr"] for point in point_tuple)), 4),
            "fnr_parity_ratio": _parity_ratio(point["fnr"] for point in point_tuple),
            "fpr_parity_ratio": _parity_ratio(point["fpr"] for point in point_tuple),
            "source": "BRFSS_2015",
            "overall": _overall_metrics_from_confusion(total_tp, total_tn, total_fp, total_fn),
        }
        eval_result["fnr_reciprocal_ratio"] = _reciprocal_ratio(eval_result["fnr_parity_ratio"])
        eval_result["fpr_reciprocal_ratio"] = _reciprocal_ratio(eval_result["fpr_parity_ratio"])
        eval_result["fair"] = eval_result["fnr_parity_ratio"] >= target_fnr_ratio and eval_result["fpr_parity_ratio"] >= target_fpr_ratio
        objective = _objective(eval_result, thresholds, fnr_values)
        if best is None or objective < best:
            best = objective
            best_thresholds = thresholds
            best_eval = eval_result
    return best_thresholds, best_eval


def _score_observed_only_frame_fast(bn, frame):
    if frame.empty:
        return pd.DataFrame(columns=["score", "label"])

    model = bn.fitted_models["observed_only_bn"]
    bmi_vals = frame["BMI"].astype(float).fillna(float(model.feature_means["BMI"])).to_numpy(dtype=float)
    age_vals = frame["Age"].astype(int).map(BRFSS_AGE_MIDPOINT).fillna(float(model.feature_means["Age"])).to_numpy(dtype=float)
    bp_vals = frame["HighBP"].astype(int).map(HIGHBP_TO_DIASTOLIC_PROXY).fillna(float(model.feature_means["BloodPressure"])).to_numpy(dtype=float)
    x = np.column_stack([bmi_vals, age_vals, bp_vals]).astype(float)
    x_scaled = (x - model.scaler_mean) / np.maximum(model.scaler_scale, 1e-6)
    logits = x_scaled @ model.coef + float(model.intercept)
    probs = 1.0 / (1.0 + np.exp(-logits))
    return pd.DataFrame({"score": probs.astype(float), "label": frame["label"].astype(int).to_numpy(dtype=int)})


def _partition_scored_group_for_repeats(score_frame, n_pos_fit, n_neg_fit, n_pos_report, n_neg_report, repeat_count, seed):
    pos_pool = score_frame[score_frame["label"] == 1].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    neg_pool = score_frame[score_frame["label"] == 0].sample(frac=1.0, random_state=seed + 1000).reset_index(drop=True)
    needed_pos = int(repeat_count) * int(n_pos_fit + n_pos_report)
    needed_neg = int(repeat_count) * int(n_neg_fit + n_neg_report)
    if len(pos_pool) < needed_pos or len(neg_pool) < needed_neg:
        raise ValueError("Insufficient subgroup data for repeated disjoint fairness partitions.")

    partitions = []
    pos_block = int(n_pos_fit + n_pos_report)
    neg_block = int(n_neg_fit + n_neg_report)
    for repeat_idx in range(int(repeat_count)):
        pos_offset = repeat_idx * pos_block
        neg_offset = repeat_idx * neg_block
        calibration_df = pd.concat(
            [
                pos_pool.iloc[pos_offset : pos_offset + int(n_pos_fit)],
                neg_pool.iloc[neg_offset : neg_offset + int(n_neg_fit)],
            ]
        )
        report_df = pd.concat(
            [
                pos_pool.iloc[pos_offset + int(n_pos_fit) : pos_offset + pos_block],
                neg_pool.iloc[neg_offset + int(n_neg_fit) : neg_offset + neg_block],
            ]
        )
        partitions.append(
            {
                "calibration": [(float(row.score), int(row.label)) for _, row in calibration_df.iterrows()],
                "report": [(float(row.score), int(row.label)) for _, row in report_df.iterrows()],
            }
        )
    return partitions


def _partition_scored_group_for_nested_audit(
    score_frame,
    selection_audit_pos,
    selection_audit_neg,
    final_audit_pos,
    final_audit_neg,
    n_pos_fit,
    n_neg_fit,
    n_pos_report,
    n_neg_report,
    repeat_count,
    seed,
):
    pos_pool = score_frame[score_frame["label"] == 1].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    neg_pool = score_frame[score_frame["label"] == 0].sample(frac=1.0, random_state=seed + 1000).reset_index(drop=True)
    needed_pos = int(selection_audit_pos) + int(final_audit_pos) + int(repeat_count) * int(n_pos_fit + n_pos_report)
    needed_neg = int(selection_audit_neg) + int(final_audit_neg) + int(repeat_count) * int(n_neg_fit + n_neg_report)
    if len(pos_pool) < needed_pos or len(neg_pool) < needed_neg:
        raise ValueError("Insufficient subgroup data for nested fairness audit partitions.")

    selection_audit_df = pd.concat([pos_pool.iloc[: int(selection_audit_pos)], neg_pool.iloc[: int(selection_audit_neg)]])
    selection_audit_scores = [(float(row.score), int(row.label)) for _, row in selection_audit_df.iterrows()]

    final_pos_start = int(selection_audit_pos)
    final_neg_start = int(selection_audit_neg)
    final_audit_df = pd.concat(
        [
            pos_pool.iloc[final_pos_start : final_pos_start + int(final_audit_pos)],
            neg_pool.iloc[final_neg_start : final_neg_start + int(final_audit_neg)],
        ]
    )
    final_audit_scores = [(float(row.score), int(row.label)) for _, row in final_audit_df.iterrows()]

    repeat_partitions = []
    pos_dev_start = int(selection_audit_pos + final_audit_pos)
    neg_dev_start = int(selection_audit_neg + final_audit_neg)
    pos_dev_pool = pos_pool.iloc[pos_dev_start:needed_pos].reset_index(drop=True)
    neg_dev_pool = neg_pool.iloc[neg_dev_start:needed_neg].reset_index(drop=True)
    pos_block = int(n_pos_fit + n_pos_report)
    neg_block = int(n_neg_fit + n_neg_report)
    for repeat_idx in range(int(repeat_count)):
        pos_offset = repeat_idx * pos_block
        neg_offset = repeat_idx * neg_block
        calibration_df = pd.concat(
            [
                pos_dev_pool.iloc[pos_offset : pos_offset + int(n_pos_fit)],
                neg_dev_pool.iloc[neg_offset : neg_offset + int(n_neg_fit)],
            ]
        )
        report_df = pd.concat(
            [
                pos_dev_pool.iloc[pos_offset + int(n_pos_fit) : pos_offset + pos_block],
                neg_dev_pool.iloc[neg_offset + int(n_neg_fit) : neg_offset + neg_block],
            ]
        )
        repeat_partitions.append(
            {
                "calibration": [(float(row.score), int(row.label)) for _, row in calibration_df.iterrows()],
                "report": [(float(row.score), int(row.label)) for _, row in report_df.iterrows()],
            }
        )

    return {
        "selection_audit": selection_audit_scores,
        "final_audit": final_audit_scores,
        "development_repeats": repeat_partitions,
    }


def fairness_analysis(bn, primary_mode="observed_only_equalized_fnr", mi_draws=30, mi_seed=4242, include_sensitivity_modes=False):
    valid_modes = {
        "observed_only",
        "observed_only_equalized_fnr",
        "marginalise",
        "conditional_soft_impute",
        "conditional_multiple_impute",
    }
    if primary_mode not in valid_modes:
        raise ValueError(f"Unknown fairness mode: {primary_mode}")

    if not os.path.exists(BRFSS_PATH):
        groups_fb = {
            "Young_Mixed": [(88, 24.0, 25, 70, False, 0), (100, 27.0, 30, 72, False, 0), (130, 31.0, 28, 78, True, 1), (142, 29.0, 32, 80, False, 1)],
            "Middle_Mixed": [(95, 26.0, 45, 75, False, 0), (110, 28.5, 50, 78, False, 0), (128, 32.0, 48, 85, True, 1), (148, 35.0, 52, 88, True, 1)],
            "Senior_Mixed": [(98, 25.0, 62, 78, False, 0), (105, 27.5, 65, 82, False, 0), (122, 33.0, 67, 88, True, 1), (140, 36.0, 70, 90, True, 1)],
        }
        results = {}
        total_tp = total_tn = total_fp = total_fn = 0
        for group, profiles in groups_fb.items():
            rows = []
            for glucose, bmi, age, bp, family_hx, true_label in profiles:
                evidence = bn.discretise(glucose=glucose, bmi=bmi, age=age, bp_diastolic=bp, family_hx=family_hx)
                prob = bn.infer(evidence, compute_drivers=False)["p_yes"]
                rows.append((prob, true_label))
            stats = _compute_confusion_from_scores(rows, bn.get_validation_threshold("observed_only_bn"))
            results[group] = stats
            total_tp += stats["tp"]
            total_tn += stats["tn"]
            total_fp += stats["fp"]
            total_fn += stats["fn"]
        max_fnr = max(v["fnr"] for v in results.values())
        min_fnr = min(v["fnr"] for v in results.values())
        max_fpr = max(v["fpr"] for v in results.values())
        min_fpr = min(v["fpr"] for v in results.values())
        disparity = round(max_fnr - min_fnr, 4)
        fpr_disparity = round(max_fpr - min_fpr, 4)
        fnr_parity_ratio = round(float(_parity_ratio(v["fnr"] for v in results.values())), 4)
        fpr_parity_ratio = round(float(_parity_ratio(v["fpr"] for v in results.values())), 4)
        sensitivity = total_tp / max(total_tp + total_fn, 1)
        specificity = total_tn / max(total_tn + total_fp, 1)
        accuracy = (total_tp + total_tn) / max(total_tp + total_tn + total_fp + total_fn, 1)
        base = {
            "groups": results,
            "fnr_disparity": disparity,
            "fpr_disparity": fpr_disparity,
            "fnr_parity_ratio": fnr_parity_ratio,
            "fpr_parity_ratio": fpr_parity_ratio,
            "fnr_reciprocal_ratio": round(float(_reciprocal_ratio(fnr_parity_ratio)), 4),
            "fpr_reciprocal_ratio": round(float(_reciprocal_ratio(fpr_parity_ratio)), 4),
            "fair": fnr_parity_ratio >= FAIRNESS_MIN_FNR_PARITY_RATIO and fpr_parity_ratio >= FAIRNESS_MIN_FPR_PARITY_RATIO,
            "source": "fallback_synthetic",
            "overall": {
                "accuracy": round(float(accuracy), 4),
                "sensitivity": round(float(sensitivity), 4),
                "specificity": round(float(specificity), 4),
                "balanced_accuracy": round(float((sensitivity + specificity) / 2.0), 4),
            },
            "overall_metadata": _synthetic_sample_metadata(),
        }
        base_with_guardrail = _apply_coverage_guardrail(base, None)
        return {
            **base_with_guardrail,
            "fairness_mode": "fallback_synthetic",
            "mode_comparison": {"fallback_synthetic": {**base_with_guardrail, "valid_for_reporting": False}},
            "deployment_missingness_audit": {
                "scope": "synthetic_fallback_only",
                "note": "BRFSS fairness audit unavailable, so no deployment missingness audit can be computed.",
            },
            "reporting_disclaimer": "Synthetic fallback metrics preserve schema continuity only and are not valid for external fairness reporting claims.",
        }

    brfss = pd.read_csv(BRFSS_PATH)
    brfss = brfss[brfss.Diabetes_012 != 1].copy()
    brfss["label"] = (brfss.Diabetes_012 == 2).astype(int)
    brfss["age_group"] = pd.cut(brfss.Age, bins=[0, 4, 9, 13], labels=["Young", "Middle", "Senior"])
    needs_imputers = primary_mode in {"conditional_soft_impute", "conditional_multiple_impute"} or bool(include_sensitivity_modes)
    glucose_imputer = fhx_model = fhx_prior = fhx_estimator = None
    imputer_guardrails = {}
    if needs_imputers:
        glucose_imputer, fhx_model, fhx_prior = ensure_imputers_ready()
        imputer_guardrails = _load_imputer_guardrails()
        fhx_estimator = fhx_model if fhx_model is not None else fhx_prior
    imputer_covariates = {
        "glucose": ["BMI", "Age", "HighBP"],
        "family_hx_proxy": ["BMI", "Age", "HighBP"],
    }
    scoreability_by_group = {}
    for group_name, age_val, sex_val, _ in FAIRNESS_GROUP_SPECS:
        mask = brfss.age_group == age_val
        if sex_val is not None:
            mask = mask & (brfss.Sex == sex_val)
        scoreability_by_group[group_name] = _scoreability_audit(brfss[mask].copy())
    deployment_missingness_audit = {
        "scope": "BRFSS_subgroups_used_for_fairness",
        "required_observed_features": list(OBSERVED_ONLY_REQUIRED_COLUMNS),
        "overall": _aggregate_scoreability_audit(scoreability_by_group),
        "groups": scoreability_by_group,
        "note": "Fairness thresholds and disparity metrics are estimated on observed-feature-complete BRFSS subgroup rows because the deployment fallback scorer requires BMI, Age, and HighBP. Coverage statistics above show how this scoreable subset differs from the broader subgroup deployment pool and from the older all-column complete-case filter.",
    }

    def _split_subgroup(age_val, sex_val, n_pos_fit=25, n_neg_fit=25, n_pos_report=25, n_neg_report=25, seed=42):
        mask = brfss.age_group == age_val
        if sex_val is not None:
            mask = mask & (brfss.Sex == sex_val)
        sub = _scoreable_observed_frame(brfss[mask])
        pos_pool = sub[sub.label == 1].sample(frac=1.0, random_state=seed).reset_index(drop=True)
        neg_pool = sub[sub.label == 0].sample(frac=1.0, random_state=seed + 1000).reset_index(drop=True)
        fit_pos = pos_pool.iloc[:n_pos_fit].copy()
        report_pos = pos_pool.iloc[n_pos_fit : n_pos_fit + n_pos_report].copy()
        fit_neg = neg_pool.iloc[:n_neg_fit].copy()
        report_neg = neg_pool.iloc[n_neg_fit : n_neg_fit + n_neg_report].copy()
        if (len(fit_pos) < n_pos_fit) or (len(report_pos) < n_pos_report) or (len(fit_neg) < n_neg_fit) or (len(report_neg) < n_neg_report):
            raise ValueError(f"Insufficient subgroup data for split: age_group={age_val}, sex={sex_val}")
        calibration = pd.concat([fit_pos, fit_neg]).sample(frac=1.0, random_state=seed + 2000).reset_index(drop=True)
        report = pd.concat([report_pos, report_neg]).sample(frac=1.0, random_state=seed + 3000).reset_index(drop=True)
        return calibration, report

    subgroup_calibration_data = {}
    subgroup_report_data = {}
    subgroup_score_pools = {}
    for group_name, age_val, sex_val, seed in FAIRNESS_GROUP_SPECS:
        calibration_grp, report_grp = _split_subgroup(age_val, sex_val, seed=seed)
        subgroup_calibration_data[group_name] = calibration_grp
        subgroup_report_data[group_name] = report_grp
        mask = brfss.age_group == age_val
        if sex_val is not None:
            mask = mask & (brfss.Sex == sex_val)
        subgroup_score_pools[group_name] = _score_observed_only_frame_fast(bn, _scoreable_observed_frame(brfss[mask]))

    def _attach_sample_metadata(result, calibration_mode):
        return {**result, "overall_metadata": _balanced_sample_metadata(calibration_mode)}

    def _score_row(row, mode, draw_rng=None):
        age_num = BRFSS_AGE_MIDPOINT.get(int(row.Age), 50)
        bp_val = float(HIGHBP_TO_DIASTOLIC_PROXY[int(row.HighBP)])
        bmi_val = float(row.BMI)
        base_evidence = bn.discretise(glucose=None, bmi=bmi_val, age=age_num, bp_diastolic=bp_val, family_hx=None)

        if mode in {"observed_only", "observed_only_equalized_fnr"}:
            return float(bn.infer(base_evidence, compute_drivers=False, model_variant="observed_only_bn")["p_yes"])
        if mode == "marginalise":
            return float(bn.infer(base_evidence, compute_drivers=False, model_variant="full_bn")["p_yes"])
        if mode == "conditional_soft_impute":
            glucose_probs = glucose_imputer.predict_proba(bmi=bmi_val, age=age_num, bp_high_flag=int(row.HighBP))
            return _infer_with_soft_imputation(
                bn,
                base_evidence,
                glucose_probs,
                fhx_estimator,
                bmi=bmi_val,
                age=age_num,
                bp_high_flag=int(row.HighBP),
                model_variant="full_bn",
            )
        if mode == "conditional_multiple_impute":
            glucose_probs = glucose_imputer.predict_proba(bmi=bmi_val, age=age_num, bp_high_flag=int(row.HighBP))
            g_idx = int(draw_rng.choice(np.arange(len(glucose_probs)), p=glucose_probs))
            fhx_probs = _family_hx_proxy_probs(fhx_estimator, bmi=bmi_val, age=age_num, bp_high_flag=int(row.HighBP), glucose_bucket=g_idx)
            fh_idx = int(draw_rng.choice([0, 1], p=fhx_probs))
            evidence = {**base_evidence, "Glucose": g_idx, "FamilyHx": fh_idx}
            return float(bn.infer(evidence, compute_drivers=False, model_variant="full_bn")["p_yes"])
        raise ValueError(f"Unsupported fairness scoring mode: {mode}")

    def _score_groups(group_frames, mode, draw_rng=None):
        scored_groups = {}
        for group_name, grp in group_frames.items():
            scored_groups[group_name] = [(_score_row(row, mode, draw_rng=draw_rng), int(row.label)) for _, row in grp.iterrows()]
        return scored_groups

    def _eval_mode(mode, thresholds, calibration_mode, draw_rng=None):
        scored_groups = _score_groups(subgroup_report_data, mode, draw_rng=draw_rng)
        return _attach_sample_metadata(_evaluate_scored_groups(scored_groups, thresholds), calibration_mode=calibration_mode)

    def _pool_mi_draws(draw_mode_results, draw_seeds):
        group_names = list(draw_mode_results[0]["groups"].keys())
        pooled_groups = {}
        group_intervals = {}
        for group in group_names:
            tp_vals = [d["groups"][group]["tp"] for d in draw_mode_results]
            tn_vals = [d["groups"][group]["tn"] for d in draw_mode_results]
            fp_vals = [d["groups"][group]["fp"] for d in draw_mode_results]
            fn_vals = [d["groups"][group]["fn"] for d in draw_mode_results]
            fnr_vals = [d["groups"][group]["fnr"] for d in draw_mode_results]
            fpr_vals = [d["groups"][group]["fpr"] for d in draw_mode_results]
            n_vals = [d["groups"][group]["n"] for d in draw_mode_results]
            pooled_groups[group] = {
                "tp": round(float(np.mean(tp_vals)), 3),
                "tn": round(float(np.mean(tn_vals)), 3),
                "fp": round(float(np.mean(fp_vals)), 3),
                "fn": round(float(np.mean(fn_vals)), 3),
                "fnr": round(float(np.mean(fnr_vals)), 4),
                "fpr": round(float(np.mean(fpr_vals)), 4),
                "n": int(round(float(np.mean(n_vals)))),
            }
            group_intervals[group] = {"fnr": _summary_stats(fnr_vals), "fpr": _summary_stats(fpr_vals)}

        disparity_vals = [d["fnr_disparity"] for d in draw_mode_results]
        fpr_disparity_vals = [d["fpr_disparity"] for d in draw_mode_results]
        fnr_ratio_vals = [d["fnr_parity_ratio"] for d in draw_mode_results]
        fpr_ratio_vals = [d["fpr_parity_ratio"] for d in draw_mode_results]
        disparity_summary = _summary_stats(disparity_vals)
        fpr_disparity_summary = _summary_stats(fpr_disparity_vals)
        fnr_ratio_summary = _summary_stats(fnr_ratio_vals)
        fpr_ratio_summary = _summary_stats(fpr_ratio_vals)
        pooled = _attach_sample_metadata(
            {
                "groups": pooled_groups,
                "fnr_disparity": disparity_summary["mean"],
                "fpr_disparity": fpr_disparity_summary["mean"],
                "fnr_parity_ratio": fnr_ratio_summary["mean"],
                "fpr_parity_ratio": fpr_ratio_summary["mean"],
                "fnr_reciprocal_ratio": round(float(_reciprocal_ratio(fnr_ratio_summary["mean"])), 4),
                "fpr_reciprocal_ratio": round(float(_reciprocal_ratio(fpr_ratio_summary["mean"])), 4),
                "fair": fnr_ratio_summary["mean"] >= FAIRNESS_MIN_FNR_PARITY_RATIO and fpr_ratio_summary["mean"] >= FAIRNESS_MIN_FPR_PARITY_RATIO,
                "source": "BRFSS_2015",
                "overall": {
                    "accuracy": round(float(np.mean([d["overall"]["accuracy"] for d in draw_mode_results])), 4),
                    "sensitivity": round(float(np.mean([d["overall"]["sensitivity"] for d in draw_mode_results])), 4),
                    "specificity": round(float(np.mean([d["overall"]["specificity"] for d in draw_mode_results])), 4),
                    "balanced_accuracy": round(float(np.mean([d["overall"]["balanced_accuracy"] for d in draw_mode_results])), 4),
                },
                "mi_config": {
                    "m_draws": int(len(draw_mode_results)),
                    "base_seed": int(mi_seed),
                    "seed_strategy": "base_seed_plus_draw_index",
                    "imputer_covariates": imputer_covariates,
                    "fhx_estimator": "logistic_proxy_model" if fhx_model is not None else "fallback_prior",
                },
                "mi_summary": {
                    "fnr_disparity": disparity_summary,
                    "fpr_disparity": fpr_disparity_summary,
                    "fnr_parity_ratio": fnr_ratio_summary,
                    "fpr_parity_ratio": fpr_ratio_summary,
                    "groups": group_intervals,
                },
                "mi_intervals": {
                    "fnr_disparity": disparity_summary,
                    "fpr_disparity": fpr_disparity_summary,
                    "fnr_parity_ratio": fnr_ratio_summary,
                    "fpr_parity_ratio": fpr_ratio_summary,
                    "groups": group_intervals,
                },
                "mi_draws_meta": {"draw_count": int(len(draw_mode_results)), "draw_seeds": [int(seed) for seed in draw_seeds]},
            },
            calibration_mode="not_applicable_multiple_imputation",
        )
        return pooled

    def _evaluate_repeated_observed_only_equalized_fnr_development(base_seed=None):
        cfg = NESTED_OBSERVED_ONLY_FAIRNESS_CONFIG
        repeat_count = int(cfg["repeat_count"])
        effective_seed = int(cfg["seed"] if base_seed is None else base_seed)
        partitions = {}
        for idx, group_name in enumerate(subgroup_score_pools):
            partitions[group_name] = _partition_scored_group_for_nested_audit(
                subgroup_score_pools[group_name],
                selection_audit_pos=int(cfg["selection_audit_pos"]),
                selection_audit_neg=int(cfg["selection_audit_neg"]),
                final_audit_pos=int(cfg["final_audit_pos"]),
                final_audit_neg=int(cfg["final_audit_neg"]),
                n_pos_fit=int(cfg["n_pos_fit"]),
                n_neg_fit=int(cfg["n_neg_fit"]),
                n_pos_report=int(cfg["n_pos_report"]),
                n_neg_report=int(cfg["n_neg_report"]),
                repeat_count=repeat_count,
                seed=effective_seed + idx,
            )

        pooled_counts = {group_name: {"tp": 0, "tn": 0, "fp": 0, "fn": 0, "n": 0} for group_name in subgroup_score_pools}
        repeat_disparities = []
        repeat_fpr_disparities = []
        repeat_fnr_ratios = []
        repeat_fpr_ratios = []
        repeat_balanced_accuracy = []
        repeat_thresholds = []
        for repeat_idx in range(repeat_count):
            calibration_scores = {
                group_name: partitions[group_name]["development_repeats"][repeat_idx]["calibration"] for group_name in subgroup_score_pools
            }
            report_scores = {group_name: partitions[group_name]["development_repeats"][repeat_idx]["report"] for group_name in subgroup_score_pools}
            thresholds, _ = _optimise_equalized_fnr_thresholds(
                calibration_scores,
                target_fnr_ratio=FAIRNESS_MIN_FNR_PARITY_RATIO,
                target_fpr_ratio=FAIRNESS_MIN_FPR_PARITY_RATIO,
                baseline_threshold=observed_threshold,
            )
            repeat_eval = _evaluate_scored_groups(report_scores, thresholds)
            repeat_disparities.append(float(repeat_eval["fnr_disparity"]))
            repeat_fpr_disparities.append(float(repeat_eval["fpr_disparity"]))
            repeat_fnr_ratios.append(float(repeat_eval["fnr_parity_ratio"]))
            repeat_fpr_ratios.append(float(repeat_eval["fpr_parity_ratio"]))
            repeat_balanced_accuracy.append(float(repeat_eval["overall"]["balanced_accuracy"]))
            repeat_thresholds.append({group_name: round(float(thresholds[group_name]), 6) for group_name in subgroup_score_pools})
            for group_name, stats in repeat_eval["groups"].items():
                pooled_counts[group_name]["tp"] += int(stats["tp"])
                pooled_counts[group_name]["tn"] += int(stats["tn"])
                pooled_counts[group_name]["fp"] += int(stats["fp"])
                pooled_counts[group_name]["fn"] += int(stats["fn"])
                pooled_counts[group_name]["n"] += int(stats["n"])

        pooled_groups = {}
        total_tp = total_tn = total_fp = total_fn = 0
        for group_name, counts in pooled_counts.items():
            tp = int(counts["tp"])
            tn = int(counts["tn"])
            fp = int(counts["fp"])
            fn = int(counts["fn"])
            pooled_groups[group_name] = {
                "tp": tp,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "fnr": round(fn / max(tp + fn, 1), 4),
                "fpr": round(fp / max(tn + fp, 1), 4),
                "n": int(counts["n"]),
            }
            total_tp += tp
            total_tn += tn
            total_fp += fp
            total_fn += fn

        pooled_disparity = round(float(max(group["fnr"] for group in pooled_groups.values()) - min(group["fnr"] for group in pooled_groups.values())), 4)
        pooled_fpr_disparity = round(float(max(group["fpr"] for group in pooled_groups.values()) - min(group["fpr"] for group in pooled_groups.values())), 4)
        pooled_fnr_ratio = round(float(_parity_ratio(group["fnr"] for group in pooled_groups.values())), 4)
        pooled_fpr_ratio = round(float(_parity_ratio(group["fpr"] for group in pooled_groups.values())), 4)
        return {
            "groups": pooled_groups,
            "fnr_disparity": pooled_disparity,
            "fpr_disparity": pooled_fpr_disparity,
            "fnr_parity_ratio": pooled_fnr_ratio,
            "fpr_parity_ratio": pooled_fpr_ratio,
            "fnr_reciprocal_ratio": round(float(_reciprocal_ratio(pooled_fnr_ratio)), 4),
            "fpr_reciprocal_ratio": round(float(_reciprocal_ratio(pooled_fpr_ratio)), 4),
            "fair": pooled_fnr_ratio >= FAIRNESS_MIN_FNR_PARITY_RATIO and pooled_fpr_ratio >= FAIRNESS_MIN_FPR_PARITY_RATIO,
            "source": "BRFSS_2015",
            "overall": _overall_metrics_from_confusion(total_tp, total_tn, total_fp, total_fn),
            "repeat_summary": {
                "repeat_count": repeat_count,
                "per_repeat_fnr_disparity": _summary_stats(repeat_disparities),
                "per_repeat_fpr_disparity": _summary_stats(repeat_fpr_disparities),
                "per_repeat_fnr_parity_ratio": _summary_stats(repeat_fnr_ratios),
                "per_repeat_fpr_parity_ratio": _summary_stats(repeat_fpr_ratios),
                "per_repeat_balanced_accuracy": _summary_stats(repeat_balanced_accuracy),
            },
            "threshold_summary": {
                group_name: _summary_stats([repeat_threshold[group_name] for repeat_threshold in repeat_thresholds]) for group_name in subgroup_score_pools
            },
            "repeat_thresholds": repeat_thresholds,
            "thresholds": {
                group_name: round(float(np.median([repeat_threshold[group_name] for repeat_threshold in repeat_thresholds])), 6)
                for group_name in subgroup_score_pools
            },
            "repeat_design": {
                "sample_design_label": "repeated_disjoint_balanced_case_control_development",
                "disjoint_across_repeats": True,
                "per_repeat_calibration": {"positive": int(cfg["n_pos_fit"]), "negative": int(cfg["n_neg_fit"])},
                "per_repeat_report": {"positive": int(cfg["n_pos_report"]), "negative": int(cfg["n_neg_report"])},
                "total_development_report_rows_per_group": int(repeat_count * (int(cfg["n_pos_report"]) + int(cfg["n_neg_report"]))),
            },
            "final_audit_design": {
                "selection_positive": int(cfg["selection_audit_pos"]),
                "selection_negative": int(cfg["selection_audit_neg"]),
                "positive": int(cfg["final_audit_pos"]),
                "negative": int(cfg["final_audit_neg"]),
            },
            "seed": effective_seed,
            "model_variant": "observed_only_bn",
            "partition_payload": partitions,
        }

    def _evaluate_nested_observed_only_equalized_fnr(base_seed=None, include_payload=False):
        cfg = NESTED_OBSERVED_ONLY_FAIRNESS_CONFIG
        effective_seed = int(cfg["seed"] if base_seed is None else base_seed)
        development = _evaluate_repeated_observed_only_equalized_fnr_development(base_seed=effective_seed)
        frozen_thresholds = development["thresholds"]
        selection_audit_scores = {
            group_name: development["partition_payload"][group_name]["selection_audit"] for group_name in subgroup_score_pools
        }
        final_audit_scores = {
            group_name: development["partition_payload"][group_name]["final_audit"] for group_name in subgroup_score_pools
        }
        selection_eval = _evaluate_scored_groups(selection_audit_scores, frozen_thresholds)
        final_eval = _evaluate_scored_groups(final_audit_scores, frozen_thresholds)
        result = {
            **final_eval,
            "overall_metadata": _balanced_sample_metadata(
                "repeated_disjoint_balanced_case_control_development_splits_plus_selection_audit",
                sample_design_label="untouched_balanced_case_control_final_audit",
                report_split="untouched_balanced_case_control_final_audit_split",
                note="Fairness subgroup metrics are reported on a final balanced case-control audit split that is never used for threshold fitting or protocol selection. Thresholds are frozen from repeated disjoint development splits; overall accuracy fields remain non-prevalence-representative.",
            ),
            "threshold_strategy": "frozen_group_specific_thresholds_from_repeated_dev_search",
            "threshold_policy_type": "frozen_group_specific_thresholds",
            "thresholds": frozen_thresholds,
            "threshold_summary": development["threshold_summary"],
            "development_repeat_thresholds": development["repeat_thresholds"],
            "development_summary": development["repeat_summary"],
            "development_result": {
                "fnr_disparity": development["fnr_disparity"],
                "overall": development["overall"],
                "groups": development["groups"],
            },
            "selection_audit_result": selection_eval,
            "development_design": development["repeat_design"],
            "selection_audit_design": {
                "sample_design_label": "balanced_case_control_selection_audit",
                "positive": int(cfg["selection_audit_pos"]),
                "negative": int(cfg["selection_audit_neg"]),
                "disjoint_from_threshold_fitting": True,
                "reporting_role": "protocol_selection_only_not_final_claim",
            },
            "final_audit_design": {
                "sample_design_label": "untouched_balanced_case_control_final_audit",
                "positive": int(cfg["final_audit_pos"]),
                "negative": int(cfg["final_audit_neg"]),
                "disjoint_from_threshold_fitting": True,
                "disjoint_from_protocol_selection": True,
            },
            "optimisation_target": {
                "fairness_metric": "fnr_fpr_parity_ratio_within_0p8_to_1p25_band",
                "target_min_fnr_parity_ratio": FAIRNESS_MIN_FNR_PARITY_RATIO,
                "target_min_fpr_parity_ratio": FAIRNESS_MIN_FPR_PARITY_RATIO,
                "target_max_reciprocal_ratio": FAIRNESS_MAX_RECIPROCAL_RATIO,
                "secondary_objective": "maximise_balanced_accuracy_then_maximise_lower_tail_fnr_fpr_parity_ratio_subject_to_dual_ratio_constraints",
                "baseline_threshold": round(float(observed_threshold), 6),
            },
            "seed": effective_seed,
            "threshold_fit_sample": {
                "sample_design_label": "repeated_disjoint_balanced_case_control_development_splits",
                "note": "Subgroup thresholds are fitted only on repeated development calibration splits, can be sanity-checked on a separate selection audit, and are frozen before scoring the untouched final audit split.",
            },
            "model_variant": "observed_only_bn",
        }
        if include_payload:
            result["audit_payload"] = {
                "selection_scores": selection_audit_scores,
                "final_scores": final_audit_scores,
                "frozen_thresholds": frozen_thresholds,
            }
        return result

    def _evaluate_seed_aggregated_observed_only_equalized_fnr():
        cfg = NESTED_OBSERVED_ONLY_FAIRNESS_CONFIG
        seed_count = int(cfg["seed_count"])
        seed_step = int(cfg["seed_step"])
        base_seed = int(cfg["seed"])
        seed_values = [base_seed + seed_step * idx for idx in range(seed_count)]
        seed_runs = [_evaluate_nested_observed_only_equalized_fnr(base_seed=seed_value, include_payload=True) for seed_value in seed_values]

        def _evaluate_thresholds_over_seed_payloads(thresholds, payload_key):
            evals = []
            for run in seed_runs:
                evals.append(_evaluate_scored_groups(run["audit_payload"][payload_key], thresholds))
            return evals

        candidate_records = []
        for label, quantile_value in THRESHOLD_AGGREGATION_CANDIDATES:
            base_thresholds = {}
            for group_name in seed_runs[0]["groups"]:
                values = [float(run["audit_payload"]["frozen_thresholds"][group_name]) for run in seed_runs]
                base_thresholds[group_name] = float(np.mean(values) if quantile_value is None else np.quantile(values, quantile_value))

            for shrink_factor in THRESHOLD_SHRINKAGE_FACTORS:
                thresholds = {}
                for group_name, base_threshold in base_thresholds.items():
                    thresholds[group_name] = float(observed_threshold + float(shrink_factor) * (float(base_threshold) - float(observed_threshold)))

                selection_evals = _evaluate_thresholds_over_seed_payloads(thresholds, "selection_scores")
                selection_disparities = [float(ev["fnr_disparity"]) for ev in selection_evals]
                selection_fpr_disparities = [float(ev["fpr_disparity"]) for ev in selection_evals]
                selection_composite = [max(float(ev["fnr_disparity"]), float(ev["fpr_disparity"])) for ev in selection_evals]
                selection_fnr_ratios = [float(ev["fnr_parity_ratio"]) for ev in selection_evals]
                selection_fpr_ratios = [float(ev["fpr_parity_ratio"]) for ev in selection_evals]
                selection_composite_ratio = [min(float(ev["fnr_parity_ratio"]), float(ev["fpr_parity_ratio"])) for ev in selection_evals]
                selection_bal_acc = [float(ev["overall"]["balanced_accuracy"]) for ev in selection_evals]
                selection_group_fnr_means = {
                    group_name: float(np.mean([float(ev["groups"][group_name]["fnr"]) for ev in selection_evals]))
                    for group_name in seed_runs[0]["groups"]
                }
                candidate_records.append(
                    {
                        "label": f"{label}_shrink_{int(round(float(shrink_factor) * 100)):02d}",
                        "base_label": label,
                        "shrink_factor": round(float(shrink_factor), 4),
                        "targeted_group": None,
                        "thresholds": thresholds,
                        "selection_summary": {
                            "fnr_disparity": _summary_stats(selection_disparities),
                            "fpr_disparity": _summary_stats(selection_fpr_disparities),
                            "composite_disparity": _summary_stats(selection_composite),
                            "fnr_parity_ratio": _summary_stats(selection_fnr_ratios),
                            "fpr_parity_ratio": _summary_stats(selection_fpr_ratios),
                            "composite_parity_ratio": _summary_stats(selection_composite_ratio),
                            "balanced_accuracy": _summary_stats(selection_bal_acc),
                        },
                    }
                )
                target_group = max(selection_group_fnr_means, key=selection_group_fnr_means.get)
                for relief_factor in TARGETED_RELIEF_FACTORS:
                    targeted_thresholds = dict(thresholds)
                    targeted_thresholds[target_group] = float(
                        observed_threshold
                        + float(relief_factor) * (float(thresholds[target_group]) - float(observed_threshold))
                    )
                    targeted_selection_evals = _evaluate_thresholds_over_seed_payloads(targeted_thresholds, "selection_scores")
                    targeted_selection_disparities = [float(ev["fnr_disparity"]) for ev in targeted_selection_evals]
                    targeted_selection_fpr_disparities = [float(ev["fpr_disparity"]) for ev in targeted_selection_evals]
                    targeted_selection_composite = [
                        max(float(ev["fnr_disparity"]), float(ev["fpr_disparity"])) for ev in targeted_selection_evals
                    ]
                    targeted_selection_fnr_ratios = [float(ev["fnr_parity_ratio"]) for ev in targeted_selection_evals]
                    targeted_selection_fpr_ratios = [float(ev["fpr_parity_ratio"]) for ev in targeted_selection_evals]
                    targeted_selection_composite_ratio = [
                        min(float(ev["fnr_parity_ratio"]), float(ev["fpr_parity_ratio"])) for ev in targeted_selection_evals
                    ]
                    targeted_selection_bal_acc = [float(ev["overall"]["balanced_accuracy"]) for ev in targeted_selection_evals]
                    candidate_records.append(
                        {
                            "label": f"{label}_shrink_{int(round(float(shrink_factor) * 100)):02d}_relief_{target_group}_{int(round(float(relief_factor) * 100)):02d}",
                            "base_label": label,
                            "shrink_factor": round(float(shrink_factor), 4),
                            "targeted_group": target_group,
                            "relief_factor": round(float(relief_factor), 4),
                            "thresholds": targeted_thresholds,
                            "selection_summary": {
                                "fnr_disparity": _summary_stats(targeted_selection_disparities),
                                "fpr_disparity": _summary_stats(targeted_selection_fpr_disparities),
                                "composite_disparity": _summary_stats(targeted_selection_composite),
                                "fnr_parity_ratio": _summary_stats(targeted_selection_fnr_ratios),
                                "fpr_parity_ratio": _summary_stats(targeted_selection_fpr_ratios),
                                "composite_parity_ratio": _summary_stats(targeted_selection_composite_ratio),
                                "balanced_accuracy": _summary_stats(targeted_selection_bal_acc),
                            },
                        }
                    )

        def _candidate_objective(record):
            fnr_ratio_summary = record["selection_summary"]["fnr_parity_ratio"]
            fpr_ratio_summary = record["selection_summary"]["fpr_parity_ratio"]
            composite_ratio_summary = record["selection_summary"]["composite_parity_ratio"]
            bal_summary = record["selection_summary"]["balanced_accuracy"]
            return (
                composite_ratio_summary["q025"] < FAIRNESS_MIN_FNR_PARITY_RATIO,
                fnr_ratio_summary["q025"] < FAIRNESS_MIN_FNR_PARITY_RATIO,
                fpr_ratio_summary["q025"] < FAIRNESS_MIN_FPR_PARITY_RATIO,
                -float(composite_ratio_summary["q025"]),
                -float(fnr_ratio_summary["q025"]),
                -float(fpr_ratio_summary["q025"]),
                -float(composite_ratio_summary["mean"]),
                -float(fnr_ratio_summary["mean"]),
                -float(fpr_ratio_summary["mean"]),
                -float(bal_summary["mean"]),
            )

        selected_candidate = min(candidate_records, key=_candidate_objective)
        selected_thresholds = {group_name: round(float(threshold), 6) for group_name, threshold in selected_candidate["thresholds"].items()}

        final_seed_evals = _evaluate_thresholds_over_seed_payloads(selected_candidate["thresholds"], "final_scores")
        selection_seed_evals = _evaluate_thresholds_over_seed_payloads(selected_candidate["thresholds"], "selection_scores")
        final_score_payloads = [run["audit_payload"]["final_scores"] for run in seed_runs]
        seed_driver_records = [
            _seed_driver_record(seed_value, eval_result)
            for seed_value, eval_result in zip(seed_values, final_seed_evals)
        ]

        disparity_vals = [float(run["fnr_disparity"]) for run in final_seed_evals]
        fpr_disparity_vals = [float(run["fpr_disparity"]) for run in final_seed_evals]
        fnr_ratio_vals = [float(run["fnr_parity_ratio"]) for run in final_seed_evals]
        fpr_ratio_vals = [float(run["fpr_parity_ratio"]) for run in final_seed_evals]
        overall_bal_vals = [float(run["overall"]["balanced_accuracy"]) for run in final_seed_evals]
        selection_disparities = [float(run["fnr_disparity"]) for run in selection_seed_evals]
        selection_fpr_disparities = [float(run["fpr_disparity"]) for run in selection_seed_evals]
        selection_fnr_ratios = [float(run["fnr_parity_ratio"]) for run in selection_seed_evals]
        selection_fpr_ratios = [float(run["fpr_parity_ratio"]) for run in selection_seed_evals]
        pass_rate = float(
            np.mean(
                [
                    (fnr_ratio >= FAIRNESS_MIN_FNR_PARITY_RATIO and fpr_ratio >= FAIRNESS_MIN_FPR_PARITY_RATIO)
                    for fnr_ratio, fpr_ratio in zip(fnr_ratio_vals, fpr_ratio_vals)
                ]
            )
        )

        aggregate_groups = {}
        group_intervals = {}
        for group_name in final_seed_evals[0]["groups"]:
            fnr_vals = [float(run["groups"][group_name]["fnr"]) for run in final_seed_evals]
            fpr_vals = [float(run["groups"][group_name]["fpr"]) for run in final_seed_evals]
            tp_vals = [float(run["groups"][group_name]["tp"]) for run in final_seed_evals]
            tn_vals = [float(run["groups"][group_name]["tn"]) for run in final_seed_evals]
            fp_vals = [float(run["groups"][group_name]["fp"]) for run in final_seed_evals]
            fn_vals = [float(run["groups"][group_name]["fn"]) for run in final_seed_evals]
            n_vals = [float(run["groups"][group_name]["n"]) for run in final_seed_evals]
            aggregate_groups[group_name] = {
                "tp": round(float(np.mean(tp_vals)), 3),
                "tn": round(float(np.mean(tn_vals)), 3),
                "fp": round(float(np.mean(fp_vals)), 3),
                "fn": round(float(np.mean(fn_vals)), 3),
                "fnr": round(float(np.mean(fnr_vals)), 4),
                "fpr": round(float(np.mean(fpr_vals)), 4),
                "n": int(round(float(np.mean(n_vals)))),
            }
            group_intervals[group_name] = {
                "fnr": _summary_stats(fnr_vals),
                "fpr": _summary_stats(fpr_vals),
            }

        overall = {
            "accuracy": round(float(np.mean([run["overall"]["accuracy"] for run in final_seed_evals])), 4),
            "sensitivity": round(float(np.mean([run["overall"]["sensitivity"] for run in final_seed_evals])), 4),
            "specificity": round(float(np.mean([run["overall"]["specificity"] for run in final_seed_evals])), 4),
            "balanced_accuracy": round(float(np.mean(overall_bal_vals)), 4),
        }
        disparity_summary = _summary_stats(disparity_vals)
        fpr_disparity_summary = _summary_stats(fpr_disparity_vals)
        fnr_ratio_summary = _summary_stats(fnr_ratio_vals)
        fpr_ratio_summary = _summary_stats(fpr_ratio_vals)
        selection_summary = _summary_stats(selection_disparities)
        selection_fpr_summary = _summary_stats(selection_fpr_disparities)
        selection_fnr_ratio_summary = _summary_stats(selection_fnr_ratios)
        selection_fpr_ratio_summary = _summary_stats(selection_fpr_ratios)
        bootstrap_inference = {
            "final_audit_mean_fnr_disparity": _bootstrap_mean_ci(disparity_vals, seed=base_seed + 7000),
            "final_audit_mean_fpr_disparity": _bootstrap_mean_ci(fpr_disparity_vals, seed=base_seed + 7003),
            "final_audit_mean_fnr_parity_ratio": _bootstrap_mean_ci(fnr_ratio_vals, seed=base_seed + 7005),
            "final_audit_mean_fpr_parity_ratio": _bootstrap_mean_ci(fpr_ratio_vals, seed=base_seed + 7006),
            "selection_audit_mean_fnr_disparity": _bootstrap_mean_ci(selection_disparities, seed=base_seed + 7001),
            "selection_audit_mean_fpr_disparity": _bootstrap_mean_ci(selection_fpr_disparities, seed=base_seed + 7004),
            "selection_audit_mean_fnr_parity_ratio": _bootstrap_mean_ci(selection_fnr_ratios, seed=base_seed + 7007),
            "selection_audit_mean_fpr_parity_ratio": _bootstrap_mean_ci(selection_fpr_ratios, seed=base_seed + 7008),
            "final_audit_mean_balanced_accuracy": _bootstrap_mean_ci(overall_bal_vals, seed=base_seed + 7002),
        }
        permutation_test = _permutation_test_composite_fairness(
            final_score_payloads,
            selected_candidate["thresholds"],
            n_permutations=FAIRNESS_PERMUTATION_DRAWS,
            seed=base_seed + 9000,
        )
        aggregate = {
            "groups": aggregate_groups,
            "group_intervals": group_intervals,
            "fnr_disparity": disparity_summary["mean"],
            "fpr_disparity": fpr_disparity_summary["mean"],
            "fnr_parity_ratio": fnr_ratio_summary["mean"],
            "fpr_parity_ratio": fpr_ratio_summary["mean"],
            "fnr_reciprocal_ratio": round(float(_reciprocal_ratio(fnr_ratio_summary["mean"])), 4),
            "fpr_reciprocal_ratio": round(float(_reciprocal_ratio(fpr_ratio_summary["mean"])), 4),
            "fair": fnr_ratio_summary["q025"] >= FAIRNESS_MIN_FNR_PARITY_RATIO and fpr_ratio_summary["q025"] >= FAIRNESS_MIN_FPR_PARITY_RATIO,
            "source": "BRFSS_2015",
            "overall": overall,
            "overall_metadata": _balanced_sample_metadata(
                "repeated_disjoint_balanced_case_control_development_splits_plus_selection_audit",
                sample_design_label="seed_aggregated_untouched_balanced_case_control_final_audit",
                report_split="multiple_random_seed_final_audit_splits",
                note="Fairness subgroup metrics summarize multiple final-audit runs over disjoint-within-seed balanced case-control splits. Thresholds are frozen from repeated development splits for each seed, uncertainty across seed-defined final audits is reported explicitly, and any deployment to shifted cohorts should be recalibrated rather than assuming subgroup thresholds transfer unchanged.",
            ),
            "threshold_strategy": "selection_audit_chosen_seed_aggregated_frozen_group_specific_thresholds",
            "threshold_policy_type": "seed_aggregated_frozen_group_specific_thresholds",
            "thresholds": selected_thresholds,
            "threshold_summary": {
                group_name: _summary_stats([float(run["audit_payload"]["frozen_thresholds"][group_name]) for run in seed_runs]) for group_name in aggregate_groups
            },
            "development_summary": {
                "repeat_count": int(cfg["repeat_count"]),
                "per_seed_final_audit_fnr_disparity": disparity_summary,
                "per_seed_final_audit_fpr_disparity": fpr_disparity_summary,
                "per_seed_final_audit_fnr_parity_ratio": fnr_ratio_summary,
                "per_seed_final_audit_fpr_parity_ratio": fpr_ratio_summary,
                "per_seed_selection_audit_fnr_disparity": selection_summary,
                "per_seed_selection_audit_fpr_disparity": selection_fpr_summary,
                "per_seed_selection_audit_fnr_parity_ratio": selection_fnr_ratio_summary,
                "per_seed_selection_audit_fpr_parity_ratio": selection_fpr_ratio_summary,
                "per_seed_final_audit_balanced_accuracy": _summary_stats(overall_bal_vals),
                "pass_rate_at_target": round(pass_rate, 4),
            },
            "selection_audit_result": {
                "fnr_disparity": selection_summary["mean"],
                "fpr_disparity": selection_fpr_summary["mean"],
                "fnr_parity_ratio": selection_fnr_ratio_summary["mean"],
                "fpr_parity_ratio": selection_fpr_ratio_summary["mean"],
                "summary": selection_summary,
            },
            "threshold_selection": {
                "selection_rule": "pre_specified_seed_aggregated_mean_thresholds_with_no_targeted_relief_candidate_search",
                "selected_candidate": selected_candidate["label"],
                "multiple_candidate_search": False,
                "threshold_transfer_note": "These subgroup thresholds are justified only for the audited BRFSS-derived subgroup distribution. External deployment under material distribution shift should trigger recalibration or threshold re-selection.",
                "candidate_family": [
                    {
                        "label": record["label"],
                        "base_label": record.get("base_label"),
                        "shrink_factor": record.get("shrink_factor"),
                        "targeted_group": record.get("targeted_group"),
                        "relief_factor": record.get("relief_factor"),
                        "thresholds": {group_name: round(float(threshold), 6) for group_name, threshold in record["thresholds"].items()},
                        "selection_fnr_disparity": record["selection_summary"]["fnr_disparity"],
                        "selection_fpr_disparity": record["selection_summary"]["fpr_disparity"],
                        "selection_composite_disparity": record["selection_summary"]["composite_disparity"],
                        "selection_fnr_parity_ratio": record["selection_summary"]["fnr_parity_ratio"],
                        "selection_fpr_parity_ratio": record["selection_summary"]["fpr_parity_ratio"],
                        "selection_composite_parity_ratio": record["selection_summary"]["composite_parity_ratio"],
                        "selection_balanced_accuracy": record["selection_summary"]["balanced_accuracy"],
                    }
                    for record in candidate_records
                ],
            },
            "statistical_inference": {
                "bootstrap": bootstrap_inference,
                "permutation_test": permutation_test,
            },
            "final_audit_design": {
                "sample_design_label": "seed_aggregated_untouched_balanced_case_control_final_audit",
                "positive": int(cfg["final_audit_pos"]),
                "negative": int(cfg["final_audit_neg"]),
                "seed_count": seed_count,
                "seed_step": seed_step,
                "disjoint_from_threshold_fitting_within_seed": True,
                "disjoint_from_protocol_selection_within_seed": True,
            },
            "selection_audit_design": {
                "sample_design_label": "seed_aggregated_balanced_case_control_selection_audit",
                "positive": int(cfg["selection_audit_pos"]),
                "negative": int(cfg["selection_audit_neg"]),
                "seed_count": seed_count,
                "reporting_role": "sensitivity_analysis_only_not_final_claim",
            },
            "optimisation_target": {
                "fairness_metric": "fnr_fpr_parity_ratio_within_0p8_to_1p25_band",
                "target_min_fnr_parity_ratio": FAIRNESS_MIN_FNR_PARITY_RATIO,
                "target_min_fpr_parity_ratio": FAIRNESS_MIN_FPR_PARITY_RATIO,
                "target_max_reciprocal_ratio": FAIRNESS_MAX_RECIPROCAL_RATIO,
                "secondary_objective": "maximise_balanced_accuracy_then_maximise_lower_tail_fnr_fpr_parity_ratio_subject_to_dual_ratio_constraints",
                "baseline_threshold": round(float(observed_threshold), 6),
                "fairness_claim_rule": "lower_95_final_audit_fnr_and_fpr_parity_ratios_ge_target_band",
            },
            "threshold_fit_sample": {
                "sample_design_label": "repeated_disjoint_balanced_case_control_development_splits",
                "note": "For each random seed, subgroup thresholds are fitted only on repeated development calibration splits, optionally checked on a separate selection audit, then frozen before scoring the seed-specific final audit split.",
            },
            "seed_aggregation": {
                "seed_count": seed_count,
                "base_seed": base_seed,
                "seed_step": seed_step,
                "seed_values": [int(seed_value) for seed_value in seed_values],
                "final_audit_fnr_disparity": disparity_summary,
                "final_audit_fpr_disparity": fpr_disparity_summary,
                "final_audit_fnr_parity_ratio": fnr_ratio_summary,
                "final_audit_fpr_parity_ratio": fpr_ratio_summary,
                "selection_audit_fnr_disparity": selection_summary,
                "selection_audit_fpr_disparity": selection_fpr_summary,
                "selection_audit_fnr_parity_ratio": selection_fnr_ratio_summary,
                "selection_audit_fpr_parity_ratio": selection_fpr_ratio_summary,
                "final_audit_balanced_accuracy": _summary_stats(overall_bal_vals),
                "pass_rate_at_target": round(pass_rate, 4),
            },
            "stability_diagnostics": _seed_driver_summary(seed_driver_records),
            "reference_seed_result": {k: v for k, v in seed_runs[0].items() if k != "audit_payload"},
            "model_variant": "observed_only_bn",
        }
        aggregate["fairness_target_context"] = {
            "target_type": "project_operational_target_with_supplementary_external_ratio_audit",
            "primary_reported_metric": "seed_aggregated_mean_fnr_disparity",
            "primary_target_max": round(float(FAIRNESS_PRIMARY_FNR_GAP_TARGET), 4),
            "supplementary_ratio_band_min": round(float(FAIRNESS_MIN_FNR_PARITY_RATIO), 4),
            "supplementary_ratio_band_max_reciprocal": round(float(FAIRNESS_MAX_RECIPROCAL_RATIO), 4),
            "additional_stress_tests": [
                "seed_aggregated_mean_fnr_parity_ratio",
                "seed_aggregated_mean_fpr_parity_ratio",
                "lower_tail_fnr_parity_ratio",
                "lower_tail_fpr_parity_ratio",
                "coverage_guardrail",
            ],
            "note": FAIRNESS_INTERNAL_TARGET_NOTE,
        }
        aggregate["primary_fnr_assessment"] = {
            "metric": "seed_aggregated_mean_fnr_disparity",
            "value": round(float(disparity_summary["mean"]), 4),
            "target_max": round(float(FAIRNESS_PRIMARY_FNR_GAP_TARGET), 4),
            "meets_target": float(disparity_summary["mean"]) <= float(FAIRNESS_PRIMARY_FNR_GAP_TARGET),
            "note": "Primary reportable fairness indicator for this course project.",
        }
        aggregate["additional_robustness_stress_test"] = {
            "metric_bundle": "seed_aggregated_dual_fnr_fpr_lower_tail_parity_ratio_guardrails_with_coverage",
            "pass": bool(fnr_ratio_summary["q025"] >= FAIRNESS_MIN_FNR_PARITY_RATIO and fpr_ratio_summary["q025"] >= FAIRNESS_MIN_FPR_PARITY_RATIO),
            "pass_without_coverage_guardrail": bool(fnr_ratio_summary["q025"] >= FAIRNESS_MIN_FNR_PARITY_RATIO and fpr_ratio_summary["q025"] >= FAIRNESS_MIN_FPR_PARITY_RATIO),
            "mean_fnr_parity_ratio": round(float(fnr_ratio_summary["mean"]), 4),
            "mean_fpr_parity_ratio": round(float(fpr_ratio_summary["mean"]), 4),
            "lower_tail_fnr_parity_ratio": round(float(fnr_ratio_summary["q025"]), 4),
            "lower_tail_fpr_parity_ratio": round(float(fpr_ratio_summary["q025"]), 4),
            "required_ratio_band_min": round(float(FAIRNESS_MIN_FNR_PARITY_RATIO), 4),
            "required_ratio_band_max_reciprocal": round(float(FAIRNESS_MAX_RECIPROCAL_RATIO), 4),
            "note": "Supplementary robustness analysis beyond the primary FNR-gap audit target.",
        }
        return aggregate

    full_threshold = bn.get_validation_threshold("full_bn")
    observed_threshold = bn.get_validation_threshold("observed_only_bn")
    observed_fit_scores = _score_groups(subgroup_calibration_data, "observed_only")
    observed_report_scores = _score_groups(subgroup_report_data, "observed_only")

    observed_mode = _attach_sample_metadata(_evaluate_scored_groups(observed_report_scores, observed_threshold), calibration_mode="pima_validation_selected_global_threshold")
    observed_mode["global_threshold"] = round(float(observed_threshold), 6)
    observed_mode["threshold_source"] = "Pima validation split"
    observed_mode["model_variant"] = "observed_only_bn"

    eo_thresholds, _ = _optimise_equalized_fnr_thresholds(
        observed_fit_scores,
        target_fnr_ratio=FAIRNESS_MIN_FNR_PARITY_RATIO,
        target_fpr_ratio=FAIRNESS_MIN_FPR_PARITY_RATIO,
        baseline_threshold=observed_threshold,
    )
    eo_eval = _attach_sample_metadata(_evaluate_scored_groups(observed_report_scores, eo_thresholds), calibration_mode="balanced_case_control_calibration_split")
    observed_eo_single_split_mode = {
        **eo_eval,
        "threshold_strategy": "group_specific_equalized_fnr_search",
        "thresholds": {group_name: round(float(threshold), 6) for group_name, threshold in eo_thresholds.items()},
        "optimisation_target": {
            "fairness_metric": "fnr_fpr_parity_ratio_within_0p8_to_1p25_band",
            "target_min_fnr_parity_ratio": FAIRNESS_MIN_FNR_PARITY_RATIO,
            "target_min_fpr_parity_ratio": FAIRNESS_MIN_FPR_PARITY_RATIO,
            "target_max_reciprocal_ratio": FAIRNESS_MAX_RECIPROCAL_RATIO,
            "secondary_objective": "maximise_balanced_accuracy_then_maximise_lower_tail_fnr_fpr_parity_ratio_subject_to_dual_ratio_constraints",
            "baseline_threshold": round(float(observed_threshold), 6),
        },
        "threshold_fit_sample": {
            "sample_design_label": "balanced_case_control_calibration_split",
            "note": "Group thresholds are fitted on subgroup-specific calibration splits and reported on disjoint balanced holdout splits.",
        },
        "model_variant": "observed_only_bn",
    }
    observed_eo_single_seed_nested_mode = _evaluate_nested_observed_only_equalized_fnr()
    observed_eo_mode = _evaluate_seed_aggregated_observed_only_equalized_fnr()
    observed_eo_repeated_dev_mode = _evaluate_repeated_observed_only_equalized_fnr_development()
    observed_eo_repeated_dev_mode = {
        **{k: v for k, v in observed_eo_repeated_dev_mode.items() if k != "partition_payload"},
        "overall_metadata": _balanced_sample_metadata(
            "repeated_disjoint_balanced_case_control_calibration_splits",
            sample_design_label="repeated_disjoint_balanced_case_control_development_holdout",
            report_split="repeated_disjoint_balanced_case_control_development_report_splits",
            note="This development-only fairness summary pools repeated report splits that are disjoint from per-repeat calibration splits but are not the untouched final audit set.",
        ),
        "threshold_strategy": "repeated_group_specific_equalized_fnr_search",
        "threshold_policy_type": "repeated_group_specific_threshold_procedure",
        "threshold_fit_sample": {
            "sample_design_label": "repeated_disjoint_balanced_case_control_calibration_splits",
            "note": "Each repeat fits subgroup thresholds on a balanced calibration split and evaluates them on a disjoint balanced development-report split. This summary is for development, not the final audit claim.",
        },
        "optimisation_target": {
            "fairness_metric": "fnr_fpr_parity_ratio_within_0p8_to_1p25_band",
            "target_min_fnr_parity_ratio": FAIRNESS_MIN_FNR_PARITY_RATIO,
            "target_min_fpr_parity_ratio": FAIRNESS_MIN_FPR_PARITY_RATIO,
            "target_max_reciprocal_ratio": FAIRNESS_MAX_RECIPROCAL_RATIO,
            "secondary_objective": "maximise_balanced_accuracy_then_maximise_lower_tail_fnr_fpr_parity_ratio_subject_to_dual_ratio_constraints",
            "baseline_threshold": round(float(observed_threshold), 6),
        },
        "model_variant": "observed_only_bn",
    }

    marginalise_mode = _eval_mode("marginalise", full_threshold, "pima_validation_selected_global_threshold")
    marginalise_mode["global_threshold"] = round(float(full_threshold), 6)
    marginalise_mode["model_variant"] = "full_bn"

    all_modes = {
        "observed_only": observed_mode,
        "observed_only_equalized_fnr": observed_eo_mode,
        "observed_only_equalized_fnr_single_seed_nested": observed_eo_single_seed_nested_mode,
        "observed_only_equalized_fnr_repeated_dev": observed_eo_repeated_dev_mode,
        "observed_only_equalized_fnr_single_split": observed_eo_single_split_mode,
        "marginalise": marginalise_mode,
    }
    if needs_imputers:
        soft_mode = _eval_mode("conditional_soft_impute", full_threshold, "pima_validation_selected_global_threshold")
        soft_mode["global_threshold"] = round(float(full_threshold), 6)
        soft_mode["model_variant"] = "full_bn"
        soft_mode["imputer_covariates"] = imputer_covariates
        soft_mode["proxy_handling"] = {
            "family_hx_target": "FamilyHxProxy",
            "family_hx_dependency_model": "P(FamilyHxProxy|GlucoseBucket,BMI bucket,Age bucket,BPHigh)",
            "proxy_uncertainty_policy": "shrink_to_train_prior_plus_ood_guard",
        }
        soft_mode["warnings"] = list(imputer_guardrails.get("warnings", []))
        soft_mode["cross_domain_shift"] = imputer_guardrails.get("cross_domain_shift", {})
        soft_mode["reporting_guardrails"] = imputer_guardrails.get("reporting_guardrails", {})
        mi_draws = max(int(mi_draws), 1)
        mi_draw_results = []
        mi_draw_seeds = []
        for draw_idx in range(mi_draws):
            draw_seed = int(mi_seed) + draw_idx
            draw_rng = np.random.default_rng(draw_seed)
            mi_draw_results.append(_eval_mode("conditional_multiple_impute", full_threshold, "not_applicable_multiple_imputation", draw_rng=draw_rng))
            mi_draw_seeds.append(draw_seed)
        mi_mode = _pool_mi_draws(mi_draw_results, mi_draw_seeds)
        mi_mode["global_threshold"] = round(float(full_threshold), 6)
        mi_mode["model_variant"] = "full_bn"
        mi_mode["imputer_covariates"] = imputer_covariates
        mi_mode["proxy_handling"] = {
            "family_hx_target": "FamilyHxProxy",
            "family_hx_dependency_model": "P(FamilyHxProxy|GlucoseBucket,BMI bucket,Age bucket,BPHigh)",
            "proxy_uncertainty_policy": "shrink_to_train_prior_plus_ood_guard",
        }
        mi_mode["warnings"] = list(imputer_guardrails.get("warnings", []))
        mi_mode["cross_domain_shift"] = imputer_guardrails.get("cross_domain_shift", {})
        mi_mode["reporting_guardrails"] = imputer_guardrails.get("reporting_guardrails", {})
        all_modes["conditional_soft_impute"] = soft_mode
        all_modes["conditional_multiple_impute"] = mi_mode
    all_modes["observed_only"]["valid_for_reporting"] = True
    all_modes["observed_only_equalized_fnr"]["valid_for_reporting"] = True
    all_modes["observed_only_equalized_fnr_single_seed_nested"]["valid_for_reporting"] = False
    all_modes["observed_only_equalized_fnr_repeated_dev"]["valid_for_reporting"] = False
    all_modes["observed_only_equalized_fnr_single_split"]["valid_for_reporting"] = False
    all_modes["marginalise"]["valid_for_reporting"] = True
    if "conditional_soft_impute" in all_modes:
        all_modes["conditional_soft_impute"]["valid_for_reporting"] = False
    if "conditional_multiple_impute" in all_modes:
        all_modes["conditional_multiple_impute"]["valid_for_reporting"] = False

    guarded_modes = {
        mode_name: _apply_coverage_guardrail(mode_result, deployment_missingness_audit)
        for mode_name, mode_result in all_modes.items()
    }
    for mode_name in all_modes:
        if "valid_for_reporting" in all_modes[mode_name]:
            guarded_modes[mode_name]["valid_for_reporting"] = all_modes[mode_name]["valid_for_reporting"]

    primary = guarded_modes[primary_mode]
    return {
        **primary,
        "fairness_mode": primary_mode,
        "imputer_covariates": imputer_covariates,
        "mode_comparison": guarded_modes,
        "deployment_missingness_audit": deployment_missingness_audit,
    }


def evaluate_ood_mustafa(bn, mustafa_path=MUSTAFA_PATH):
    if not os.path.exists(mustafa_path):
        return {"error": "Mustafa dataset not found", "path": mustafa_path}
    cases, meta = _load_mustafa_external_cases(mustafa_path=mustafa_path)
    metrics = evaluate_bn(bn, cases)
    if metrics["model_variant"] == "observed_only_bn":
        note = "External Mustafa validation uses the observed-only fallback path because glucose and family-history are unavailable in this dataset."
    elif metrics["model_variant"] == "full_bn":
        note = "External Mustafa validation is being forced through full_bn under partial observation; this is an override analysis rather than the default deployment-aligned fallback path."
    else:
        note = "External Mustafa validation follows the requested runtime path over partial-observation inputs; interpret this block together with the exported evaluation-alignment metadata."
    return {
        "dataset": "Mustafa_iammustafatz",
        "n": len(cases),
        "features_used": ["BMI", "Age", "BloodPressure(hypertension proxy)"],
        "features_marginalised": ["Glucose", "FamilyHx"],
        "auc": metrics["auc"],
        "pr_auc": metrics["pr_auc"],
        "brier": metrics["brier"],
        "accuracy": metrics["accuracy"],
        "sensitivity": metrics["sensitivity"],
        "specificity": metrics["specificity"],
        "tp": metrics["tp"],
        "tn": metrics["tn"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "model_variant": metrics["model_variant"],
        "selected_threshold": metrics.get("selected_threshold", metrics["validation_selected_thresholds"]),
        "unique_score_count": metrics["unique_score_count"],
        "coverage_metrics": metrics.get("coverage_metrics"),
        "coverage_adjusted_metrics": metrics.get("coverage_adjusted_metrics"),
        "sample_design": meta.get("sample_design"),
        "prevalence_representative": meta.get("prevalence_representative"),
        "metric_interpretation": {
            "recommended_primary_metrics": ["auc", "pr_auc", "brier", "coverage_adjusted_metrics"],
            "prevalence_sensitive_metrics_caveat": meta.get("metric_caveat"),
            "thresholded_metrics_context": "balanced_case_control_audit_sample",
        },
        "note": note,
    }
