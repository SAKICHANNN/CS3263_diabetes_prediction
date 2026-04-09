import math
import os
from itertools import product

import numpy as np
import pandas as pd

from .imputation import ensure_imputers_ready
from .paths import BRFSS_PATH, MUSTAFA_PATH, PIMA_PATH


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
    if not os.path.exists(PIMA_PATH):
        return _fallback_demo_cases(), {"dataset": "fallback_demo", "evaluation_role": "fallback_demo", "independent": False}
    df = pd.read_csv(PIMA_PATH)
    df = df[(df.Glucose > 0) & (df.BMI > 0) & (df.BloodPressure > 0)].copy()
    rng_seed = 2025
    pos_pool = df[df.Outcome == 1].sample(frac=1.0, random_state=rng_seed).reset_index(drop=True)
    neg_pool = df[df.Outcome == 0].sample(frac=1.0, random_state=rng_seed + 1).reset_index(drop=True)
    pos_holdout = pos_pool.tail(min(60, len(pos_pool))).reset_index(drop=True)
    neg_holdout = neg_pool.tail(min(60, len(neg_pool))).reset_index(drop=True)
    test = pd.concat([pos_holdout, neg_holdout]).reset_index(drop=True)
    cases = []
    for i, row in test.iterrows():
        name = f"PimaHoldout#{i:03d}_{'D' if row.Outcome == 1 else 'N'}"
        cases.append(
            (
                name,
                float(row.Glucose),
                float(row.BMI),
                float(row.Age),
                float(row.BloodPressure),
                bool(row.DiabetesPedigreeFunction >= 0.5),
                int(row.Outcome),
            )
        )
    return cases, {
        "dataset": "Pima_Indians_Diabetes",
        "evaluation_role": "internal_holdout",
        "independent": False,
        "note": "Internal holdout from the same source used for CPT calibration; useful for sanity checks but not an independent generalisation estimate.",
    }


def _load_mustafa_external_cases(n_pos=60, n_neg=60, seed=99):
    if not os.path.exists(MUSTAFA_PATH):
        return None, None
    df = pd.read_csv(MUSTAFA_PATH)
    df = df[df.gender != "Other"].copy()
    pos = df[df.diabetes == 1].sample(n_pos, random_state=seed)
    neg = df[df.diabetes == 0].sample(n_neg, random_state=seed)
    test = pd.concat([pos, neg]).reset_index(drop=True)
    cases = []
    for i, row in test.iterrows():
        bp_val = 85 if row.hypertension == 1 else 68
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
        "features_used": ["BMI", "Age", "BloodPressure(hypertension proxy)"],
        "features_missing": ["Glucose", "FamilyHx"],
        "note": "Primary evaluation uses the external Mustafa dataset to avoid reporting main performance on the same source used for Pima-based calibration.",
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


def evaluate_bn(bn, cases, threshold=0.40):
    y_true, y_pred, y_prob = [], [], []
    for case in cases:
        _, glucose, bmi, age, bp, family_hx, true_label = case
        ev = bn.discretise(glucose=glucose, bmi=bmi, age=age, bp_diastolic=bp, family_hx=family_hx)
        result = bn.infer(ev)
        prob = result["p_yes"]
        pred = 1 if prob >= threshold else 0
        y_true.append(true_label)
        y_pred.append(pred)
        y_prob.append(prob)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    accuracy = (tp + tn) / len(y_true)
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1)

    auc = _pairwise_auc(y_true, y_prob)

    return {
        "accuracy": round(accuracy, 4),
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "ppv": round(ppv, 4),
        "auc": round(auc, 4),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "per_case": [
            {"name": cases[i][0], "p_yes": round(float(y_prob[i]), 4), "pred": int(y_pred[i]), "true": int(y_true[i])}
            for i in range(len(cases))
        ],
    }


def ablation_study(cases):
    naive_probs = []
    for case in cases:
        _, glucose, bmi, age, bp, family_hx, _ = case
        logit = -3.20
        if glucose is not None:
            b = 0 if glucose < 100 else (1 if glucose < 126 else 2)
            logit += [0, 0.80, 2.00][b]
        if bmi is not None:
            b = 0 if bmi < 25 else (1 if bmi < 30 else 2)
            logit += [0, 0.50, 1.00][b]
        if age is not None:
            b = 0 if age < 40 else (1 if age < 60 else 2)
            logit += [0, 0.55, 1.10][b]
        if bp is not None:
            b = 0 if bp < 80 else (1 if bp < 90 else 2)
            logit += [0, 0.25, 0.45][b]
        if family_hx is not None:
            logit += 0.70 if family_hx else 0
        naive_probs.append(1 / (1 + math.exp(-logit)))

    y_true = [c[6] for c in cases]
    preds = [1 if p >= 0.40 else 0 for p in naive_probs]
    tp = sum(1 for p, t in zip(preds, y_true) if p == 1 and t == 1)
    tn = sum(1 for p, t in zip(preds, y_true) if p == 0 and t == 0)
    fp = sum(1 for p, t in zip(preds, y_true) if p == 1 and t == 0)
    fn = sum(1 for p, t in zip(preds, y_true) if p == 0 and t == 1)
    return {
        "accuracy": round((tp + tn) / len(y_true), 4),
        "sensitivity": round(tp / max(tp + fn, 1), 4),
        "specificity": round(tn / max(tn + fp, 1), 4),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


_AGE_MIDPOINT = {1: 22, 2: 27, 3: 32, 4: 37, 5: 42, 6: 47, 7: 52, 8: 57, 9: 62, 10: 67, 11: 72, 12: 77, 13: 82}


def _sim_glucose_idx(label, rng):
    if label == 1:
        return rng.choice([0, 1, 2], p=[0.04, 0.16, 0.80])
    return rng.choice([0, 1, 2], p=[0.42, 0.36, 0.22])


def _sim_fhx_idx(label, rng):
    return rng.choice([0, 1], p=[0.35, 0.65] if label == 1 else [0.65, 0.35])


def _infer_with_soft_imputation(bn, base_evidence, glucose_probs, fhx_probs):
    p_yes = 0.0
    for g_idx in range(3):
        for fh_idx in range(2):
            w = float(glucose_probs[g_idx]) * float(fhx_probs[fh_idx])
            if w <= 0:
                continue
            ev = {**base_evidence, "Glucose": g_idx, "FamilyHx": fh_idx}
            p_yes += w * bn.infer(ev, compute_drivers=False)["p_yes"]
    return float(p_yes)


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
    disparity = round(max_fnr - min_fnr, 4)
    sensitivity = total_tp / max(total_tp + total_fn, 1)
    specificity = total_tn / max(total_tn + total_fp, 1)
    accuracy = (total_tp + total_tn) / max(total_tp + total_tn + total_fp + total_fn, 1)
    return {
        "groups": mode_results,
        "fnr_disparity": disparity,
        "fair": disparity <= 0.15,
        "source": "BRFSS_2015",
        "overall": {
            "accuracy": round(float(accuracy), 4),
            "sensitivity": round(float(sensitivity), 4),
            "specificity": round(float(specificity), 4),
            "balanced_accuracy": round(float((sensitivity + specificity) / 2.0), 4),
        },
    }


def _balanced_sample_metadata(calibration_mode):
    return {
        "sample_design_label": "balanced_case_control_holdout",
        "population_representative": False,
        "calibration_split": calibration_mode,
        "report_split": "disjoint_balanced_case_control_split",
        "note": "Fairness subgroup metrics are reported on balanced case-control holdout samples for stable FNR/FPR comparison; overall accuracy fields are not prevalence-representative population estimates.",
    }


def _synthetic_sample_metadata():
    return {
        "sample_design_label": "synthetic_profiles",
        "population_representative": False,
        "calibration_split": "not_applicable",
        "report_split": "synthetic_profiles",
        "note": "Fallback fairness metrics are computed on a tiny synthetic profile set for schema continuity only and are not suitable for reporting claims.",
    }


def _candidate_thresholds(rows, baseline_threshold=0.40):
    probs = sorted({round(float(prob), 6) for prob, _ in rows})
    candidates = {round(float(baseline_threshold), 6)}
    for prob in probs:
        candidates.add(prob)
        candidates.add(round(max(0.0, prob - 1e-6), 6))
    return sorted(candidates)


def _optimise_equalized_fnr_thresholds(scored_groups, target_disparity=0.15, baseline_threshold=0.40):
    group_names = list(scored_groups.keys())
    candidate_map = {group_name: _candidate_thresholds(rows, baseline_threshold=baseline_threshold) for group_name, rows in scored_groups.items()}
    best = None
    best_thresholds = None
    best_eval = None

    def _objective(eval_result, thresholds):
        disparity = float(eval_result["fnr_disparity"])
        overall = eval_result["overall"]
        max_fpr = max(group["fpr"] for group in eval_result["groups"].values())
        threshold_shift = sum(abs(float(thresholds[group_name]) - baseline_threshold) for group_name in group_names)
        meets_target = disparity <= target_disparity
        if meets_target:
            return (
                0,
                -float(overall["balanced_accuracy"]),
                max_fpr,
                disparity,
                threshold_shift,
            )
        return (
            1,
            disparity,
            -float(overall["balanced_accuracy"]),
            max_fpr,
            threshold_shift,
        )

    for threshold_tuple in product(*[candidate_map[group_name] for group_name in group_names]):
        thresholds = {group_name: float(threshold_tuple[idx]) for idx, group_name in enumerate(group_names)}
        eval_result = _evaluate_scored_groups(scored_groups, thresholds)
        objective = _objective(eval_result, thresholds)
        if best is None or objective < best:
            best = objective
            best_thresholds = thresholds
            best_eval = eval_result

    return best_thresholds, best_eval


def fairness_analysis(bn, primary_mode="conditional_soft_impute_equalized_fnr", mi_draws=30, mi_seed=4242):
    valid_modes = {
        "leakage_sim",
        "marginalise",
        "conditional_soft_impute",
        "conditional_soft_impute_equalized_fnr",
        "conditional_multiple_impute",
    }
    if primary_mode not in valid_modes:
        raise ValueError(f"Unknown fairness mode: {primary_mode}")

    if not os.path.exists(BRFSS_PATH):
        groups_fb = {
            "Young_Female": [(88, 24.0, 25, 70, False, 0), (100, 27.0, 30, 72, False, 0), (130, 31.0, 28, 78, True, 1), (142, 29.0, 32, 80, False, 1)],
            "Middle_Male": [(95, 26.0, 45, 75, False, 0), (110, 28.5, 50, 78, False, 0), (128, 32.0, 48, 85, True, 1), (148, 35.0, 52, 88, True, 1)],
            "Senior_Mixed": [(98, 25.0, 62, 78, False, 0), (105, 27.5, 65, 82, False, 0), (122, 33.0, 67, 88, True, 1), (140, 36.0, 70, 90, True, 1)],
        }
        results = {}
        for group, profiles in groups_fb.items():
            tp = tn = fp = fn = 0
            for glucose, bmi, age, bp, family_hx, true_label in profiles:
                ev = bn.discretise(glucose=glucose, bmi=bmi, age=age, bp_diastolic=bp, family_hx=family_hx)
                p = bn.infer(ev, compute_drivers=False)["p_yes"]
                pred = 1 if p >= 0.40 else 0
                if pred == 1 and true_label == 1:
                    tp += 1
                elif pred == 0 and true_label == 0:
                    tn += 1
                elif pred == 1 and true_label == 0:
                    fp += 1
                else:
                    fn += 1
            results[group] = {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "fnr": round(fn / max(tp + fn, 1), 4), "fpr": round(fp / max(tn + fp, 1), 4), "n": len(profiles)}
        max_fnr = max(v["fnr"] for v in results.values())
        min_fnr = min(v["fnr"] for v in results.values())
        disparity = round(max_fnr - min_fnr, 4)
        total_tp = sum(v["tp"] for v in results.values())
        total_tn = sum(v["tn"] for v in results.values())
        total_fp = sum(v["fp"] for v in results.values())
        total_fn = sum(v["fn"] for v in results.values())
        sensitivity = total_tp / max(total_tp + total_fn, 1)
        specificity = total_tn / max(total_tn + total_fp, 1)
        accuracy = (total_tp + total_tn) / max(total_tp + total_tn + total_fp + total_fn, 1)
        base = {
            "groups": results,
            "fnr_disparity": disparity,
            "fair": disparity <= 0.15,
            "source": "fallback_synthetic",
            "overall": {
                "accuracy": round(float(accuracy), 4),
                "sensitivity": round(float(sensitivity), 4),
                "specificity": round(float(specificity), 4),
                "balanced_accuracy": round(float((sensitivity + specificity) / 2.0), 4),
            },
            "overall_metadata": _synthetic_sample_metadata(),
        }
        return {**base, "fairness_mode": "fallback_synthetic", "mode_comparison": {"fallback_synthetic": {**base, "valid_for_reporting": True}}}

    brfss = pd.read_csv(BRFSS_PATH)
    brfss = brfss[brfss.Diabetes_012 != 1].copy()
    brfss["label"] = (brfss.Diabetes_012 == 2).astype(int)
    brfss["age_group"] = pd.cut(brfss.Age, bins=[0, 4, 9, 13], labels=["Young", "Middle", "Senior"])
    glucose_imputer, fhx_model, fhx_prior = ensure_imputers_ready()
    fhx_estimator = fhx_model if fhx_model is not None else fhx_prior
    imputer_covariates = {
        "glucose": ["BMI", "Age", "HighBP"],
        "family_hx_proxy": ["BMI", "Age", "HighBP"],
    }

    def _split_subgroup(age_val, sex_val, n_pos_fit=25, n_neg_fit=25, n_pos_report=25, n_neg_report=25, seed=42):
        mask = brfss.age_group == age_val
        if sex_val is not None:
            mask = mask & (brfss.Sex == sex_val)
        sub = brfss[mask].dropna()
        pos_pool = sub[sub.label == 1].sample(frac=1.0, random_state=seed).reset_index(drop=True)
        neg_pool = sub[sub.label == 0].sample(frac=1.0, random_state=seed + 1000).reset_index(drop=True)

        fit_pos = pos_pool.iloc[:n_pos_fit].copy()
        report_pos = pos_pool.iloc[n_pos_fit : n_pos_fit + n_pos_report].copy()
        fit_neg = neg_pool.iloc[:n_neg_fit].copy()
        report_neg = neg_pool.iloc[n_neg_fit : n_neg_fit + n_neg_report].copy()

        if (len(fit_pos) < n_pos_fit) or (len(report_pos) < n_pos_report) or (len(fit_neg) < n_neg_fit) or (len(report_neg) < n_neg_report):
            raise ValueError(
                f"Insufficient subgroup data for split: age_group={age_val}, sex={sex_val}, "
                f"needed pos {n_pos_fit + n_pos_report}, neg {n_neg_fit + n_neg_report}"
            )

        calibration = pd.concat([fit_pos, fit_neg]).sample(frac=1.0, random_state=seed + 2000).reset_index(drop=True)
        report = pd.concat([report_pos, report_neg]).sample(frac=1.0, random_state=seed + 3000).reset_index(drop=True)
        return calibration, report

    subgroup_calibration_data = {}
    subgroup_report_data = {}
    for group_name, age_val, sex_val, seed in [
        ("Young_Female", "Young", 0, 42),
        ("Middle_Male", "Middle", 1, 43),
        ("Senior_Mixed", "Senior", None, 44),
    ]:
        calibration_grp, report_grp = _split_subgroup(age_val, sex_val, 25, 25, 25, 25, seed)
        subgroup_calibration_data[group_name] = calibration_grp
        subgroup_report_data[group_name] = report_grp

    subgroup_data = subgroup_report_data

    def _attach_sample_metadata(result, calibration_mode):
        return {
            **result,
            "overall_metadata": _balanced_sample_metadata(calibration_mode),
        }

    def _score_group_rows(grp, mode, leakage_rng=None, draw_rng=None):
        scored_rows = []
        for _, row in grp.iterrows():
            age_num = _AGE_MIDPOINT.get(int(row.Age), 50)
            bp_val = 85 if row.HighBP == 1 else 68
            bp_high_flag = int(row.HighBP)
            bmi_val = float(row.BMI)
            base_ev = {
                "BMI": 0 if bmi_val < 25 else (1 if bmi_val < 30 else 2),
                "Age": 0 if age_num < 40 else (1 if age_num < 60 else 2),
                "BP": 0 if bp_val < 80 else (1 if bp_val < 90 else 2),
            }

            if mode == "leakage_sim":
                g_idx = int(_sim_glucose_idx(row.label, leakage_rng))
                fh_idx = int(_sim_fhx_idx(row.label, leakage_rng))
                ev = {**base_ev, "Glucose": g_idx, "FamilyHx": fh_idx}
                prob = bn.infer(ev, compute_drivers=False)["p_yes"]
            elif mode == "marginalise":
                prob = bn.infer(base_ev, compute_drivers=False)["p_yes"]
            elif mode == "conditional_soft_impute":
                glucose_probs = glucose_imputer.predict_proba(bmi=bmi_val, age=age_num, bp_high_flag=bp_high_flag)
                fhx_probs = fhx_estimator.predict_proba(bmi=bmi_val, age=age_num, bp_high_flag=bp_high_flag)
                prob = _infer_with_soft_imputation(bn, base_ev, glucose_probs, fhx_probs)
            else:
                glucose_probs = glucose_imputer.predict_proba(bmi=bmi_val, age=age_num, bp_high_flag=bp_high_flag)
                fhx_probs = fhx_estimator.predict_proba(bmi=bmi_val, age=age_num, bp_high_flag=bp_high_flag)
                g_idx = int(draw_rng.choice([0, 1, 2], p=glucose_probs))
                fh_idx = int(draw_rng.choice([0, 1], p=fhx_probs))
                ev = {**base_ev, "Glucose": g_idx, "FamilyHx": fh_idx}
                prob = bn.infer(ev, compute_drivers=False)["p_yes"]

            scored_rows.append((float(prob), int(row.label)))
        return scored_rows

    def _eval_subgroup(grp, mode, leakage_rng=None, draw_rng=None):
        tp = tn = fp = fn = 0
        for _, row in grp.iterrows():
            age_num = _AGE_MIDPOINT.get(int(row.Age), 50)
            bp_val = 85 if row.HighBP == 1 else 68
            bp_high_flag = int(row.HighBP)
            bmi_val = float(row.BMI)
            base_ev = {
                "BMI": 0 if bmi_val < 25 else (1 if bmi_val < 30 else 2),
                "Age": 0 if age_num < 40 else (1 if age_num < 60 else 2),
                "BP": 0 if bp_val < 80 else (1 if bp_val < 90 else 2),
            }

            if mode == "leakage_sim":
                g_idx = int(_sim_glucose_idx(row.label, leakage_rng))
                fh_idx = int(_sim_fhx_idx(row.label, leakage_rng))
                ev = {
                    **base_ev,
                    "Glucose": g_idx,
                    "FamilyHx": fh_idx,
                }
                p = bn.infer(ev, compute_drivers=False)["p_yes"]
            elif mode == "marginalise":
                p = bn.infer(base_ev, compute_drivers=False)["p_yes"]
            elif mode == "conditional_soft_impute":
                glucose_probs = glucose_imputer.predict_proba(bmi=bmi_val, age=age_num, bp_high_flag=bp_high_flag)
                fhx_probs = fhx_estimator.predict_proba(bmi=bmi_val, age=age_num, bp_high_flag=bp_high_flag)
                p = _infer_with_soft_imputation(bn, base_ev, glucose_probs, fhx_probs)
            else:
                glucose_probs = glucose_imputer.predict_proba(bmi=bmi_val, age=age_num, bp_high_flag=bp_high_flag)
                fhx_probs = fhx_estimator.predict_proba(bmi=bmi_val, age=age_num, bp_high_flag=bp_high_flag)
                g_idx = int(draw_rng.choice([0, 1, 2], p=glucose_probs))
                fh_idx = int(draw_rng.choice([0, 1], p=fhx_probs))
                ev = {**base_ev, "Glucose": g_idx, "FamilyHx": fh_idx}
                p = bn.infer(ev, compute_drivers=False)["p_yes"]

            pred = 1 if p >= 0.40 else 0
            true = int(row.label)
            if pred == 1 and true == 1:
                tp += 1
            elif pred == 0 and true == 0:
                tn += 1
            elif pred == 1 and true == 0:
                fp += 1
            else:
                fn += 1
        return {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "fnr": round(fn / max(tp + fn, 1), 4), "fpr": round(fp / max(tn + fp, 1), 4), "n": int(len(grp))}

    def _eval_mode(mode, leakage_rng=None, draw_rng=None):
        mode_results = {}
        for group_name, grp in subgroup_data.items():
            mode_results[group_name] = _eval_subgroup(grp, mode, leakage_rng=leakage_rng, draw_rng=draw_rng)
        max_fnr = max(v["fnr"] for v in mode_results.values())
        min_fnr = min(v["fnr"] for v in mode_results.values())
        disparity = round(max_fnr - min_fnr, 4)
        total_tp = sum(v["tp"] for v in mode_results.values())
        total_tn = sum(v["tn"] for v in mode_results.values())
        total_fp = sum(v["fp"] for v in mode_results.values())
        total_fn = sum(v["fn"] for v in mode_results.values())
        sensitivity = total_tp / max(total_tp + total_fn, 1)
        specificity = total_tn / max(total_tn + total_fp, 1)
        accuracy = (total_tp + total_tn) / max(total_tp + total_tn + total_fp + total_fn, 1)
        return _attach_sample_metadata({
            "groups": mode_results,
            "fnr_disparity": disparity,
            "fair": disparity <= 0.15,
            "source": "BRFSS_2015",
            "overall": {
                "accuracy": round(float(accuracy), 4),
                "sensitivity": round(float(sensitivity), 4),
                "specificity": round(float(specificity), 4),
                "balanced_accuracy": round(float((sensitivity + specificity) / 2.0), 4),
            },
        }, calibration_mode="not_applicable_fixed_rule")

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
        disparity_summary = _summary_stats(disparity_vals)
        pooled = _attach_sample_metadata({
            "groups": pooled_groups,
            "fnr_disparity": disparity_summary["mean"],
            "fair": disparity_summary["mean"] <= 0.15,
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
                "groups": group_intervals,
            },
            "mi_intervals": {
                "fnr_disparity": disparity_summary,
                "groups": group_intervals,
            },
            "mi_draws_meta": {
                "draw_count": int(len(draw_mode_results)),
                "draw_seeds": [int(s) for s in draw_seeds],
            },
        }, calibration_mode="not_applicable_multiple_imputation")
        return pooled

    mi_draws = max(int(mi_draws), 1)
    mi_draw_results = []
    mi_draw_seeds = []
    for draw_idx in range(mi_draws):
        draw_seed = int(mi_seed) + draw_idx
        draw_rng = np.random.default_rng(draw_seed)
        mi_draw_results.append(_eval_mode("conditional_multiple_impute", draw_rng=draw_rng))
        mi_draw_seeds.append(draw_seed)

    soft_scored_groups_fit = {
        group_name: _score_group_rows(grp, "conditional_soft_impute")
        for group_name, grp in subgroup_calibration_data.items()
    }
    soft_scored_groups_report = {
        group_name: _score_group_rows(grp, "conditional_soft_impute")
        for group_name, grp in subgroup_report_data.items()
    }

    eo_thresholds, _ = _optimise_equalized_fnr_thresholds(soft_scored_groups_fit, target_disparity=0.15, baseline_threshold=0.40)
    eo_eval = _attach_sample_metadata(
        _evaluate_scored_groups(soft_scored_groups_report, eo_thresholds),
        calibration_mode="balanced_case_control_calibration_split",
    )
    eo_mode = {
        **eo_eval,
        "threshold_strategy": "group_specific_equalized_fnr_search",
        "thresholds": {group_name: round(float(threshold), 6) for group_name, threshold in eo_thresholds.items()},
        "optimisation_target": {
            "fairness_metric": "fnr_disparity",
            "target_max_disparity": 0.15,
            "secondary_objective": "maximise_balanced_accuracy_then_minimise_max_fpr",
            "baseline_threshold": 0.40,
        },
        "threshold_fit_sample": {
            "sample_design_label": "balanced_case_control_calibration_split",
            "note": "Group thresholds are fitted on subgroup-specific calibration splits and reported on disjoint balanced holdout splits.",
        },
    }

    all_modes = {
        "leakage_sim": _eval_mode("leakage_sim", leakage_rng=np.random.default_rng(42)),
        "marginalise": _eval_mode("marginalise"),
        "conditional_soft_impute": _eval_mode("conditional_soft_impute"),
        "conditional_soft_impute_equalized_fnr": eo_mode,
        "conditional_multiple_impute": _pool_mi_draws(mi_draw_results, mi_draw_seeds),
    }
    all_modes["leakage_sim"]["valid_for_reporting"] = False
    all_modes["marginalise"]["valid_for_reporting"] = True
    all_modes["conditional_soft_impute"]["valid_for_reporting"] = True
    all_modes["conditional_soft_impute_equalized_fnr"]["valid_for_reporting"] = True
    all_modes["conditional_multiple_impute"]["valid_for_reporting"] = True
    all_modes["conditional_soft_impute"]["imputer_covariates"] = imputer_covariates
    all_modes["conditional_soft_impute_equalized_fnr"]["imputer_covariates"] = imputer_covariates
    all_modes["conditional_multiple_impute"]["imputer_covariates"] = imputer_covariates

    primary = all_modes[primary_mode]
    return {
        **primary,
        "fairness_mode": primary_mode,
        "imputer_covariates": imputer_covariates,
        "mode_comparison": all_modes,
    }


def evaluate_ood_mustafa(bn, mustafa_path=MUSTAFA_PATH, threshold=0.40, n_pos=60, n_neg=60):
    if not os.path.exists(mustafa_path):
        return {"error": "Mustafa dataset not found", "path": mustafa_path}
    df = pd.read_csv(mustafa_path)
    df = df[df.gender != "Other"].copy()
    np.random.seed(99)
    pos = df[df.diabetes == 1].sample(n_pos, random_state=99)
    neg = df[df.diabetes == 0].sample(n_neg, random_state=99)
    test = pd.concat([pos, neg]).reset_index(drop=True)
    preds, labels = [], []
    for _, row in test.iterrows():
        bp_val = 85 if row.hypertension == 1 else 68
        ev = bn.discretise(glucose=None, bmi=float(row.bmi), age=float(row.age), bp_diastolic=bp_val, family_hx=None)
        p = bn.infer(ev, compute_drivers=False)["p_yes"]
        preds.append(p)
        labels.append(int(row.diabetes))
    preds = np.array(preds)
    labels = np.array(labels)
    auc = _pairwise_auc(labels, preds)
    pb = (preds >= threshold).astype(int)
    tp = int(np.sum((pb == 1) & (labels == 1)))
    tn = int(np.sum((pb == 0) & (labels == 0)))
    fp = int(np.sum((pb == 1) & (labels == 0)))
    fn = int(np.sum((pb == 0) & (labels == 1)))
    return {
        "dataset": "Mustafa_iammustafatz",
        "n": n_pos + n_neg,
        "features_used": ["BMI", "Age", "BloodPressure(hypertension proxy)"],
        "features_marginalised": ["Glucose", "FamilyHx"],
        "auc": round(float(auc), 4),
        "accuracy": round((tp + tn) / (n_pos + n_neg), 4),
        "sensitivity": round(tp / max(tp + fn, 1), 4),
        "specificity": round(tn / max(tn + fp, 1), 4),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "note": "Glucose excluded (near-tautological in Mustafa: all diabetics have glucose>=126). VE marginalises Glucose and FamilyHx.",
    }
