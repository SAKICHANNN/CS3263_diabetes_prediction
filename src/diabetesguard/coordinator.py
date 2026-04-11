from itertools import product

import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold

DECISIONS = ["DoNothing", "MonitorHome", "SeeGP", "SeeDoctor"]
URGENCY_LABELS = ["Low", "Moderate", "High", "Critical"]
URGENCY_THRESHOLDS = [0.20, 0.40, 0.65]
ESCALATION_DECISIONS = {"SeeGP", "SeeDoctor"}

UTILITY_TABLE = {
    "DoNothing": [80, 45, 10, -30],
    "MonitorHome": [75, 78, 50, 20],
    "SeeGP": [60, 75, 80, 70],
    "SeeDoctor": [40, 60, 85, 95],
}

def _validate_thresholds(thresholds):
    values = [float(v) for v in thresholds]
    if len(values) != 3:
        raise ValueError(f"Urgency thresholds must contain exactly 3 values, got {len(values)}")
    if not (0.0 < values[0] < values[1] < values[2] < 1.0):
        raise ValueError(f"Urgency thresholds must satisfy 0 < t1 < t2 < t3 < 1, got {values}")
    return values


def _tier_boundaries(thresholds=None):
    values = _validate_thresholds(URGENCY_THRESHOLDS if thresholds is None else thresholds)
    return [0.0] + values + [1.0]


def _tier_centers(thresholds=None):
    boundaries = _tier_boundaries(thresholds=thresholds)
    return [(a + b) / 2.0 for a, b in zip(boundaries[:-1], boundaries[1:])]


def tier_interval(p_yes, thresholds=None):
    boundaries = _tier_boundaries(thresholds=thresholds)
    tier = risk_tier(p_yes, thresholds=thresholds)
    lower = float(boundaries[tier])
    upper = float(boundaries[tier + 1])
    return {"tier": int(tier), "lower": lower, "upper": upper}


def within_tier_position(p_yes, thresholds=None):
    interval = tier_interval(p_yes, thresholds=thresholds)
    width = max(float(interval["upper"]) - float(interval["lower"]), 1e-9)
    position = (float(p_yes) - float(interval["lower"])) / width
    return float(np.clip(position, 0.0, 1.0))


def risk_tier(p_yes, thresholds=None):
    values = _validate_thresholds(URGENCY_THRESHOLDS if thresholds is None else thresholds)
    for i, t in enumerate(values):
        if p_yes < t:
            return i
    return 3


def _tier_eu(decision, p_yes, thresholds=None):
    """Expected utility via piecewise-linear interpolation over tier centres.

    Rather than snapping p_yes to a single tier (a step function with sharp
    discontinuities at the boundaries), we interpolate the utility table over
    the tier-centre grid.  This gives a continuous EU(p_yes) function and
    correctly propagates risk uncertainty when p_yes sits near a boundary.
    """
    centres = _tier_centers(thresholds=thresholds)
    utilities = [float(UTILITY_TABLE[decision][i]) for i in range(4)]
    return float(np.interp(float(p_yes), centres, utilities))


def coordinator_agent(p_yes, user_constraints=None, thresholds=None):
    threshold_values = _validate_thresholds(URGENCY_THRESHOLDS if thresholds is None else thresholds)
    if p_yes is None:
        raise ValueError(
            "coordinator_agent requires a numeric p_yes. Use the pipeline abstention path when evidence is insufficient."
        )
    eu_scores = {}
    for d in DECISIONS:
        eu = _tier_eu(d, p_yes, thresholds=threshold_values)
        if user_constraints:
            if user_constraints.get("cost_sensitive") and d == "SeeDoctor":
                eu -= 10
            if user_constraints.get("time_constrained") and d in ["SeeGP", "SeeDoctor"]:
                eu -= 8
            if user_constraints.get("low_confidence") and d == "SeeGP":
                eu += 12
        eu_scores[d] = eu

    optimal = max(eu_scores, key=eu_scores.get)
    tier = risk_tier(p_yes, thresholds=threshold_values)
    interval = tier_interval(p_yes, thresholds=threshold_values)
    tier_pos = within_tier_position(p_yes, thresholds=threshold_values)
    action_map = {
        "DoNothing": "Maintain current lifestyle and re-check if symptoms or major risk factors change.",
        "MonitorHome": "Increase home monitoring and collect additional follow-up evidence before the next review.",
        "SeeGP": "Arrange a routine GP review for confirmatory assessment and testing.",
        "SeeDoctor": "Seek prompt in-person clinical review.",
    }
    return {
        "p_yes": float(p_yes),
        "optimal_decision": optimal,
        "action": action_map[optimal],
        "urgency": URGENCY_LABELS[tier],
        "eu_scores": eu_scores,
        "eu_optimal": eu_scores[optimal],
        "risk_tier": tier,
        "risk_interval": interval,
        "within_tier_position": round(float(tier_pos), 6),
        "urgency_thresholds": [round(float(v), 6) for v in threshold_values],
        "decision_policy_type": "project_expected_utility_policy",
        "decision_policy_note": "Coordinator actions are selected by the project's utility table and are not externally validated service-level timing commitments.",
    }


def _score_thresholds(score_label_pairs, thresholds, fn_cost=1.0, fp_cost=1.0, indices=None):
    fn = fp = tp = tn = 0
    selected_eu = []
    decision_counts = {decision: 0 for decision in DECISIONS}
    iterator = score_label_pairs if indices is None else [score_label_pairs[i] for i in indices]
    for score, label in iterator:
        coord = coordinator_agent(float(score), thresholds=thresholds)
        decision = coord["optimal_decision"]
        decision_counts[decision] += 1
        escalate = decision in ESCALATION_DECISIONS
        selected_eu.append(float(coord["eu_optimal"]))
        if int(label) == 1:
            if escalate:
                tp += 1
            else:
                fn += 1
        else:
            if escalate:
                fp += 1
            else:
                tn += 1
    sensitivity = float(tp) / max(tp + fn, 1)
    specificity = float(tn) / max(tn + fp, 1)
    accuracy = float(tp + tn) / max(tp + tn + fp + fn, 1)
    balanced_accuracy = (sensitivity + specificity) / 2.0
    weighted_cost = float(fn_cost * fn + fp_cost * fp)
    avg_selected_eu = float(np.mean(selected_eu)) if selected_eu else 0.0
    return {
        "weighted_error_cost": round(weighted_cost, 6),
        "fn": int(fn),
        "fp": int(fp),
        "tp": int(tp),
        "tn": int(tn),
        "accuracy": round(accuracy, 6),
        "sensitivity": round(sensitivity, 6),
        "specificity": round(specificity, 6),
        "balanced_accuracy": round(balanced_accuracy, 6),
        "avg_selected_eu": round(avg_selected_eu, 6),
        "decision_counts": decision_counts,
    }


def _mean_metric_summary(metric_records):
    if not metric_records:
        return {
            "accuracy": None,
            "sensitivity": None,
            "specificity": None,
            "balanced_accuracy": None,
            "avg_selected_eu": None,
            "weighted_error_cost": None,
        }
    keys = ("accuracy", "sensitivity", "specificity", "balanced_accuracy", "avg_selected_eu", "weighted_error_cost")
    return {key: round(float(np.mean([record[key] for record in metric_records])), 6) for key in keys}


def _candidate_threshold_grid(baseline_thresholds):
    t1, t2, t3 = _validate_thresholds(baseline_thresholds)
    t1_points = sorted({round(v, 2) for v in (t1 - 0.05, t1, t1 + 0.05, t1 + 0.10) if 0.05 <= v <= 0.40})
    t2_points = sorted({round(v, 2) for v in (t2 - 0.05, t2, t2 + 0.05) if 0.20 <= v <= 0.60})
    t3_points = sorted({round(v, 2) for v in (t3 - 0.10, t3 - 0.05, t3, t3 + 0.05, t3 + 0.10) if 0.45 <= v <= 0.85})
    candidates = []
    for thresholds in product(t1_points, t2_points, t3_points):
        if not (thresholds[0] < thresholds[1] < thresholds[2]):
            continue
        if (thresholds[1] - thresholds[0]) < 0.05:
            continue
        if (thresholds[2] - thresholds[1]) < 0.10:
            continue
        candidates.append(tuple(float(v) for v in thresholds))
    baseline_tuple = tuple(float(v) for v in baseline_thresholds)
    if baseline_tuple not in candidates:
        candidates.append(baseline_tuple)
    return sorted(set(candidates))


def calibrate_urgency_thresholds(
    score_label_pairs,
    baseline_thresholds=None,
    fn_cost=1.0,
    fp_cost=1.0,
    cv_splits=5,
    cv_repeats=20,
    cv_seed=20260411,
    min_eu_gain=0.10,
):
    baseline_thresholds = _validate_thresholds(URGENCY_THRESHOLDS if baseline_thresholds is None else baseline_thresholds)
    if not score_label_pairs:
        return {
            "selected_thresholds": [float(v) for v in baseline_thresholds],
            "fallback_reason": "empty_score_label_pairs",
            "candidate_count": 0,
            "selection_rule": "fallback_to_default_when_no_score_label_pairs",
        }

    labels = [int(label) for _, label in score_label_pairs]
    positive_count = sum(labels)
    negative_count = len(labels) - positive_count
    if min(positive_count, negative_count) < 2:
        return {
            "selected_thresholds": [float(v) for v in baseline_thresholds],
            "fallback_reason": "insufficient_class_support_for_cv",
            "candidate_count": 0,
            "selection_rule": "fallback_to_default_when_repeated_cv_is_not_supported",
        }

    candidate_thresholds = _candidate_threshold_grid(baseline_thresholds)
    effective_splits = max(2, min(int(cv_splits), positive_count, negative_count))
    fold_splitter = RepeatedStratifiedKFold(
        n_splits=effective_splits,
        n_repeats=int(cv_repeats),
        random_state=int(cv_seed),
    )
    dummy_scores = np.zeros(len(score_label_pairs), dtype=float)
    folds = list(fold_splitter.split(dummy_scores, labels))

    candidate_records = []
    baseline_tuple = tuple(float(v) for v in baseline_thresholds)
    for thresholds in candidate_thresholds:
        cv_fold_metrics = [
            _score_thresholds(score_label_pairs, thresholds, fn_cost=fn_cost, fp_cost=fp_cost, indices=test_idx)
            for _, test_idx in folds
        ]
        cv_mean = _mean_metric_summary(cv_fold_metrics)
        full_metrics = _score_thresholds(score_label_pairs, thresholds, fn_cost=fn_cost, fp_cost=fp_cost)
        distance_from_default = round(
            float(sum(abs(float(a) - float(b)) for a, b in zip(thresholds, baseline_tuple))),
            6,
        )
        candidate_records.append(
            {
                "thresholds": [round(float(v), 6) for v in thresholds],
                "cv_mean_metrics": cv_mean,
                "full_holdout_metrics": full_metrics,
                "distance_from_default": distance_from_default,
            }
        )

    baseline_record = next(record for record in candidate_records if tuple(record["thresholds"]) == baseline_tuple)
    feasible_records = [
        record
        for record in candidate_records
        if float(record["cv_mean_metrics"]["accuracy"]) >= float(baseline_record["cv_mean_metrics"]["accuracy"])
        and float(record["cv_mean_metrics"]["balanced_accuracy"]) >= float(baseline_record["cv_mean_metrics"]["balanced_accuracy"])
        and float(record["cv_mean_metrics"]["specificity"]) >= float(baseline_record["cv_mean_metrics"]["specificity"])
        and float(record["cv_mean_metrics"]["avg_selected_eu"]) >= float(baseline_record["cv_mean_metrics"]["avg_selected_eu"]) + float(min_eu_gain)
    ]
    feasible_records.sort(
        key=lambda record: (
            -float(record["cv_mean_metrics"]["avg_selected_eu"]),
            float(record["distance_from_default"]),
            -float(record["full_holdout_metrics"]["avg_selected_eu"]),
        )
    )
    selected_record = feasible_records[0] if feasible_records else baseline_record
    adopted_learned_thresholds = tuple(selected_record["thresholds"]) != baseline_tuple
    top_candidates = sorted(
        candidate_records,
        key=lambda record: (
            -float(record["cv_mean_metrics"]["accuracy"]),
            -float(record["cv_mean_metrics"]["balanced_accuracy"]),
            -float(record["cv_mean_metrics"]["specificity"]),
            -float(record["cv_mean_metrics"]["avg_selected_eu"]),
            float(record["distance_from_default"]),
        ),
    )[:5]
    return {
        "selected_thresholds": selected_record["thresholds"],
        "candidate_count": int(len(candidate_thresholds)),
        "baseline_thresholds": [round(float(v), 6) for v in baseline_tuple],
        "adopted_learned_thresholds": bool(adopted_learned_thresholds),
        "selection_rule": (
            "search a conservative neighbourhood around the default urgency thresholds; "
            "retain only candidates whose repeated-stratified-CV mean accuracy, balanced_accuracy, and specificity "
            "are each at least as good as the default; among those feasible candidates choose the one with the "
            f"largest repeated-CV mean avg_selected_eu, requiring an avg_selected_eu gain of at least {float(min_eu_gain):.2f}; "
            "break ties by staying closer to the default thresholds"
        ),
        "candidate_space": {
            "type": "conservative_neighbourhood_around_default",
            "thresholds": [[round(float(v), 6) for v in thresholds] for thresholds in candidate_thresholds],
            "min_gap_rule": {"t2_minus_t1": 0.05, "t3_minus_t2": 0.10},
        },
        "cv_protocol": {
            "n_splits": int(effective_splits),
            "n_repeats": int(cv_repeats),
            "seed": int(cv_seed),
            "min_eu_gain": float(min_eu_gain),
        },
        "baseline_record": baseline_record,
        "selected_record": selected_record,
        "top_candidates": top_candidates,
        "fn_cost": float(fn_cost),
        "fp_cost": float(fp_cost),
    }

