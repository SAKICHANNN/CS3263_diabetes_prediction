import numpy as np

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


def calibrate_urgency_thresholds(score_label_pairs, fn_cost=1.0, fp_cost=1.0):
    if not score_label_pairs:
        return {
            "selected_thresholds": [float(v) for v in URGENCY_THRESHOLDS],
            "fallback_reason": "empty_score_label_pairs",
            "candidate_count": 0,
            "objective": {"weighted_error_cost": None},
        }

    candidate_points = np.round(np.linspace(0.10, 0.90, 17), 3)
    min_gap = 0.05
    candidate_thresholds = []
    for t1 in candidate_points:
        for t2 in candidate_points:
            for t3 in candidate_points:
                if not (t1 < t2 < t3):
                    continue
                if (t2 - t1) < min_gap or (t3 - t2) < min_gap:
                    continue
                candidate_thresholds.append((float(t1), float(t2), float(t3)))

    if not candidate_thresholds:
        return {
            "selected_thresholds": [float(v) for v in URGENCY_THRESHOLDS],
            "fallback_reason": "no_valid_threshold_candidates",
            "candidate_count": 0,
            "objective": {"weighted_error_cost": None},
        }

    def _score_thresholds(thresholds):
        fn = fp = tp = tn = 0
        selected_eu = []
        decision_counts = {decision: 0 for decision in DECISIONS}
        for score, label in score_label_pairs:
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

    best = None
    best_obj = None
    candidate_records = []
    for thresholds in candidate_thresholds:
        metrics = _score_thresholds(thresholds)
        objective = (
            -float(metrics["accuracy"]),
            -float(metrics["balanced_accuracy"]),
            abs(float(metrics["sensitivity"]) - float(metrics["specificity"])),
            float(metrics["weighted_error_cost"]),
            -float(metrics["avg_selected_eu"]),
        )
        record = {"thresholds": [round(float(v), 6) for v in thresholds], "metrics": metrics}
        candidate_records.append(record)
        if best_obj is None or objective < best_obj:
            best_obj = objective
            best = record

    top_candidates = sorted(
        candidate_records,
        key=lambda rec: (
            -float(rec["metrics"]["accuracy"]),
            -float(rec["metrics"]["balanced_accuracy"]),
            abs(float(rec["metrics"]["sensitivity"]) - float(rec["metrics"]["specificity"])),
            float(rec["metrics"]["weighted_error_cost"]),
            -float(rec["metrics"]["avg_selected_eu"]),
        ),
    )[:5]
    return {
        "selected_thresholds": best["thresholds"],
        "candidate_count": int(len(candidate_thresholds)),
        "objective": best["metrics"],
        "selection_rule": (
            "maximise accuracy, then maximise balanced_accuracy, then minimise "
            "sensitivity-specificity gap, then minimise weighted_error_cost(fn_cost*fn + fp_cost*fp), "
            "then maximise average selected decision utility"
        ),
        "fn_cost": float(fn_cost),
        "fp_cost": float(fp_cost),
        "top_candidates": top_candidates,
    }

