import numpy as np

DECISIONS = ["DoNothing", "MonitorHome", "SeeGP", "SeeDoctor"]
URGENCY_LABELS = ["Low", "Moderate", "High", "Critical"]
URGENCY_THRESHOLDS = [0.20, 0.40, 0.65]

UTILITY_TABLE = {
    "DoNothing": [80, 45, 10, -30],
    "MonitorHome": [75, 78, 50, 20],
    "SeeGP": [60, 75, 80, 70],
    "SeeDoctor": [40, 60, 85, 95],
}

_TIER_BOUNDARIES = [0.0] + list(URGENCY_THRESHOLDS) + [1.0]
_TIER_CENTERS = [
    (a + b) / 2.0 for a, b in zip(_TIER_BOUNDARIES[:-1], _TIER_BOUNDARIES[1:])
]


def tier_interval(p_yes):
    tier = risk_tier(p_yes)
    lower = float(_TIER_BOUNDARIES[tier])
    upper = float(_TIER_BOUNDARIES[tier + 1])
    return {"tier": int(tier), "lower": lower, "upper": upper}


def within_tier_position(p_yes):
    interval = tier_interval(p_yes)
    width = max(float(interval["upper"]) - float(interval["lower"]), 1e-9)
    position = (float(p_yes) - float(interval["lower"])) / width
    return float(np.clip(position, 0.0, 1.0))


def risk_tier(p_yes):
    for i, t in enumerate(URGENCY_THRESHOLDS):
        if p_yes < t:
            return i
    return 3


def _tier_eu(decision, p_yes):
    """Expected utility via piecewise-linear interpolation over tier centres.

    Rather than snapping p_yes to a single tier (a step function with sharp
    discontinuities at the boundaries), we interpolate the utility table over
    the tier-centre grid.  This gives a continuous EU(p_yes) function and
    correctly propagates risk uncertainty when p_yes sits near a boundary.
    """
    utilities = [float(UTILITY_TABLE[decision][i]) for i in range(4)]
    return float(np.interp(float(p_yes), _TIER_CENTERS, utilities))


def coordinator_agent(p_yes, user_constraints=None):
    if p_yes is None:
        raise ValueError(
            "coordinator_agent requires a numeric p_yes. Use the pipeline abstention path when evidence is insufficient."
        )
    eu_scores = {}
    for d in DECISIONS:
        eu = _tier_eu(d, p_yes)
        if user_constraints:
            if user_constraints.get("cost_sensitive") and d == "SeeDoctor":
                eu -= 10
            if user_constraints.get("time_constrained") and d in ["SeeGP", "SeeDoctor"]:
                eu -= 8
            if user_constraints.get("low_confidence") and d == "SeeGP":
                eu += 12
        eu_scores[d] = eu

    optimal = max(eu_scores, key=eu_scores.get)
    tier = risk_tier(p_yes)
    interval = tier_interval(p_yes)
    tier_pos = within_tier_position(p_yes)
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
        "decision_policy_type": "project_expected_utility_policy",
        "decision_policy_note": "Coordinator actions are selected by the project's utility table and are not externally validated service-level timing commitments.",
    }

