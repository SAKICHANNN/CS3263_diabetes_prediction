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
    action_map = {
        "DoNothing": "Maintain current lifestyle. Re-assess in 6 months.",
        "MonitorHome": "Monitor glucose and weight at home weekly. Re-assess in 4 weeks.",
        "SeeGP": "Book a GP appointment within 2 weeks for fasting glucose test.",
        "SeeDoctor": "See a doctor or specialist urgently within 3-5 days.",
    }
    return {
        "optimal_decision": optimal,
        "action": action_map[optimal],
        "urgency": URGENCY_LABELS[tier],
        "eu_scores": eu_scores,
        "eu_optimal": eu_scores[optimal],
        "risk_tier": tier,
    }

