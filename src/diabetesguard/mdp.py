import numpy as np


ACTION_NAMES = ["DoGlucoseTest", "LogSymptoms", "LifestyleChange", "BookGP", "SeeDoctor", "DoNothing"]
N_STATES = 32
N_ACTIONS = 6
GAMMA = 0.90


def _clip01(value):
    return float(np.clip(float(value), 0.0, 1.0))


def _normalise_followup_context(followup_context=None):
    context = dict(followup_context or {})
    p_yes = _clip01(context.get("p_yes", 0.5))
    within_tier = _clip01(context.get("within_tier_position", p_yes))
    return {
        "p_yes": p_yes,
        "within_tier_position": within_tier,
        "low_confidence": bool(context.get("low_confidence", False)),
        "cost_sensitive": bool(context.get("cost_sensitive", False)),
        "time_constrained": bool(context.get("time_constrained", False)),
        "tests_already_done": bool(context.get("tests_already_done", False)),
        "fallback_variant": bool(context.get("fallback_variant", False)),
    }


def encode_state(risk, tests, symptoms, doctor):
    return risk * 8 + tests * 4 + symptoms * 2 + doctor


def decode_state(s):
    doctor = s % 2
    s //= 2
    symptoms = s % 2
    s //= 2
    tests = s % 2
    s //= 2
    risk = s
    return risk, tests, symptoms, doctor


def build_transitions_rewards(followup_context=None):
    context = _normalise_followup_context(followup_context)
    within_tier = float(context["within_tier_position"])
    p_yes = float(context["p_yes"])
    low_confidence = bool(context["low_confidence"])
    cost_sensitive = bool(context["cost_sensitive"])
    time_constrained = bool(context["time_constrained"])
    tests_already_done = bool(context["tests_already_done"])
    fallback_variant = bool(context["fallback_variant"])

    info_acquisition_bonus = 4.0 if (low_confidence or fallback_variant or not tests_already_done) else 0.0
    escalation_bonus = 4.0 * within_tier + 6.0 * max(0.0, p_yes - 0.5)
    lifestyle_penalty = 3.0 * within_tier + 2.0 * max(0.0, p_yes - 0.5)
    do_nothing_penalty = 4.0 * within_tier + 6.0 * max(0.0, p_yes - 0.35)
    cost_penalty = 6.0 if cost_sensitive else 0.0
    time_penalty = 4.0 if time_constrained else 0.0

    T = np.zeros((N_STATES, N_ACTIONS, N_STATES))
    R = np.zeros((N_STATES, N_ACTIONS))

    for s in range(N_STATES):
        risk, tests, symptoms, doctor = decode_state(s)

        if doctor == 1:
            # Once a clinician has been seen, planning stops; keep the state absorbing.
            for a in range(N_ACTIONS):
                T[s, a, s] = 1.0
                R[s, a] = 0.0
            continue

        for a, action in enumerate(ACTION_NAMES):
            if action == "DoGlucoseTest":
                if tests == 1:
                    T[s, a, s] = 1.0
                    R[s, a] = -2.0
                else:
                    ns = encode_state(risk, 1, symptoms, doctor)
                    if risk < 3:
                        ns_higher = encode_state(min(risk + 1, 3), 1, symptoms, doctor)
                        reveal_worse_prob = _clip01(0.20 + 0.20 * within_tier + (0.10 if low_confidence or fallback_variant else 0.0))
                        T[s, a, ns] = 1.0 - reveal_worse_prob
                        T[s, a, ns_higher] = reveal_worse_prob
                    else:
                        T[s, a, ns] = 1.0
                    R[s, a] = [4, 5, 6, 4][risk] + info_acquisition_bonus

            elif action == "LogSymptoms":
                if symptoms == 1:
                    T[s, a, s] = 1.0
                    R[s, a] = -1.0
                else:
                    ns = encode_state(risk, tests, 1, doctor)
                    T[s, a, ns] = 1.0
                    R[s, a] = [2, 3, 4, 4][risk] + (2.0 if low_confidence else 0.0)

            elif action == "LifestyleChange":
                if risk > 0:
                    base_stay_prob = [1.0, 0.60, 0.75, 0.90][risk]
                    stay_prob = _clip01(base_stay_prob + 0.10 * within_tier)
                    improve_prob = 1.0 - stay_prob
                    T[s, a, encode_state(risk, tests, symptoms, doctor)] = stay_prob
                    T[s, a, encode_state(risk - 1, tests, symptoms, doctor)] = improve_prob
                else:
                    T[s, a, s] = 1.0
                information_delay_penalty = 2.0 if (tests == 0 and (low_confidence or fallback_variant)) else 0.0
                R[s, a] = [6, 5, -4, -12][risk] - lifestyle_penalty - information_delay_penalty

            elif action == "BookGP":
                prob = 0.85 if tests == 1 else _clip01(0.45 + 0.20 * within_tier)
                T[s, a, encode_state(risk, tests, symptoms, 1)] = prob
                T[s, a, encode_state(risk, tests, symptoms, doctor)] += 1.0 - prob
                R[s, a] = [2, 14, 28, 24][risk] + 0.6 * escalation_bonus - 0.5 * cost_penalty - 0.5 * time_penalty

            elif action == "SeeDoctor":
                T[s, a, encode_state(risk, tests, symptoms, 1)] = 1.0
                R[s, a] = [1, 12, 38, 60][risk] + escalation_bonus - cost_penalty - time_penalty

            elif action == "DoNothing":
                if risk < 3:
                    worsen_prob = _clip01(0.20 + 0.10 * within_tier + 0.10 * max(0.0, p_yes - 0.5))
                    T[s, a, s] = 1.0 - worsen_prob
                    T[s, a, encode_state(risk + 1, tests, symptoms, doctor)] = worsen_prob
                else:
                    T[s, a, s] = 1.0
                R[s, a] = [2, -5, -15, -30][risk] - do_nothing_penalty

        for a in range(N_ACTIONS):
            row_sum = T[s, a, :].sum()
            if row_sum > 0:
                T[s, a, :] /= row_sum

    return T, R


def value_iteration(T, R, gamma=GAMMA, epsilon=1e-6, max_iter=10000):
    V = np.zeros(N_STATES)
    pi = np.zeros(N_STATES, dtype=int)
    for i in range(max_iter):
        V_new = np.zeros(N_STATES)
        for s in range(N_STATES):
            q = [R[s, a] + gamma * np.dot(T[s, a, :], V) for a in range(N_ACTIONS)]
            V_new[s] = max(q)
            pi[s] = int(np.argmax(q))
        delta = np.max(np.abs(V_new - V))
        V = V_new
        if delta < epsilon:
            return V, pi, i + 1
    return V, pi, max_iter


def _select_representative_next_state(transition_row):
    nonzero_states = np.flatnonzero(transition_row > 0)
    if nonzero_states.size == 0:
        return 0
    return int(
        max(
            nonzero_states.tolist(),
            key=lambda ns: (
                float(transition_row[ns]),
                decode_state(ns)[3],      # prefer doctor-visited absorbing progress
                decode_state(ns)[1],      # then prefer tests completed
                decode_state(ns)[2],      # then prefer symptoms logged
                -decode_state(ns)[0],     # then prefer lower risk
                -int(ns),
            ),
        )
    )


def extract_representative_trajectory(pi, T, initial_state, horizon=7):
    """Return a most-likely rollout under the fixed policy.

    This is a deterministic representative trajectory produced by repeatedly
    following the policy action and then advancing to the highest-probability
    successor state. It is useful for illustrating the policy logic, but it
    should not be over-interpreted as an individualized care plan.
    """
    trajectory = []
    state = initial_state
    for day in range(1, horizon + 1):
        risk, tests, symptoms, doctor = decode_state(state)
        if doctor == 1:
            break
        risk_label = ["Low", "Moderate", "High", "Critical"][risk]
        state_desc = (
            f"Risk={risk_label}, Tests={'Done' if tests else 'Pending'}, "
            f"Symptoms={'Logged' if symptoms else 'None'}, "
            f"Doctor={'Visited' if doctor else 'Not yet'}"
        )
        action = ACTION_NAMES[pi[state]]
        trajectory.append({"day": day, "state": state_desc, "action": action})
        state = _select_representative_next_state(T[state, pi[state], :])
        _, _, _, next_doctor = decode_state(state)
        if next_doctor == 1:
            break
    return trajectory


def extract_plan(pi, T, initial_state, horizon=7):
    """Backward-compatible alias for representative trajectory extraction."""
    return extract_representative_trajectory(pi, T, initial_state, horizon=horizon)
