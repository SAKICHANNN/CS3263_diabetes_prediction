import json
import os
from statistics import median

from .bn import BayesianNetwork, SUPPORTED_RISK_MODELS
from .coordinator import URGENCY_THRESHOLDS, calibrate_urgency_thresholds, coordinator_agent
from .evaluation import (
    PIMA_HOLDOUT_CASES,
    PIMA_HOLDOUT_INFO,
    PRIMARY_EVAL_CASES,
    PRIMARY_EVAL_INFO,
    ablation_study,
    evaluate_bn,
    evaluate_ood_mustafa,
    fairness_analysis,
)
from .mdp import ACTION_NAMES, GAMMA, build_transitions_rewards, encode_state, extract_representative_trajectory, value_iteration
from .paths import MUSTAFA_PATH, OUTPUTS_DIR, RESULTS_PATH


def _build_followup_policy_context(bn_result, coord, constraints=None, has_glucose_observation=False):
    constraints = constraints or {}
    confidence = str(bn_result.get("confidence", ""))
    low_confidence = bool(
        constraints.get("low_confidence")
        or confidence in {"Low", "Medium", "Insufficient"}
        or bn_result.get("is_fallback_variant")
    )
    return {
        "p_yes": float(coord.get("p_yes", bn_result.get("p_yes", 0.5))),
        "within_tier_position": float(coord.get("within_tier_position", 0.5)),
        "low_confidence": low_confidence,
        "cost_sensitive": bool(constraints.get("cost_sensitive")),
        "time_constrained": bool(constraints.get("time_constrained")),
        "tests_already_done": bool(has_glucose_observation),
        "fallback_variant": bool(bn_result.get("is_fallback_variant")),
        "route_reason": bn_result.get("route_reason"),
        "decision_policy_type": coord.get("decision_policy_type"),
    }


def _coordinator_escalation_summary(cases, bn, thresholds, fn_cost=1.0, fp_cost=1.0):
    tp = tn = fp = fn = 0
    score_label_pairs = []
    selected_eu = []
    decision_counts = {}
    for case in cases:
        _, glucose, bmi, age, bp, family_hx, label = case
        evidence = bn.discretise(glucose=glucose, bmi=bmi, age=age, bp_diastolic=bp, family_hx=family_hx)
        result = bn.infer(evidence, compute_drivers=False)
        p_yes = result.get("p_yes")
        if p_yes is None:
            continue
        label = int(label)
        score_label_pairs.append((float(p_yes), label))
        coord = coordinator_agent(float(p_yes), thresholds=thresholds)
        decision = coord["optimal_decision"]
        decision_counts[decision] = decision_counts.get(decision, 0) + 1
        selected_eu.append(float(coord["eu_optimal"]))
        escalate = decision in {"SeeGP", "SeeDoctor"}
        if label == 1:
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
    return {
        "cases": int(len(cases)),
        "scoreable_cases": int(len(score_label_pairs)),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "accuracy": round(accuracy, 6),
        "sensitivity": round(sensitivity, 6),
        "specificity": round(specificity, 6),
        "balanced_accuracy": round(balanced_accuracy, 6),
        "weighted_error_cost": round(float(fn_cost * fn + fp_cost * fp), 6),
        "avg_selected_eu": round(float(sum(selected_eu) / max(len(selected_eu), 1)), 6),
        "decision_counts": decision_counts,
        "score_label_pairs": score_label_pairs,
    }


def _real_demo_candidate(case, bn, thresholds, constraints=None, source_name=None, source_role=None):
    case_id, glucose, bmi, age, bp, family_hx, label = case
    evidence = bn.discretise(glucose=glucose, bmi=bmi, age=age, bp_diastolic=bp, family_hx=family_hx)
    bn_result = bn.infer(evidence, compute_drivers=False)
    if bn_result.get("status") == "insufficient_evidence":
        return None
    coord = coordinator_agent(bn_result["p_yes"], constraints, thresholds=thresholds)
    return {
        "name": f"Real Case - {case_id}",
        "inputs": (glucose, bmi, age, bp, family_hx),
        "constraints": constraints,
        "source_type": "real_case",
        "source_dataset": source_name,
        "source_role": source_role,
        "source_case_id": case_id,
        "true_label": int(label),
        "bn_result": bn_result,
        "coord": coord,
    }


def _pick_median_demo_case(candidates, decision, model_variant=None):
    filtered = [candidate for candidate in candidates if candidate["coord"]["optimal_decision"] == decision]
    if model_variant is not None:
        filtered = [candidate for candidate in filtered if candidate["bn_result"]["model_variant"] == model_variant]
    if not filtered:
        return None
    median_score = median(candidate["bn_result"]["p_yes"] for candidate in filtered)
    return min(filtered, key=lambda candidate: abs(candidate["bn_result"]["p_yes"] - median_score))


def _build_demo_cases(bn, urgency_thresholds):
    pima_candidates = [
        _real_demo_candidate(
            case,
            bn,
            urgency_thresholds,
            source_name=PIMA_HOLDOUT_INFO["dataset"],
            source_role=PIMA_HOLDOUT_INFO["evaluation_role"],
        )
        for case in PIMA_HOLDOUT_CASES
    ]
    pima_candidates = [candidate for candidate in pima_candidates if candidate is not None]
    primary_candidates = [
        _real_demo_candidate(
            case,
            bn,
            urgency_thresholds,
            source_name=PRIMARY_EVAL_INFO["dataset"],
            source_role=PRIMARY_EVAL_INFO["evaluation_role"],
        )
        for case in PRIMARY_EVAL_CASES
    ]
    primary_candidates = [candidate for candidate in primary_candidates if candidate is not None]

    demo_cases = []
    for decision in ("DoNothing", "MonitorHome", "SeeGP", "SeeDoctor"):
        candidate = _pick_median_demo_case(pima_candidates, decision, model_variant="full_bn")
        if candidate is not None:
            candidate = dict(candidate)
            candidate["name"] = f"Real Holdout Case - {decision} ({candidate['source_case_id']})"
            demo_cases.append(candidate)

    observed_only_candidate = _pick_median_demo_case(primary_candidates, "MonitorHome", model_variant="observed_only_bn")
    if observed_only_candidate is not None:
        observed_only_candidate = dict(observed_only_candidate)
        observed_only_candidate["name"] = f"Real External Observed-Only Case ({observed_only_candidate['source_case_id']})"
        demo_cases.append(observed_only_candidate)

    demo_cases.append(
        {
            "name": "Illustrative Abstention Case",
            "inputs": (130, 33.0, 40, None, True),
            "constraints": {"low_confidence": True},
            "source_type": "illustrative_case",
            "source_dataset": None,
            "source_role": "illustrative_walkthrough_only",
            "source_case_id": None,
            "true_label": None,
            "bn_result": None,
            "coord": None,
        }
    )
    return demo_cases


def build_validation_policy_metadata(metrics_block, scope="primary_validation", reference_role="requested_runtime_path"):
    note = (
        "Validation metrics use thresholds selected on the disjoint Pima validation split and should not be conflated with BRFSS fairness-policy thresholds. External Mustafa validation reflects the partial-observation deployment path rather than the complete-evidence BN path."
        if scope == "primary_validation"
        else (
            "Internal holdout metrics use thresholds selected on the disjoint Pima validation split and reflect the currently requested runtime path on the Pima holdout, separately from BRFSS fairness-policy thresholds."
            if reference_role != "complete_evidence_reference"
            else "Internal holdout metrics use thresholds selected on the disjoint Pima validation split and serve as the fixed complete-evidence BN reference, separately from BRFSS fairness-policy thresholds."
        )
    )
    thresholds = metrics_block.get("validation_selected_thresholds", {})
    return {
        "policy_type": "validation_selected_variant_thresholds",
        "thresholds": thresholds,
        "model_variant": metrics_block.get("model_variant"),
        "scope": scope,
        "reference_role": reference_role,
        "note": note,
    }


def build_metric_interpretation(evaluation_info, metrics_block):
    interpretation = {
        "sample_design": evaluation_info.get("sample_design"),
        "prevalence_representative": evaluation_info.get("prevalence_representative"),
        "recommended_primary_metrics": ["auc", "pr_auc", "brier", "coverage_adjusted_metrics"],
    }
    if evaluation_info.get("prevalence_representative") is False:
        interpretation["prevalence_sensitive_metrics_caveat"] = evaluation_info.get(
            "metric_caveat",
            "Accuracy, PPV, and related thresholded rates are computed on a balanced audit sample and should not be read as deployment-prevalence performance.",
        )
        interpretation["thresholded_metrics_context"] = "balanced_case_control_audit_sample"
    else:
        interpretation["thresholded_metrics_context"] = "evaluation_sample"
    if metrics_block.get("coverage_metrics"):
        interpretation["coverage_note"] = metrics_block["coverage_metrics"].get("note")
    return interpretation


def build_evaluation_alignment(risk_model):
    if risk_model == "full_bn":
        note = "Both the primary evaluation and the internal holdout are forced onto the complete-evidence BN path. External Mustafa results still reflect a partial-observation feature set, but the runtime path is explicitly overridden to full_bn for analysis."
    elif risk_model == "observed_only_bn":
        note = "The requested observed_only_bn override forces both the primary evaluation and the internal holdout onto the observed-only fallback path. A separate internal_complete_evidence_metrics block is exported as the actual complete-evidence BN reference."
    else:
        note = "The complete-evidence BN path is represented by internal_complete_evidence_metrics, while the external Mustafa validation measures the partial-observation deployment/fallback pathway because glucose and family-history are unavailable there."
    return {
        "requested_risk_model": risk_model,
        "primary_complete_evidence_reference": "internal_complete_evidence_metrics",
        "requested_model_internal_reference": "internal_holdout_metrics",
        "external_partial_observation_reference": "metrics",
        "note": note,
    }


def build_mdp_followup_trajectory(coord, bn_result, user_constraints=None, has_glucose_observation=False, horizon=7):
    decision = coord["optimal_decision"]
    risk_tier = coord["risk_tier"]

    if decision == "DoNothing":
        return {
            "trajectory": [],
            "initial_state": None,
            "note": "Coordinator selected DoNothing, so no MDP representative follow-up trajectory is generated.",
            "followup_policy_context": None,
            "policy_iterations": None,
        }

    if decision == "RequestMoreEvidence":
        return {
            "trajectory": [],
            "initial_state": None,
            "note": "The diagnostic layer abstained because evidence was insufficient for either the primary BN path or the observed-only fallback path. No MDP representative trajectory is generated until additional measurements are collected.",
            "followup_policy_context": None,
            "policy_iterations": None,
        }

    if decision in {"SeeGP", "SeeDoctor"}:
        return {
            "trajectory": [],
            "initial_state": None,
            "note": f"Coordinator selected {decision}, so the immediate clinical escalation stands without an MDP representative follow-up trajectory.",
            "followup_policy_context": None,
            "policy_iterations": None,
        }

    tests_done = 1 if has_glucose_observation else 0
    init_state = encode_state(risk_tier, tests_done, 0, 0)
    followup_policy_context = _build_followup_policy_context(
        bn_result,
        coord,
        constraints=user_constraints,
        has_glucose_observation=has_glucose_observation,
    )
    T_case, R_case = build_transitions_rewards(followup_context=followup_policy_context)
    _, pi_case, case_iters = value_iteration(T_case, R_case)
    return {
        "trajectory": extract_representative_trajectory(pi_case, T_case, init_state, horizon=horizon),
        "initial_state": init_state,
        "note": "MDP representative follow-up trajectory starts after the coordinator's MonitorHome decision, carries forward whether glucose has already been observed, and conditions the downstream policy on the upstream continuous risk estimate, route confidence, and user constraints. It is a most-likely policy rollout, not a patient-specific guaranteed care plan.",
        "followup_policy_context": followup_policy_context,
        "policy_iterations": int(case_iters),
    }
def run_full_pipeline(
    verbose=True,
    fairness_mode="observed_only_equalized_fnr",
    risk_model="auto",
    learn_urgency=False,
):
    if risk_model not in SUPPORTED_RISK_MODELS:
        raise ValueError(f"Unsupported risk model: {risk_model}")
    if verbose:
        print("=" * 65)
        print("  DiabetesGuard - CS3263 Project: Full System Run")
        print("=" * 65)

    if verbose:
        print("\n[MDP] Building transition/reward matrices...")
    T_mat, R_mat = build_transitions_rewards()
    V_star, pi_star, iters = value_iteration(T_mat, R_mat)
    if verbose:
        print(f"  Reference Value Iteration converged in {iters} iterations (gamma={GAMMA})")
        print(f"  Reference V*(first 8 states): {[round(float(v), 2) for v in V_star[:8]]}")
        print(f"  Reference policy (first 8): {[ACTION_NAMES[p] for p in pi_star[:8]]}")

    if verbose:
        print("\n" + "-" * 65)
        print("[Evaluation] BN Performance on Primary Validation Set")
        print("-" * 65)
    bn = BayesianNetwork(risk_model=risk_model)
    complete_reference_bn = BayesianNetwork(risk_model="full_bn")
    metrics = evaluate_bn(bn, PRIMARY_EVAL_CASES)
    metrics["evaluation_info"] = PRIMARY_EVAL_INFO
    metrics["classification_policy"] = build_validation_policy_metadata(metrics, scope="primary_validation")
    metrics["metric_interpretation"] = build_metric_interpretation(PRIMARY_EVAL_INFO, metrics)
    internal_metrics = evaluate_bn(bn, PIMA_HOLDOUT_CASES)
    internal_metrics["evaluation_info"] = PIMA_HOLDOUT_INFO
    internal_metrics["classification_policy"] = build_validation_policy_metadata(
        internal_metrics,
        scope="internal_holdout",
        reference_role="requested_runtime_path",
    )
    internal_metrics["metric_interpretation"] = build_metric_interpretation(PIMA_HOLDOUT_INFO, internal_metrics)
    internal_complete_metrics = evaluate_bn(complete_reference_bn, PIMA_HOLDOUT_CASES)
    internal_complete_metrics["evaluation_info"] = {
        **PIMA_HOLDOUT_INFO,
        "evaluation_role": "internal_complete_evidence_reference",
        "note": "This block is the fixed complete-evidence BN reference, independent of any explicit risk-model override used for the main run.",
    }
    internal_complete_metrics["classification_policy"] = build_validation_policy_metadata(
        internal_complete_metrics,
        scope="internal_holdout",
        reference_role="complete_evidence_reference",
    )
    internal_complete_metrics["metric_interpretation"] = build_metric_interpretation(internal_complete_metrics["evaluation_info"], internal_complete_metrics)

    urgency_fn_cost = 1.0
    urgency_fp_cost = 1.0
    if learn_urgency:
        urgency_default_summary = _coordinator_escalation_summary(
            PIMA_HOLDOUT_CASES,
            bn,
            URGENCY_THRESHOLDS,
            fn_cost=urgency_fn_cost,
            fp_cost=urgency_fp_cost,
        )
        urgency_selection = calibrate_urgency_thresholds(
            urgency_default_summary["score_label_pairs"],
            baseline_thresholds=URGENCY_THRESHOLDS,
            fn_cost=urgency_fn_cost,
            fp_cost=urgency_fp_cost,
        )
        urgency_selected_thresholds = [float(v) for v in urgency_selection["selected_thresholds"]]
        urgency_selected_summary = _coordinator_escalation_summary(
            PIMA_HOLDOUT_CASES,
            bn,
            urgency_selected_thresholds,
            fn_cost=urgency_fn_cost,
            fp_cost=urgency_fp_cost,
        )
        urgency_adoption = {
            "adopted_learned_thresholds": bool(urgency_selection.get("adopted_learned_thresholds")),
            "reason": (
                "selected_candidate_improves_repeated_cv_expected_utility_without_losing_default_binary_metrics"
                if urgency_selection.get("adopted_learned_thresholds")
                else "default_thresholds_remained_best_under_repeated_cv_selection_rule"
            ),
            "selection_rule": urgency_selection["selection_rule"],
        }
        urgency_policy = {
            "policy_type": "conservative_repeated_cv_urgency_threshold_selection",
            "selection_protocol": {
                "dataset": PIMA_HOLDOUT_INFO["dataset"],
                "source_block": "PIMA_HOLDOUT_CASES",
                "requested_runtime_path": risk_model,
                "cv_protocol": urgency_selection["cv_protocol"],
                "candidate_space": urgency_selection["candidate_space"],
                "note": "Urgency thresholds are selected from a conservative neighbourhood around the default thresholds using repeated stratified out-of-sample comparison on the Pima holdout. Learned thresholds are adopted only if they preserve the default binary escalation metrics while improving average selected expected utility.",
            },
            "default_thresholds": [float(v) for v in URGENCY_THRESHOLDS],
            "selected_thresholds": [float(v) for v in urgency_selected_thresholds],
            "selection_result": urgency_selection,
            "adoption_decision": urgency_adoption,
            "full_holdout_metrics": {
                "default_thresholds": {k: v for k, v in urgency_default_summary.items() if k != "score_label_pairs"},
                "selected_thresholds": {k: v for k, v in urgency_selected_summary.items() if k != "score_label_pairs"},
            },
            "objective_note": "Selection is baseline-aware rather than accuracy-only: the selected thresholds must match or exceed the default thresholds on repeated-CV mean accuracy, balanced_accuracy, and specificity, and only then are allowed to win via higher repeated-CV mean selected expected utility.",
        }
    else:
        urgency_selected_thresholds = [float(v) for v in URGENCY_THRESHOLDS]
        urgency_selected_summary = _coordinator_escalation_summary(
            PIMA_HOLDOUT_CASES,
            bn,
            urgency_selected_thresholds,
            fn_cost=urgency_fn_cost,
            fp_cost=urgency_fp_cost,
        )
        urgency_adoption = {
            "adopted_learned_thresholds": False,
            "reason": "fixed_optimal_thresholds_applied",
            "selection_rule": "use_fixed_prelearned_optimal_thresholds",
        }
        urgency_policy = {
            "policy_type": "fixed_optimal_urgency_threshold_selection",
            "selection_protocol": {
                "dataset": PIMA_HOLDOUT_INFO["dataset"],
                "source_block": "PIMA_HOLDOUT_CASES",
                "requested_runtime_path": risk_model,
                "cv_protocol": None,
                "candidate_space": None,
                "note": "Urgency thresholds are fixed to pre-learned optimal values.",
            },
            "default_thresholds": [float(v) for v in URGENCY_THRESHOLDS],
            "selected_thresholds": [float(v) for v in urgency_selected_thresholds],
            "selection_result": None,
            "adoption_decision": urgency_adoption,
            "full_holdout_metrics": {
                "default_thresholds": {k: v for k, v in urgency_selected_summary.items() if k != "score_label_pairs"},
                "selected_thresholds": {k: v for k, v in urgency_selected_summary.items() if k != "score_label_pairs"},
            },
            "objective_note": "Using pre-identified optimal thresholds without dynamic active learning.",
        }

    if verbose:
        print(f"  Dataset: {PRIMARY_EVAL_INFO['dataset']}")
        print(f"  Role:    {PRIMARY_EVAL_INFO['evaluation_role']}")
        print(f"  Indep.:  {'Yes' if PRIMARY_EVAL_INFO['independent'] else 'No'}")
        if "note" in PRIMARY_EVAL_INFO:
            print(f"  Note:    {PRIMARY_EVAL_INFO['note']}")
        print(f"  Eval alignment: {build_evaluation_alignment(risk_model)['note']}")
        print(f"  Risk model request: {risk_model}")
        if risk_model != "auto":
            print("  Warning: explicit risk-model selection bypasses the default auto abstention/route-selection safety policy.")
        print(f"  Model variant used: {metrics['model_variant']}")
        print(f"  Thresholds: {metrics['validation_selected_thresholds']}")
        if learn_urgency:
            print(
                "  Urgency thresholds: "
                f"default={urgency_policy['default_thresholds']} -> active={urgency_policy['selected_thresholds']}"
            )
            print(
                "  Urgency adoption: "
                f"{'LEARNED' if urgency_policy['adoption_decision']['adopted_learned_thresholds'] else 'DEFAULT FALLBACK'}"
            )
            print(
                "  Urgency repeated-CV mean: "
                f"default Acc={urgency_policy['selection_result']['baseline_record']['cv_mean_metrics']['accuracy']:.1%}, "
                f"active Acc={urgency_policy['selection_result']['selected_record']['cv_mean_metrics']['accuracy']:.1%}, "
                f"default EU={urgency_policy['selection_result']['baseline_record']['cv_mean_metrics']['avg_selected_eu']:.2f}, "
                f"active EU={urgency_policy['selection_result']['selected_record']['cv_mean_metrics']['avg_selected_eu']:.2f}"
            )
            print(
                "  Urgency holdout summary: "
                f"default Acc={urgency_policy['full_holdout_metrics']['default_thresholds']['accuracy']:.1%}, "
                f"active Acc={urgency_policy['full_holdout_metrics']['selected_thresholds']['accuracy']:.1%}, "
                f"default EU={urgency_policy['full_holdout_metrics']['default_thresholds']['avg_selected_eu']:.2f}, "
                f"active EU={urgency_policy['full_holdout_metrics']['selected_thresholds']['avg_selected_eu']:.2f}"
            )
        else:
            print(
                "  Urgency thresholds: "
                f"fixed_optimal={urgency_policy['selected_thresholds']}"
            )
            print(
                "  Urgency adoption: FIXED OPTIMAL"
            )
            print(
                "  Urgency holdout summary: "
                f"Acc={urgency_policy['full_holdout_metrics']['selected_thresholds']['accuracy']:.1%}, "
                f"EU={urgency_policy['full_holdout_metrics']['selected_thresholds']['avg_selected_eu']:.2f}"
            )
        if metrics.get("metric_interpretation", {}).get("prevalence_sensitive_metrics_caveat"):
            print(f"  Metric caveat: {metrics['metric_interpretation']['prevalence_sensitive_metrics_caveat']}")
        cm = metrics["confusion_matrix"]
        print("\n  Confusion Matrix (validation-selected threshold):")
        print("                 Pred=No   Pred=Yes")
        print(f"  Actual=No        {cm[0][0]:3d}       {cm[0][1]:3d}")
        print(f"  Actual=Yes       {cm[1][0]:3d}       {cm[1][1]:3d}")
        print(f"\n  Accuracy:    {metrics['accuracy']:.1%}")
        print(f"  Sensitivity: {metrics['sensitivity']:.1%}")
        print(f"  Specificity: {metrics['specificity']:.1%}")
        print(f"  Precision:   {metrics['ppv']:.1%}")
        print(f"  AUC:         {metrics['auc']:.3f}")
        print(f"  PR-AUC:      {metrics['pr_auc']:.3f}")
        print(f"  Brier:       {metrics['brier']:.3f}")
        print(f"  Unique scores: {metrics['unique_score_count']}")
        if "coverage_metrics" in metrics:
            print(
                "  Coverage:    "
                f"{metrics['coverage_metrics']['coverage']:.1%} "
                f"(scoreable {metrics['coverage_metrics']['scoreable_cases']}/{metrics['coverage_metrics']['total_cases']})"
            )
            print(
                "  End-to-end:  "
                f"Acc={metrics['coverage_adjusted_metrics']['accuracy']:.1%}  "
                f"Sens={metrics['coverage_adjusted_metrics']['sensitivity']:.1%}  "
                f"Spec={metrics['coverage_adjusted_metrics']['specificity']:.1%}"
            )
        print("\n  Per-case results:")
        for c in metrics["per_case"]:
            flag = "OK" if c["pred"] == c["true"] else "!!"
            print(
                f"  [{flag}] {c['name']:<32} P(T2DM)={c['p_yes']:.1%}  "
                f"Pred={'Yes' if c['pred'] else 'No ':3}  "
                f"True={'Yes' if c['true'] else 'No'}"
            )

    if verbose:
        print("\n" + "-" * 65)
        print("[Ablation] Structured BN vs Naive Bayes (Primary Validation Set)")
        print("-" * 65)
    nb = ablation_study(PRIMARY_EVAL_CASES)
    if verbose:
        acc_delta = metrics["accuracy"] - nb["accuracy"]
        sens_delta = metrics["sensitivity"] - nb["sensitivity"]
        spec_delta = metrics["specificity"] - nb["specificity"]
        print("  Metric         Naive Bayes    Structured BN  Delta")
        print(f"  Accuracy       {nb['accuracy']:.1%}          {metrics['accuracy']:.1%}          {acc_delta:+.1%}")
        print(f"  Sensitivity    {nb['sensitivity']:.1%}          {metrics['sensitivity']:.1%}          {sens_delta:+.1%}")
        print(f"  Specificity    {nb['specificity']:.1%}          {metrics['specificity']:.1%}          {spec_delta:+.1%}")
        print("\n  Internal sanity-check set:")
        print(f"  Dataset: {PIMA_HOLDOUT_INFO['dataset']}")
        print(f"  Role:    {PIMA_HOLDOUT_INFO['evaluation_role']}")
        print(f"  Indep.:  {'Yes' if PIMA_HOLDOUT_INFO['independent'] else 'No'}")
        print(f"  Accuracy:    {internal_metrics['accuracy']:.1%}")
        print(f"  Sensitivity: {internal_metrics['sensitivity']:.1%}")
        print(f"  Specificity: {internal_metrics['specificity']:.1%}")
        print(f"  AUC / PR-AUC:{internal_metrics['auc']:.3f} / {internal_metrics['pr_auc']:.3f}")
        if internal_metrics.get("metric_interpretation", {}).get("prevalence_sensitive_metrics_caveat"):
            print(f"  Metric caveat: {internal_metrics['metric_interpretation']['prevalence_sensitive_metrics_caveat']}")
        if risk_model != "full_bn":
            print(
                "  Complete-evidence reference (fixed full_bn): "
                f"AUC / PR-AUC {internal_complete_metrics['auc']:.3f} / {internal_complete_metrics['pr_auc']:.3f}"
            )
            if internal_complete_metrics.get("metric_interpretation", {}).get("prevalence_sensitive_metrics_caveat"):
                print(
                    "  Complete-evidence caveat: "
                    f"{internal_complete_metrics['metric_interpretation']['prevalence_sensitive_metrics_caveat']}"
                )

    if verbose:
        print("\n" + "-" * 65)
        print("[Responsible AI] Fairness - FNR/FPR parity ratios with coverage guardrail")
        print("-" * 65)
    fairness = fairness_analysis(
        bn,
        primary_mode=fairness_mode,
    )
    if verbose:
        for group, vals in fairness["groups"].items():
            print(f"  {group:<20}  FNR={vals['fnr']:.1%}  FPR={vals['fpr']:.1%}")
        if "seed_aggregation" in fairness:
            print(
                "\n  Seed-aggregated final-audit mean fairness summary: "
                f"FNR gap={fairness.get('fnr_disparity', 0.0):.1%}  "
                f"FNR ratio={fairness.get('fnr_parity_ratio', 0.0):.3f}  "
                f"FPR ratio={fairness.get('fpr_parity_ratio', 0.0):.3f}"
            )
            primary = fairness.get("primary_fnr_assessment", {})
            print(
                "  Primary fairness indicator "
                f"({primary.get('metric', 'fnr_disparity')} <= {primary.get('target_max', 0.15):.0%} project target): "
                f"{'MEETS' if primary.get('meets_target') else 'DOES NOT MEET'}"
            )
            stress = fairness.get("additional_robustness_stress_test", {})
            print(
                "  Additional robustness stress test "
                "(dual FNR/FPR lower-tail parity-ratio guardrails + coverage): "
                f"{'PASS' if stress.get('pass') else 'FAIL'}"
            )
        else:
            print(
                "\n  Fairness summary: "
                f"FNR gap={fairness['fnr_disparity']:.1%}  "
                f"FNR ratio={fairness.get('fnr_parity_ratio', 0.0):.3f}  "
                f"FPR ratio={fairness.get('fpr_parity_ratio', 0.0):.3f}  "
                f"(FPR gap={fairness['fpr_disparity']:.1%})"
            )
            primary = fairness.get("primary_fnr_assessment", {})
            print(
                "  Primary fairness indicator "
                f"({primary.get('metric', 'fnr_disparity')} <= {primary.get('target_max', 0.15):.0%} project target): "
                f"{'MEETS' if primary.get('meets_target') else 'DOES NOT MEET'}"
            )
            stress = fairness.get("additional_robustness_stress_test", {})
            print(
                "  Additional robustness stress test "
                "(dual parity-ratio guardrails + coverage): "
                f"{'PASS' if stress.get('pass') else 'FAIL'}"
            )
        print(f"  Fairness mode: {fairness.get('fairness_mode', fairness_mode)}")
        if fairness.get("fairness_target_context", {}).get("note"):
            print(f"  Target note: {fairness['fairness_target_context']['note']}")
        if fairness.get("thresholds"):
            print("  Note: Fairness uses BRFSS subgroup-specific thresholds and is reported separately from external validation metrics.")
        if "overall_metadata" in fairness:
            print(f"  Fairness sample: {fairness['overall_metadata']['sample_design_label']}")
        if "overall" in fairness:
            print(
                "  Fairness balanced-sample overall: "
                f"Acc={fairness['overall']['accuracy']:.1%}  "
                f"Sens={fairness['overall']['sensitivity']:.1%}  "
                f"Spec={fairness['overall']['specificity']:.1%}  "
                f"BalAcc={fairness['overall']['balanced_accuracy']:.1%}"
            )
        if "deployment_missingness_audit" in fairness and "overall" in fairness["deployment_missingness_audit"]:
            missing_audit = fairness["deployment_missingness_audit"]["overall"]
            print(
                "  Deployment scoreability: "
                f"{missing_audit['observed_feature_coverage']:.1%} overall  "
                f"(pos {missing_audit['observed_feature_positive_coverage']:.1%}, "
                f"neg {missing_audit['observed_feature_negative_coverage']:.1%})"
            )
        if "coverage_guardrail" in fairness and fairness["coverage_guardrail"].get("applied"):
            guardrail = fairness["coverage_guardrail"]
            print(
                "  Coverage guardrail: "
                f"{'PASS' if guardrail['pass'] else 'FAIL'}  "
                f"(min subgroup scoreable coverage {guardrail['minimum_group_coverage']:.1%} vs target {guardrail['min_required_group_coverage']:.1%})"
            )
        if "thresholds" in fairness:
            print(f"  Group thresholds: {fairness['thresholds']}")
        if fairness.get("threshold_selection", {}).get("selected_candidate"):
            print(f"  Threshold candidate: {fairness['threshold_selection']['selected_candidate']}")
        dev_summary = fairness.get("development_summary") or fairness.get("repeat_summary")
        if dev_summary:
            if "seed_aggregation" in fairness:
                repeat_disp = dev_summary["per_seed_final_audit_fnr_disparity"]
                repeat_fpr = dev_summary["per_seed_final_audit_fpr_disparity"]
                repeat_ratio = dev_summary.get("per_seed_final_audit_fnr_parity_ratio")
                repeat_fpr_ratio = dev_summary.get("per_seed_final_audit_fpr_parity_ratio")
                repeat_bal = dev_summary["per_seed_final_audit_balanced_accuracy"]
                print(
                    "  Seed summary: "
                    f"mean FNR ratio={repeat_ratio['mean']:.3f}  "
                    f"q02.5 FNR ratio={repeat_ratio['q025']:.3f}  "
                    f"q02.5 FPR ratio={repeat_fpr_ratio['q025']:.3f}  "
                    f"pass rate={dev_summary['pass_rate_at_target']:.1%}  "
                    f"mean bal acc={repeat_bal['mean']:.1%}"
                )
                print(
                    "  Auxiliary gap summary: "
                    f"mean FNR gap={repeat_disp['mean']:.1%}  "
                    f"q97.5 FNR gap={repeat_disp['q975']:.1%}  "
                    f"q97.5 FPR gap={repeat_fpr['q975']:.1%}"
                )
            else:
                repeat_disp = dev_summary["per_repeat_fnr_disparity"]
                repeat_fpr = dev_summary.get("per_repeat_fpr_disparity")
                repeat_ratio = dev_summary.get("per_repeat_fnr_parity_ratio")
                repeat_fpr_ratio = dev_summary.get("per_repeat_fpr_parity_ratio")
                repeat_bal = dev_summary["per_repeat_balanced_accuracy"]
                repeat_fpr_text = "" if repeat_fpr is None else f"q97.5 FPR gap={repeat_fpr['q975']:.1%}  "
                repeat_fpr_ratio_text = "" if repeat_fpr_ratio is None else f"q02.5 FPR ratio={repeat_fpr_ratio['q025']:.3f}  "
                print(
                    "  Development summary: "
                    f"mean FNR ratio={repeat_ratio['mean']:.3f}  "
                    f"q02.5 FNR ratio={repeat_ratio['q025']:.3f}  "
                    f"{repeat_fpr_ratio_text}"
                    f"mean bal acc={repeat_bal['mean']:.1%}"
                )
                print(
                    "  Auxiliary gap summary: "
                    f"mean FNR gap={repeat_disp['mean']:.1%}  "
                    f"q97.5 FNR gap={repeat_disp['q975']:.1%}  "
                    f"{repeat_fpr_text}".rstrip()
                )
        if "selection_audit_result" in fairness:
            if "summary" in fairness["selection_audit_result"]:
                print(
                    "  Selection audit mean ratios: "
                    f"FNR={fairness['selection_audit_result'].get('fnr_parity_ratio', 0.0):.3f}  "
                    f"FPR={fairness['selection_audit_result'].get('fpr_parity_ratio', 0.0):.3f}"
                )
            else:
                print(
                    "  Selection audit ratios: "
                    f"FNR={fairness['selection_audit_result'].get('fnr_parity_ratio', 0.0):.3f}  "
                    f"FPR={fairness['selection_audit_result'].get('fpr_parity_ratio', 0.0):.3f}"
                )
        if "statistical_inference" in fairness:
            bootstrap = fairness["statistical_inference"].get("bootstrap", {})
            if "final_audit_mean_fnr_parity_ratio" in bootstrap:
                ci = bootstrap["final_audit_mean_fnr_parity_ratio"]
                fpr_ci = bootstrap.get("final_audit_mean_fpr_parity_ratio")
                print(f"  Bootstrap CI (mean FNR ratio): {ci['ci_lower']:.3f} - {ci['ci_upper']:.3f}")
                if fpr_ci:
                    print(f"  Bootstrap CI (mean FPR ratio): {fpr_ci['ci_lower']:.3f} - {fpr_ci['ci_upper']:.3f}")
            elif "final_audit_mean_fnr_disparity" in bootstrap:
                ci = bootstrap["final_audit_mean_fnr_disparity"]
                fpr_ci = bootstrap.get("final_audit_mean_fpr_disparity")
                print(f"  Bootstrap CI (mean FNR gap): {ci['ci_lower']:.1%} - {ci['ci_upper']:.1%}")
                if fpr_ci:
                    print(f"  Bootstrap CI (mean FPR gap): {fpr_ci['ci_lower']:.1%} - {fpr_ci['ci_upper']:.1%}")
            perm = fairness["statistical_inference"].get("permutation_test")
            if perm:
                print(f"  Permutation test p-value: {perm['p_value']:.4f}")
        if fairness.get("stability_diagnostics", {}).get("worst_final_audit_seeds"):
            worst = fairness["stability_diagnostics"]["worst_final_audit_seeds"][0]
            print(
                "  Worst seed: "
                f"{worst['seed']}  composite={worst['composite_disparity']:.1%}  "
                f"max FNR group={worst['max_fnr_group']}  max FPR group={worst['max_fpr_group']}"
            )
    if verbose:
        print("\n" + "-" * 65)
        print("[Demo] Patient Pipeline Walkthroughs")
        print("-" * 65)

    demo_patients = _build_demo_cases(bn, urgency_selected_thresholds)

    demo_results = {}
    for demo_case in demo_patients:
        name = demo_case["name"]
        g, b, a, bp, fh = demo_case["inputs"]
        constraints = demo_case["constraints"]
        if verbose:
            print(f"\n{'='*60}")
            print(f"  PATIENT: {name}")
            print(f"{'='*60}")
            print(f"  Inputs: Glucose={g}, BMI={b}, Age={a}, BP={bp}, FamilyHx={fh}")
            if demo_case["source_type"] == "real_case":
                print(
                    f"  Source: {demo_case['source_dataset']} / {demo_case['source_role']} / "
                    f"{demo_case['source_case_id']} / TrueLabel={demo_case['true_label']}"
                )
            else:
                print("  Source: Illustrative walkthrough only (not a directly sampled evaluation case)")

        if demo_case["bn_result"] is not None:
            evidence = bn.discretise(glucose=g, bmi=b, age=a, bp_diastolic=bp, family_hx=fh)
            bn_result = bn.infer(evidence)
        else:
            evidence = bn.discretise(glucose=g, bmi=b, age=a, bp_diastolic=bp, family_hx=fh)
            bn_result = bn.infer(evidence)
        if verbose:
            if bn_result.get("status") == "insufficient_evidence":
                print(
                    "\n  [Agent 1 - BN] "
                    f"Abstained  Confidence={bn_result['confidence']}  Model={bn_result['model_variant']}"
                )
                print(f"    Reason: {bn_result['recommended_next_step']}")
            else:
                print(f"\n  [Agent 1 - BN] P(T2DM=Yes)={bn_result['p_yes']:.1%}  Confidence={bn_result['confidence']}  Model={bn_result['model_variant']}")
                for d in bn_result["top_drivers"]:
                    print(f"    Driver: {d['feature']} (impact +{d['impact']:.1%})")

        if bn_result.get("status") == "insufficient_evidence":
            coord = {
                "optimal_decision": "RequestMoreEvidence",
                "action": bn_result["recommended_next_step"],
                "urgency": "Deferred",
                "eu_scores": {},
                "eu_optimal": None,
                "risk_tier": None,
            }
        else:
            coord = coordinator_agent(bn_result["p_yes"], constraints, thresholds=urgency_selected_thresholds)
        if verbose:
            print(f"\n  [Agent 2 - ID] Urgency={coord['urgency']}  Decision={coord['optimal_decision']}  EU={coord['eu_optimal']}")
            print(f"    Action: {coord['action']}")

        trajectory_bundle = build_mdp_followup_trajectory(
            coord,
            bn_result,
            user_constraints=constraints,
            has_glucose_observation=(g is not None),
            horizon=7,
        )
        trajectory = trajectory_bundle["trajectory"]
        if verbose:
            print("\n  [Agent 3 - MDP Representative Trajectory]")
            print(f"    {trajectory_bundle['note']}")
            for step in trajectory:
                print(f"    Day {step['day']}: {step['state']}  -> {step['action']}")

        demo_results[name] = {
            "bn": bn_result,
            "coordinator": coord,
            "source_type": demo_case["source_type"],
            "source_dataset": demo_case["source_dataset"],
            "source_role": demo_case["source_role"],
            "source_case_id": demo_case["source_case_id"],
            "true_label": demo_case["true_label"],
            "representative_trajectory": trajectory,
            "trajectory_note": trajectory_bundle["note"],
            "initial_state": trajectory_bundle["initial_state"],
            "followup_policy_context": trajectory_bundle["followup_policy_context"],
            "policy_iterations": trajectory_bundle["policy_iterations"],
        }

    if verbose:
        print("\n" + "-" * 65)
        print("[OOD Validation] Mustafa Dataset (BMI+Age+BP only, Glucose marginalised)")
        print("-" * 65)
    if PRIMARY_EVAL_INFO["dataset"] == "Mustafa_iammustafatz":
        ood = {
            "skipped": True,
            "reason": "Mustafa external dataset is already being used as the primary validation set.",
        }
    else:
        ood = evaluate_ood_mustafa(bn, MUSTAFA_PATH)
    if verbose:
        if ood.get("skipped"):
            print(f"  Skipped: {ood['reason']}")
        elif "error" not in ood:
            print(f"  AUC:         {ood['auc']:.3f}")
            print(f"  Accuracy:    {ood['accuracy']:.1%}")
            print(f"  Sensitivity: {ood['sensitivity']:.1%}")
            print(f"  Specificity: {ood['specificity']:.1%}")
            print(f"  CM: TP={ood['tp']} TN={ood['tn']} FP={ood['fp']} FN={ood['fn']}")
            if ood.get("metric_interpretation", {}).get("prevalence_sensitive_metrics_caveat"):
                print(f"  Metric caveat: {ood['metric_interpretation']['prevalence_sensitive_metrics_caveat']}")
        else:
            print(f"  Skipped: {ood['error']}")

    export = {
        "model_variant": risk_model,
        "architecture": bn.get_architecture_profile(),
        "evaluation_alignment": build_evaluation_alignment(risk_model),
        "risk_model_registry": bn.get_model_registry(),
        "threshold_table": {
            "validation_selected_global_thresholds": bn.get_threshold_table(),
            "fairness_thresholds": fairness.get("thresholds"),
            "default_urgency_thresholds": [float(v) for v in URGENCY_THRESHOLDS],
            "urgency_thresholds": urgency_policy["selected_thresholds"],
        },
        "metrics": metrics,
        "internal_holdout_metrics": internal_metrics,
        "internal_complete_evidence_metrics": internal_complete_metrics,
        "ablation": nb,
        "fairness": fairness,
        "reporting_policy": {
            "external_validation_metrics": metrics["classification_policy"],
            "urgency_policy": urgency_policy,
            "fairness_policy": {
                "policy_type": fairness.get("threshold_policy_type", "group_specific_thresholds" if fairness.get("thresholds") else "global_threshold"),
                "thresholds": fairness.get("thresholds"),
                "scope": "BRFSS_fairness_evaluation",
                "deployment_caveat": "Subgroup thresholds are justified only for the audited BRFSS-derived subgroup distribution and should be recalibrated before use under material distribution shift.",
                "note": (
                    "Fairness-policy thresholds are learned on repeated disjoint BRFSS development splits, can be checked on a separate selection audit, and are summarized over multiple untouched final-audit seeds with explicit uncertainty, separately from external validation metrics."
                    if fairness.get("threshold_policy_type") == "seed_aggregated_frozen_group_specific_thresholds"
                    else (
                        "Fairness-policy thresholds are learned on repeated disjoint BRFSS development splits, can be checked on a separate selection audit, and are reported once on an untouched balanced final audit split, separately from external validation metrics."
                        if fairness.get("threshold_policy_type") == "frozen_group_specific_thresholds"
                        else (
                            "Fairness-policy thresholds are re-fit on repeated disjoint BRFSS subgroup calibration splits and reported on disjoint balanced holdout splits, separately from external validation metrics."
                            if fairness.get("threshold_policy_type") == "repeated_group_specific_threshold_procedure"
                            else "Fairness-policy thresholds are fitted on BRFSS subgroup calibration splits and reported on disjoint balanced holdout splits, separately from external validation metrics."
                        )
                    )
                ),
            },
        },
        "mdp_iterations": iters,
        "gamma": GAMMA,
        "ood_mustafa": ood,
        "mdp_reference_policy_note": "Top-level v_star/policy describe the context-free reference MDP. Patient-level follow-up trajectories are re-solved per case using upstream risk and constraint context.",
        "v_star": [round(v, 3) for v in V_star.tolist()],
        "policy": [ACTION_NAMES[p] for p in pi_star.tolist()],
        "demo_results": {
            k: {
                "p_yes": v["bn"]["p_yes"],
                "model_variant": v["bn"]["model_variant"],
                "is_fallback_variant": v["bn"].get("is_fallback_variant"),
                "route_reason": v["bn"].get("route_reason"),
                "source_type": v["source_type"],
                "source_dataset": v["source_dataset"],
                "source_role": v["source_role"],
                "source_case_id": v["source_case_id"],
                "true_label": v["true_label"],
                "urgency": v["coordinator"]["urgency"],
                "decision": v["coordinator"]["optimal_decision"],
                "eu": v["coordinator"]["eu_optimal"],
                "eu_scores": v["coordinator"]["eu_scores"],
                "initial_state": v["initial_state"],
                "followup_policy_context": v["followup_policy_context"],
                "policy_iterations": v["policy_iterations"],
                "trajectory_note": v["trajectory_note"],
                "representative_trajectory": v["representative_trajectory"],
                "plan_note": v["trajectory_note"],
                "plan": v["representative_trajectory"],
            }
            for k, v in demo_results.items()
        },
    }
    return export


def write_results(export, output_path=RESULTS_PATH):
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(export, f, indent=2)
