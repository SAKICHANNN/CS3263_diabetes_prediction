# End-to-End Flow: Earliest Main-Era vs Current Pipeline

This note contrasts the **documented earliest `main` baseline** (single `diabetesguard.py`, pre-package) with the **current** orchestration in `run_full_pipeline`. Sources: `docs/main_to_current_net_changes.md`, `docs/system_evolution_log_2026-04-10.md`, `docs/report_preparation/old_report_rewrite_map.md`, and `src/diabetesguard/pipeline.py` / `bn.py`.

---

## 1. Earliest main-era flow (conceptual)

Characteristics of that baseline (engineering + report narrative):

- **One script** as the program surface; logic not split by subsystem files.
- **One dominant BN story**: complete-evidence-style inference; missing-feature and cross-dataset scenarios were **not** first-class as separate scored pathways.
- **Coordinator / ID**: posterior summarized into **discrete urgency tiers**; downstream framing often read as **tier-initialized** planning.
- **MDP**: described more like **long-horizon patient action planning** rather than an explicitly scoped representative rollout.
- **Evaluation**: **weaker separation** between internal holdout, external validation, complete-evidence reference metrics, and mixed-route honesty.
- **Fairness (early)**: BRFSS work could include a **label-leaky simulation path** (`leakage_sim`); threshold fitting and fairness reporting were **not cleanly layered** (see evolution log).
- **Imputation**: easier to treat as part of the **primary** missing-data story rather than sensitivity-only.

```mermaid
flowchart TD
  subgraph OldSurface["Program surface"]
    A["Run: diabetesguard.py (monolith)"]
  end

  A --> B["Load / build cases (Pima, demos, BRFSS-style fairness inputs)"]
  B --> C["Single BN inference path\n(variable elimination on one network view)"]
  C --> D["Posterior P(T2DM=Yes)"]
  D --> E["Map to discrete urgency tiers\n(influence diagram framing)"]
  E --> F["Utility-based coordinator action"]
  F --> G{Escalation branch}
  G -->|MonitorHome| H["MDP: value iteration → plan\n(often narrated as longer-term care)"]
  G -->|Other| I["Immediate triage terminal action"]

  B --> J["Evaluation block\n(metrics on validation / mixed reporting)"]
  J --> K["Fairness block\n(early: could include leaky BRFSS simulation)"]

  C -.->|optional| L["Imputation / soft missing handling\n(often central to story)"]
  L -.-> C
```

---

## 2. Current flow (as implemented)

Entry: `python -m src.diabetesguard` → `run_full_pipeline` in `pipeline.py` (default `risk_model="auto"`, `fairness_mode="observed_only_equalized_fnr"`).

**Offline / batch order inside `run_full_pipeline`:**

1. Build **reference** MDP (`build_transitions_rewards` without case context, `value_iteration`) → exports global `V*`, `policy` as **context-free reference** only.
2. Construct `BayesianNetwork(risk_model)` and a **fixed** `BayesianNetwork(risk_model="full_bn")` for reference-only metrics.
3. **Primary validation** metrics: `evaluate_bn(bn, PRIMARY_EVAL_CASES)`.
4. **Internal holdout** (requested runtime path): `evaluate_bn(bn, PIMA_HOLDOUT_CASES)`.
5. **Internal complete-evidence reference** (always `full_bn`): `evaluate_bn(complete_reference_bn, PIMA_HOLDOUT_CASES)`.
6. **Urgency threshold selection**: `calibrate_urgency_thresholds` on holdout score–label pairs (baseline-aware repeated CV rule).
7. **Ablation**: `ablation_study(PRIMARY_EVAL_CASES)`.
8. **Fairness**: `fairness_analysis(...)` — primary mode `observed_only_equalized_fnr`, nested splits / selection audit / final audit / seed aggregation / uncertainty (per `evaluation.py`); imputation fairness modes optional sensitivity.
9. **Demos**: real holdout / primary cases → per patient `infer` → `coordinator_agent` (continuous EU) → `build_mdp_followup_trajectory` (case-conditioned representative trajectory, only after `MonitorHome`).
10. **OOD**: `evaluate_ood_mustafa` unless Mustafa is already primary validation.
11. Assemble large **JSON export** (`write_results`).

**Per-case inference (`bn.infer` when `risk_model="auto"`):**

- `_resolve_variant`: **full_bn** if complete evidence OR (BMI+Age+BP plus at least one of Glucose/FamilyHx); **observed_only_bn** if only BMI+Age+BP; else **`insufficient_evidence`** abstention.
- Thresholds are **per-variant** validation-selected (`get_threshold_table`).

```mermaid
flowchart TD
  subgraph NewSurface["Program surface"]
    S["Run: python -m src.diabetesguard"]
  end

  S --> M0["Reference MDP: T,R + VI\n(context-free V*, pi*)"]
  M0 --> BN["BayesianNetwork(risk_model)"]

  BN --> E1["evaluate_bn → PRIMARY_EVAL_CASES"]
  E1 --> E2["evaluate_bn → PIMA_HOLDOUT\n(requested runtime path)"]
  E2 --> E3["evaluate_bn → PIMA_HOLDOUT\n(fixed full_bn reference only)"]
  E3 --> UT["calibrate_urgency_thresholds\n(holdout, baseline-aware CV)"]
  UT --> AB["ablation_study"]
  AB --> FA["fairness_analysis\n(observed_only_equalized_fnr + layered audit)"]
  FA --> DM["demo walkthroughs:\ninfer → coordinator → case MDP trajectory"]
  DM --> OOD["evaluate_ood_mustafa (if not redundant)"]
  OOD --> OUT["JSON export: metrics, policies, fairness, demos, OOD"]
```

```mermaid
flowchart LR
  subgraph PerCase["Per patient (runtime path)"]
    DIS["discretise()"] --> RV{"_resolve_variant (auto)"}
    RV -->|full evidence or partial + Glu/FHx| FB["_infer_full_bn"]
    RV -->|BMI+Age+BP only| OO["_infer_observed_only"]
    RV -->|neither path justified| AB["insufficient_evidence\nRequestMoreEvidence"]
    FB --> CO["coordinator_agent\n(continuous EU over p_yes)"]
    OO --> CO
    AB --> RM["Pipeline maps to\nRequestMoreEvidence / Deferred"]
    CO --> MDPC["build_mdp_followup_trajectory\n(if MonitorHome: case VI + representative trajectory)"]
  end
```

---

## 3. One-glance comparison

| Stage | Earliest main-era (documented) | Current |
|--------|----------------------------------|---------|
| Code layout | One monolithic script | Package + `pipeline` orchestration |
| BN | One dominant inference story | `full_bn` / `observed_only_bn` / `auto` + abstain |
| Risk parameters | Hand-tuned narrative | Fitted + split-aware thresholds per variant |
| Coordinator | Tier-centric story | Continuous EU; tiers mainly for `urgency` label |
| MDP | Long-horizon plan framing | Representative trajectory; case-conditioned VI |
| Evaluation | Easier to mix settings | Primary vs holdout vs complete-evidence ref; coverage |
| Fairness | Leaky path existed historically | Observed-only primary; layered audit; no public `leakage_sim` |
| Imputation | Could anchor claims | Sensitivity / robustness; not headline fairness |

---

## 4. File anchors (current implementation)

- Batch order: `run_full_pipeline` in `src/diabetesguard/pipeline.py`.
- Routing and abstention: `BayesianNetwork.infer` and `_resolve_variant` in `src/diabetesguard/bn.py`.
- Fairness orchestration: `fairness_analysis` in `src/diabetesguard/evaluation.py`.
