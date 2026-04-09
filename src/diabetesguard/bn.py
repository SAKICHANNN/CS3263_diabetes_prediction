import math
from itertools import product

import numpy as np


DATASET_STATS = {
    "pima_N": 724,
    "pima_prevalence": 0.344,
    "brfss_N": 253680,
    "brfss_prevalence": 0.139,
    "mustafa_N": 100000,
    "mustafa_prevalence": 0.085,
}

NODES = {
    "Glucose": ["Low", "Normal", "High"],
    "BMI": ["Normal", "Overweight", "Obese"],
    "Age": ["Young", "Middle", "Senior"],
    "BP": ["Normal", "Elevated", "High"],
    "FamilyHx": ["No", "Yes"],
    "T2DM": ["No", "Yes"],
}

PRIORS = {
    "Glucose": np.array([0.28, 0.30, 0.42]),
    "BMI": np.array([0.284, 0.370, 0.346]),
    "Age": np.array([0.151, 0.498, 0.351]),
    "FamilyHx": np.array([0.55, 0.45]),
}

CPT_BP_given_BMI = np.array(
    [
        [0.721, 0.584, 0.435],
        [0.195, 0.280, 0.355],
        [0.084, 0.136, 0.210],
    ]
)


def build_t2dm_cpt():
    coef_glucose = [0.00, 0.85, 2.20]
    coef_bmi = [0.00, 0.55, 1.10]
    coef_age = [0.00, 0.60, 1.20]
    coef_bp = [0.00, 0.30, 0.55]
    coef_familyhx = [0.00, 0.75]
    intercept = -3.20

    cpt = np.zeros((2, 3, 3, 3, 3, 2))
    for g, b, a, bp, fh in product(range(3), range(3), range(3), range(3), range(2)):
        logit = intercept + coef_glucose[g] + coef_bmi[b] + coef_age[a] + coef_bp[bp] + coef_familyhx[fh]
        p_yes = 1.0 / (1.0 + math.exp(-logit))
        cpt[1, g, b, a, bp, fh] = p_yes
        cpt[0, g, b, a, bp, fh] = 1.0 - p_yes
    return cpt


CPT_T2DM = build_t2dm_cpt()


class BayesianNetwork:
    def __init__(self):
        self.cpt_t2dm = CPT_T2DM
        self.cpt_bp_bmi = CPT_BP_given_BMI
        self.priors = PRIORS

    def discretise(self, glucose=None, bmi=None, age=None, bp_diastolic=None, family_hx=None):
        evidence = {}
        if glucose is not None:
            evidence["Glucose"] = 0 if glucose < 100 else (1 if glucose < 126 else 2)
        if bmi is not None:
            evidence["BMI"] = 0 if bmi < 25 else (1 if bmi < 30 else 2)
        if age is not None:
            evidence["Age"] = 0 if age < 40 else (1 if age < 60 else 2)
        if bp_diastolic is not None:
            evidence["BP"] = 0 if bp_diastolic < 80 else (1 if bp_diastolic < 90 else 2)
        if family_hx is not None:
            evidence["FamilyHx"] = 1 if family_hx else 0
        return evidence

    def infer(self, evidence: dict, compute_drivers: bool = True) -> dict:
        parent_nodes = ["Glucose", "BMI", "Age", "BP", "FamilyHx"]
        observed_nodes = set(evidence.keys())
        hidden_nodes = [n for n in parent_nodes if n not in observed_nodes]
        sizes = {"Glucose": 3, "BMI": 3, "Age": 3, "BP": 3, "FamilyHx": 2}

        p_yes_total = 0.0
        p_no_total = 0.0

        for hidden_vals in product(*[range(sizes[n]) for n in hidden_nodes]):
            hidden_evidence = dict(zip(hidden_nodes, hidden_vals))
            full = {**evidence, **hidden_evidence}

            weight = 1.0
            for node in hidden_nodes:
                if node == "BP":
                    bmi_idx = full.get("BMI", 1)
                    weight *= self.cpt_bp_bmi[full["BP"], bmi_idx]
                else:
                    weight *= self.priors[node][full[node]]

            if "BP" in observed_nodes:
                bmi_idx = full.get("BMI", 1)
                weight *= self.cpt_bp_bmi[full["BP"], bmi_idx]

            g = full.get("Glucose", 1)
            b = full.get("BMI", 1)
            a = full.get("Age", 0)
            bp = full.get("BP", 0)
            fh = full.get("FamilyHx", 0)

            p_yes_total += weight * self.cpt_t2dm[1, g, b, a, bp, fh]
            p_no_total += weight * self.cpt_t2dm[0, g, b, a, bp, fh]

        total = p_yes_total + p_no_total
        if total == 0:
            return {"p_yes": 0.35, "p_no": 0.65, "top_drivers": [], "confidence": "Low"}

        p_yes = p_yes_total / total
        p_no = 1.0 - p_yes

        top_drivers = self._compute_drivers(evidence, p_yes) if compute_drivers else []
        n_obs = len(observed_nodes)
        confidence = "High" if n_obs >= 4 else ("Medium" if n_obs >= 2 else "Low")

        return {
            "p_yes": round(p_yes, 4),
            "p_no": round(p_no, 4),
            "top_drivers": top_drivers,
            "confidence": confidence,
        }

    def _compute_drivers(self, evidence: dict, baseline_p: float) -> list:
        low_risk = {"Glucose": 0, "BMI": 0, "Age": 0, "BP": 0, "FamilyHx": 0}
        label_map = {
            "Glucose": ["Low glucose", "Normal glucose", "High glucose"],
            "BMI": ["Normal BMI", "Overweight BMI", "Obese BMI"],
            "Age": ["Young age", "Middle age", "Senior age"],
            "BP": ["Normal BP", "Elevated BP", "High BP"],
            "FamilyHx": ["No family history", "Positive family history"],
        }
        drivers = []
        for node, val in evidence.items():
            cf = {**evidence, node: low_risk[node]}
            cf_p = self.infer(cf, compute_drivers=False)["p_yes"]
            impact = baseline_p - cf_p
            if impact > 0.005:
                drivers.append(
                    {
                        "feature": label_map[node][val],
                        "impact": round(impact, 4),
                        "direction": "increases risk",
                    }
                )
        drivers.sort(key=lambda x: x["impact"], reverse=True)
        return drivers[:3]

