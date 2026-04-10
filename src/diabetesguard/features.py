from __future__ import annotations

from typing import Dict, List


GLUCOSE_BUCKET_LABELS = ["Low", "Prediabetic", "High", "VeryHigh"]
BMI_BUCKET_LABELS = ["Normal", "Overweight", "Obese_I", "Obese_II"]
AGE_BUCKET_LABELS = ["Young", "MidAdult", "OlderAdult", "Senior"]
BP_BUCKET_LABELS = ["Normal", "Elevated", "High"]
FAMILY_HX_LABELS = ["No", "Yes"]

FEATURE_BUCKET_LABELS: Dict[str, List[str]] = {
    "Glucose": GLUCOSE_BUCKET_LABELS,
    "BMI": BMI_BUCKET_LABELS,
    "Age": AGE_BUCKET_LABELS,
    "BP": BP_BUCKET_LABELS,
    "FamilyHx": FAMILY_HX_LABELS,
}

FEATURE_BUCKET_REPRESENTATIVES = {
    "Glucose": [90.0, 112.5, 140.0, 170.0],
    "BMI": [22.0, 27.5, 32.0, 38.0],
    "Age": [30.0, 42.0, 57.0, 72.0],
    "BP": [70.0, 85.0, 95.0],
}

LOW_RISK_BASELINE_RAW = {
    "Glucose": 90.0,
    "BMI": 22.0,
    "Age": 30.0,
    "BP": 70.0,
}

HIGHBP_TO_DIASTOLIC_PROXY = {0: 68.0, 1: 85.0}

BRFSS_AGE_MIDPOINT = {1: 22, 2: 27, 3: 32, 4: 37, 5: 42, 6: 47, 7: 52, 8: 57, 9: 62, 10: 67, 11: 72, 12: 77, 13: 82}


def bucket_glucose(glucose: float) -> int:
    return 0 if glucose < 100 else (1 if glucose < 126 else (2 if glucose < 156 else 3))


def bucket_bmi(bmi: float) -> int:
    return 0 if bmi < 25 else (1 if bmi < 30 else (2 if bmi < 35 else 3))


def bucket_age(age: float) -> int:
    return 0 if age < 35 else (1 if age < 50 else (2 if age < 65 else 3))


def bucket_bp(bp_diastolic: float) -> int:
    return 0 if bp_diastolic < 80 else (1 if bp_diastolic < 90 else 2)


def family_history_proxy_from_dpf(dpf: float) -> int:
    return 1 if float(dpf) >= 0.5 else 0


def feature_state_size(feature: str) -> int:
    return len(FEATURE_BUCKET_LABELS[feature])


def feature_label(feature: str, idx: int) -> str:
    return FEATURE_BUCKET_LABELS[feature][idx]


def representative_value(feature: str, bucket_idx: int) -> float:
    return float(FEATURE_BUCKET_REPRESENTATIVES[feature][bucket_idx])


def low_risk_raw_value(feature: str) -> float:
    return float(LOW_RISK_BASELINE_RAW[feature])
