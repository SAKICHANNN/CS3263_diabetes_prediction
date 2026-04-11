from __future__ import annotations

import os

import pandas as pd

from .features import bucket_age, bucket_bmi, bucket_bp, bucket_glucose, family_history_proxy_from_dpf
from .paths import PIMA_PATH


PIMA_SPLIT_SEED = 2025
PIMA_VALIDATION_PER_CLASS = 60
PIMA_HOLDOUT_PER_CLASS = 60


def load_pima_modeling_frame(pima_path=PIMA_PATH):
    if not os.path.exists(pima_path):
        raise FileNotFoundError(f"Pima dataset not found: {pima_path}")

    df = pd.read_csv(pima_path)
    required = ["Glucose", "BMI", "BloodPressure", "Age", "DiabetesPedigreeFunction", "Outcome"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Pima dataset missing required columns: {missing}")

    df = df[(df["Glucose"] > 0) & (df["BMI"] > 0) & (df["BloodPressure"] > 0) & (df["Age"] > 0)].copy()
    df["label"] = df["Outcome"].astype(int)
    df["FamilyHxProxy"] = df["DiabetesPedigreeFunction"].apply(family_history_proxy_from_dpf).astype(int)
    df["GlucoseBucket"] = df["Glucose"].apply(bucket_glucose).astype(int)
    df["BMIBucket"] = df["BMI"].apply(bucket_bmi).astype(int)
    df["AgeBucket"] = df["Age"].apply(bucket_age).astype(int)
    df["BPBucket"] = df["BloodPressure"].apply(bucket_bp).astype(int)
    df["BPHigh"] = (df["BloodPressure"] >= 80).astype(int)
    return df


def _split_case_control_pool(pool, n_validation=PIMA_VALIDATION_PER_CLASS, n_holdout=PIMA_HOLDOUT_PER_CLASS):
    holdout = pool.tail(min(n_holdout, len(pool))).copy()
    remaining = pool.iloc[: len(pool) - len(holdout)].copy()
    validation = remaining.tail(min(n_validation, len(remaining))).copy()
    train = remaining.iloc[: len(remaining) - len(validation)].copy()
    return train.reset_index(drop=True), validation.reset_index(drop=True), holdout.reset_index(drop=True)


def split_pima_train_validation_holdout(pima_path=PIMA_PATH):
    df = load_pima_modeling_frame(pima_path)
    pos_pool = df[df["label"] == 1].sample(frac=1.0, random_state=PIMA_SPLIT_SEED).reset_index(drop=True)
    neg_pool = df[df["label"] == 0].sample(frac=1.0, random_state=PIMA_SPLIT_SEED + 1).reset_index(drop=True)

    pos_train, pos_validation, pos_holdout = _split_case_control_pool(pos_pool)
    neg_train, neg_validation, neg_holdout = _split_case_control_pool(neg_pool)

    train = pd.concat([pos_train, neg_train]).sample(frac=1.0, random_state=PIMA_SPLIT_SEED + 10).reset_index(drop=True)
    validation = pd.concat([pos_validation, neg_validation]).sample(frac=1.0, random_state=PIMA_SPLIT_SEED + 11).reset_index(drop=True)
    holdout = pd.concat([pos_holdout, neg_holdout]).sample(frac=1.0, random_state=PIMA_SPLIT_SEED + 12).reset_index(drop=True)

    return {"train": train, "validation": validation, "holdout": holdout}


def pima_frame_to_cases(frame, prefix):
    frame = frame.reset_index(drop=True)
    cases = []
    for i, row in frame.iterrows():
        label = int(row["label"])
        cases.append(
            (
                f"{prefix}#{i:03d}_{'D' if label == 1 else 'N'}",
                float(row["Glucose"]),
                float(row["BMI"]),
                float(row["Age"]),
                float(row["BloodPressure"]),
                bool(int(row["FamilyHxProxy"])),
                label,
            )
        )
    return cases
