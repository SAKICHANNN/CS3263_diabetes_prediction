import argparse

from .imputation import train_and_save_imputation_artifacts
from .paths import FHX_IMPUTER_PATH, FHX_MODEL_PATH, GLUCOSE_IMPUTER_PATH, IMPUTER_METRICS_PATH, RESULTS_PATH
from .pipeline import run_full_pipeline, write_results


def main():
    parser = argparse.ArgumentParser(description="DiabetesGuard command entrypoint")
    parser.add_argument(
        "--train-imputers",
        action="store_true",
        help="Train and persist non-leaky BRFSS imputation artifacts.",
    )
    parser.add_argument(
        "--fairness-mode",
        default="conditional_soft_impute_equalized_fnr",
        choices=[
            "leakage_sim",
            "marginalise",
            "conditional_soft_impute",
            "conditional_soft_impute_equalized_fnr",
            "conditional_multiple_impute",
        ],
        help="Fairness evaluation mode for BRFSS analysis.",
    )
    parser.add_argument(
        "--mi-draws",
        type=int,
        default=30,
        help="Number of multiple-imputation draws for conditional_multiple_impute mode.",
    )
    parser.add_argument(
        "--mi-seed",
        type=int,
        default=4242,
        help="Base random seed for multiple-imputation draws.",
    )
    args = parser.parse_args()

    if args.train_imputers:
        train_and_save_imputation_artifacts()
        print(f"[OK] Glucose imputer saved: {GLUCOSE_IMPUTER_PATH}")
        print(f"[OK] FamilyHx proxy model saved: {FHX_MODEL_PATH}")
        print(f"[OK] FamilyHx prior fallback saved: {FHX_IMPUTER_PATH}")
        print(f"[OK] Imputer calibration metrics saved: {IMPUTER_METRICS_PATH}")
        return

    export = run_full_pipeline(
        verbose=True,
        fairness_mode=args.fairness_mode,
        mi_draws=args.mi_draws,
        mi_seed=args.mi_seed,
    )
    write_results(export, RESULTS_PATH)
    print("\n\n[OK] results.json saved.")
    print("[OK] DiabetesGuard full pipeline complete.")


if __name__ == "__main__":
    main()
