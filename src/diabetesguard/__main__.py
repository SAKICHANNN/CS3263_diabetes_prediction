import argparse

from .imputation import train_and_save_imputation_artifacts
from .paths import FHX_IMPUTER_PATH, GLUCOSE_IMPUTER_PATH, RESULTS_PATH
from .pipeline import run_full_pipeline, write_results


def main():
    parser = argparse.ArgumentParser(description="DiabetesGuard command entrypoint")
    parser.add_argument(
        "--train-imputers",
        action="store_true",
        help="Train and persist non-leaky BRFSS imputation artifacts.",
    )
    args = parser.parse_args()

    if args.train_imputers:
        train_and_save_imputation_artifacts()
        print(f"[OK] Glucose imputer saved: {GLUCOSE_IMPUTER_PATH}")
        print(f"[OK] FamilyHx prior saved: {FHX_IMPUTER_PATH}")
        return

    export = run_full_pipeline(verbose=True)
    write_results(export, RESULTS_PATH)
    print("\n\n[OK] results.json saved.")
    print("[OK] DiabetesGuard full pipeline complete.")


if __name__ == "__main__":
    main()

