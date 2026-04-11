import argparse

from .paths import RESULTS_PATH
from .pipeline import run_full_pipeline, write_results


def main():
    parser = argparse.ArgumentParser(description="DiabetesGuard command entrypoint")
    parser.add_argument(
        "--fairness-mode",
        default="observed_only_equalized_fnr",
        choices=[
            "observed_only",
            "observed_only_equalized_fnr",
            "marginalise",
        ],
        help="Fairness evaluation mode for BRFSS analysis.",
    )
    parser.add_argument(
        "--risk-model",
        default="auto",
        choices=["full_bn", "observed_only_bn", "auto"],
        help="Risk model variant for inference: full BN, observed-only model, or automatic routing.",
    )
    args = parser.parse_args()

    export = run_full_pipeline(
        verbose=True,
        fairness_mode=args.fairness_mode,
        risk_model=args.risk_model,
    )
    write_results(export, RESULTS_PATH)
    print("\n\n[OK] results.json saved.")
    print("[OK] DiabetesGuard full pipeline complete.")


if __name__ == "__main__":
    main()
