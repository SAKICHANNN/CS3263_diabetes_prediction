from .paths import RESULTS_PATH
from .pipeline import run_full_pipeline, write_results


def main():
    export = run_full_pipeline(verbose=True)
    write_results(export, RESULTS_PATH)
    print("\n\n[OK] results.json saved.")
    print("[OK] DiabetesGuard full pipeline complete.")


if __name__ == "__main__":
    main()

