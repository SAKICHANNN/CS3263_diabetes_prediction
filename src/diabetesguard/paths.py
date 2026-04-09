import os


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
RESULTS_PATH = os.path.join(OUTPUTS_DIR, "results.json")
GLUCOSE_IMPUTER_PATH = os.path.join(OUTPUTS_DIR, "imputer_glucose_logreg.json")
FHX_IMPUTER_PATH = os.path.join(OUTPUTS_DIR, "imputer_fhx_prior.json")
FHX_MODEL_PATH = os.path.join(OUTPUTS_DIR, "imputer_fhx_logreg.json")
IMPUTER_METRICS_PATH = os.path.join(OUTPUTS_DIR, "imputer_calibration_metrics.json")
PIMA_PATH = os.path.join(DATA_DIR, "diabetes.csv")
BRFSS_PATH = os.path.join(DATA_DIR, "diabetes_012_health_indicators_BRFSS2015.csv")
MUSTAFA_PATH = os.path.join(DATA_DIR, "diabetes_prediction_dataset.csv")

