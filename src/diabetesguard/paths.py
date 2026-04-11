import os


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
RESULTS_PATH = os.path.join(OUTPUTS_DIR, "results.json")
PIMA_PATH = os.path.join(DATA_DIR, "diabetes.csv")
BRFSS_PATH = os.path.join(DATA_DIR, "diabetes_012_health_indicators_BRFSS2015.csv")
MUSTAFA_PATH = os.path.join(DATA_DIR, "diabetes_prediction_dataset.csv")

