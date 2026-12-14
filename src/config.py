from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

TARGET = "Churn"
ID_COLUMN = "customerID"

RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE = 0.20

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "Telco_Customer_Churn_Optuna"

N_TRIALS = 30
DIRECTION = "maximize"
