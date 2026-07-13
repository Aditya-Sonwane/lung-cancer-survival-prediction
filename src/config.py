from pathlib import Path


# Paths

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
DOCS_DIR = ROOT_DIR / "docs"
MLRUNS_DIR = ROOT_DIR / "mlruns"

RAW_DATA_PATH = DATA_RAW_DIR / "lung_cancer_data.csv"
PROCESSED_TRAIN_PATH = DATA_PROCESSED_DIR / "train.csv"
PROCESSED_TEST_PATH = DATA_PROCESSED_DIR / "test.csv"

PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
FEATURE_NAMES_PATH = MODELS_DIR / "feature_names.json"

for d in [DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR, DOCS_DIR, MLRUNS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Columns

ID_COL = "id"
TARGET_COL = "survived"
TARGET_POSITIVE_LABEL = "yes"  # "survived == yes" -> 1

DATE_COLS = ["diagnosis_date", "end_treatment_date"]

NUMERIC_COLS = ["age", "bmi", "cholesterol_level"]

BINARY_YES_NO_COLS = [
    "family_history", "hypertension", "asthma", "cirrhosis", "other_cancer",
]

CATEGORICAL_COLS = [
    "gender", "country", "cancer_stage", "smoking_status", "treatment_type",
]

# Engineered features created in build_features.py
ENGINEERED_NUMERIC_COLS = [
    "treatment_duration_days", "bmi_category_code", "age_group_code",
    "comorbidity_count", "diagnosis_year", "diagnosis_month",
]

CANCER_STAGE_ORDER = {"stage i": 1, "stage ii": 2, "stage iii": 3, "stage iv": 4}

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 3

MLFLOW_EXPERIMENT_NAME = "lung_cancer_survival_prediction"

MLFLOW_TRACKING_URI = f"sqlite:///{ROOT_DIR / 'mlflow.db'}"
