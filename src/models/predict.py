import sys
import json
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

import joblib
import pandas as pd
import numpy as np

from src.config import (
    PREPROCESSOR_PATH, BEST_MODEL_PATH, MODEL_METADATA_PATH, FEATURE_NAMES_PATH,
)
from src.features.build_features import get_feature_frame
from src.utils.logger import get_logger

logger = get_logger(__name__)

REQUIRED_RAW_FIELDS = [
    "age", "gender", "country", "diagnosis_date", "cancer_stage",
    "family_history", "smoking_status", "bmi", "cholesterol_level",
    "hypertension", "asthma", "cirrhosis", "other_cancer", "treatment_type",
    "end_treatment_date",
]


class SurvivalPredictor:
    _instance = None

    def __init__(self):
        if not BEST_MODEL_PATH.exists() or not PREPROCESSOR_PATH.exists():
            raise FileNotFoundError(
                "Trained model/preprocessor not found. Run `python -m src.models.train` first."
            )
        self.model = joblib.load(BEST_MODEL_PATH)
        self.preprocessor = joblib.load(PREPROCESSOR_PATH)
        self.feature_names = json.loads(FEATURE_NAMES_PATH.read_text())
        self.metadata = json.loads(MODEL_METADATA_PATH.read_text()) if MODEL_METADATA_PATH.exists() else {}
        logger.info(f"Loaded model: {self.metadata.get('best_model_name', type(self.model).__name__)}")

    @classmethod
    def instance(cls) -> "SurvivalPredictor":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _validate_and_normalize(self, record: dict) -> pd.DataFrame:
        missing = [f for f in REQUIRED_RAW_FIELDS if f not in record or record[f] is None]
        if missing:
            raise ValueError(f"Missing required fields: {missing}")

        df = pd.DataFrame([record])
        obj_cols = df.select_dtypes(include="object").columns.tolist()
        for col in obj_cols:
            if col not in ("diagnosis_date", "end_treatment_date"):
                df[col] = df[col].astype(str).str.strip().str.lower()
        return df

    def predict_single(self, record: dict) -> dict:
        df = self._validate_and_normalize(record)
        X_raw = get_feature_frame(df)
        X_t = self.preprocessor.transform(X_raw)

        proba = self.model.predict_proba(X_t)[0] if hasattr(self.model, "predict_proba") else None
        pred = self.model.predict(X_t)[0]

        survival_probability = float(proba[1]) if proba is not None else float(pred)
        return {
            "prediction": "survived" if pred == 1 else "did_not_survive",
            "survival_probability": round(survival_probability, 4),
            "death_probability": round(1 - survival_probability, 4),
            "model_used": self.metadata.get("best_model_name", type(self.model).__name__),
        }

    def predict_batch(self, records: list) -> list:
        return [self.predict_single(r) for r in records]

    def get_feature_frame_for_record(self, record: dict) -> pd.DataFrame:
        """Exposed for SHAP local explanations (needs the pre-transform feature frame)."""
        df = self._validate_and_normalize(record)
        return get_feature_frame(df)


if __name__ == "__main__":
    sample_patient = {
        "age": 67, "gender": "male", "country": "USA",
        "diagnosis_date": "2021-03-15", "cancer_stage": "Stage III",
        "family_history": "yes", "smoking_status": "current smoker",
        "bmi": 24.5, "cholesterol_level": 210, "hypertension": "yes",
        "asthma": "no", "cirrhosis": "no", "other_cancer": "no",
        "treatment_type": "combined", "end_treatment_date": "2021-11-20",
    }
    predictor = SurvivalPredictor.instance()
    result = predictor.predict_single(sample_patient)
    print(json.dumps(result, indent=2))
