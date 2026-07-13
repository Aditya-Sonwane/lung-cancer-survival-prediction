import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

import json
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    PREPROCESSOR_PATH, BEST_MODEL_PATH, FEATURE_NAMES_PATH,
    PROCESSED_TRAIN_PATH, DOCS_DIR,
)
from src.features.build_features import get_feature_frame
from src.utils.logger import get_logger

logger = get_logger(__name__)
IMG_DIR = DOCS_DIR / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

TREE_MODEL_NAMES = ("RandomForestClassifier", "XGBClassifier", "CatBoostClassifier", "LGBMClassifier")


class SurvivalExplainer:
    def __init__(self, model=None, preprocessor=None, feature_names=None, background_sample_size=200):
        self.model = model or joblib.load(BEST_MODEL_PATH)
        self.preprocessor = preprocessor or joblib.load(PREPROCESSOR_PATH)
        self.feature_names = feature_names or json.loads(FEATURE_NAMES_PATH.read_text())
        self.background_sample_size = background_sample_size
        self._explainer = None

    def _get_background(self):
        train_df = pd.read_csv(PROCESSED_TRAIN_PATH, parse_dates=["diagnosis_date", "end_treatment_date"])
        X_raw = get_feature_frame(train_df.sample(
            min(self.background_sample_size, len(train_df)), random_state=42
        ))
        return self.preprocessor.transform(X_raw)

    def _build_explainer(self):
        if self._explainer is not None:
            return self._explainer
        model_type = type(self.model).__name__
        if model_type in TREE_MODEL_NAMES:
            self._explainer = shap.TreeExplainer(self.model)
        else:
            background = self._get_background()
            predict_fn = (
                self.model.predict_proba if hasattr(self.model, "predict_proba") else self.model.predict
            )
            self._explainer = shap.KernelExplainer(lambda x: predict_fn(x)[:, 1] if hasattr(self.model, "predict_proba") else predict_fn(x), background)
        return self._explainer

    def _shap_values_for_positive_class(self, X_transformed):
        explainer = self._build_explainer()
        model_type = type(self.model).__name__
        if model_type in TREE_MODEL_NAMES:
            sv = explainer.shap_values(X_transformed)
            if isinstance(sv, list):
                sv = sv[1]
            elif sv.ndim == 3:
                sv = sv[:, :, 1]
            return sv
        else:
            return explainer.shap_values(X_transformed, nsamples=100)

    def global_summary_plot(self, sample_size=500, out_path=None):
        train_df = pd.read_csv(PROCESSED_TRAIN_PATH, parse_dates=["diagnosis_date", "end_treatment_date"])
        sample = train_df.sample(min(sample_size, len(train_df)), random_state=42)
        X_raw = get_feature_frame(sample)
        X_t = self.preprocessor.transform(X_raw)

        shap_values = self._shap_values_for_positive_class(X_t)

        plt.figure()
        shap.summary_plot(shap_values, X_t, feature_names=self.feature_names, show=False)
        out_path = out_path or (IMG_DIR / "shap_global_summary.png")
        plt.tight_layout()
        plt.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close()
        logger.info(f"Global SHAP summary saved -> {out_path}")
        return out_path

    def global_bar_plot(self, sample_size=500, out_path=None):
        train_df = pd.read_csv(PROCESSED_TRAIN_PATH, parse_dates=["diagnosis_date", "end_treatment_date"])
        sample = train_df.sample(min(sample_size, len(train_df)), random_state=42)
        X_raw = get_feature_frame(sample)
        X_t = self.preprocessor.transform(X_raw)
        shap_values = self._shap_values_for_positive_class(X_t)

        plt.figure()
        shap.summary_plot(shap_values, X_t, feature_names=self.feature_names, plot_type="bar", show=False)
        out_path = out_path or (IMG_DIR / "shap_global_importance.png")
        plt.tight_layout()
        plt.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close()
        logger.info(f"Global SHAP importance bar chart saved -> {out_path}")
        return out_path

    def explain_instance(self, patient_df: pd.DataFrame) -> dict:
        X_t = self.preprocessor.transform(patient_df)
        shap_values = self._shap_values_for_positive_class(X_t)
        sv_row = np.array(shap_values)[0]

        explainer = self._build_explainer()
        base_value = explainer.expected_value
        if isinstance(base_value, (list, np.ndarray)):
            base_value = base_value[1] if len(np.atleast_1d(base_value)) > 1 else base_value[0]

        contributions = sorted(
            zip(self.feature_names, sv_row.tolist()), key=lambda kv: abs(kv[1]), reverse=True
        )
        top_contributions = [
            {"feature": f, "shap_value": round(v, 4)} for f, v in contributions[:10]
        ]
        return {
            "base_value": round(float(base_value), 4),
            "top_contributions": top_contributions,
        }


if __name__ == "__main__":
    explainer = SurvivalExplainer()
    explainer.global_summary_plot()
    explainer.global_bar_plot()
    logger.info("Global SHAP plots generated.")