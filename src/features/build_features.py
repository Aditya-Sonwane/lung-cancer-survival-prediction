import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.config import (
    NUMERIC_COLS, CATEGORICAL_COLS, BINARY_YES_NO_COLS, CANCER_STAGE_ORDER,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

ENGINEERED_NUMERIC = [
    "treatment_duration_days", "comorbidity_count", "diagnosis_year",
    "diagnosis_month", "cancer_stage_ordinal", "age_group_code", "bmi_category_code",
]
ALL_NUMERIC = NUMERIC_COLS + ENGINEERED_NUMERIC
ALL_CATEGORICAL = CATEGORICAL_COLS + BINARY_YES_NO_COLS


def _age_group(age: pd.Series) -> pd.Series:
    bins = [0, 40, 50, 60, 70, 80, 200]
    labels = [0, 1, 2, 3, 4, 5]
    return pd.cut(age, bins=bins, labels=labels).astype(float)


def _bmi_category(bmi: pd.Series) -> pd.Series:
    bins = [0, 18.5, 25, 30, 100]
    labels = [0, 1, 2, 3]  # underweight, normal, overweight, obese
    return pd.cut(bmi, bins=bins, labels=labels).astype(float)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds derived columns to a cleaned dataframe. Pure function, no fitting."""
    df = df.copy()

    df["diagnosis_date"] = pd.to_datetime(df["diagnosis_date"])
    df["end_treatment_date"] = pd.to_datetime(df["end_treatment_date"])

    df["treatment_duration_days"] = (
        (df["end_treatment_date"] - df["diagnosis_date"]).dt.days
    )
    df["treatment_duration_days"] = df["treatment_duration_days"].clip(lower=0)

    df["diagnosis_year"] = df["diagnosis_date"].dt.year
    df["diagnosis_month"] = df["diagnosis_date"].dt.month

    df["cancer_stage_ordinal"] = df["cancer_stage"].map(CANCER_STAGE_ORDER)

    binary_map = {"yes": 1, "no": 0}
    comorbid_cols = ["hypertension", "asthma", "cirrhosis", "other_cancer", "family_history"]
    for col in comorbid_cols:
        df[col + "_flag"] = df[col].map(binary_map)
    df["comorbidity_count"] = df[[c + "_flag" for c in comorbid_cols]].sum(axis=1)
    df = df.drop(columns=[c + "_flag" for c in comorbid_cols])

    df["age_group_code"] = _age_group(df["age"])
    df["bmi_category_code"] = _bmi_category(df["bmi"])

    return df


def build_preprocessor() -> ColumnTransformer:
    """Returns an UNFIT ColumnTransformer for numeric + categorical features."""
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, ALL_NUMERIC),
        ("cat", categorical_pipeline, ALL_CATEGORICAL),
    ])
    return preprocessor


def get_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Engineers features and returns only the columns the preprocessor expects."""
    df = engineer_features(df)
    return df[ALL_NUMERIC + ALL_CATEGORICAL]


def get_output_feature_names(preprocessor: ColumnTransformer) -> list:
    """Retrieves human-readable feature names after fitting (for SHAP / importance)."""
    num_names = ALL_NUMERIC
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_names = list(cat_encoder.get_feature_names_out(ALL_CATEGORICAL))
    return num_names + cat_names
