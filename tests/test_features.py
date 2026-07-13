import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd
import pytest

from src.features.build_features import (
    engineer_features, build_preprocessor, get_feature_frame, get_output_feature_names,
    ALL_NUMERIC, ALL_CATEGORICAL,
)


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "age": [65, 45],
        "bmi": [25.0, 32.0],
        "cholesterol_level": [200, 220],
        "gender": ["male", "female"],
        "country": ["usa", "uk"],
        "diagnosis_date": pd.to_datetime(["2020-01-01", "2019-06-15"]),
        "cancer_stage": ["stage i", "stage iv"],
        "family_history": ["yes", "no"],
        "smoking_status": ["never smoked", "current smoker"],
        "hypertension": ["no", "yes"],
        "asthma": ["no", "no"],
        "cirrhosis": ["no", "yes"],
        "other_cancer": ["no", "no"],
        "treatment_type": ["surgery", "combined"],
        "end_treatment_date": pd.to_datetime(["2020-07-01", "2020-01-15"]),
    })


def test_engineer_features_adds_expected_columns(sample_df):
    out = engineer_features(sample_df)
    for col in ["treatment_duration_days", "comorbidity_count", "cancer_stage_ordinal",
                "age_group_code", "bmi_category_code", "diagnosis_year", "diagnosis_month"]:
        assert col in out.columns


def test_treatment_duration_non_negative(sample_df):
    out = engineer_features(sample_df)
    assert (out["treatment_duration_days"] >= 0).all()


def test_comorbidity_count_range(sample_df):
    out = engineer_features(sample_df)
    assert out["comorbidity_count"].between(0, 5).all()


def test_cancer_stage_ordinal_mapping(sample_df):
    out = engineer_features(sample_df)
    assert out.loc[0, "cancer_stage_ordinal"] == 1  # stage i
    assert out.loc[1, "cancer_stage_ordinal"] == 4  # stage iv


def test_get_feature_frame_returns_expected_columns(sample_df):
    frame = get_feature_frame(sample_df)
    assert set(frame.columns) == set(ALL_NUMERIC + ALL_CATEGORICAL)


def test_preprocessor_fit_transform_shape(sample_df):
    frame = get_feature_frame(sample_df)
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(frame)
    assert transformed.shape[0] == len(sample_df)
    names = get_output_feature_names(preprocessor)
    assert transformed.shape[1] == len(names)
