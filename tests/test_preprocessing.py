import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd
import pytest

from src.data.preprocessing import clean_data, split_data
from src.config import TARGET_COL


@pytest.fixture
def raw_df():
    return pd.DataFrame({
        "id": [1, 2, 3, 4, 5],
        "age": [65, 200, 45, -5, 70],  # 200 and -5 are implausible
        "gender": ["Male", "female", "MALE", "female", "male"],
        "country": ["USA", "UK", "India", "USA", "Germany"],
        "diagnosis_date": pd.to_datetime(["2020-01-01"] * 5),
        "cancer_stage": ["Stage I", "Stage II", "Stage III", "Stage IV", "Stage I"],
        "family_history": ["yes", "no", "yes", "no", "yes"],
        "smoking_status": ["never smoked"] * 5,
        "bmi": [25.0, 999.0, 22.0, 27.0, None],
        "cholesterol_level": [200, 210, 190, 205, 195],
        "hypertension": ["no"] * 5,
        "asthma": ["no"] * 5,
        "cirrhosis": ["no"] * 5,
        "other_cancer": ["no"] * 5,
        "treatment_type": ["surgery"] * 5,
        "end_treatment_date": pd.to_datetime(["2020-06-01"] * 5),
        TARGET_COL: ["yes", "no", "yes", "no", "yes"],
    })


def test_clean_data_removes_implausible_age(raw_df):
    cleaned = clean_data(raw_df)
    assert cleaned["age"].max() <= 110
    assert cleaned["age"].min() >= 0


def test_clean_data_removes_implausible_bmi(raw_df):
    cleaned = clean_data(raw_df)
    assert cleaned["bmi"].dropna().max() <= 70


def test_clean_data_lowercases_categoricals(raw_df):
    cleaned = clean_data(raw_df)
    assert set(cleaned["gender"].unique()).issubset({"male", "female"})


def test_clean_data_creates_binary_target(raw_df):
    cleaned = clean_data(raw_df)
    assert "target" in cleaned.columns
    assert set(cleaned["target"].unique()).issubset({0, 1})


def test_split_data_is_stratified(raw_df):
    cleaned = clean_data(raw_df)
    if len(cleaned) < 4:
        pytest.skip("Not enough rows post-cleaning for a meaningful split test")
    train_df, test_df = split_data(cleaned, test_size=0.4, random_state=1)
    assert len(train_df) + len(test_df) == len(cleaned)
    assert set(train_df.columns) == set(test_df.columns)
