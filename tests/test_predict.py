import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import pytest

from src.config import BEST_MODEL_PATH, PREPROCESSOR_PATH

pytestmark = pytest.mark.skipif(
    not (BEST_MODEL_PATH.exists() and PREPROCESSOR_PATH.exists()),
    reason="Trained model artifacts not found; run `python -m src.models.train` first.",
)

VALID_PATIENT = {
    "age": 67, "gender": "male", "country": "USA",
    "diagnosis_date": "2021-03-15", "cancer_stage": "Stage III",
    "family_history": "yes", "smoking_status": "current smoker",
    "bmi": 24.5, "cholesterol_level": 210, "hypertension": "yes",
    "asthma": "no", "cirrhosis": "no", "other_cancer": "no",
    "treatment_type": "combined", "end_treatment_date": "2021-11-20",
}


@pytest.fixture(scope="module")
def predictor():
    from src.models.predict import SurvivalPredictor
    return SurvivalPredictor.instance()


def test_predict_single_returns_expected_keys(predictor):
    result = predictor.predict_single(VALID_PATIENT)
    for key in ["prediction", "survival_probability", "death_probability", "model_used"]:
        assert key in result


def test_predict_single_probabilities_sum_to_one(predictor):
    result = predictor.predict_single(VALID_PATIENT)
    assert abs(result["survival_probability"] + result["death_probability"] - 1.0) < 1e-6


def test_predict_single_prediction_label_valid(predictor):
    result = predictor.predict_single(VALID_PATIENT)
    assert result["prediction"] in {"survived", "did_not_survive"}


def test_predict_single_missing_field_raises(predictor):
    bad_record = {k: v for k, v in VALID_PATIENT.items() if k != "age"}
    with pytest.raises(ValueError):
        predictor.predict_single(bad_record)


def test_predict_batch_returns_list_of_correct_length(predictor):
    results = predictor.predict_batch([VALID_PATIENT, VALID_PATIENT])
    assert len(results) == 2
