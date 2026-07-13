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
def client():
    from fastapi.testclient import TestClient
    from api.main import app
    with TestClient(app) as c:
        yield c


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_root_endpoint(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "service" in resp.json()


def test_predict_endpoint_valid_patient(client):
    resp = client.post("/predict", json=VALID_PATIENT)
    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction"] in {"survived", "did_not_survive"}
    assert 0.0 <= body["survival_probability"] <= 1.0


def test_predict_endpoint_invalid_age(client):
    bad_patient = {**VALID_PATIENT, "age": 500}
    resp = client.post("/predict", json=bad_patient)
    assert resp.status_code == 422  # pydantic validation error


def test_predict_endpoint_end_before_diagnosis(client):
    bad_patient = {**VALID_PATIENT, "end_treatment_date": "2020-01-01"}
    resp = client.post("/predict", json=bad_patient)
    assert resp.status_code == 422


def test_predict_explain_endpoint(client):
    resp = client.post("/predict/explain", json=VALID_PATIENT)
    assert resp.status_code == 200
    body = resp.json()
    assert "top_contributions" in body
    assert len(body["top_contributions"]) > 0


def test_predict_batch_endpoint(client):
    resp = client.post("/predict/batch", json={"patients": [VALID_PATIENT, VALID_PATIENT]})
    assert resp.status_code == 200
    assert len(resp.json()["results"]) == 2


def test_model_info_endpoint(client):
    resp = client.get("/model/info")
    assert resp.status_code == 200
    assert "best_model_name" in resp.json()
