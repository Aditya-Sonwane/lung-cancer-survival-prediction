# API Reference

Base URL (local): `http://localhost:8000`
Interactive docs (Swagger UI): `http://localhost:8000/docs`
Interactive docs (ReDoc): `http://localhost:8000/redoc`

---

## `GET /health`

Liveness/readiness probe.

**Response 200**
```json
{
  "status": "ok",
  "model_loaded": true,
  "model_name": "random_forest",
  "version": "1.0.0"
}
```
`status` is `"degraded"` if artifacts failed to load — used by orchestrators (Docker/K8s) to gate traffic.

---

## `GET /model/info`

Returns training metadata for the currently deployed model: which model won, every candidate's metrics, feature count, and training timestamp.

---

## `POST /predict`

Single-patient survival prediction.

**Request body** (`PatientRecord`)
```json
{
  "age": 67,
  "gender": "male",
  "country": "USA",
  "diagnosis_date": "2021-03-15",
  "cancer_stage": "Stage III",
  "family_history": "yes",
  "smoking_status": "current smoker",
  "bmi": 24.5,
  "cholesterol_level": 210,
  "hypertension": "yes",
  "asthma": "no",
  "cirrhosis": "no",
  "other_cancer": "no",
  "treatment_type": "combined",
  "end_treatment_date": "2021-11-20"
}
```

**Response 200**
```json
{
  "prediction": "did_not_survive",
  "survival_probability": 0.3908,
  "death_probability": 0.6092,
  "model_used": "random_forest"
}
```

**Response 422** — Pydantic validation error (e.g. `age > 110`, `end_treatment_date < diagnosis_date`, invalid enum value).

---

## `POST /predict/explain`

Same as `/predict`, plus a SHAP-based local explanation.

**Response 200**
```json
{
  "prediction": "did_not_survive",
  "survival_probability": 0.3908,
  "death_probability": 0.6092,
  "model_used": "random_forest",
  "base_value": 0.4998,
  "top_contributions": [
    {"feature": "cancer_stage_ordinal", "shap_value": -0.0422},
    {"feature": "cancer_stage_stage iv", "shap_value": 0.0309},
    {"feature": "smoking_status_current smoker", "shap_value": -0.0249}
  ]
}
```
Positive `shap_value` pushes the prediction toward survival; negative pushes toward higher risk. `base_value` is the model's average output over the background dataset (SHAP's expected value).

---

## `POST /predict/batch`

**Request body**
```json
{ "patients": [ { ...PatientRecord }, { ...PatientRecord } ] }
```

**Response 200**
```json
{ "results": [ { ...PredictionResponse }, { ...PredictionResponse } ] }
```

---

## Error Handling

| Status | Meaning |
|---|---|
| 422 | Request failed Pydantic schema validation |
| 400 | Valid schema but the pipeline raised an error at inference time |
| 503 | Model artifacts not loaded (train the model first) |

## Authentication

Not implemented in this reference build (open endpoints for demo purposes). For production, front the API with an API-gateway/auth layer (API keys, OAuth2, or mTLS) — see `docs/architecture.md` for where that would sit in the request path.
