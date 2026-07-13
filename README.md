# Lung Cancer Survival Prediction System

A production-grade, end-to-end ML system that predicts lung cancer patient survival from clinical and demographic data — built through the full SDLC: requirements, EDA, modeling, explainability, deployment.

[![Python](https://img.shields.io/badge/Python-3.11-blue)]()
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)]()
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)]()
[![Docker](https://img.shields.io/badge/Container-Docker-2496ED)]()
[![Tests](https://img.shields.io/badge/tests-26%20passing-brightgreen)]()

## Overview

Predicts whether a lung cancer patient survives treatment given 16 clinical/demographic features (age, cancer stage, smoking status, comorbidities, treatment type, etc.). Trains and compares 5 classification algorithms, tunes each with cross-validated search, selects the best by ROC-AUC, explains predictions with SHAP, and serves them through a FastAPI backend and a Streamlit UI.

> **Data note:** the source brief specified a schema, not row-level data. `src/data/make_dataset.py` generates a schema-matched synthetic dataset with realistic clinical relationships. Point the pipeline at a real CSV with matching column names (see `docs/requirements.md`) and every downstream module works unchanged.

## Key Features

- Full SDLC discipline — requirements, EDA, preprocessing, feature engineering, modeling, evaluation, explainability, API, UI, tests, containerization (see `docs/`).
- 5-model bake-off: Logistic Regression, Random Forest, XGBoost, CatBoost, LightGBM — tuned via `GridSearchCV`/`RandomizedSearchCV` (5-fold CV, ROC-AUC scoring), evaluated on Accuracy/Precision/Recall/F1/ROC-AUC/Confusion Matrix, best selected automatically.
- Stratified train/validation/test split; validation set used for early stopping in XGBoost, LightGBM, and CatBoost.
- Imbalance handled natively per model (`class_weight="balanced"`, `scale_pos_weight`, `is_unbalance`, `auto_class_weights`) — no synthetic oversampling.
- Two fitted preprocessors persisted via joblib: scaled (for Logistic Regression) and unscaled (for tree/boosting models) — no unnecessary scaling for models that don't need it, and zero train/serve skew either way.
- Config-driven training via `config.yaml` — split ratios, CV folds, search budget, and per-model hyperparameter grids, no code changes required.
- Explainable AI — global SHAP summary/importance plots plus per-patient local explanations in the API response and UI.
- Production API — FastAPI with Pydantic validation: `/health`, `/predict`, `/predict/explain`, `/predict/batch`, `/model/info`.
- Clinical-facing UI — responsive Streamlit app with a probability gauge and SHAP contribution chart, falls back to an in-process model if the API is unreachable.
- 26 passing unit/integration tests across preprocessing, features, evaluation, prediction, and the API layer.
- Containerized — separate `Dockerfile.api`/`Dockerfile.streamlit` + `docker-compose.yml` with health-check gating.

## Model Results

Stratified 64/16/20 train/val/test split, 5-fold cross-validated hyperparameter search, ROC-AUC as the selection metric (see `models/results.csv` for the live output of your last training run):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **CatBoost** (best) | 0.7175 | 0.6395 | 0.7863 | 0.7053 | **0.7995** |
| Random Forest | 0.7200 | 0.6489 | 0.7602 | 0.7001 | 0.7983 |
| XGBoost | 0.7175 | 0.6422 | 0.7747 | 0.7022 | 0.7982 |
| Logistic Regression | 0.7113 | 0.6345 | 0.7747 | 0.6976 | 0.7960 |
| LightGBM | 0.7087 | 0.6337 | 0.7645 | 0.6930 | 0.7950 |

**Top global predictors (SHAP):** cancer stage, smoking status, treatment type, age, comorbidity count — consistent with clinical intuition and validated in `docs/eda_report.md`.

![Model Comparison](docs/images/model_comparison.png)
![ROC Curves](docs/images/roc_curves_comparison.png)
![SHAP Global Importance](docs/images/shap_global_importance.png)

## Architecture

See [`docs/architecture.md`](docs/architecture.md) for full diagrams. Summary:

```
Streamlit UI ──REST──▶ FastAPI ──▶ Preprocessor (scaled/unscaled) ──▶ Best Model (joblib)
                            │                                              │
                            └──────────────▶ SHAP Explainer ◀──────────────┘
```

```
lung-cancer-survival-prediction/
├── api/                  FastAPI backend (main.py, schemas.py)
├── app/                  Streamlit frontend
├── config.yaml           Training config: splits, CV, search grids, early stopping
├── src/
│   ├── config.py           Central paths, columns, constants
│   ├── data/                make_dataset.py, preprocessing.py, eda.py
│   ├── features/             build_features.py (engineering + ColumnTransformer)
│   ├── models/                train.py, model_registry.py, evaluate.py, predict.py
│   ├── explainability/         shap_explainer.py
│   └── utils/logger.py
├── tests/                 pytest suite (26 tests)
├── models/                persisted artifacts (generated)
├── docs/                  architecture, API reference, requirements, EDA report, images
├── Dockerfile.api / Dockerfile.streamlit / docker-compose.yml
└── scripts/run_pipeline.sh
```

## Quickstart

### Local (Python)

```bash
git clone <repo-url> && cd lung-cancer-survival-prediction
python -m venv .venv && .venv\Scripts\activate   # Windows; use `source .venv/bin/activate` on macOS/Linux
pip install -r requirements.txt

# Full pipeline: data -> EDA -> preprocessing -> training -> SHAP -> tests
bash scripts/run_pipeline.sh

# Serve the API
uvicorn api.main:app --reload --port 8000
# -> http://localhost:8000/docs

# In another terminal, serve the UI
streamlit run app/streamlit_app.py
# -> http://localhost:8501
```

### Docker Compose

```bash
docker compose up --build
# API:      http://localhost:8000/docs
# Frontend: http://localhost:8501
```

Build artifacts locally first (`bash scripts/run_pipeline.sh`) so `models/*.joblib` exist before the containers start — the images mount `./models` read-only rather than training inside the container.

## API Usage

```bash
curl -X POST http://localhost:8000/predict/explain \
  -H "Content-Type: application/json" \
  -d '{
    "age": 67, "gender": "male", "country": "USA",
    "diagnosis_date": "2021-03-15", "cancer_stage": "Stage III",
    "family_history": "yes", "smoking_status": "current smoker",
    "bmi": 24.5, "cholesterol_level": 210, "hypertension": "yes",
    "asthma": "no", "cirrhosis": "no", "other_cancer": "no",
    "treatment_type": "combined", "end_treatment_date": "2021-11-20"
  }'
```

Full endpoint reference: [`docs/API.md`](docs/API.md).

## Testing

```bash
python -m pytest tests/ -v
# 26 passed, 1 skipped
```

## Tech Stack

| Layer | Tools |
|---|---|
| Data & Features | pandas, numpy, scikit-learn `ColumnTransformer` |
| Modeling | scikit-learn, XGBoost, CatBoost, LightGBM |
| Tuning | `GridSearchCV`, `RandomizedSearchCV` (5-fold CV, ROC-AUC scoring) |
| Explainability | SHAP (TreeExplainer / KernelExplainer) |
| Config | YAML (`config.yaml`) |
| Serving | FastAPI, Pydantic v2, Uvicorn |
| Frontend | Streamlit, Plotly |
| Persistence | joblib |
| Testing | pytest, httpx |
| Containerization | Docker, Docker Compose |

## Talking Points for Interviews

- **Why ROC-AUC for model selection?** Threshold-independent, appropriate for a probabilistic risk score whose operating threshold is a downstream clinical decision, not a modeling one.
- **How is train/serve skew avoided?** Two `ColumnTransformer`s (scaled/unscaled) are fit once on training data and persisted; the exact same fitted objects transform inference-time requests.
- **Why two preprocessors?** Tree/boosting models split on raw values and gain nothing from scaling; only Logistic Regression needs it. Avoids wasted compute and keeps each model's input matrix minimal.
- **How is class imbalance handled?** Natively per model (`class_weight="balanced"`, `scale_pos_weight`, `is_unbalance`, `auto_class_weights`) rather than oversampling, avoiding synthetic-sample artifacts.
- **How does early stopping interact with cross-validation?** A fixed validation set is threaded through `fit_params` for XGBoost/LightGBM/CatBoost, applied uniformly across CV folds — a pragmatic simplification over per-fold early stopping.
- **How would this scale to real data?** Swap `data/raw/lung_cancer_data.csv`; the schema-driven `ColumnTransformer` and Pydantic contract are the only two places needing field-list updates.

## Disclaimer

Built on synthetic data for educational/portfolio purposes. Not validated for, and must not be used for, real clinical decision-making.

## License

MIT — see [`LICENSE`](LICENSE).