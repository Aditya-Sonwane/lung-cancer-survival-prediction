# System Architecture

## 1. High-Level System Overview

```mermaid
flowchart TB
    subgraph Client["Client Layer"]
        UI["Streamlit Frontend<br/>(app/streamlit_app.py)"]
        EXT["External API Consumers<br/>(curl / Postman / other services)"]
    end

    subgraph Service["Service Layer"]
        API["FastAPI Backend<br/>(api/main.py)"]
    end

    subgraph ML["ML Core"]
        PRE["Preprocessor<br/>(ColumnTransformer, joblib)"]
        MODEL["Best Model<br/>(joblib artifact)"]
        SHAP["SHAP Explainer"]
    end

    subgraph Ops["MLOps / Persistence"]
        MLF["MLflow Tracking<br/>(sqlite backend)"]
        ART["Model Artifacts<br/>(models/*.joblib, metadata.json)"]
    end

    UI -- "REST (JSON)" --> API
    EXT -- "REST (JSON)" --> API
    API --> PRE --> MODEL
    API --> SHAP
    MODEL -.trained & logged.-> MLF
    MODEL -.persisted.-> ART
    PRE -.persisted.-> ART
    ART -.loaded at startup.-> API
```

## 2. ML Pipeline (Training-Time)

```mermaid
flowchart LR
    RAW["Raw Clinical Data<br/>(CSV)"] --> CLEAN["Data Cleaning<br/>(preprocessing.py)"]
    CLEAN --> SPLIT["Stratified Train/Test Split"]
    SPLIT --> FE["Feature Engineering<br/>(build_features.py)"]
    FE --> CT["ColumnTransformer<br/>(impute + scale + one-hot)"]
    CT --> IMB{"Class Imbalance?"}
    IMB -- "Yes: class_weight or SMOTE" --> TRAIN
    IMB -- "No" --> TRAIN["Train 6 Candidate Models"]

    TRAIN --> LR["Logistic Regression<br/>(GridSearchCV)"]
    TRAIN --> RF["Random Forest<br/>(RandomizedSearchCV)"]
    TRAIN --> XGB["XGBoost<br/>(RandomizedSearchCV)"]
    TRAIN --> CB["CatBoost<br/>(RandomizedSearchCV)"]
    TRAIN --> LGB["LightGBM<br/>(RandomizedSearchCV)"]
    TRAIN --> SVM["SVM<br/>(GridSearchCV)"]

    LR --> EVAL["Evaluate on Held-out Test Set<br/>Accuracy / Precision / Recall / F1 / ROC-AUC"]
    RF --> EVAL
    XGB --> EVAL
    CB --> EVAL
    LGB --> EVAL
    SVM --> EVAL

    EVAL --> LOG["Log params/metrics/artifacts to MLflow"]
    EVAL --> SELECT["Select Best Model by ROC-AUC"]
    SELECT --> SAVE["Persist via joblib<br/>(best_model.joblib, preprocessor.joblib)"]
    SAVE --> SHAPX["Generate Global SHAP Plots"]
```

## 3. Inference-Time Request Flow

```mermaid
sequenceDiagram
    participant U as User (Streamlit)
    participant A as FastAPI
    participant P as Preprocessor
    participant M as Best Model
    participant S as SHAP Explainer

    U->>A: POST /predict/explain (patient JSON)
    A->>A: Pydantic validation
    A->>P: transform(feature_frame)
    P-->>A: transformed feature vector
    A->>M: predict_proba(vector)
    M-->>A: survival probability
    A->>S: explain_instance(feature_frame)
    S-->>A: top SHAP contributions
    A-->>U: {prediction, probability, explanation}
```

## 4. Project Structure

```
lung-cancer-survival-prediction/
├── api/                    # FastAPI backend
│   ├── main.py              # Routes: /health, /predict, /predict/explain, /predict/batch
│   └── schemas.py           # Pydantic request/response models
├── app/
│   └── streamlit_app.py     # Patient-facing frontend
├── src/
│   ├── config.py             # Central paths, column names, constants
│   ├── data/
│   │   ├── make_dataset.py   # Synthetic data generator (schema-matched)
│   │   ├── preprocessing.py  # Cleaning + train/test split
│   │   └── eda.py            # EDA plots + markdown report
│   ├── features/
│   │   └── build_features.py # Feature engineering + ColumnTransformer
│   ├── models/
│   │   ├── train.py          # 6-model training + tuning + MLflow
│   │   ├── evaluate.py       # Metrics + comparison plots
│   │   └── predict.py        # Inference-time singleton predictor
│   ├── explainability/
│   │   └── shap_explainer.py # Global + local SHAP explanations
│   └── utils/
│       └── logger.py
├── tests/                    # pytest unit + API tests
├── models/                   # Persisted joblib artifacts (generated)
├── docs/                     # This file, EDA report, images
├── data/                     # raw/ + processed/ (generated, gitignored)
├── mlflow.db                 # MLflow tracking store (generated)
├── Dockerfile.api
├── Dockerfile.streamlit
├── docker-compose.yml
├── requirements.txt
└── scripts/run_pipeline.sh   # One-command full pipeline
```

## 5. Design Decisions & Rationale

| Decision | Rationale |
|---|---|
| Single `ColumnTransformer` fit once, reused for train + inference | Eliminates train/serve skew — the exact same imputation/scaling/encoding logic runs in both paths. |
| `class_weight="balanced"` as default imbalance handling, SMOTE as opt-in flag | Dataset imbalance here is mild (~57/43); class weighting is usually sufficient and avoids synthetic-sample artifacts. SMOTE remains available via `--smote` for more skewed real-world data. |
| ROC-AUC as model-selection criterion | Threshold-independent, appropriate for a probabilistic clinical risk score where the deployment threshold may be tuned separately for sensitivity/specificity trade-offs. |
| MLflow with SQLite backend (not the legacy filestore) | MLflow 3.x deprecated the raw filesystem store; SQLite is the lightweight, dependency-free alternative recommended for single-node use. |
| joblib artifact logging instead of `mlflow.sklearn.log_model` | Several boosting libraries trip MLflow's `skops` safe-serialization audit for non-native sklearn types; joblib + `log_artifact` preserves full experiment traceability without that friction. |
| SHAP `TreeExplainer` for tree models, `KernelExplainer` fallback otherwise | TreeExplainer is exact and fast for tree ensembles; KernelExplainer is a general-purpose fallback for linear/SVM models at a higher compute cost, so it's used only when necessary. |
| FastAPI + separate Streamlit frontend (not a single monolith) | Decouples the model-serving runtime (autoscaled, stateless) from the human-facing UI, matching how such a system would be deployed in production. |
| Docker Compose with a `service_healthy` dependency | Frontend waits for the API's `/health` check to pass before starting, avoiding race conditions in `docker compose up`. |
