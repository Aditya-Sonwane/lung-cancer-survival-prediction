# Requirements Analysis

## 1. Problem Statement
Given a lung-cancer patient's demographic, clinical, and treatment data, predict
whether the patient survives (binary classification: `survived` = yes/no).

## 2. Stakeholders
- **Clinicians / oncology teams** — consume risk scores as decision support (not a diagnostic replacement).
- **Data/ML engineering** — owns the training pipeline, model registry, and retraining cadence.
- **Platform/DevOps** — owns deployment, scaling, and monitoring of the API.

## 3. Functional Requirements
| ID | Requirement |
|---|---|
| FR-1 | System ingests structured patient records with the 16 fields defined in the source schema. |
| FR-2 | System performs EDA producing distribution, correlation, and survival-rate visualizations. |
| FR-3 | System cleans data (implausible values, duplicates, missingness) before modeling. |
| FR-4 | System engineers domain-informed features (treatment duration, comorbidity count, ordinal stage, etc.). |
| FR-5 | System trains and tunes 6 candidate classifiers and automatically selects the best by ROC-AUC. |
| FR-6 | System explains predictions globally (feature importance) and locally (per-patient). |
| FR-7 | System exposes predictions via a REST API with a health-check endpoint. |
| FR-8 | System provides a human-usable web UI for single-patient prediction. |
| FR-9 | System logs every training run's parameters/metrics/artifacts for reproducibility. |
| FR-10 | System is containerized and runnable via a single `docker compose up`. |

## 4. Non-Functional Requirements
| ID | Requirement |
|---|---|
| NFR-1 | **Reproducibility** — fixed random seeds; identical preprocessing at train and inference time. |
| NFR-2 | **Maintainability** — modular package structure (data / features / models / explainability / API / UI) with no circular imports. |
| NFR-3 | **Testability** — unit tests for preprocessing, features, evaluation, prediction, and API layers. |
| NFR-4 | **Observability** — structured logging; `/health` and `/model/info` endpoints for monitoring. |
| NFR-5 | **Portability** — runs via Docker with pinned dependencies; no hard-coded absolute paths. |
| NFR-6 | **Explainability** — every prediction can be locally explained (SHAP) for clinical trust and auditability. |
| NFR-7 | **Latency** — single-patient prediction responds in well under 1s on commodity hardware (tree models are fast at inference; only the tuning phase is compute-heavy). |

## 5. Data Contract
See `docs/architecture.md §4` for the field list, and `api/schemas.py` for the enforced Pydantic contract (types, allowed categories, numeric ranges, and cross-field validation such as `end_treatment_date >= diagnosis_date`).

## 6. Out of Scope (for this reference build)
- Real-time streaming ingestion (batch/CSV and single-record REST calls only).
- Authentication/authorization on the API (noted as a production gap in `docs/API.md`).
- Multi-class or time-to-event (survival-analysis / Cox model) formulation — this is framed as binary classification per the source brief.
- A model registry with staged promotion (dev → staging → prod); MLflow experiment tracking is included, a registry is a natural next step.

## 7. Data Note
The original brief supplied a **schema description** (column names/types), not row-level data. `src/data/make_dataset.py` generates a schema-matched **synthetic** dataset with realistic clinical relationships (e.g., survival probability decreasing with cancer stage, age, and comorbidities) so the full pipeline is demonstrable end-to-end. Swapping in a real CSV with matching column names requires no code changes elsewhere in the pipeline.
