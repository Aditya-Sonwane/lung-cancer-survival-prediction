import sys
import json
import time
from pathlib import Path
from contextlib import asynccontextmanager

sys.path.append(str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    PatientRecord, PredictionResponse, ExplainedPredictionResponse,
    BatchPredictionRequest, BatchPredictionResponse, HealthResponse,
)
from src.models.predict import SurvivalPredictor
from src.config import MODEL_METADATA_PATH
from src.utils.logger import get_logger

logger = get_logger(__name__)
APP_VERSION = "1.0.0"

_state = {"predictor": None, "explainer": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading model artifacts...")
    try:
        _state["predictor"] = SurvivalPredictor.instance()
    except FileNotFoundError as e:
        logger.error(str(e))
        _state["predictor"] = None
    yield
    logger.info("Shutting down API.")


app = FastAPI(
    title="Lung Cancer Survival Prediction API",
    description="Production ML API for predicting lung cancer patient survival outcomes.",
    version=APP_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_predictor() -> SurvivalPredictor:
    if _state["predictor"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train the model first.")
    return _state["predictor"]


def get_explainer():
    if _state["explainer"] is None:
        from src.explainability.shap_explainer import SurvivalExplainer
        _state["explainer"] = SurvivalExplainer()
    return _state["explainer"]


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health_check():
    predictor = _state["predictor"]
    return HealthResponse(
        status="ok" if predictor is not None else "degraded",
        model_loaded=predictor is not None,
        model_name=predictor.metadata.get("best_model_name") if predictor else None,
        version=APP_VERSION,
    )


@app.get("/model/info", tags=["Monitoring"])
def model_info():
    if not MODEL_METADATA_PATH.exists():
        raise HTTPException(status_code=404, detail="Model metadata not found.")
    return json.loads(MODEL_METADATA_PATH.read_text())


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(patient: PatientRecord):
    predictor = get_predictor()
    record = patient.model_dump(mode="json")
    try:
        result = predictor.predict_single(record)
    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=400, detail=str(e))
    return PredictionResponse(**result)


@app.post("/predict/explain", response_model=ExplainedPredictionResponse, tags=["Prediction"])
def predict_with_explanation(patient: PatientRecord):
    predictor = get_predictor()
    record = patient.model_dump(mode="json")
    try:
        result = predictor.predict_single(record)
        explainer = get_explainer()
        feature_frame = predictor.get_feature_frame_for_record(record)
        explanation = explainer.explain_instance(feature_frame)
    except Exception as e:
        logger.exception("Explained prediction failed")
        raise HTTPException(status_code=400, detail=str(e))
    return ExplainedPredictionResponse(**result, **explanation)


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
def predict_batch(payload: BatchPredictionRequest):
    predictor = get_predictor()
    records = [p.model_dump(mode="json") for p in payload.patients]
    try:
        results = predictor.predict_batch(records)
    except Exception as e:
        logger.exception("Batch prediction failed")
        raise HTTPException(status_code=400, detail=str(e))
    return BatchPredictionResponse(results=[PredictionResponse(**r) for r in results])


@app.get("/", tags=["Root"])
def root():
    return {
        "service": "Lung Cancer Survival Prediction API",
        "version": APP_VERSION,
        "docs": "/docs",
        "health": "/health",
    }
