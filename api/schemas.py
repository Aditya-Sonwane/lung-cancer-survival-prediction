from datetime import date
from typing import Literal, List, Optional
from pydantic import BaseModel, Field, field_validator, ConfigDict


YesNo = Literal["yes", "no"]


class PatientRecord(BaseModel):
    age: int = Field(..., ge=0, le=110, description="Patient age at diagnosis")
    gender: Literal["male", "female"]
    country: str = Field(..., min_length=2, max_length=64)
    diagnosis_date: date
    cancer_stage: Literal["Stage I", "Stage II", "Stage III", "Stage IV"]
    family_history: YesNo
    smoking_status: Literal["never smoked", "former smoker", "current smoker", "passive smoker"]
    bmi: float = Field(..., ge=10, le=70)
    cholesterol_level: float = Field(..., ge=80, le=500)
    hypertension: YesNo
    asthma: YesNo
    cirrhosis: YesNo
    other_cancer: YesNo
    treatment_type: Literal["surgery", "chemotherapy", "radiation", "combined"]
    end_treatment_date: date

    @field_validator("end_treatment_date")
    @classmethod
    def end_after_start(cls, v, info):
        diag = info.data.get("diagnosis_date")
        if diag and v < diag:
            raise ValueError("end_treatment_date must be on/after diagnosis_date")
        return v

    model_config = ConfigDict(json_schema_extra={
            "example": {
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
                "end_treatment_date": "2021-11-20",
            }
    })


class PredictionResponse(BaseModel):
    prediction: str
    survival_probability: float
    death_probability: float
    model_used: str


class ExplainedPredictionResponse(PredictionResponse):
    base_value: float
    top_contributions: List[dict]


class BatchPredictionRequest(BaseModel):
    patients: List[PatientRecord]


class BatchPredictionResponse(BaseModel):
    results: List[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: Optional[str] = None
    version: str
