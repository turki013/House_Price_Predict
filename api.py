"""FastAPI serving for the Riyadh villa price estimator.

Run `python train.py` first (builds house_price_model.joblib locally), then:
    uvicorn api:app --port 8000
Endpoints: GET /health, POST /predict, POST /predict_batch.
If the artifact is missing the API answers 503 with instructions instead of
crashing. Prediction logic lives in predict.py (shared with the CLI/notebook).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from aqar_benchmark_mapper import AqarBenchmarkMapper
from predict import MODEL_PATH, ModelNotTrainedError, load_artifact, predict_property

ROOT = Path(__file__).resolve().parent

app = FastAPI(
    title="Riyadh Villa Price Estimator API",
    description=("Estimates Riyadh villa asking prices (2015-16 level) with a "
                 "conformal prediction interval, plus a 2026 figure scaled by "
                 "the Aqar index growth ratio. Research estimate, not a "
                 "certified valuation."),
    version="3.0.0",
)

_MODEL_ARTIFACT = None
_MAPPER = None
MODEL_FILE = MODEL_PATH  # monkeypatched in tests


def get_model() -> dict:
    global _MODEL_ARTIFACT
    if _MODEL_ARTIFACT is None:
        try:
            _MODEL_ARTIFACT = load_artifact(MODEL_FILE)
        except ModelNotTrainedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _MODEL_ARTIFACT


def get_mapper() -> AqarBenchmarkMapper:
    global _MAPPER
    if _MAPPER is None:
        _MAPPER = AqarBenchmarkMapper()
    return _MAPPER


class PropertyInput(BaseModel):
    size: float = Field(..., ge=100.0, le=1200.0,
                        description="Plot size in m2 (training range 100-1200)")
    district: str = Field(..., min_length=2,
                          description="Riyadh district, e.g. 'النرجس' or 'حي الياسمين - الرياض'")
    bedrooms: Optional[float] = Field(None, ge=1.0, le=20.0)
    bathrooms: Optional[float] = Field(None, ge=1.0, le=15.0)
    details: Optional[str] = Field("", description="Listing description text")
    title: Optional[str] = Field("", description="Listing title")


class PredictionInterval(BaseModel):
    level: float
    lower_2016_sar: float
    upper_2016_sar: float
    lower_2026_sar: float
    upper_2026_sar: float
    note: str


class PricePredictionResponse(BaseModel):
    district: str
    size_m2: float
    size_bucket: str
    champion_name: Optional[str] = None
    predicted_price_2016_sar: float
    predicted_price_2026_sar: float
    prediction_interval: Optional[PredictionInterval] = None
    aqar_benchmark_2026_sar: float
    growth_ratio_applied: float
    is_district_benchmark_imputed: bool
    warnings: List[str]
    features_used: Dict[str, Any]


class BatchPredictionRequest(BaseModel):
    properties: List[PropertyInput] = Field(..., min_length=1, max_length=100)


def _round_money(result: dict) -> dict:
    for key in ("predicted_price_2016_sar", "predicted_price_2026_sar",
                "aqar_benchmark_2026_sar"):
        result[key] = round(result[key], -3)
    result["growth_ratio_applied"] = round(result["growth_ratio_applied"], 4)
    interval = result.get("prediction_interval")
    if interval:
        for key in ("lower_2016_sar", "upper_2016_sar",
                    "lower_2026_sar", "upper_2026_sar"):
            interval[key] = round(interval[key], -3)
    return result


@app.get("/health")
def health_check():
    artifact = get_model()
    return {
        "status": "healthy",
        "model_version": app.version,
        "champion_architecture": artifact.get("champion_name"),
        "training_samples": artifact.get("n_train"),
        "prediction_interval_level": (artifact.get("conformal") or {}).get("level"),
    }


@app.post("/predict", response_model=PricePredictionResponse)
def predict_single_price(prop: PropertyInput):
    result = predict_property(
        get_model(), get_mapper(), size=prop.size, district=prop.district,
        bedrooms=prop.bedrooms, bathrooms=prop.bathrooms,
        title=prop.title or "", details=prop.details or "")
    return _round_money(result)


@app.post("/predict_batch", response_model=List[PricePredictionResponse])
def predict_batch_prices(req: BatchPredictionRequest):
    return [predict_single_price(p) for p in req.properties]
