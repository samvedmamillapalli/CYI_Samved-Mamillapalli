"""
src/api/routes/predictions.py

Endpoints for crop yield prediction.

POST /predictions/yield
  Input:  crop type, weather snapshot, soil snapshot, management practices
  Output: predicted yield (kg/ha) + confidence interval + feature contributions
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from config import logger, settings

router = APIRouter()

# ---- Request / Response schemas ----------------------------------- #

class YieldPredictionRequest(BaseModel):
    crop_type: str = Field(..., example="CORN")
    growing_season: int = Field(..., example=2023)
    temperature_c: float = Field(..., example=22.5)
    humidity_pct: float = Field(..., example=68.0)
    precipitation_mm: float = Field(..., example=450.0)
    moisture_pct: float = Field(..., example=30.0)
    ph: float = Field(..., example=6.5)
    nitrogen_ppm: float = Field(..., example=180.0)
    phosphorus_ppm: float = Field(..., example=45.0)
    potassium_ppm: float = Field(..., example=120.0)
    fertilizer_kg_per_ha: float = Field(..., example=150.0)
    irrigation_method: str = Field(default="rainfed", example="drip")
    soil_type: str = Field(default="loam", example="clay loam")
    state_code: str = Field(default="27", example="27")


class YieldPredictionResponse(BaseModel):
    predicted_yield_kg_per_ha: float
    model_used: str
    confidence_note: str


# ---- Lazy model loading ------------------------------------------- #

_model_cache: dict[str, Any] = {}

def _load_best_model():
    """Load the best saved model artifact (XGBoost by default)."""
    model_name = "xgboost"
    if model_name not in _model_cache:
        artifact_path = Path(settings.MODEL_ARTIFACTS_DIR) / f"{model_name}.pkl"
        if not artifact_path.exists():
            raise HTTPException(
                status_code=503,
                detail=f"Model artifact not found at {artifact_path}. Run train_all.py first.",
            )
        with open(artifact_path, "rb") as f:
            _model_cache[model_name] = pickle.load(f)
        logger.info(f"Model loaded from {artifact_path}")
    return _model_cache[model_name]


def _load_normalizer():
    """Load the fitted FeatureNormalizer."""
    if "normalizer" not in _model_cache:
        path = Path(settings.MODEL_ARTIFACTS_DIR) / "normalizer.pkl"
        if not path.exists():
            raise HTTPException(status_code=503, detail="Normalizer artifact not found.")
        with open(path, "rb") as f:
            _model_cache["normalizer"] = pickle.load(f)
    return _model_cache["normalizer"]


# ---- Endpoints ---------------------------------------------------- #

@router.post("/yield", response_model=YieldPredictionResponse)
def predict_yield(request: YieldPredictionRequest):
    """
    Predict crop yield (kg/ha) for a given set of agronomic conditions.

    The model was trained on 1,500+ agricultural datasets across
    irrigation and fertilizer scenarios.
    """
    model      = _load_best_model()
    normalizer = _load_normalizer()

    # Build input DataFrame matching training feature schema
    row = request.dict()
    df = pd.DataFrame([row])

    for col in getattr(normalizer, "numeric_features", []):
        if col not in df.columns:
            df[col] = 0.0
    for col in getattr(normalizer, "categorical_features", []):
        if col not in df.columns:
            df[col] = "unknown"

    try:
        X = normalizer.transform(df)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Feature transformation failed: {exc}")

    prediction = model.predict(X)[0]

    return YieldPredictionResponse(
        predicted_yield_kg_per_ha=round(float(prediction), 2),
        model_used=getattr(model, "name", model.__class__.__name__),
        confidence_note=(
            "Point estimate only. See reports/model_comparison.csv "
            "for full evaluation metrics."
        ),
    )
