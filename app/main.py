from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any

from datetime import datetime
import numpy as np
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
MODEL_DIR = ROOT_DIR / "model"

MODEL_PATH = MODEL_DIR / "energymodel.joblib"      # ensure the correct name of your model file
SCHEMA_PATH = MODEL_DIR / "feature_schema.json"    # ensure feature_schema.json exists and matches the model features exactly

app = FastAPI(title="ML Predictors", version="1.0.0")

# Loaded at startup
model = None
api_request_features: list[str] | None = None
model_features: list[str] | None = None
timestamp_format: str = "%Y-%m-%d %H:%M:%S"


class PredictRequest(BaseModel):
    # Example:
    # {
    #   "features": {
    #       "timestamp": "2026-06-02 18:30:00",
    #       "T3": 21.5,
    #       "T8": 20.8,
    #       "RH_out": 78.0,
    #       "lights": 40.0,
    #       "Press_mm_hg": 760.5
    #   }
    # }
    features: Dict[str, Any] = Field(
        ...,
        description="Raw API input features (must match schema api_request list)."
    )


class PredictResponse(BaseModel):
    prediction: float
    model_type: str
    used_features: int

@app.on_event("startup")
def _load_model():
    global model, api_request_features, model_features, timestamp_format

    if not MODEL_PATH.exists():
        raise RuntimeError(f"Darragh's Energy Model not found at {MODEL_PATH}")

    if not SCHEMA_PATH.exists():
        raise RuntimeError(f"Feature schema not found at {SCHEMA_PATH}")

    model = joblib.load(MODEL_PATH)

    with open(SCHEMA_PATH, "r") as f:
        schema = json.load(f)

    api_request_features = schema.get("api_request")
    if not api_request_features or not isinstance(api_request_features, list):
        raise RuntimeError(
            "feature_schema.json must contain a list under key 'api_request'."
        )

    model_features = schema.get("model_features")
    if not model_features or not isinstance(model_features, list):
        raise RuntimeError(
            "feature_schema.json must contain a list under key 'model_features'."
        )

    timestamp_format = schema.get("timestamp_format", timestamp_format)


def engineer_time_features(ts_str: str) -> Dict[str, float]:
    """
    Create engineered time features required by the model_features list.

    Schema expects:
    - hour_sin, hour_cos: cyclical hour-of-day encoding
    - dow_sin: cyclical day-of-week encoding (sine only, as per schema)
    """
    dt = datetime.strptime(ts_str, timestamp_format)

    hour = dt.hour + dt.minute / 60.0  # smoother than just dt.hour
    dow = dt.weekday()  # Monday=0 ... Sunday=6

    feats: Dict[str, float] = {}

    if "hour_sin" in model_features:
        feats["hour_sin"] = float(np.sin(2.0 * np.pi * hour / 24.0))
    if "hour_cos" in model_features:
        feats["hour_cos"] = float(np.cos(2.0 * np.pi * hour / 24.0))

    if "dow_sin" in model_features:
        feats["dow_sin"] = float(np.sin(2.0 * np.pi * dow / 7.0))
    if "dow_cos" in model_features:
        feats["dow_cos"] = float(np.cos(2.0 * np.pi * dow / 7.0))

    return feats
    
@app.get("/health")
def health():
    return {
        "status": "ok",
        "darragh_energy_model_loaded": model is not None,
        "api_request_features": len(api_request_features or []),
        "model_features": len(model_features or []),
    }
    
@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if model is None or api_request_features is None or model_features is None:
        raise HTTPException(
            status_code=503,
            detail="Model or schema not loaded."
        )

    incoming = req.features

    # 1) Validate required raw API inputs exist (schema api_request)
    missing_raw = [f for f in api_request_features if f not in incoming]
    if missing_raw:
        raise HTTPException(
            status_code=400,
            detail=f"Missing api_request fields: {missing_raw[:10]}{'...' if len(missing_raw) > 10 else ''}"
        )

    # 2) Parse timestamp and engineer required time features
    ts_str = incoming.get("timestamp")
    if not isinstance(ts_str, str) or not ts_str.strip():
        raise HTTPException(
            status_code=400,
            detail="Field 'timestamp' must be a non-empty string."
        )

    try:
        engineered = engineer_time_features(ts_str)
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid timestamp '{ts_str}' for format '{timestamp_format}': {e}"
        )

    # 3) Build model input row in exact model_features order
    row: Dict[str, Any] = {}
    for f in model_features:
        if f == "timestamp":
            continue
        elif f in incoming:
            row[f] = incoming[f]
        elif f in engineered:
            row[f] = engineered[f]
        else:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Cannot construct model feature '{f}'. "
                    "Ensure it is provided in api_request or implemented in time feature engineering."
                )
            )

    X = pd.DataFrame([row], columns=model_features)

    # 4) Predict
    try:
        y_hat = model.predict(X)
        pred = float(y_hat[0])
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Prediction failed: {e}"
        )

    return PredictResponse(
        prediction=pred,
        model_type=type(model).__name__,
        used_features=len(model_features),
    )
