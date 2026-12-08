"""Charge une paire modèle/explainer d'un même run au démarrage."""

from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, FiniteFloat

from src.common import FEATURES, explain, load_assets, top_indices


class HeartInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    age: FiniteFloat
    sex: FiniteFloat
    cp: FiniteFloat
    trestbps: FiniteFloat
    chol: FiniteFloat
    fbs: FiniteFloat
    restecg: FiniteFloat
    thalach: FiniteFloat
    exang: FiniteFloat
    oldpeak: FiniteFloat
    slope: FiniteFloat
    ca: FiniteFloat | None
    thal: FiniteFloat | None


@asynccontextmanager
async def lifespan(app):
    app.state.assets = load_assets()
    yield


app = FastAPI(title="Heart XAI", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "run_id": request.app.state.assets.run_id}


@app.post("/predict")
def predict(payload: HeartInput, request: Request):
    assets = request.app.state.assets
    payload_data = payload.model_dump()
    rows = pd.DataFrame([payload_data], columns=list(FEATURES), dtype=float)
    probability = float(assets.model.predict_proba(rows)[0, 1])
    values = explain(assets.explainer, rows)[0]
    top = [
        {"feature": FEATURES[index], "value": payload_data[FEATURES[index]],
         "shap_value": float(values[index])}
        for index in top_indices(values)
    ]
    return {
        "probability": probability,
        "prediction": int(probability >= 0.5),
        "run_id": assets.run_id,
        "shap_scale": "log_odds",
        "base_value": float(np.asarray(assets.explainer.expected_value).item()),
        "top_3": top,
    }
