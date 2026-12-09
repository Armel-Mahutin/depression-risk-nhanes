"""Load the trained model and return a risk estimate with a simple explanation."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import base64
import io

import joblib
import numpy as np

from features import FEATURES, to_frame

HERE = Path(__file__).resolve().parent
# Model files sit next to this file (flat layout) or in a "model" folder.
MODEL_DIR = HERE if (HERE / "metadata.json").exists() else HERE / "model"

LABELS = {
    "Age": "Age", "Poverty": "Income-to-poverty ratio", "BMI": "BMI",
    "SleepHrsNight": "Hours of sleep", "AlcoholYear": "Drinking days per year",
    "DaysPhysHlthBad": "Days of poor physical health", "Gender": "Sex",
    "Education": "Education", "MaritalStatus": "Marital status", "HomeOwn": "Housing",
    "Work": "Employment", "PhysActive": "Physical activity", "SleepTrouble": "Sleep trouble",
    "SmokingStatus": "Smoking", "HealthGen": "Self-rated health", "Diabetes": "Diabetes",
}


@lru_cache(maxsize=1)
def load():
    # The model is stored as base64 text so the repository holds no binary files.
    b64 = MODEL_DIR / "model.b64"
    if b64.exists():
        model = joblib.load(io.BytesIO(base64.b64decode(b64.read_text())))
    else:
        model = joblib.load(MODEL_DIR / "model.joblib")
    meta = json.loads((MODEL_DIR / "metadata.json").read_text())
    return model, meta


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return float(np.log(p / (1 - p)))


def risk_level(p: float, prevalence: float) -> str:
    if p < 0.75 * prevalence:
        return "low"
    if p < 1.75 * prevalence:
        return "moderate"
    return "high"


def predict(record: dict, top: int = 5) -> dict:
    """Probability, risk level and the factors that move this person's risk most.

    Each factor's contribution is the change in log-odds when that single input
    is replaced by the typical value in the training data (median or most
    frequent category). Positive values raise the estimated risk.
    """
    model, meta = load()
    x = to_frame(record)
    p = float(model.predict_proba(x)[0, 1])
    base = _logit(p)
    contrib = []
    for f in FEATURES:
        if x.at[0, f] is None or (isinstance(x.at[0, f], float) and np.isnan(x.at[0, f])):
            continue
        ref = x.copy()
        ref.at[0, f] = meta["reference"][f]
        delta = base - _logit(float(model.predict_proba(ref)[0, 1]))
        if abs(delta) >= 0.05:
            contrib.append({"feature": f, "label": LABELS[f], "value": record.get(f),
                            "effect": round(delta, 3)})
    contrib.sort(key=lambda d: -abs(d["effect"]))
    return {
        "probability": round(p, 3),
        "risk_level": risk_level(p, meta["prevalence"]),
        "screen_positive": p >= meta["threshold"],
        "threshold": meta["threshold"],
        "population_prevalence": meta["prevalence"],
        "top_factors": contrib[:top],
        "model_version": meta["version"],
    }
