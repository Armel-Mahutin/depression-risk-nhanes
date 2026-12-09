"""REST API for the depression-risk screening model.

Run locally: uvicorn main:app --reload
Docs: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

from typing import Literal, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from predict import load, predict

DISCLAIMER = (
    "Educational project. This estimate is not a diagnosis and does not replace a health "
    "professional. If you feel low, hopeless or think about harming yourself, please contact "
    "a doctor or a local helpline."
)

app = FastAPI(
    title="Depression Risk Screening API",
    version="2.0.0",
    description="Estimates the probability of a positive PHQ-2 depression screen (score >= 3) from "
    "socio-demographic, lifestyle and health answers, without any question on mood. Developed on "
    "NHANES 2009-2010 (survey-weighted), temporally validated on 2011-2012. " + DISCLAIMER,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


class Person(BaseModel):
    Age: int = Field(..., ge=18, le=80, examples=[34])
    Gender: Literal["female", "male"]
    Education: Optional[Literal["8th Grade", "9 - 11th Grade", "High School", "Some College", "College Grad"]] = None
    MaritalStatus: Optional[Literal["Married", "LivePartner", "NeverMarried", "Divorced", "Separated", "Widowed"]] = None
    Poverty: Optional[float] = Field(None, ge=0, le=5, description="Family income / poverty line (0-5)")
    HomeOwn: Optional[Literal["Own", "Rent", "Other"]] = None
    Work: Literal["Working", "NotWorking", "Looking"]
    BMI: Optional[float] = Field(None, ge=13, le=80)
    PhysActive: Literal["Yes", "No"]
    SleepHrsNight: Optional[int] = Field(None, ge=2, le=12)
    SleepTrouble: Literal["No", "Yes"]
    SmokingStatus: Optional[Literal["Never", "Former", "Current"]] = None
    AlcoholYear: Optional[int] = Field(None, ge=0, le=364, description="Days with alcohol in the past year")
    HealthGen: Literal["Excellent", "Vgood", "Good", "Fair", "Poor"]
    DaysPhysHlthBad: int = Field(0, ge=0, le=30, description="Days of poor physical health, past 30 days")
    Diabetes: Literal["No", "Yes"] = "No"

    model_config = {"json_schema_extra": {"examples": [{
        "Age": 34, "Gender": "female", "Education": "Some College", "MaritalStatus": "NeverMarried",
        "Poverty": 1.2, "HomeOwn": "Rent", "Work": "Looking", "BMI": 27.5, "PhysActive": "No",
        "SleepHrsNight": 5, "SleepTrouble": "Yes", "SmokingStatus": "Current", "AlcoholYear": 24,
        "HealthGen": "Fair", "DaysPhysHlthBad": 6, "Diabetes": "No"}]}}


@app.get("/")
def root():
    return {"name": "Depression Risk Screening API", "docs": "/docs", "disclaimer": DISCLAIMER}


@app.get("/health")
def health():
    load()
    return {"status": "ok"}


@app.get("/model-info")
def model_info():
    _, meta = load()
    keys = ["model", "version", "trained_on", "data", "target", "prevalence", "threshold", "test", "fairness", "importance"]
    return {k: meta[k] for k in keys}


@app.post("/predict")
def predict_endpoint(person: Person):
    result = predict(person.model_dump())
    result["disclaimer"] = DISCLAIMER
    return result
