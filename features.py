"""Shared feature definitions for the depression-risk model.

The same code prepares the training data and the inputs received by the
API and the web app, so the model always sees identical features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC = ["Age", "Poverty", "BMI", "SleepHrsNight", "AlcoholYear", "DaysPhysHlthBad"]
CATEGORICAL = [
    "Gender",
    "Education",
    "MaritalStatus",
    "HomeOwn",
    "Work",
    "PhysActive",
    "SleepTrouble",
    "SmokingStatus",
    "HealthGen",
    "Diabetes",
]
FEATURES = NUMERIC + CATEGORICAL

# Allowed values, used by the API schema and the app's drop-down menus.
CHOICES = {
    "Gender": ["female", "male"],
    "Education": ["8th Grade", "9 - 11th Grade", "High School", "Some College", "College Grad"],
    "MaritalStatus": ["Married", "LivePartner", "NeverMarried", "Divorced", "Separated", "Widowed"],
    "HomeOwn": ["Own", "Rent", "Other"],
    "Work": ["Working", "NotWorking", "Looking"],
    "PhysActive": ["Yes", "No"],
    "SleepTrouble": ["No", "Yes"],
    "SmokingStatus": ["Never", "Former", "Current"],
    "HealthGen": ["Excellent", "Vgood", "Good", "Fair", "Poor"],
    "Diabetes": ["No", "Yes"],
}

RANGES = {
    "Age": (18, 80),
    "Poverty": (0.0, 5.0),
    "BMI": (13.0, 80.0),
    "SleepHrsNight": (2, 12),
    "AlcoholYear": (0, 364),
    "DaysPhysHlthBad": (0, 30),
}


def load_raw(path: str) -> pd.DataFrame:
    """Read the NHANES csv. "None" is a real answer (no depressed days),
    so only "NA" and empty cells are treated as missing."""
    return pd.read_csv(path, keep_default_na=False, na_values=["NA", ""])


def smoking_status(df: pd.DataFrame) -> pd.Series:
    """Never / Former / Current, from Smoke100 and SmokeNow."""
    status = pd.Series(np.nan, index=df.index, dtype="object")
    status[df["Smoke100"] == "No"] = "Never"
    status[(df["Smoke100"] == "Yes") & (df["SmokeNow"] == "No")] = "Former"
    status[(df["Smoke100"] == "Yes") & (df["SmokeNow"] == "Yes")] = "Current"
    return status


def build_dataset(raw: pd.DataFrame) -> pd.DataFrame:
    """Adults with a depression answer, with the target and model features."""
    d = raw[(raw["Age"] >= 18) & raw["Depressed"].notna()].copy()
    d["SmokingStatus"] = smoking_status(d)
    # Target: felt down, depressed or hopeless on several days or more
    # in the past two weeks (PHQ-9 item 2).
    d["target"] = d["Depressed"].isin(["Several", "Most"]).astype(int)
    keep = ["ID", "Race1", "target"] + FEATURES
    return d[keep].reset_index(drop=True)


def to_frame(record: dict) -> pd.DataFrame:
    """One input record (from the API or the app) to a one-row DataFrame."""
    row = {f: record.get(f) for f in FEATURES}
    return pd.DataFrame([row], columns=FEATURES)
