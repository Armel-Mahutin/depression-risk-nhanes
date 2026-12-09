"""Shared feature definitions for the depression-screening model.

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

# PHQ-2 item scores. NHANESraw merges "more than half the days" (2) and
# "nearly every day" (3) into a single level, "Most". The primary analysis
# scores it 2 (a positive screen is then certain); a sensitivity analysis
# scores it 3 (upper bound).
PHQ_SCORE_LOW = {"None": 0, "Several": 1, "Most": 2}
PHQ_SCORE_HIGH = {"None": 0, "Several": 1, "Most": 3}


def load_raw(path) -> pd.DataFrame:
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
    """Adults who answered both PHQ-2 items, with the outcome, the model
    features, the survey design variables and the audit variable Race1."""
    d = raw[(raw["Age"] >= 18) & raw["Depressed"].notna() & raw["LittleInterest"].notna()].copy()
    d["SmokingStatus"] = smoking_status(d)
    low = d["LittleInterest"].map(PHQ_SCORE_LOW) + d["Depressed"].map(PHQ_SCORE_LOW)
    high = d["LittleInterest"].map(PHQ_SCORE_HIGH) + d["Depressed"].map(PHQ_SCORE_HIGH)
    d["phq2_low"], d["phq2_high"] = low, high
    # Outcome: positive PHQ-2 screen (score >= 3, Kroenke et al. 2003).
    d["target"] = (low >= 3).astype(int)
    d["target_upper"] = (high >= 3).astype(int)
    # The PHQ is asked in the mobile examination centre: MEC weights apply.
    # Combined 4-year weight = 2-year weight / 2 (NCHS analytic guidelines).
    d["weight"] = d["WTMEC2YR"] / 2
    keep = ["ID", "SurveyYr", "SDMVSTRA", "SDMVPSU", "weight", "Race1",
            "phq2_low", "phq2_high", "target", "target_upper"] + FEATURES
    return d[keep].reset_index(drop=True)


def to_frame(record: dict) -> pd.DataFrame:
    """One input record (from the API or the app) to a one-row DataFrame."""
    row = {f: record.get(f) for f in FEATURES}
    return pd.DataFrame([row], columns=FEATURES)
