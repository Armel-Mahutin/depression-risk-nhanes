from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

EXAMPLE = {
    "Age": 34, "Gender": "female", "Education": "Some College", "MaritalStatus": "NeverMarried",
    "Poverty": 1.2, "HomeOwn": "Rent", "Work": "Looking", "BMI": 27.5, "PhysActive": "No",
    "SleepHrsNight": 5, "SleepTrouble": "Yes", "SmokingStatus": "Current", "AlcoholYear": 24,
    "HealthGen": "Fair", "DaysPhysHlthBad": 6, "Diabetes": "No",
}


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_returns_probability_and_factors():
    r = client.post("/predict", json=EXAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probability"] <= 1
    assert body["risk_level"] in {"low", "moderate", "high"}
    assert len(body["top_factors"]) > 0
    assert "disclaimer" in body


def test_optional_fields_can_be_missing():
    minimal = {k: EXAMPLE[k] for k in ["Age", "Gender", "Work", "PhysActive", "SleepTrouble", "HealthGen"]}
    assert client.post("/predict", json=minimal).status_code == 200


def test_invalid_input_rejected():
    bad = {**EXAMPLE, "Age": 12}
    assert client.post("/predict", json=bad).status_code == 422


def test_lower_risk_profile_scores_lower():
    low = {**EXAMPLE, "HealthGen": "Excellent", "SleepTrouble": "No", "Work": "Working",
           "MaritalStatus": "Married", "Poverty": 4.5, "SleepHrsNight": 8, "PhysActive": "Yes",
           "SmokingStatus": "Never", "DaysPhysHlthBad": 0}
    p_high = client.post("/predict", json=EXAMPLE).json()["probability"]
    p_low = client.post("/predict", json=low).json()["probability"]
    assert p_low < p_high
