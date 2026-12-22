from fastapi.testclient import TestClient

from app.main import app

VALID_PAYLOAD = {
    "Age": 21,
    "Gender": "Male",
    "Country": "Canada",
    "Academic_Level": "Undergraduate",
    "Most_Used_Platform": "Instagram",
    "Purpose_Of_Use": "Entertainment",
    "Avg_Daily_Usage_Hours": 4.6,
    "Daily_Unlocks": 166,
    "Study_Hours": 4.0,
    "Physical_Activity_Hours": 1.8,
    "Sleep_Hours_Per_Night": 6.7,
    "Stress_Level": "Medium",
}


def test_health_ok():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["model_loaded"] is True


def test_meta_contains_metrics():
    with TestClient(app) as client:
        response = client.get("/meta")
        assert response.status_code == 200
        body = response.json()
        assert body["task"] == "regression"
        assert body["test_r2"] > 0.8
        assert body["n_rows"] > 0


def test_predict_valid_payload():
    with TestClient(app) as client:
        response = client.post("/predict", json=VALID_PAYLOAD)
        assert response.status_code == 200
        body = response.json()
        assert 3 <= body["predicted_mental_health_score"] <= 10
        assert 0 <= body["confidence"] <= 1
        assert body["band"] in {"lower", "moderate", "higher"}


def test_predict_rejects_negative_age():
    payload = dict(VALID_PAYLOAD)
    payload["Age"] = -5
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
        assert response.status_code == 422


def test_predict_accepts_age_25():
    payload = dict(VALID_PAYLOAD)
    payload["Age"] = 25
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        assert "extrapolation" in response.json()["note"]


def test_frontend_is_served():
    with TestClient(app) as client:
        response = client.get("/")
        assert response.status_code == 200
        assert "Student Mental Health Score Predictor" in response.text
