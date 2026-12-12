"""Test FastAPI (langkah 4 CI: pengujian fungsi prediksi). Memakai model hasil fixture `workspace`."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

PATIENT = {
    "gender": "Female", "age": 72, "hypertension": 1, "heart_disease": 0,
    "ever_married": "Yes", "work_type": "Private", "Residence_type": "Urban",
    "avg_glucose_level": 215.4, "bmi": None, "smoking_status": "formerly smoked",
}


@pytest.fixture()
def client(workspace, monkeypatch, tmp_path):
    monkeypatch.setenv("ARTIFACTS_DIR", str(workspace["artifacts"]))
    monkeypatch.setenv("REGISTRY_PATH", str(tmp_path / "none.json"))
    monkeypatch.setenv("PREDICTION_LOG", str(tmp_path / "log.jsonl"))
    from app.api import app

    with TestClient(app) as c:
        yield c, tmp_path / "log.jsonl"


def test_health(client):
    c, _ = client
    r = c.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_returns_valid_probability_and_logs(client):
    c, log = client
    r = c.post("/predict", json=PATIENT)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["risk_probability"] <= 1.0
    assert body["risk_flag"] in (0, 1)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["age"] == 72


def test_high_risk_patient_scores_above_low_risk(client):
    c, _ = client
    low = dict(PATIENT, age=25, hypertension=0, avg_glucose_level=85, ever_married="No")
    assert c.post("/predict", json=PATIENT).json()["risk_probability"] > c.post("/predict", json=low).json()["risk_probability"]


@pytest.mark.parametrize("field,value", [("age", 200), ("gender", "Other"), ("avg_glucose_level", 5), ("hypertension", 3)])
def test_invalid_input_rejected(client, field, value):
    c, _ = client
    assert c.post("/predict", json={**PATIENT, field: value}).status_code == 422


def test_batch_endpoint(client):
    c, _ = client
    r = c.post("/predict/batch", json=[PATIENT, dict(PATIENT, age=30)])
    assert r.status_code == 200 and len(r.json()) == 2
