"""Integration test terhadap API yang SEDANG BERJALAN (staging) - Deployment Gate (langkah 16).

Kegunaan : memastikan container staging benar-benar sehat sebelum dipromosikan ke produksi:
           endpoint ada, format keluaran benar, waktu respons wajar.
Input    : env API_URL (mis. http://localhost:8001). Jika tidak di-set, test dilewati.
Output   : pass/fail pytest -> menentukan lanjut ke produksi atau rollback.
Cara pakai: API_URL=http://localhost:8001 pytest tests/integration -v
Signifikansi: "Offline accuracy bagus tidak menjamin sistem produksi baik" (Sesi 5) - ini
              menguji sistem utuh, bukan hanya model.
"""

from __future__ import annotations

import os
import time

import httpx
import pytest

API_URL = os.getenv("API_URL")
pytestmark = pytest.mark.skipif(not API_URL, reason="API_URL tidak di-set")

PATIENT = {
    "gender": "Male", "age": 68, "hypertension": 1, "heart_disease": 1, "ever_married": "Yes",
    "work_type": "Self-employed", "Residence_type": "Rural", "avg_glucose_level": 190.0,
    "bmi": 31.2, "smoking_status": "smokes",
}


def test_health_ok():
    r = httpx.get(f"{API_URL}/health", timeout=10)
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_schema_and_latency():
    start = time.perf_counter()
    r = httpx.post(f"{API_URL}/predict", json=PATIENT, timeout=10)
    elapsed = time.perf_counter() - start
    assert r.status_code == 200
    body = r.json()
    for key in ("risk_probability", "risk_flag", "risk_label", "threshold", "model_version"):
        assert key in body
    assert 0 <= body["risk_probability"] <= 1
    assert elapsed < 1.0, f"respons terlalu lambat: {elapsed:.2f}s"


def test_invalid_payload_is_rejected():
    assert httpx.post(f"{API_URL}/predict", json={"age": -5}, timeout=10).status_code == 422
