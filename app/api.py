"""FastAPI: layanan prediksi real-time risiko stroke (langkah 20 diagram CI/CD).

Kegunaan
    Mengubah model menjadi layanan HTTP (Sesi 4: "Request -> Prediction -> Response")
    yang dibungkus Docker. Dipakai oleh UI Streamlit dan oleh integration test.
    Setiap prediksi dicatat ke log JSONL untuk monitoring drift (Sesi 11).

Input yang dibutuhkan
    - Artefak di artifacts/ (atau ARTIFACTS_DIR): preprocessor.joblib, model.joblib, model_meta.json
    - JSON pasien (POST /predict) dengan 10 fitur; bmi boleh kosong (diimputasi median train)
    - Env opsional: MODEL_VERSION, PREDICTION_LOG (default monitoring/prediction_log.jsonl)

Output yang dihasilkan
    - GET  /health        -> status layanan, nama & versi model, threshold
    - POST /predict       -> risk_probability, risk_flag, risk_label, threshold, model_version
    - POST /predict/batch -> daftar hasil untuk banyak pasien (maks 1000)
    - Baris log per prediksi di monitoring/prediction_log.jsonl

Cara pakai
    uvicorn app.api:app --reload --port 8000        # lalu buka http://localhost:8000/docs
    curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d @sample_patient.json

Signifikansi / manfaat ke depan
    Satu antarmuka standar: UI, sistem rumah sakit, atau skrip lain bisa memanggil
    model tanpa tahu isi modelnya; mengganti model = membangun ulang image, bukan menulis ulang aplikasi.
    DISCLAIMER: alat bantu skrining, bukan diagnosis.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.inference import ModelBundle, load_bundle, predict_frame

logger = logging.getLogger("stroke-api")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(message)s")

_log_lock = threading.Lock()


class Patient(BaseModel):
    """Skema input; rentang nilai mengikuti skema Pandera pada src/validate.py."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "gender": "Female", "age": 72, "hypertension": 1, "heart_disease": 0,
                "ever_married": "Yes", "work_type": "Private", "Residence_type": "Urban",
                "avg_glucose_level": 215.4, "bmi": None, "smoking_status": "formerly smoked",
            }
        }
    )
    gender: Literal["Male", "Female"]
    age: float = Field(gt=0, le=120)
    hypertension: Literal[0, 1]
    heart_disease: Literal[0, 1]
    ever_married: Literal["Yes", "No"]
    work_type: Literal["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
    Residence_type: Literal["Urban", "Rural"]
    avg_glucose_level: float = Field(ge=40, le=400)
    bmi: Optional[float] = Field(default=None, ge=10, le=100)
    smoking_status: Literal["formerly smoked", "never smoked", "smokes", "Unknown"]


class Prediction(BaseModel):
    risk_probability: float
    risk_flag: int
    risk_label: str
    threshold: float
    model_version: str
    latency_ms: float


def _label(flag: int) -> str:
    return "BERISIKO TINGGI - disarankan pemeriksaan lanjutan" if flag else "Risiko rendah"


def _log_predictions(rows: list[dict]) -> None:
    path = Path(os.getenv("PREDICTION_LOG", "monitoring/prediction_log.jsonl"))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _log_lock, open(path, "a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, default=str) + "\n")
    except OSError as exc:  # logging tidak boleh menjatuhkan layanan
        logger.warning("Gagal menulis log prediksi: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.bundle = load_bundle()
    b: ModelBundle = app.state.bundle
    logger.info("Model dimuat: %s (%s), threshold=%.4f", b.name, b.version, b.threshold)
    yield


app = FastAPI(title="Stroke Risk Screening API", version="1.0.0", lifespan=lifespan)


def _score(patients: list[Patient]) -> list[Prediction]:
    start = time.perf_counter()
    bundle: ModelBundle = app.state.bundle
    df = pd.DataFrame([p.model_dump() for p in patients])
    out = predict_frame(bundle, df)
    latency = (time.perf_counter() - start) * 1000
    results = [
        Prediction(
            risk_probability=float(r.risk_probability), risk_flag=int(r.risk_flag),
            risk_label=_label(int(r.risk_flag)), threshold=bundle.threshold,
            model_version=bundle.version, latency_ms=round(latency / len(out), 3),
        )
        for r in out.itertuples()
    ]
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _log_predictions([
        {**row, "risk_probability": res.risk_probability, "risk_flag": res.risk_flag,
         "model_version": bundle.version, "scored_at_utc": ts, "source": "api"}
        for row, res in zip(df.to_dict("records"), results)
    ])
    return results


@app.get("/health")
def health() -> dict:
    b: Optional[ModelBundle] = getattr(app.state, "bundle", None)
    if b is None:
        raise HTTPException(status_code=503, detail="Model belum dimuat")
    return {"status": "ok", "model": b.name, "model_version": b.version, "threshold": b.threshold}


@app.post("/predict", response_model=Prediction)
def predict(patient: Patient) -> Prediction:
    return _score([patient])[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(patients: list[Patient]) -> list[Prediction]:
    if not 1 <= len(patients) <= 1000:
        raise HTTPException(status_code=422, detail="Jumlah pasien harus 1-1000")
    return _score(patients)
