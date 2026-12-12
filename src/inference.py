"""Inti inferensi yang dipakai BERSAMA oleh FastAPI (real-time) dan batch inference.

Kegunaan
    Satu tempat untuk memuat artefak (preprocessor + model + threshold) dan
    menghitung probabilitas risiko stroke. Dengan satu kode yang sama, hasil
    real-time dan batch pasti konsisten (mencegah training-serving skew,
    topik Sesi 2 & 6).

Input yang dibutuhkan
    Folder artefak (default `artifacts/`) berisi:
      preprocessor.joblib, model.joblib, model_meta.json  (hasil `dvc repro`)
    Opsional: reports/registry.json (untuk membaca nomor versi champion).

Output yang dihasilkan
    Objek ModelBundle, dan DataFrame dengan kolom tambahan
    `risk_probability` (0-1) dan `risk_flag` (1 = perlu pemeriksaan lanjutan).

Cara pakai
    from src.inference import load_bundle, predict_frame
    bundle = load_bundle("artifacts")
    hasil = predict_frame(bundle, dataframe_pasien)

Signifikansi / manfaat ke depan
    Menjadi "kontrak" antara training dan serving; kalau model diganti
    (retraining), API & batch tidak perlu diubah.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

import src.features  # noqa: F401  (diperlukan agar joblib bisa meng-unpickle StrokeFeatureEngineer)

RAW_FEATURES = [
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "ever_married",
    "work_type",
    "Residence_type",
    "avg_glucose_level",
    "bmi",
    "smoking_status",
]


@dataclass
class ModelBundle:
    preprocessor: Any
    model: Any
    threshold: float
    features: list[str]
    name: str
    version: str
    meta: dict


def _resolve_version(meta: dict, registry_path: Path) -> str:
    env = os.getenv("MODEL_VERSION")
    if env:
        return env
    if registry_path.exists():
        try:
            champion = json.loads(registry_path.read_text(encoding="utf-8")).get("champion")
            if champion and champion.get("version") is not None:
                return f"v{champion['version']}"
        except (json.JSONDecodeError, OSError):
            pass
    trained = str(meta.get("trained_at_utc", "unknown"))[:10]
    return f"{meta.get('model_name', 'model')}@{trained}"


def load_bundle(artifacts_dir: str | Path | None = None, registry_path: str | Path | None = None) -> ModelBundle:
    art = Path(artifacts_dir or os.getenv("ARTIFACTS_DIR", "artifacts"))
    reg = Path(registry_path or os.getenv("REGISTRY_PATH", "reports/registry.json"))
    meta = json.loads((art / "model_meta.json").read_text(encoding="utf-8"))
    return ModelBundle(
        preprocessor=joblib.load(art / "preprocessor.joblib"),
        model=joblib.load(art / "model.joblib"),
        threshold=float(meta["decision_threshold"]),
        features=list(meta["features"]),
        name=str(meta.get("model_name", "model")),
        version=_resolve_version(meta, reg),
        meta=meta,
    )


def predict_frame(bundle: ModelBundle, df: pd.DataFrame) -> pd.DataFrame:
    """Hitung risk_probability & risk_flag untuk DataFrame berisi 10 fitur mentah."""
    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ada: {missing}")
    raw = df[RAW_FEATURES].copy()
    transformed = bundle.preprocessor.transform(raw)
    X = pd.DataFrame(np.asarray(transformed), columns=bundle.features)
    proba = bundle.model.predict_proba(X)[:, 1]
    out = df.copy()
    out["risk_probability"] = np.round(proba.astype(float), 6)
    out["risk_flag"] = (proba >= bundle.threshold).astype(int)
    return out
