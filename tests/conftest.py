"""Fixture bersama: melatih pipeline kecil dari data SIMULASI agar test tidak butuh dataset asli.

Kegunaan : membuat artefak (preprocessor, model, meta, metrics) di folder sementara.
Input    : tidak ada (data dibuat oleh src.simulate_data).
Output   : fixture `workspace` (dict path) yang dipakai test_api, test_monitor, test_batch, test_gate.
Cara pakai: otomatis dipakai pytest (`pytest -v`).
Signifikansi: CI dapat memverifikasi seluruh pipeline end-to-end di GitHub Actions tanpa DVC remote.
"""

from __future__ import annotations

import pytest

from src.preprocess import run_preprocessing
from src.simulate_data import make_stroke_like
from src.train import run_training


@pytest.fixture(scope="session")
def workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("ws")
    raw = root / "raw.csv"
    make_stroke_like(3000, seed=1, add_other_gender=True).to_csv(raw, index=False)
    processed, artifacts, reports = root / "processed", root / "artifacts", root / "reports"
    run_preprocessing(raw_csv_path=raw, processed_dir=processed, artifacts_dir=artifacts)
    run_training(
        train_path=processed / "train_transformed.csv",
        test_path=processed / "test_transformed.csv",
        artifacts_dir=artifacts, reports_dir=reports,
        model_names=["logreg", "gradient_boosting"], cv_folds=3, n_jobs=1, use_mlflow=False,
    )
    return {"root": root, "raw": raw, "processed": processed, "artifacts": artifacts, "reports": reports}
