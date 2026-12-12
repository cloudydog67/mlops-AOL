"""Test quality gate, batch inference, deteksi drift, dan retraining (CI langkah 4, 11, 23, 24)."""

from __future__ import annotations

import json

import pandas as pd

from src.batch_inference import run_batch
from src.monitor import detect_drift, run_monitor
from src.quality_gate import evaluate_gate
from src.simulate_data import make_stroke_like, sample_from_real

PARAMS = {"absolute": {"test_recall": 0.7, "test_roc_auc": 0.75}, "regression": {"metric": "cv_pr_auc", "tolerance": 0.02}}


def test_gate_passes_good_model():
    assert evaluate_gate({"test_recall": 0.84, "test_roc_auc": 0.83}, PARAMS)["status"] == "PASSED"


def test_gate_rejects_low_recall():
    res = evaluate_gate({"test_recall": 0.5, "test_roc_auc": 0.83}, PARAMS)
    assert res["status"] == "FAILED"


def test_gate_rejects_regression_vs_champion():
    champion = {"metrics": {"cv_pr_auc": 0.30}}
    res = evaluate_gate({"test_recall": 0.9, "test_roc_auc": 0.9, "cv_pr_auc": 0.20}, PARAMS, champion)
    assert res["status"] == "FAILED"


def test_gate_fails_when_metric_missing():
    assert evaluate_gate({"test_recall": 0.9}, PARAMS)["status"] == "FAILED"


def test_no_drift_on_same_distribution():
    ref = make_stroke_like(3000, seed=1)
    cur = make_stroke_like(600, seed=2, drift="none")
    summary, _ = detect_drift(ref, cur)
    assert not summary["retrain_recommended"]


def test_strong_drift_detected():
    ref = make_stroke_like(3000, seed=1)
    cur = make_stroke_like(600, seed=3, drift="strong")
    summary, table = detect_drift(ref, cur)
    assert summary["retrain_recommended"]
    assert "age" in summary["drifted_features"]


def test_too_little_data_never_triggers_retrain():
    ref = make_stroke_like(3000, seed=1)
    cur = make_stroke_like(20, seed=3, drift="strong")
    assert not detect_drift(ref, cur)[0]["retrain_recommended"]


def test_batch_inference_quarantines_bad_rows_and_sorts(workspace, tmp_path):
    batch = make_stroke_like(200, seed=5, with_labels=False)
    batch.loc[batch.index[0], "age"] = 999  # baris tidak valid
    path = tmp_path / "batch.csv"
    batch.to_csv(path, index=False)
    s = run_batch(path, tmp_path / "pred", workspace["artifacts"])
    assert s["rows_rejected"] == 1 and s["rows_scored"] == 199
    pred = pd.read_csv(tmp_path / "pred" / "batch_predictions.csv")
    assert pred["risk_probability"].is_monotonic_decreasing
    assert (tmp_path / "pred" / "batch_rejected.csv").exists()


def test_end_to_end_batch_then_monitor(workspace, tmp_path):
    batch = make_stroke_like(400, seed=7, drift="strong", with_labels=False)
    path = tmp_path / "drift.csv"
    batch.to_csv(path, index=False)
    s = run_batch(path, tmp_path / "pred", workspace["artifacts"])
    m = run_monitor(
        tmp_path / "pred" / "drift_predictions.csv",
        reference_path=workspace["processed"] / "train_cleaned.csv",
        out_dir=tmp_path / "drift", artifacts_dir=workspace["artifacts"], use_evidently=False,
    )
    assert s["rows_scored"] == 400 and m["retrain_recommended"]
    summary = json.loads((tmp_path / "drift" / "drift_summary.json").read_text())
    assert summary["status"] == "DRIFT_TERDETEKSI"
    assert (tmp_path / "drift" / "history.csv").exists()


def test_real_data_shift_older_is_detected_and_none_is_not():
    real = make_stroke_like(4000, seed=9)
    ref = real.sample(3000, random_state=0)
    normal = sample_from_real(real, 600, "none", seed=1, with_labels=False)
    older = sample_from_real(real, 600, "older", seed=2, with_labels=False)
    assert not detect_drift(ref, normal)[0]["retrain_recommended"]
    s_old, _ = detect_drift(ref, older)
    assert "age" in s_old["drifted_features"]
    assert s_old["retrain_recommended"]  # usia (fitur kritis) bergeser walau fitur lain stabil
