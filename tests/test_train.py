"""Unit tests for the multi-model training module (src/train.py)."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.features import TARGET_COL
from src.train import build_model_zoo, compute_metrics, run_training, tune_threshold


@pytest.fixture
def toy_splits(tmp_path):
    """Small imbalanced dataset (~8% positives) with real signal in f0/f1."""
    rng = np.random.default_rng(0)

    def make(n: int) -> pd.DataFrame:
        X = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f"f{i}" for i in range(6)])
        logit = -3.2 + 1.8 * X["f0"] + 1.2 * X["f1"]
        X[TARGET_COL] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
        return X

    train_path, test_path = tmp_path / "train.csv", tmp_path / "test.csv"
    make(800).to_csv(train_path, index=False)
    make(300).to_csv(test_path, index=False)
    return train_path, test_path


def test_model_zoo_has_core_models():
    zoo = build_model_zoo()
    for name in ("logreg", "random_forest", "gradient_boosting", "svm_rbf", "mlp"):
        assert name in zoo
    for estimator, _ in zoo.values():
        assert hasattr(estimator, "predict_proba")


def test_tune_threshold_favours_recall_with_beta2():
    y = np.array([0] * 90 + [1] * 10)
    proba = np.concatenate([np.linspace(0.0, 0.6, 90), np.linspace(0.3, 0.95, 10)])
    thr, score = tune_threshold(y, proba, beta=2.0)
    assert 0.0 < thr < 1.0 and 0.0 < score <= 1.0
    assert compute_metrics(y, proba, thr)["recall"] >= 0.5


def test_compute_metrics_confusion_counts():
    y = np.array([0, 0, 1, 1])
    proba = np.array([0.1, 0.6, 0.4, 0.9])
    m = compute_metrics(y, proba, threshold=0.5)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 1, 1)


def test_run_training_produces_artifacts(toy_splits, tmp_path):
    train_path, test_path = toy_splits
    artifacts, reports = tmp_path / "artifacts", tmp_path / "reports"

    summary = run_training(
        train_path=train_path, test_path=test_path,
        artifacts_dir=artifacts, reports_dir=reports,
        model_names=["logreg", "decision_tree"],
        cv_folds=3, n_jobs=1, use_mlflow=False,
    )

    assert summary["best_model"] in {"logreg", "decision_tree"}
    model = joblib.load(artifacts / "model.joblib")
    assert model.predict_proba(pd.read_csv(test_path).drop(columns=[TARGET_COL])).shape == (300, 2)

    meta = json.loads((artifacts / "model_meta.json").read_text())
    assert 0.0 < meta["decision_threshold"] <= 1.0
    assert meta["n_features"] == 6

    comparison = pd.read_csv(reports / "model_comparison.csv")
    assert len(comparison) == 2
    assert comparison["cv_pr_auc"].is_monotonic_decreasing  # sorted by selection metric
    assert (reports / "metrics.json").exists()
    assert (reports / "figures" / "model_pr_curves.png").exists()


def test_unknown_model_raises(toy_splits, tmp_path):
    train_path, test_path = toy_splits
    with pytest.raises(ValueError, match="Unknown model"):
        run_training(
            train_path=train_path, test_path=test_path,
            artifacts_dir=tmp_path / "a", reports_dir=tmp_path / "r",
            model_names=["does_not_exist"], use_mlflow=False,
        )
