"""Multi-model training, comparison and model selection for Stroke Prediction.

Consumes the leakage-free splits produced by ``src.preprocess``:
    data/processed/train_transformed.csv
    data/processed/test_transformed.csv

Pipeline
--------
1. Build a "model zoo" (Logistic Regression, KNN, Naive Bayes, Decision Tree,
   Random Forest, Extra Trees, Gradient Boosting, HistGradientBoosting,
   AdaBoost, SVM, MLP, plus XGBoost / LightGBM when installed).
2. For each model: stratified K-fold out-of-fold (OOF) probabilities on TRAIN
   only -> CV ROC-AUC / PR-AUC and a decision threshold tuned for recall
   (F-beta, default beta=2, because missing a stroke is costlier than a false alarm).
3. Optional ``--tune``: RandomizedSearchCV (scoring=average_precision) on the top-k models.
4. Model selection uses CV PR-AUC ONLY. The test set is touched once per model,
   for reporting, and never influences selection or the threshold.
5. Persist: artifacts/model.joblib, artifacts/model_meta.json,
   reports/metrics.json (DVC metrics), reports/model_comparison.csv,
   reports/figures/model_pr_curves.png, and (optionally) MLflow runs.

Usage
-----
    python -m src.train                                  # compare all models
    python -m src.train --models logreg,random_forest    # subset
    python -m src.train --tune --tune-top-k 2            # + hyperparameter search
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import loguniform, randint, uniform  # noqa: E402
from sklearn.base import BaseEstimator, clone  # noqa: E402
from sklearn.ensemble import (  # noqa: E402
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (  # noqa: E402
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.naive_bayes import GaussianNB  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.svm import SVC  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from src.features import TARGET_COL  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_TRAIN = Path("data/processed/train_transformed.csv")
DEFAULT_TEST = Path("data/processed/test_transformed.csv")


# --------------------------------------------------------------------------- #
# Model zoo
# --------------------------------------------------------------------------- #
def build_model_zoo(seed: int = 42, pos_weight: float = 1.0) -> dict[str, tuple[BaseEstimator, dict]]:
    """Return ``{name: (estimator, param_distributions_for_tuning)}``.

    Class imbalance (~5% strokes) is handled with ``class_weight`` where the
    estimator supports it. Models without that option (KNN, NB, GB, AdaBoost,
    MLP) rely on threshold tuning instead.
    """
    zoo: dict[str, tuple[BaseEstimator, dict]] = {
        "logreg": (
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
            {"C": loguniform(1e-3, 1e2)},
        ),
        "knn": (
            KNeighborsClassifier(n_neighbors=25),
            {"n_neighbors": randint(5, 61), "weights": ["uniform", "distance"]},
        ),
        "naive_bayes": (GaussianNB(), {"var_smoothing": loguniform(1e-11, 1e-5)}),
        "decision_tree": (
            DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, class_weight="balanced", random_state=seed),
            {"max_depth": randint(2, 10), "min_samples_leaf": randint(5, 60)},
        ),
        "random_forest": (
            RandomForestClassifier(
                n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
                random_state=seed, n_jobs=1,
            ),
            {
                "n_estimators": randint(200, 600),
                "max_depth": [None, 4, 6, 8, 12],
                "min_samples_leaf": randint(1, 12),
                "max_features": ["sqrt", "log2", 0.5],
            },
        ),
        "extra_trees": (
            ExtraTreesClassifier(
                n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                random_state=seed, n_jobs=1,
            ),
            {
                "n_estimators": randint(200, 600),
                "max_depth": [None, 4, 6, 8, 12],
                "min_samples_leaf": randint(1, 12),
                "max_features": ["sqrt", "log2", 0.5],
            },
        ),
        "gradient_boosting": (
            GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=seed),
            {
                "n_estimators": randint(100, 400),
                "learning_rate": loguniform(0.01, 0.3),
                "max_depth": randint(2, 5),
                "subsample": uniform(0.6, 0.4),
            },
        ),
        "hist_gradient_boosting": (
            HistGradientBoostingClassifier(
                learning_rate=0.05, max_iter=200, class_weight="balanced", random_state=seed
            ),
            {
                "learning_rate": loguniform(0.01, 0.3),
                "max_leaf_nodes": randint(8, 64),
                "min_samples_leaf": randint(10, 60),
                "l2_regularization": loguniform(1e-3, 10),
            },
        ),
        "adaboost": (
            AdaBoostClassifier(n_estimators=150, learning_rate=0.5, random_state=seed),
            {"n_estimators": randint(50, 400), "learning_rate": loguniform(0.01, 1.5)},
        ),
        "svm_rbf": (
            SVC(C=1.0, kernel="rbf", class_weight="balanced", probability=True, random_state=seed),
            {"C": loguniform(0.1, 50), "gamma": loguniform(1e-4, 1e-1)},
        ),
        "mlp": (
            MLPClassifier(
                hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=500,
                early_stopping=True, random_state=seed,
            ),
            {
                "hidden_layer_sizes": [(32,), (64,), (64, 32)],
                "alpha": loguniform(1e-5, 1e-1),
            },
        ),
    }

    # Optional boosters: only registered when the library is installed.
    try:
        from xgboost import XGBClassifier

        zoo["xgboost"] = (
            XGBClassifier(
                n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8,
                colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="logloss",
                random_state=seed, n_jobs=1, verbosity=0,
            ),
            {
                "n_estimators": randint(100, 500),
                "learning_rate": loguniform(0.01, 0.3),
                "max_depth": randint(2, 7),
                "subsample": uniform(0.6, 0.4),
                "colsample_bytree": uniform(0.6, 0.4),
            },
        )
    except ImportError:
        logger.info("xgboost not installed - skipping.")

    try:
        from lightgbm import LGBMClassifier

        zoo["lightgbm"] = (
            LGBMClassifier(
                n_estimators=300, learning_rate=0.05, num_leaves=15, class_weight="balanced",
                subsample=0.8, colsample_bytree=0.8, random_state=seed, n_jobs=1, verbose=-1,
            ),
            {
                "n_estimators": randint(100, 500),
                "learning_rate": loguniform(0.01, 0.3),
                "num_leaves": randint(7, 63),
                "min_child_samples": randint(10, 60),
            },
        )
    except ImportError:
        logger.info("lightgbm not installed - skipping.")

    return zoo


# --------------------------------------------------------------------------- #
# Metrics & threshold
# --------------------------------------------------------------------------- #
def tune_threshold(y_true: np.ndarray, proba: np.ndarray, beta: float = 2.0) -> tuple[float, float]:
    """Pick the probability threshold that maximises F-beta on (out-of-fold) predictions."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    if len(thresholds) == 0:
        return 0.5, 0.0
    precision, recall = precision[:-1], recall[:-1]
    denom = (beta**2) * precision + recall
    fbeta = np.divide(
        (1 + beta**2) * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0
    )
    best = int(np.argmax(fbeta))
    return float(thresholds[best]), float(fbeta[best])


def compute_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float, beta: float = 2.0) -> dict:
    """Threshold-free (ROC/PR-AUC, Brier) and thresholded classification metrics."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "brier": float(brier_score_loss(y_true, proba)),
        "threshold": float(threshold),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        f"f{beta:g}": float(fbeta_score(y_true, pred, beta=beta, zero_division=0)),
        "f1": float(fbeta_score(y_true, pred, beta=1.0, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


# --------------------------------------------------------------------------- #
# Core routines
# --------------------------------------------------------------------------- #
def load_split(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(path)
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in {path}")
    return df.drop(columns=[TARGET_COL]), df[TARGET_COL].astype(int).to_numpy()


def evaluate_model(
    name: str,
    estimator: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    cv: StratifiedKFold,
    beta: float,
    n_jobs: int,
) -> dict[str, Any]:
    """CV on train (OOF) -> tuned threshold -> refit on full train -> report on test."""
    start = time.perf_counter()

    oof = cross_val_predict(
        clone(estimator), X_train, y_train, cv=cv, method="predict_proba", n_jobs=n_jobs
    )[:, 1]
    threshold, cv_fbeta = tune_threshold(y_train, oof, beta)
    cv_metrics = compute_metrics(y_train, oof, threshold, beta)

    fitted = clone(estimator).fit(X_train, y_train)
    test_proba = fitted.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, test_proba, threshold, beta)

    return {
        "name": name,
        "estimator": fitted,
        "threshold": threshold,
        "cv": cv_metrics,
        "test": test_metrics,
        "test_proba": test_proba,
        "fit_seconds": round(time.perf_counter() - start, 2),
    }


def _row(result: dict, beta: float, tuned_params: dict | None = None) -> dict:
    fb = f"f{beta:g}"
    return {
        "model": result["name"],
        "cv_pr_auc": result["cv"]["pr_auc"],
        "cv_roc_auc": result["cv"]["roc_auc"],
        f"cv_{fb}": result["cv"][fb],
        "threshold": result["threshold"],
        "test_pr_auc": result["test"]["pr_auc"],
        "test_roc_auc": result["test"]["roc_auc"],
        "test_recall": result["test"]["recall"],
        "test_precision": result["test"]["precision"],
        f"test_{fb}": result["test"][fb],
        "test_f1": result["test"]["f1"],
        "test_balanced_accuracy": result["test"]["balanced_accuracy"],
        "test_mcc": result["test"]["mcc"],
        "test_brier": result["test"]["brier"],
        "fit_seconds": result["fit_seconds"],
        "tuned_params": json.dumps(tuned_params, default=str) if tuned_params else "",
    }


def _setup_mlflow(use_mlflow: bool, tracking_uri: str, experiment_name: str):
    if not use_mlflow:
        return None
    try:
        import mlflow
    except ImportError:
        logger.warning("mlflow not installed - experiment tracking disabled.")
        return None
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    return mlflow


def _flat_params(estimator: BaseEstimator) -> dict[str, str]:
    return {k: str(v)[:250] for k, v in estimator.get_params(deep=False).items()}


def plot_pr_curves(results: list[dict], y_test: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    for r in results:
        precision, recall, _ = precision_recall_curve(y_test, r["test_proba"])
        ax.plot(recall, precision, lw=1.5, label=f"{r['name']} (AP={r['test']['pr_auc']:.3f})")
    ax.axhline(y_test.mean(), color="grey", ls="--", lw=1, label=f"baseline ({y_test.mean():.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves (test set)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_training(
    train_path: Path = DEFAULT_TRAIN,
    test_path: Path = DEFAULT_TEST,
    artifacts_dir: Path = Path("artifacts"),
    reports_dir: Path = Path("reports"),
    model_names: list[str] | None = None,
    cv_folds: int = 5,
    beta: float = 2.0,
    seed: int = 42,
    tune: bool = False,
    tune_top_k: int = 1,
    tune_iter: int = 25,
    n_jobs: int = -1,
    use_mlflow: bool = True,
    tracking_uri: str = "sqlite:///mlflow.db",
    experiment_name: str = "stroke-prediction",
) -> dict:
    """Train, compare, select and persist the best stroke model. Returns the metrics summary."""
    warnings.filterwarnings("ignore", category=UserWarning)

    X_train, y_train = load_split(train_path)
    X_test, y_test = load_split(test_path)
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Train/test feature columns differ - re-run `dvc repro`.")

    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    zoo = build_model_zoo(seed=seed, pos_weight=pos_weight)
    if model_names:
        unknown = sorted(set(model_names) - set(zoo))
        if unknown:
            raise ValueError(f"Unknown model(s): {unknown}. Available: {sorted(zoo)}")
        zoo = {k: zoo[k] for k in model_names}

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    mlflow = _setup_mlflow(use_mlflow, tracking_uri, experiment_name)
    parent_ctx = mlflow.start_run(run_name="model_comparison") if mlflow else None

    logger.info(
        "Train: %s rows (%.2f%% stroke) | Test: %s rows | Features: %d | Models: %d",
        len(X_train), 100 * y_train.mean(), len(X_test), X_train.shape[1], len(zoo),
    )

    results: list[dict] = []
    rows: list[dict] = []

    def _track(result: dict, tuned_params: dict | None = None) -> None:
        if not mlflow:
            return
        with mlflow.start_run(run_name=result["name"], nested=True):
            mlflow.log_params(_flat_params(result["estimator"]))
            mlflow.log_param("beta", beta)
            mlflow.log_param("cv_folds", cv_folds)
            mlflow.log_param("tuned", bool(tuned_params))
            mlflow.log_metric("threshold", result["threshold"])
            mlflow.log_metric("fit_seconds", result["fit_seconds"])
            mlflow.log_metrics({f"cv_{k}": v for k, v in result["cv"].items() if k != "threshold"})
            mlflow.log_metrics({f"test_{k}": v for k, v in result["test"].items() if k != "threshold"})

    # Stage 1: baseline comparison with default hyper-parameters
    for name, (estimator, _) in zoo.items():
        try:
            res = evaluate_model(name, estimator, X_train, y_train, X_test, y_test, cv, beta, n_jobs)
        except Exception as exc:  # one failing model must not kill the whole run
            logger.exception("Model '%s' failed and was skipped: %s", name, exc)
            continue
        results.append(res)
        rows.append(_row(res, beta))
        _track(res)
        logger.info(
            "%-24s CV PR-AUC=%.3f | test PR-AUC=%.3f ROC-AUC=%.3f recall=%.3f (%.1fs)",
            name, res["cv"]["pr_auc"], res["test"]["pr_auc"], res["test"]["roc_auc"],
            res["test"]["recall"], res["fit_seconds"],
        )

    if not results:
        raise RuntimeError("All models failed - nothing to select.")

    # Stage 2 (optional): hyper-parameter search on the top-k models (selected by CV only)
    if tune:
        ranked = sorted(results, key=lambda r: r["cv"]["pr_auc"], reverse=True)[:tune_top_k]
        for base in ranked:
            estimator, dist = zoo[base["name"]]
            if not dist:
                continue
            logger.info("Tuning %s (%d iterations)...", base["name"], tune_iter)
            search = RandomizedSearchCV(
                clone(estimator), dist, n_iter=tune_iter, scoring="average_precision",
                cv=cv, random_state=seed, n_jobs=n_jobs, refit=False,
            ).fit(X_train, y_train)
            tuned_est = clone(estimator).set_params(**search.best_params_)
            res = evaluate_model(
                f"{base['name']}_tuned", tuned_est, X_train, y_train, X_test, y_test, cv, beta, n_jobs
            )
            results.append(res)
            rows.append(_row(res, beta, search.best_params_))
            _track(res, search.best_params_)
            logger.info(
                "%-24s CV PR-AUC=%.3f | test PR-AUC=%.3f", res["name"], res["cv"]["pr_auc"], res["test"]["pr_auc"]
            )

    # Model selection: CV PR-AUC only (test set is never used to choose)
    comparison = pd.DataFrame(rows).sort_values("cv_pr_auc", ascending=False).reset_index(drop=True)
    best = max(results, key=lambda r: r["cv"]["pr_auc"])

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "figures").mkdir(parents=True, exist_ok=True)

    model_path = artifacts_dir / "model.joblib"
    meta_path = artifacts_dir / "model_meta.json"
    comparison_path = reports_dir / "model_comparison.csv"
    metrics_path = reports_dir / "metrics.json"
    pr_plot_path = reports_dir / "figures" / "model_pr_curves.png"

    joblib.dump(best["estimator"], model_path)
    comparison.to_csv(comparison_path, index=False)
    plot_pr_curves(results, y_test, pr_plot_path)

    meta = {
        "model_name": best["name"],
        "model_class": type(best["estimator"]).__name__,
        "decision_threshold": best["threshold"],
        "threshold_objective": f"F{beta:g} on out-of-fold train predictions",
        "selection_metric": "cv_pr_auc",
        "features": list(X_train.columns),
        "n_features": int(X_train.shape[1]),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_stroke_rate": round(float(y_train.mean()), 4),
        "seed": seed,
        "cv_folds": cv_folds,
        "hyperparameters": _flat_params(best["estimator"]),
        "cv_metrics": best["cv"],
        "test_metrics": best["test"],
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Flat file so `dvc metrics show` works out of the box
    summary = {
        "best_model": best["name"],
        "decision_threshold": round(best["threshold"], 4),
        **{f"cv_{k}": round(v, 4) for k, v in best["cv"].items() if k in ("pr_auc", "roc_auc")},
        **{f"test_{k}": (round(v, 4) if isinstance(v, float) else v)
           for k, v in best["test"].items() if k != "threshold"},
    }
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if mlflow:
        mlflow.log_params({"best_model": best["name"], "beta": beta, "seed": seed})
        mlflow.log_metrics({f"best_test_{k}": v for k, v in best["test"].items()
                            if isinstance(v, float) and k != "threshold"})
        for path in (model_path, meta_path, comparison_path, metrics_path, pr_plot_path):
            mlflow.log_artifact(str(path))
        mlflow.end_run()

    print("\n" + comparison.drop(columns=["tuned_params", "fit_seconds"]).round(3).to_string(index=False))
    print(f"\nBest model: {best['name']}  (threshold={best['threshold']:.3f})")
    return summary


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train & compare ML models for stroke prediction.")
    p.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    p.add_argument("--test", type=Path, default=DEFAULT_TEST)
    p.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--reports-dir", type=Path, default=Path("reports"))
    p.add_argument("--models", type=str, default="all",
                   help="Comma-separated model names, or 'all'.")
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--beta", type=float, default=2.0,
                   help="F-beta used to tune the decision threshold (beta>1 favours recall).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tune", action="store_true", help="RandomizedSearchCV on the top-k models.")
    p.add_argument("--tune-top-k", type=int, default=1)
    p.add_argument("--tune-iter", type=int, default=25)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--tracking-uri", type=str, default="sqlite:///mlflow.db")
    p.add_argument("--experiment-name", type=str, default="stroke-prediction")
    return p.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _parse_args()
    names = None if args.models.strip().lower() == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
    run_training(
        train_path=args.train,
        test_path=args.test,
        artifacts_dir=args.artifacts_dir,
        reports_dir=args.reports_dir,
        model_names=names,
        cv_folds=args.cv_folds,
        beta=args.beta,
        seed=args.seed,
        tune=args.tune,
        tune_top_k=args.tune_top_k,
        tune_iter=args.tune_iter,
        n_jobs=args.n_jobs,
        use_mlflow=not args.no_mlflow,
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
    )
