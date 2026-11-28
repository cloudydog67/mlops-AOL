"""End-to-end Data Cleaning, Feature Engineering, and Transformation pipeline.

Produces:
- data/processed/train_cleaned.csv & test_cleaned.csv (human-readable engineered features)
- data/processed/train_transformed.csv & test_transformed.csv (scaled + encoded ML-ready splits)
- data/processed/preprocessing_summary.json (run metadata & feature list)
- artifacts/preprocessor.joblib (fitted sklearn Pipeline reusable by Training and FastAPI)
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.features import (
    BINARY_NUMERIC_FEATURES,
    BMI_MAX_CLIP,
    BMI_MIN_CLIP,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COL,
    StrokeFeatureEngineer,
)
from src.validate import validate_cleaned_data, validate_raw_data

logger = logging.getLogger(__name__)


def clean_raw_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Perform stateless row/column cleaning prior to train/test splitting.

    Steps:
    1. Drop non-predictive identifier column (`id`).
    2. Coerce `bmi` to numeric (turning string 'N/A' into NaN).
    3. Drop exact duplicate rows (safety check).
    4. Remove the single rare `gender == 'Other'` row (n=1) so train/test
       stratification and binary encoding stay consistent.
    5. Clip extreme `bmi` outliers to [12.0, 60.0] while keeping NaNs for
       train-only median imputation. High `avg_glucose_level` values are
       clinically valid diabetic readings and are retained.
    """
    cleaned = df.copy()

    if "id" in cleaned.columns:
        cleaned = cleaned.drop(columns=["id"])

    cleaned["bmi"] = pd.to_numeric(cleaned["bmi"], errors="coerce")
    cleaned = cleaned.drop_duplicates()
    cleaned = cleaned[cleaned["gender"] != "Other"].reset_index(drop=True)
    cleaned["bmi"] = cleaned["bmi"].clip(lower=BMI_MIN_CLIP, upper=BMI_MAX_CLIP)

    return cleaned


def build_preprocessing_pipeline() -> Pipeline:
    """Create the reusable Scikit-learn preprocessing pipeline."""
    column_transformer = ColumnTransformer(
        transformers=[
            ("num", RobustScaler(), NUMERIC_FEATURES),
            ("bin", "passthrough", BINARY_NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(
                    drop="if_binary",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("feature_engineering", StrokeFeatureEngineer()),
            ("column_transform", column_transformer),
        ]
    )


def run_preprocessing(
    raw_csv_path: Path = Path("data/raw/healthcare-dataset-stroke-data.csv"),
    processed_dir: Path = Path("data/processed"),
    artifacts_dir: Path = Path("artifacts"),
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """Execute full Validation -> Cleaning -> Split -> Feature Engineering -> Transformation."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & Validate Raw Data (Pandera)
    raw_df = pd.read_csv(raw_csv_path, na_values=["N/A", "NA", ""])
    raw_df = validate_raw_data(raw_df)

    # 2. Stateless Row/Column Cleaning
    cleaned_df = clean_raw_dataframe(raw_df)

    # 3. Stratified Train/Test Split BEFORE fitting imputers or scalers (no data leakage)
    X = cleaned_df.drop(columns=[TARGET_COL])
    y = cleaned_df[TARGET_COL].astype(int)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # 4. Fit Full Pipeline ONCE on X_train_raw, then extract both engineered & transformed splits
    pipeline = build_preprocessing_pipeline()
    X_train_trans = pipeline.fit_transform(X_train_raw)
    X_test_trans = pipeline.transform(X_test_raw)

    fe: StrokeFeatureEngineer = pipeline.named_steps["feature_engineering"]
    X_train_eng = fe.transform(X_train_raw)
    X_test_eng = fe.transform(X_test_raw)

    # 5. Validate cleaned + engineered splits with Pandera (verifies 0 nulls & valid ranges)
    train_cleaned = X_train_eng.assign(**{TARGET_COL: y_train.values})
    train_cleaned = validate_cleaned_data(train_cleaned)

    test_cleaned = X_test_eng.assign(**{TARGET_COL: y_test.values})
    test_cleaned = validate_cleaned_data(test_cleaned)

    train_cleaned.to_csv(processed_dir / "train_cleaned.csv", index=False)
    test_cleaned.to_csv(processed_dir / "test_cleaned.csv", index=False)

    # 6. Save scaled & encoded ML-ready splits
    feature_names = list(pipeline.named_steps["column_transform"].get_feature_names_out())

    train_transformed = pd.DataFrame(X_train_trans, columns=feature_names)
    train_transformed[TARGET_COL] = y_train.values

    test_transformed = pd.DataFrame(X_test_trans, columns=feature_names)
    test_transformed[TARGET_COL] = y_test.values

    train_transformed.to_csv(processed_dir / "train_transformed.csv", index=False)
    test_transformed.to_csv(processed_dir / "test_transformed.csv", index=False)

    # 7. Save serialized pipeline artifact for Model Training & FastAPI inference
    preprocessor_path = artifacts_dir / "preprocessor.joblib"
    joblib.dump(pipeline, preprocessor_path)

    summary = {
        "raw_rows": int(len(raw_df)),
        "cleaned_rows": int(len(cleaned_df)),
        "dropped_rows": int(len(raw_df) - len(cleaned_df)),
        "train_rows": int(len(train_transformed)),
        "test_rows": int(len(test_transformed)),
        "train_stroke_rate": round(float(y_train.mean()), 4),
        "test_stroke_rate": round(float(y_test.mean()), 4),
        "train_bmi_median_imputed": round(float(fe.bmi_median_), 2),
        "engineered_feature_count": int(X_train_eng.shape[1]),
        "transformed_feature_count": int(len(feature_names)),
        "transformed_features": feature_names,
        "preprocessor_artifact": preprocessor_path.as_posix(),
    }

    with open(processed_dir / "preprocessing_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        "Preprocessing complete! Summary saved to %s",
        (processed_dir / "preprocessing_summary.json").as_posix(),
    )
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stroke Prediction preprocessing pipeline.")
    parser.add_argument(
        "--raw",
        type=Path,
        default=Path("data/raw/healthcare-dataset-stroke-data.csv"),
        help="Path to raw stroke CSV.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
        help="Output directory for processed CSVs and summary JSON.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("artifacts"),
        help="Output directory for serialized preprocessor artifact.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of dataset reserved for test split.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducible stratified splitting.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _parse_args()
    result = run_preprocessing(
        raw_csv_path=args.raw,
        processed_dir=args.processed_dir,
        artifacts_dir=args.artifacts_dir,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    print(json.dumps(result, indent=2))
