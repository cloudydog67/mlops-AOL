"""Data cleaning, stratified splitting, and sklearn preprocessing pipeline."""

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
    """Basic row/column cleaning that doesn't rely on dataset statistics."""
    cleaned = df.copy()

    if "id" in cleaned.columns:
        cleaned = cleaned.drop(columns=["id"])

    cleaned["bmi"] = pd.to_numeric(cleaned["bmi"], errors="coerce")
    cleaned = cleaned.drop_duplicates()

    # Drop the single gender='Other' row (not enough samples to stratify)
    cleaned = cleaned[cleaned["gender"] != "Other"].reset_index(drop=True)

    # Cap extreme BMI outliers (e.g. 97.6) while keeping NaNs for train-only imputation
    cleaned["bmi"] = cleaned["bmi"].clip(BMI_MIN_CLIP, BMI_MAX_CLIP)

    return cleaned


def build_preprocessing_pipeline() -> Pipeline:
    """Build the sklearn pipeline (feature engineering + scaling + encoding)."""
    col_transformer = ColumnTransformer(
        transformers=[
            ("num", RobustScaler(), NUMERIC_FEATURES),
            ("bin", "passthrough", BINARY_NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        [
            ("feature_engineering", StrokeFeatureEngineer()),
            ("column_transform", col_transformer),
        ]
    )


def run_preprocessing(
    raw_csv_path: Path = Path("data/raw/healthcare-dataset-stroke-data.csv"),
    processed_dir: Path = Path("data/processed"),
    artifacts_dir: Path = Path("artifacts"),
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """Run validation, cleaning, stratified split, feature engineering, and save outputs."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(raw_csv_path, na_values=["N/A", "NA", ""])
    raw_df = validate_raw_data(raw_df)

    cleaned_df = clean_raw_dataframe(raw_df)

    # Split before fitting anything so test data never leaks into train stats
    X = cleaned_df.drop(columns=[TARGET_COL])
    y = cleaned_df[TARGET_COL].astype(int)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    pipeline = build_preprocessing_pipeline()
    X_train_trans = pipeline.fit_transform(X_train_raw)
    X_test_trans = pipeline.transform(X_test_raw)

    # Save human-readable cleaned + engineered splits (after Pandera check)
    fe = pipeline.named_steps["feature_engineering"]
    train_cleaned = validate_cleaned_data(fe.transform(X_train_raw).assign(**{TARGET_COL: y_train.values}))
    test_cleaned = validate_cleaned_data(fe.transform(X_test_raw).assign(**{TARGET_COL: y_test.values}))

    train_cleaned.to_csv(processed_dir / "train_cleaned.csv", index=False)
    test_cleaned.to_csv(processed_dir / "test_cleaned.csv", index=False)

    # Save scaled + one-hot encoded splits for model training
    feature_names = list(pipeline.named_steps["column_transform"].get_feature_names_out())

    train_transformed = pd.DataFrame(X_train_trans, columns=feature_names)
    train_transformed[TARGET_COL] = y_train.values
    test_transformed = pd.DataFrame(X_test_trans, columns=feature_names)
    test_transformed[TARGET_COL] = y_test.values

    train_transformed.to_csv(processed_dir / "train_transformed.csv", index=False)
    test_transformed.to_csv(processed_dir / "test_transformed.csv", index=False)

    # Save fitted pipeline so training and FastAPI use the exact same transforms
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
        "engineered_feature_count": int(train_cleaned.shape[1] - 1),
        "transformed_feature_count": int(len(feature_names)),
        "transformed_features": feature_names,
        "preprocessor_artifact": preprocessor_path.as_posix(),
    }

    summary_path = processed_dir / "preprocessing_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Done! Summary saved to %s", summary_path.as_posix())
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run stroke dataset preprocessing.")
    parser.add_argument("--raw", type=Path, default=Path("data/raw/healthcare-dataset-stroke-data.csv"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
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
