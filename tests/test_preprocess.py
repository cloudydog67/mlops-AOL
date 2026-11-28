"""Unit tests for Data Validation (Pandera), Feature Engineering, and Preprocessing (Pytest).

Matches Section II Step 4 (Code Testing with Pytest) of the Group 7 MLOps pipeline.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

try:
    from pandera.errors import SchemaErrors
except ImportError:  # pragma: no cover
    from pandera.errors import SchemaError as SchemaErrors

from src.features import StrokeFeatureEngineer
from src.preprocess import (
    build_preprocessing_pipeline,
    clean_raw_dataframe,
    run_preprocessing,
)
from src.validate import validate_cleaned_data, validate_raw_data

RAW_CSV = Path("data/raw/healthcare-dataset-stroke-data.csv")


@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "id": 1,
                "gender": "Male",
                "age": 67.0,
                "hypertension": 1,
                "heart_disease": 1,
                "ever_married": "Yes",
                "work_type": "Private",
                "Residence_type": "Urban",
                "avg_glucose_level": 228.69,
                "bmi": 36.6,
                "smoking_status": "formerly smoked",
                "stroke": 1,
            },
            {
                "id": 2,
                "gender": "Female",
                "age": 61.0,
                "hypertension": 0,
                "heart_disease": 0,
                "ever_married": "Yes",
                "work_type": "Self-employed",
                "Residence_type": "Rural",
                "avg_glucose_level": 202.21,
                "bmi": np.nan,
                "smoking_status": "never smoked",
                "stroke": 1,
            },
            {
                "id": 3,
                "gender": "Other",
                "age": 26.0,
                "hypertension": 0,
                "heart_disease": 0,
                "ever_married": "No",
                "work_type": "Private",
                "Residence_type": "Rural",
                "avg_glucose_level": 143.33,
                "bmi": 97.6,
                "smoking_status": "formerly smoked",
                "stroke": 0,
            },
            {
                "id": 4,
                "gender": "Female",
                "age": 12.0,
                "hypertension": 0,
                "heart_disease": 0,
                "ever_married": "No",
                "work_type": "children",
                "Residence_type": "Urban",
                "avg_glucose_level": 85.0,
                "bmi": 18.0,
                "smoking_status": "Unknown",
                "stroke": 0,
            },
        ]
    )


def test_raw_schema_accepts_valid_data(sample_raw_df: pd.DataFrame) -> None:
    validated = validate_raw_data(sample_raw_df)
    assert len(validated) == 4


def test_raw_schema_rejects_invalid_stroke_label(sample_raw_df: pd.DataFrame) -> None:
    bad_df = sample_raw_df.copy()
    bad_df.loc[0, "stroke"] = 5
    with pytest.raises(SchemaErrors):
        validate_raw_data(bad_df)


def test_raw_schema_rejects_negative_age(sample_raw_df: pd.DataFrame) -> None:
    bad_df = sample_raw_df.copy()
    bad_df.loc[0, "age"] = -10.0
    with pytest.raises(SchemaErrors):
        validate_raw_data(bad_df)


def test_raw_schema_rejects_duplicate_ids(sample_raw_df: pd.DataFrame) -> None:
    bad_df = sample_raw_df.copy()
    bad_df.loc[1, "id"] = 1
    with pytest.raises(SchemaErrors):
        validate_raw_data(bad_df)


def test_cleaned_schema_rejects_null_bmi(sample_raw_df: pd.DataFrame) -> None:
    cleaned = clean_raw_dataframe(sample_raw_df)
    fe = StrokeFeatureEngineer()
    eng = fe.fit_transform(cleaned.drop(columns=["stroke"]))
    eng["stroke"] = cleaned["stroke"].values
    eng.loc[0, "bmi"] = np.nan

    with pytest.raises(SchemaErrors):
        validate_cleaned_data(eng)


def test_clean_raw_dataframe_drops_id_and_other_gender(sample_raw_df: pd.DataFrame) -> None:
    cleaned = clean_raw_dataframe(sample_raw_df)
    assert "id" not in cleaned.columns
    assert "Other" not in cleaned["gender"].values
    assert len(cleaned) == 3


def test_feature_engineer_imputes_bmi_and_creates_features(sample_raw_df: pd.DataFrame) -> None:
    cleaned = clean_raw_dataframe(sample_raw_df)
    X = cleaned.drop(columns=["stroke"])
    y = cleaned["stroke"]

    fe = StrokeFeatureEngineer()
    eng = fe.fit_transform(X)

    # Median of [36.6, 18.0] = 27.3
    assert pytest.approx(fe.bmi_median_, 0.01) == 27.3
    assert eng["bmi"].isna().sum() == 0
    assert eng.loc[0, "comorbidity_count"] == 2
    assert eng.loc[0, "age_group"] == "senior"
    assert eng.loc[0, "glucose_category"] == "very_high"
    assert eng.loc[2, "age_group"] == "child"
    assert eng.loc[2, "bmi_category"] == "underweight"

    validate_cleaned_data(eng.assign(stroke=y.values))


def test_feature_engineer_handles_extreme_unseen_values(sample_raw_df: pd.DataFrame) -> None:
    cleaned = clean_raw_dataframe(sample_raw_df)
    fe = StrokeFeatureEngineer().fit(cleaned.drop(columns=["stroke"]))

    extreme_patient = pd.DataFrame(
        [
            {
                "gender": "Male",
                "age": 125.0,
                "hypertension": 1,
                "heart_disease": 1,
                "ever_married": "Yes",
                "work_type": "Private",
                "Residence_type": "Urban",
                "avg_glucose_level": 500.0,
                "bmi": 120.0,
                "smoking_status": "smokes",
            }
        ]
    )
    out = fe.transform(extreme_patient)
    assert out.loc[0, "bmi"] == 60.0
    assert out.loc[0, "age_group"] == "senior"
    assert out.loc[0, "glucose_category"] == "very_high"
    assert out.loc[0, "bmi_category"] == "obese"


def test_pipeline_no_nans_and_unseen_category_safe(sample_raw_df: pd.DataFrame) -> None:
    cleaned = clean_raw_dataframe(sample_raw_df)
    X = cleaned.drop(columns=["stroke"])

    pipe = build_preprocessing_pipeline()
    X_trans = pipe.fit_transform(X)
    assert not np.isnan(X_trans).any()

    # Known categories -> zero warnings, zero NaNs
    known_patient = pd.DataFrame(
        [
            {
                "gender": "Male",
                "age": 70.0,
                "hypertension": 1,
                "heart_disease": 0,
                "ever_married": "Yes",
                "work_type": "Private",
                "Residence_type": "Urban",
                "avg_glucose_level": 210.0,
                "bmi": np.nan,
                "smoking_status": "formerly smoked",
            }
        ]
    )
    known_out = pipe.transform(known_patient)
    assert known_out.shape == (1, X_trans.shape[1])
    assert not np.isnan(known_out).any()

    # Unseen category -> safely ignored without crashing
    unseen_patient = known_patient.assign(smoking_status="smokes")
    with pytest.warns(UserWarning, match="Found unknown categories"):
        unseen_out = pipe.transform(unseen_patient)
    assert unseen_out.shape == (1, X_trans.shape[1])
    assert not np.isnan(unseen_out).any()


@pytest.mark.skipif(not RAW_CSV.exists(), reason="Raw dataset CSV not present")
def test_end_to_end_preprocessing_on_real_dataset(tmp_path: Path) -> None:
    processed_dir = tmp_path / "processed"
    artifacts_dir = tmp_path / "artifacts"

    summary = run_preprocessing(
        raw_csv_path=RAW_CSV,
        processed_dir=processed_dir,
        artifacts_dir=artifacts_dir,
    )

    assert summary["raw_rows"] == 5110
    assert summary["cleaned_rows"] == 5109
    assert summary["train_rows"] + summary["test_rows"] == 5109
    assert abs(summary["train_stroke_rate"] - summary["test_stroke_rate"]) < 0.005

    train_df = pd.read_csv(processed_dir / "train_transformed.csv")
    test_df = pd.read_csv(processed_dir / "test_transformed.csv")
    assert train_df.isna().sum().sum() == 0
    assert test_df.isna().sum().sum() == 0
    assert list(train_df.columns) == list(test_df.columns)

    loaded_pipe = joblib.load(artifacts_dir / "preprocessor.joblib")
    patient = pd.DataFrame(
        [
            {
                "gender": "Female",
                "age": 72.0,
                "hypertension": 1,
                "heart_disease": 0,
                "ever_married": "Yes",
                "work_type": "Private",
                "Residence_type": "Urban",
                "avg_glucose_level": 210.5,
                "bmi": np.nan,
                "smoking_status": "never smoked",
            }
        ]
    )
    transformed_patient = loaded_pipe.transform(patient)
    assert transformed_patient.shape == (1, len(summary["transformed_features"]))
    assert not np.isnan(transformed_patient).any()
