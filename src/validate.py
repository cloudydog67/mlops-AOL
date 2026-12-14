"""Pandera schemas for checking the stroke dataset before and after preprocessing."""

import json
import logging
from pathlib import Path

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

logger = logging.getLogger(__name__)

RAW_GENDERS = ["Male", "Female", "Other"]
CLEAN_GENDERS = ["Male", "Female"]
EVER_MARRIED_VALUES = ["Yes", "No"]
WORK_TYPES = ["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
RESIDENCE_TYPES = ["Urban", "Rural"]
SMOKING_VALUES = ["formerly smoked", "never smoked", "smokes", "Unknown"]

AGE_GROUPS = ["child", "young_adult", "middle_aged", "senior"]
GLUCOSE_CATEGORIES = ["normal", "prediabetes", "high", "very_high"]
BMI_CATEGORIES = ["underweight", "normal", "overweight", "obese"]


RAW_STROKE_SCHEMA = DataFrameSchema(
    {
        "id": Column(int, Check.greater_than(0), unique=True, nullable=False, coerce=True),
        "gender": Column(str, Check.isin(RAW_GENDERS), nullable=False),
        "age": Column(
            float,
            Check.in_range(0.0, 120.0, include_min=False, include_max=True),
            nullable=False,
            coerce=True,
        ),
        "hypertension": Column(int, Check.isin([0, 1]), nullable=False, coerce=True),
        "heart_disease": Column(int, Check.isin([0, 1]), nullable=False, coerce=True),
        "ever_married": Column(str, Check.isin(EVER_MARRIED_VALUES), nullable=False),
        "work_type": Column(str, Check.isin(WORK_TYPES), nullable=False),
        "Residence_type": Column(str, Check.isin(RESIDENCE_TYPES), nullable=False),
        "avg_glucose_level": Column(float, Check.in_range(40.0, 400.0), nullable=False, coerce=True),
        # bmi has 201 missing rows in the raw csv, imputed after train/test split
        "bmi": Column(float, Check.in_range(10.0, 100.0), nullable=True, coerce=True),
        "smoking_status": Column(str, Check.isin(SMOKING_VALUES), nullable=False),
        "stroke": Column(int, Check.isin([0, 1]), nullable=False, coerce=True),
    },
    strict=True,
    name="RawStrokeDatasetSchema",
)


CLEANED_ENGINEERED_SCHEMA = DataFrameSchema(
    {
        "gender": Column(str, Check.isin(CLEAN_GENDERS), nullable=False),
        "age": Column(
            float,
            Check.in_range(0.0, 120.0, include_min=False, include_max=True),
            nullable=False,
            coerce=True,
        ),
        "hypertension": Column(int, Check.isin([0, 1]), nullable=False, coerce=True),
        "heart_disease": Column(int, Check.isin([0, 1]), nullable=False, coerce=True),
        "ever_married": Column(str, Check.isin(EVER_MARRIED_VALUES), nullable=False),
        "work_type": Column(str, Check.isin(WORK_TYPES), nullable=False),
        "Residence_type": Column(str, Check.isin(RESIDENCE_TYPES), nullable=False),
        "avg_glucose_level": Column(float, Check.in_range(40.0, 400.0), nullable=False, coerce=True),
        "bmi": Column(float, Check.in_range(12.0, 60.0), nullable=False, coerce=True),
        "smoking_status": Column(str, Check.isin(SMOKING_VALUES), nullable=False),
        "comorbidity_count": Column(int, Check.isin([0, 1, 2]), nullable=False, coerce=True),
        "age_group": Column(str, Check.isin(AGE_GROUPS), nullable=False),
        "glucose_category": Column(str, Check.isin(GLUCOSE_CATEGORIES), nullable=False),
        "bmi_category": Column(str, Check.isin(BMI_CATEGORIES), nullable=False),
        "age_glucose_interaction": Column(float, Check.greater_than(0.0), nullable=False, coerce=True),
        "stroke": Column(int, Check.isin([0, 1]), nullable=False, coerce=True),
    },
    strict=True,
    name="CleanedEngineeredStrokeSchema",
)


def validate_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Check raw input data against the raw schema."""
    validated = RAW_STROKE_SCHEMA.validate(df, lazy=True)
    logger.info("Raw validation passed (%d rows, %d cols)", len(validated), validated.shape[1])
    return validated


def validate_cleaned_data(df: pd.DataFrame) -> pd.DataFrame:
    """Check cleaned + engineered data (no nulls, BMI in [12, 60])."""
    validated = CLEANED_ENGINEERED_SCHEMA.validate(df, lazy=True)
    logger.info("Cleaned validation passed (%d rows, %d cols)", len(validated), validated.shape[1])
    return validated


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    raw_path = Path("data/raw/healthcare-dataset-stroke-data.csv")
    raw_df = pd.read_csv(raw_path, na_values=["N/A", "NA", ""])
    validated_df = validate_raw_data(raw_df)

    report_path = Path("reports/validation_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": RAW_STROKE_SCHEMA.name,
        "status": "PASSED",
        "rows": int(len(validated_df)),
        "columns": int(validated_df.shape[1]),
        "missing_bmi_rows": int(validated_df["bmi"].isna().sum()),
        "duplicate_ids": int(validated_df["id"].duplicated().sum()),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Raw validation passed on {len(validated_df)} rows.")
