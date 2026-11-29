"""Data validation schemas using Pandera for the Stroke Prediction MLOps pipeline.

Matches Section II Step 6 (Data Validation) of the Group 7 MLOps architecture:
validates schema, data types, allowed categories, value ranges, 0/1 labels,
duplicate IDs, and missing values before and after preprocessing.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

try:
    import pandera.pandas as pa
except ImportError:  # pragma: no cover - fallback for older pandera versions
    import pandera as pa

Check = pa.Check
Column = pa.Column
DataFrameSchema = pa.DataFrameSchema

logger = logging.getLogger(__name__)

# Allowed categorical domains
ALLOWED_RAW_GENDERS = ["Male", "Female", "Other"]
ALLOWED_CLEAN_GENDERS = ["Male", "Female"]
ALLOWED_EVER_MARRIED = ["Yes", "No"]
ALLOWED_WORK_TYPES = ["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
ALLOWED_RESIDENCE_TYPES = ["Urban", "Rural"]
ALLOWED_SMOKING_STATUS = ["formerly smoked", "never smoked", "smokes", "Unknown"]

ALLOWED_AGE_GROUPS = ["child", "young_adult", "middle_aged", "senior"]
ALLOWED_GLUCOSE_CATEGORIES = ["normal", "prediabetes", "high", "very_high"]
ALLOWED_BMI_CATEGORIES = ["underweight", "normal", "overweight", "obese"]


RAW_STROKE_SCHEMA = DataFrameSchema(
    columns={
        "id": Column(
            int,
            checks=Check.greater_than(0),
            unique=True,
            nullable=False,
            coerce=True,
        ),
        "gender": Column(
            str,
            checks=Check.isin(ALLOWED_RAW_GENDERS),
            nullable=False,
        ),
        "age": Column(
            float,
            checks=Check.in_range(0.0, 120.0, include_min=False, include_max=True),
            nullable=False,
            coerce=True,
        ),
        "hypertension": Column(
            int,
            checks=Check.isin([0, 1]),
            nullable=False,
            coerce=True,
        ),
        "heart_disease": Column(
            int,
            checks=Check.isin([0, 1]),
            nullable=False,
            coerce=True,
        ),
        "ever_married": Column(
            str,
            checks=Check.isin(ALLOWED_EVER_MARRIED),
            nullable=False,
        ),
        "work_type": Column(
            str,
            checks=Check.isin(ALLOWED_WORK_TYPES),
            nullable=False,
        ),
        "Residence_type": Column(
            str,
            checks=Check.isin(ALLOWED_RESIDENCE_TYPES),
            nullable=False,
        ),
        "avg_glucose_level": Column(
            float,
            checks=Check.in_range(40.0, 400.0),
            nullable=False,
            coerce=True,
        ),
        "bmi": Column(
            float,
            checks=Check.in_range(10.0, 100.0),
            nullable=True,  # Raw CSV has 201 N/A rows (3.93%), imputed later
            coerce=True,
        ),
        "smoking_status": Column(
            str,
            checks=Check.isin(ALLOWED_SMOKING_STATUS),
            nullable=False,
        ),
        "stroke": Column(
            int,
            checks=Check.isin([0, 1]),
            nullable=False,
            coerce=True,
        ),
    },
    strict=True,
    name="RawStrokeDatasetSchema",
)


CLEANED_ENGINEERED_SCHEMA = DataFrameSchema(
    columns={
        "gender": Column(str, checks=Check.isin(ALLOWED_CLEAN_GENDERS), nullable=False),
        "age": Column(
            float,
            checks=Check.in_range(0.0, 120.0, include_min=False, include_max=True),
            nullable=False,
            coerce=True,
        ),
        "hypertension": Column(int, checks=Check.isin([0, 1]), nullable=False, coerce=True),
        "heart_disease": Column(int, checks=Check.isin([0, 1]), nullable=False, coerce=True),
        "ever_married": Column(str, checks=Check.isin(ALLOWED_EVER_MARRIED), nullable=False),
        "work_type": Column(str, checks=Check.isin(ALLOWED_WORK_TYPES), nullable=False),
        "Residence_type": Column(str, checks=Check.isin(ALLOWED_RESIDENCE_TYPES), nullable=False),
        "avg_glucose_level": Column(
            float, checks=Check.in_range(40.0, 400.0), nullable=False, coerce=True
        ),
        "bmi": Column(
            float, checks=Check.in_range(12.0, 60.0), nullable=False, coerce=True
        ),
        "smoking_status": Column(str, checks=Check.isin(ALLOWED_SMOKING_STATUS), nullable=False),
        "comorbidity_count": Column(
            int, checks=Check.isin([0, 1, 2]), nullable=False, coerce=True
        ),
        "age_group": Column(str, checks=Check.isin(ALLOWED_AGE_GROUPS), nullable=False),
        "glucose_category": Column(
            str, checks=Check.isin(ALLOWED_GLUCOSE_CATEGORIES), nullable=False
        ),
        "bmi_category": Column(str, checks=Check.isin(ALLOWED_BMI_CATEGORIES), nullable=False),
        "age_glucose_interaction": Column(
            float, checks=Check.greater_than(0.0), nullable=False, coerce=True
        ),
        "stroke": Column(int, checks=Check.isin([0, 1]), nullable=False, coerce=True),
    },
    strict=True,
    name="CleanedEngineeredStrokeSchema",
)


def validate_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate raw stroke dataframe against RAW_STROKE_SCHEMA."""
    validated = RAW_STROKE_SCHEMA.validate(df, lazy=True)
    logger.info("Raw data validation PASSED (%d rows, %d cols).", len(validated), validated.shape[1])
    return validated


def validate_cleaned_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate cleaned & engineered dataframe (zero nulls, clipped BMI, engineered cols)."""
    validated = CLEANED_ENGINEERED_SCHEMA.validate(df, lazy=True)
    logger.info(
        "Cleaned/engineered data validation PASSED (%d rows, %d cols).",
        len(validated),
        validated.shape[1],
    )
    return validated


if __name__ == "__main__":
    import json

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
    print(f"Pandera raw validation succeeded on {len(validated_df)} rows!")
