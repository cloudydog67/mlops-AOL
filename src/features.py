"""Custom sklearn transformer for BMI imputation and feature engineering.

Kept in its own module so joblib.load("artifacts/preprocessor.joblib") works
properly from training scripts, tests, and FastAPI.
"""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

TARGET_COL = "stroke"
BMI_MIN_CLIP = 12.0
BMI_MAX_CLIP = 60.0

NUMERIC_FEATURES = [
    "age",
    "avg_glucose_level",
    "bmi",
    "comorbidity_count",
    "age_glucose_interaction",
]

BINARY_NUMERIC_FEATURES = [
    "hypertension",
    "heart_disease",
]

CATEGORICAL_FEATURES = [
    "gender",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status",
    "age_group",
    "glucose_category",
    "bmi_category",
]


class StrokeFeatureEngineer(BaseEstimator, TransformerMixin):
    """Imputes missing BMI using the train median and adds 5 clinical features."""

    def __init__(self, bmi_min: float = BMI_MIN_CLIP, bmi_max: float = BMI_MAX_CLIP):
        self.bmi_min = bmi_min
        self.bmi_max = bmi_max

    def fit(self, X: pd.DataFrame, y=None):
        # Compute median only on training data to avoid leakage
        bmi = pd.to_numeric(X["bmi"], errors="coerce").clip(self.bmi_min, self.bmi_max)
        self.bmi_median_ = float(bmi.median())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        if "id" in df.columns:
            df = df.drop(columns=["id"])

        df["bmi"] = (
            pd.to_numeric(df["bmi"], errors="coerce")
            .clip(self.bmi_min, self.bmi_max)
            .fillna(self.bmi_median_)
        )
        df["age"] = pd.to_numeric(df["age"], errors="coerce")
        df["avg_glucose_level"] = pd.to_numeric(df["avg_glucose_level"], errors="coerce")
        df["hypertension"] = df["hypertension"].astype(int)
        df["heart_disease"] = df["heart_disease"].astype(int)

        # Combine hypertension and heart disease into a simple risk count (0, 1, or 2)
        df["comorbidity_count"] = (df["hypertension"] + df["heart_disease"]).astype(int)

        df["age_group"] = pd.cut(
            df["age"],
            bins=[0.0, 18.0, 40.0, 60.0, float("inf")],
            labels=["child", "young_adult", "middle_aged", "senior"],
            right=False,
        ).astype(str)

        df["glucose_category"] = pd.cut(
            df["avg_glucose_level"],
            bins=[0.0, 100.0, 126.0, 200.0, float("inf")],
            labels=["normal", "prediabetes", "high", "very_high"],
            right=False,
        ).astype(str)

        df["bmi_category"] = pd.cut(
            df["bmi"],
            bins=[0.0, 18.5, 25.0, 30.0, float("inf")],
            labels=["underweight", "normal", "overweight", "obese"],
            right=False,
        ).astype(str)

        df["age_glucose_interaction"] = (df["age"] * df["avg_glucose_level"]).astype(float)

        return df
