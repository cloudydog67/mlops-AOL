"""Feature engineering transformer kept in a dedicated module for safe joblib serialization.

Keeping `StrokeFeatureEngineer` in `src.features` (instead of `__main__`) ensures
`joblib.load("artifacts/preprocessor.joblib")` works cleanly from any entry point
(Training scripts, FastAPI inference service, or Pytest).
"""

from __future__ import annotations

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
    """Leakage-free Scikit-learn transformer for BMI imputation and feature engineering.

    - Learns `bmi_median_` ONLY during `.fit(X_train)` so there is zero data leakage.
    - Clips `bmi` to [12.0, 60.0] and imputes missing BMI using `bmi_median_`.
    - Creates clinical domain features:
        * comorbidity_count: hypertension + heart_disease (0, 1, or 2)
        * age_group: child (<18), young_adult (18-39), middle_aged (40-59), senior (60+)
        * glucose_category: normal (<100), prediabetes (100-125), high (126-199), very_high (>=200)
        * bmi_category: underweight (<18.5), normal (18.5-24.9), overweight (25-29.9), obese (>=30)
        * age_glucose_interaction: age * avg_glucose_level
    """

    def __init__(self, bmi_min: float = BMI_MIN_CLIP, bmi_max: float = BMI_MAX_CLIP) -> None:
        self.bmi_min = bmi_min
        self.bmi_max = bmi_max

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "StrokeFeatureEngineer":
        bmi_series = pd.to_numeric(X["bmi"], errors="coerce").clip(
            lower=self.bmi_min, upper=self.bmi_max
        )
        self.bmi_median_: float = float(bmi_series.median())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        if "id" in df.columns:
            df = df.drop(columns=["id"])

        # Numeric coercion, outlier clipping, and train-fitted median imputation
        df["bmi"] = (
            pd.to_numeric(df["bmi"], errors="coerce")
            .clip(lower=self.bmi_min, upper=self.bmi_max)
            .fillna(self.bmi_median_)
        )
        df["age"] = pd.to_numeric(df["age"], errors="coerce")
        df["avg_glucose_level"] = pd.to_numeric(df["avg_glucose_level"], errors="coerce")
        df["hypertension"] = df["hypertension"].astype(int)
        df["heart_disease"] = df["heart_disease"].astype(int)

        # 1. Comorbidity count (0, 1, or 2)
        df["comorbidity_count"] = (df["hypertension"] + df["heart_disease"]).astype(int)

        # 2. Clinical age groups
        df["age_group"] = pd.cut(
            df["age"],
            bins=[0.0, 18.0, 40.0, 60.0, float("inf")],
            labels=["child", "young_adult", "middle_aged", "senior"],
            right=False,
        ).astype(str)

        # 3. Clinical blood glucose categories
        df["glucose_category"] = pd.cut(
            df["avg_glucose_level"],
            bins=[0.0, 100.0, 126.0, 200.0, float("inf")],
            labels=["normal", "prediabetes", "high", "very_high"],
            right=False,
        ).astype(str)

        # 4. WHO BMI categories (computed after median imputation)
        df["bmi_category"] = pd.cut(
            df["bmi"],
            bins=[0.0, 18.5, 25.0, 30.0, float("inf")],
            labels=["underweight", "normal", "overweight", "obese"],
            right=False,
        ).astype(str)

        # 5. Interaction feature capturing combined aging + hyperglycemia risk
        df["age_glucose_interaction"] = (df["age"] * df["avg_glucose_level"]).astype(float)

        return df
