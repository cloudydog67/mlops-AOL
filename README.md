# Early Stroke Detection (MLOps - LB84 - Group 7)

Repository for Group 7's MLOps project on early stroke risk prediction. Covers data validation (Pandera), preprocessing and feature engineering (Scikit-learn), unit testing (Pytest), and dataset versioning (DVC).

## Folder Structure

```text
mlops-AOL/
├── data/
│   ├── raw/
│   │   └── healthcare-dataset-stroke-data.csv  # raw Kaggle dataset (DVC-tracked)
│   └── processed/
│       ├── train_cleaned.csv                   # cleaned + engineered train split
│       ├── test_cleaned.csv                    # cleaned + engineered test split
│       ├── train_transformed.csv               # scaled & encoded train split (31 features)
│       ├── test_transformed.csv                # scaled & encoded test split (31 features)
│       └── preprocessing_summary.json          # row counts, metrics, feature list
├── notebooks/
│   └── 01_preprocessing_walkthrough.ipynb      # EDA & preprocessing walkthrough
├── src/
│   ├── validate.py                             # Pandera schemas (raw & cleaned)
│   ├── features.py                             # StrokeFeatureEngineer custom transformer
│   ├── preprocess.py                           # cleaning, split, scaling & encoding script
│   └── generate_insights.py                    # generates the 4 EDA charts
├── tests/
│   └── test_preprocess.py                      # Pytest unit tests
├── artifacts/
│   └── preprocessor.joblib                     # saved sklearn pipeline (DVC-tracked)
├── reports/
│   ├── validation_report.json                  # Pandera raw validation output
│   └── figures/                                # EDA & preprocessing charts (PNG)
├── dvc.yaml                                    # DVC pipeline (validate -> preprocess)
├── dvc.lock                                    # data & artifact MD5 hashes
└── requirements.txt
```

## How to Run

```powershell
# 1. Create and activate venv
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install packages
pip install -r requirements.txt

# 3. Pull DVC-tracked data (if not already local)
dvc pull

# 4. Run validation + preprocessing pipeline via DVC
dvc repro

# 5. Check DVC status and metrics
dvc dag
dvc status
dvc metrics show

# 6. Generate charts
python -m src.generate_insights

# 7. Run tests
pytest -v
```

## Dataset Versioning (DVC)

Raw and processed datasets are tracked with DVC (`data/raw/healthcare-dataset-stroke-data.csv.dvc` and `dvc.lock`) so data versions stay linked to Git commits without committing large CSV/joblib files directly.

```powershell
# After updating raw data
dvc add data/raw/healthcare-dataset-stroke-data.csv
dvc repro
dvc push
```

## Preprocessing Summary

| Step | What Happens | Result |
|---|---|---|
| **Validation (Pandera)** | Checks column types, value ranges, unique IDs, and `0/1` target labels | `5,110` raw rows validated |
| **Cleaning** | Drops `id` and the 1 `gender="Other"` row; clips `bmi` to `[12, 60]`; keeps all `201` missing `bmi` rows | `5,109` rows (`249/249` stroke cases kept) |
| **Stratified Split** | `80/20` split (`random_state=42`) done before fitting any imputer or scaler | `4,087` train (`4.87%`) / `1,022` test (`4.89%`) |
| **Feature Engineering** | Fills missing `bmi` with train median (`28.1`) and adds 5 features (`comorbidity_count`, `age_group`, `glucose_category`, `bmi_category`, `age_glucose_interaction`) | `15` features, `0` nulls |
| **Scaling & Encoding** | `RobustScaler` on numeric columns + `OneHotEncoder(drop="if_binary", handle_unknown="ignore")` on categoricals | `31` numeric features + `artifacts/preprocessor.joblib` |

## Loading the Preprocessor (Training / FastAPI)

```python
import joblib
import pandas as pd

preprocessor = joblib.load("artifacts/preprocessor.joblib")

patient = pd.DataFrame([{
    "gender": "Female",
    "age": 72.0,
    "hypertension": 1,
    "heart_disease": 0,
    "ever_married": "Yes",
    "work_type": "Private",
    "Residence_type": "Urban",
    "avg_glucose_level": 215.4,
    "bmi": None,  # filled automatically with train median (28.1)
    "smoking_status": "formerly smoked",
}])

X_ready = preprocessor.transform(patient)  # shape: (1, 31)
```
