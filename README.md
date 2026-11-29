# ML Based Early Stroke Detection (MLOps - LB84 - Group 7)

Automated early stroke risk screening pipeline built with MLOps practices: Data Validation (Pandera), Preprocessing & Feature Engineering (Scikit-learn), Unit Testing (Pytest), Dataset Versioning (DVC), Experiment Tracking (MLflow), CI/CD (GitHub Actions), and FastAPI Deployment.

## Project Structure

```text
mlops-AOL/
├── data/
│   ├── raw/
│   │   └── healthcare-dataset-stroke-data.csv  # Original immutable Stroke Prediction Dataset
│   └── processed/
│       ├── train_cleaned.csv                   # Leakage-free cleaned + engineered train split
│       ├── test_cleaned.csv                    # Leakage-free cleaned + engineered test split
│       ├── train_transformed.csv               # Scaled & encoded ML-ready train split (31 features)
│       ├── test_transformed.csv                # Scaled & encoded ML-ready test split (31 features)
│       └── preprocessing_summary.json          # Pipeline metrics & feature manifest
├── notebooks/
│   └── 01_preprocessing_walkthrough.ipynb      # Step-by-step EDA, preprocessing & insights walkthrough
├── src/
│   ├── validate.py                             # Pandera data validation schemas (raw & cleaned)
│   ├── features.py                             # Reusable StrokeFeatureEngineer transformer
│   ├── preprocess.py                           # Cleaning, stratified split, scaling & encoding CLI
│   └── generate_insights.py                    # Report figure generator
├── tests/
│   └── test_preprocess.py                      # Pytest unit & integration tests (CI Step 4)
├── artifacts/
│   └── preprocessor.joblib                     # Fitted sklearn Pipeline (DVC-tracked)
├── reports/
│   ├── validation_report.json                  # Pandera raw validation report
│   └── figures/                                # Generated EDA & preprocessing charts (PNG)
├── dvc.yaml                                    # Reproducible DVC pipeline (validate -> preprocess)
├── dvc.lock                                    # Exact MD5 hashes tying Git commits to data versions
├── requirements.txt
├── .dvc/                                       # DVC config (remote storage setup)
├── .gitattributes
└── .gitignore
```

## Quick Start

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Pull versioned datasets from DVC remote (if not present locally)
dvc pull

# 4. Reproduce the full DVC pipeline (Pandera validation -> preprocessing)
dvc repro

# 5. Inspect DVC pipeline graph, status, and metrics
dvc dag
dvc status
dvc metrics show

# 6. Generate EDA & preprocessing charts
python -m src.generate_insights

# 7. Run automated tests
pytest -v
```

## Dataset Versioning (DVC)

Raw and processed datasets are versioned with **DVC** so every Git commit links to an exact MD5 fingerprint of the data (`data/raw/healthcare-dataset-stroke-data.csv.dvc` and `dvc.lock`), while large binary/data files stay out of Git history.

```powershell
# Track updated raw data and reproduce downstream artifacts
dvc add data/raw/healthcare-dataset-stroke-data.csv
dvc repro
dvc push

# Optional: switch default remote to a shared team remote (e.g., Google Drive / DagsHub / S3)
# dvc remote add -d team_storage gdrive://<FOLDER_ID>
```

## Preprocessing Overview

| Stage | What It Does | Output |
|---|---|---|
| **Validation (Pandera)** | Checks schema, types, value ranges, unique IDs, and `0/1` target labels | Validated `5,110` raw rows |
| **Cleaning** | Drops `id` & single `gender="Other"` row; clips `bmi` to `[12, 60]`; retains all `201` missing `bmi` rows (MNAR) | `5,109` rows (`249/249` strokes preserved) |
| **Stratified Split** | `80/20` stratified split (`random_state=42`) *before* fitting any imputer or scaler | `4,087` train (`4.87%`) / `1,022` test (`4.89%`) |
| **Feature Engineering** | Train-only median BMI imputation (`28.1`) + 5 clinical features (`comorbidity_count`, `age_group`, `glucose_category`, `bmi_category`, `age_glucose_interaction`) | `15` engineered features, `0` nulls |
| **Transformation** | `RobustScaler` on numeric features + `OneHotEncoder(drop="if_binary", handle_unknown="ignore")` on categoricals | `31` numeric features + `artifacts/preprocessor.joblib` |

## Using the Preprocessor in Training & FastAPI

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
    "bmi": None,  # Automatically imputed with train median (28.1)
    "smoking_status": "formerly smoked",
}])

X_ready = preprocessor.transform(patient)  # shape: (1, 31), zero NaNs
```
