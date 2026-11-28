# ML Based Early Stroke Detection (MLOps - LB84 - Group 7)

Automated early stroke risk screening pipeline built with MLOps practices (Data Validation, Preprocessing, Feature Engineering, Dataset Versioning, Experiment Tracking, CI/CD, and Monitoring).

## Project Structure

```text
mlops-AOL/
├── data/
│   ├── raw/            # Original immutable Stroke Prediction Dataset
│   └── processed/      # Cleaned, engineered, and split datasets (train/test)
├── src/                # Reusable pipeline scripts (validation, preprocessing, training)
├── tests/              # Pytest unit tests for CI/CD
├── artifacts/          # Saved fitted preprocessors / models (.joblib)
├── reports/
│   └── figures/        # EDA & preprocessing plots for documentation
├── requirements.txt
└── .gitignore
```

## Quick Start

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Validate raw data (Pandera)
python -m src.validate

# 4. Run preprocessing & feature engineering pipeline
python -m src.preprocess

# 5. Generate EDA & preprocessing charts for report
python -m src.generate_insights

# 6. Run unit tests (Pytest)
pytest -v
```
