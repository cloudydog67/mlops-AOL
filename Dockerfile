# Image API prediksi: model + preprocessor + kode inferensi dalam SATU paket (Sesi 4-5).
#
# Kegunaan  : "Build once, run many" - image yang sama dipakai di staging dan produksi.
# Input     : artifacts/ (hasil `dvc repro`, WAJIB ada saat build), src/, app/, reports/registry.json
# Output    : image `stroke-api` yang menjalankan FastAPI di port 8000
# Cara pakai: docker build -t stroke-api:candidate .
#             docker run --rm -p 8000:8000 stroke-api:candidate
# Signifikansi: lingkungan identik di mana pun -> menghilangkan "it works on my machine".

# Python 3.10 = sama dengan venv training, agar pickle model kompatibel
FROM python:3.10-slim

# libgomp dibutuhkan LightGBM/XGBoost bila model terpilih salah satunya
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt

COPY src/ ./src/
COPY app/__init__.py app/api.py ./app/
COPY artifacts/preprocessor.joblib artifacts/model.joblib artifacts/model_meta.json ./artifacts/
COPY reports/registry.json* ./reports/

ENV ARTIFACTS_DIR=/app/artifacts \
    REGISTRY_PATH=/app/reports/registry.json \
    PREDICTION_LOG=/app/monitoring/prediction_log.jsonl
RUN useradd -m appuser && mkdir -p /app/monitoring && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --retries=5 CMD curl -fs http://localhost:8000/health || exit 1
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
