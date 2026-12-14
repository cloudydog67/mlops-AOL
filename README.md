# ML-Based Early Stroke Detection — MLOps AoL (LB84 Group 7)

> **Project scope:** prototipe *early stroke-risk screening* berbasis machine learning dengan pipeline MLOps end-to-end. Proyek ini dibuat untuk demonstrasi akademik proses validasi data, preprocessing, dataset/model versioning, training, evaluation, CI/CD, local deployment, inference, dan monitoring.
>
> **Disclaimer medis:** aplikasi ini hanya prototipe alat bantu skrining/decision support. Hasil prediksi **bukan diagnosis medis**, tidak menggantikan dokter, dan tidak boleh digunakan sebagai dasar keputusan klinis tanpa validasi medis dan regulasi yang sesuai.

## 1. Project Overview

Proyek ini membangun pipeline untuk memprediksi risiko stroke berdasarkan karakteristik demografis dan faktor kesehatan pasien. Fokus proyek bukan hanya menghasilkan model klasifikasi, tetapi mengotomatisasi seluruh siklus hidup model agar proses dapat dijalankan ulang, diuji, dilacak, dan di-deploy secara konsisten.

Implementasi utama mencakup:

- **Data validation:** validasi struktur, tipe, rentang nilai, dan konsistensi data menggunakan Pandera.
- **EDA, preprocessing, dan feature engineering:** pembersihan data, pembagian train/test secara stratified, imputasi, pembuatan fitur, encoding, dan scaling menggunakan scikit-learn.
- **Dataset versioning:** pengelolaan data dan dependency pipeline menggunakan DVC.
- **Model training dan evaluation:** perbandingan beberapa algoritma, Stratified K-Fold cross-validation, out-of-fold prediction, pemilihan threshold, dan evaluasi test set.
- **Experiment tracking dan model registry:** pencatatan eksperimen serta registrasi versi model dengan MLflow.
- **Continuous Integration (CI):** linting dan automated testing menggunakan GitHub Actions.
- **Continuous Delivery (CD):** orkestrasi pipeline lokal menggunakan Jenkins.
- **Local deployment:** FastAPI dan Streamlit dikemas menggunakan Docker dan dijalankan dengan Docker Compose.
- **Monitoring dan continuous training:** pencatatan prediksi, deteksi data drift, batch inference, dan retraining bersyarat.

## 2. Technology Stack

| Komponen | Teknologi | Peran |
|---|---|---|
| Bahasa pemrograman | Python | Data processing, training, API, monitoring |
| Data validation | Pandera | Memeriksa schema dan kualitas data |
| Data processing / ML | Pandas, NumPy, scikit-learn | Preprocessing, feature engineering, model training |
| Dataset versioning | DVC | Versioning data dan reproducible pipeline |
| Experiment tracking / registry | MLflow | Melacak eksperimen dan versi model |
| CI | GitHub Actions | Linting dan automated testing saat push / pull request |
| CD | Jenkins | Menjalankan pipeline training-to-deployment secara lokal |
| Model API | FastAPI, Uvicorn | Menyediakan endpoint inference |
| Web interface | Streamlit | UI skrining dan dashboard monitoring |
| Containerization | Docker | Mengemas aplikasi dan runtime |
| Container orchestration | Docker Compose | Menjalankan API production, staging, dan UI lokal |
| Testing / linting | Pytest, Ruff | Menguji dan memeriksa kode |
| Drift monitoring | SciPy, Evidently (report tambahan) | Mengukur perubahan distribusi data |

## 3. End-to-End MLOps Architecture

```mermaid
flowchart TD
    A[Dataset Stroke] --> B[DVC: Dataset Versioning]
    B --> C[Pandera: Data Validation]
    C --> D[EDA, Preprocessing & Feature Engineering]
    D --> E[Train/Test Split & Transformed Features]
    E --> F[Model Training: Stratified 5-Fold CV / OOF]
    F --> G[Evaluation & Threshold Optimization]
    G --> H{Quality Gate}
    H -- Fail --> X[Stop Pipeline: Reject Model]
    H -- Pass --> I[MLflow Model Registry: Challenger]
    I --> J[Jenkins CD]
    J --> K[Docker Build: Candidate Image]
    K --> L[Staging API :8001]
    L --> M[Health Check & Integration Test]
    M -- Fail --> N[Stop: Production Lama Tetap Aktif]
    M -- Pass --> O[Promote Image ke Production :8000]
    O --> P[FastAPI + Streamlit UI :8501]
    P --> Q[Prediction Logging]
    Q --> R[Batch Inference & Data Drift Monitoring]
    R --> S{Retraining Disarankan?}
    S -- Tidak --> P
    S -- Ya, tersedia label --> T[Retraining + Quality Gate]
    T --> U[Register Challenger]
    U --> J

    CI[GitHub Actions: Ruff + Pytest] -. push / pull request .-> A
```

### CI dan CD adalah dua proses yang berbeda

1. **CI — GitHub Actions:** berjalan pada setiap push dan pull request. Workflow melakukan checkout kode, menyiapkan Python 3.10, menjalankan Ruff, menjalankan Pytest, lalu menyimpan laporan test sebagai artifact.
2. **CD — Jenkins lokal:** mengambil kode dari branch yang dikonfigurasi pada Jenkins, menyiapkan virtual environment, menjalankan test, mengambil data dari DVC, menjalankan `dvc repro`, memeriksa quality gate, mendaftarkan model sebagai challenger, lalu menjalankan Docker build, staging, integration test, dan promosi ke production.
3. **Monitoring — Jenkins job terpisah:** menjalankan batch inference dan pemeriksaan drift secara terjadwal atau manual. Jika drift terdeteksi dan data berlabel tersedia, proses retraining dapat dijalankan. Model hasil retraining menjadi challenger terlebih dahulu dan tidak otomatis mengganti production.

## 4. Dataset

Proyek menggunakan file `healthcare-dataset-stroke-data.csv` dengan target `stroke` (`1` = terdapat label stroke, `0` = tidak terdapat label stroke).

### Fitur input

| Fitur | Deskripsi |
|---|---|
| `gender` | Jenis kelamin |
| `age` | Usia pasien |
| `hypertension` | Riwayat hipertensi (0/1) |
| `heart_disease` | Riwayat penyakit jantung (0/1) |
| `ever_married` | Status pernah menikah |
| `work_type` | Jenis pekerjaan |
| `Residence_type` | Tipe tempat tinggal (Urban/Rural) |
| `avg_glucose_level` | Rata-rata kadar glukosa darah |
| `bmi` | Body Mass Index; dapat memiliki nilai kosong |
| `smoking_status` | Status merokok |
| `stroke` | Target klasifikasi (0/1) |

Kolom `id` digunakan sebagai identifier dan tidak menjadi fitur model.

### Ringkasan data dan preprocessing

Ringkasan berikut berasal dari hasil preprocessing yang tercatat pada proyek:

- Data awal: **5.110 baris**.
- Terdapat **249 baris** dengan target stroke positif.
- Satu baris dengan `gender = Other` dikeluarkan sesuai aturan cleaning, sehingga tersisa **5.109 baris**; seluruh 249 baris positif dipertahankan.
- Nilai BMI kosong dipertahankan pada tahap cleaning, bukan langsung menghapus baris. Imputasi menggunakan median BMI dari data training (sekitar **28,1**) untuk mencegah informasi test set bocor ke proses training.
- BMI di-*clip* pada rentang `[12, 60]` untuk menangani nilai ekstrem sesuai aturan preprocessing proyek.
- Data dibagi secara stratified dengan rasio **80:20** dan `random_state=42`: **4.087 data training** dan **1.022 data testing**.
- Feature engineering menghasilkan fitur turunan seperti `comorbidity_count`, `age_group`, `glucose_category`, `bmi_category`, dan `age_glucose_interaction`.
- Fitur numerik ditransformasikan dengan `RobustScaler`; fitur kategorikal di-encode dengan `OneHotEncoder` (`handle_unknown="ignore"`).
- Hasil akhir adalah **31 fitur numerik hasil transformasi** yang digunakan oleh model.

Preprocessor yang sudah di-fit disimpan di `artifacts/preprocessor.joblib` dan digunakan kembali pada inference agar preprocessing saat serving konsisten dengan training.

## 5. Dataset Versioning dan Reproducible Pipeline (DVC)

DVC digunakan untuk melacak dataset berukuran besar di luar Git serta menghubungkan versi kode dengan fingerprint data dan dependency pipeline. File pointer DVC dan `dvc.lock` disimpan di Git.

Pipeline pada `dvc.yaml` memiliki tiga stage:

| Stage | Perintah | Output utama |
|---|---|---|
| `validate` | `python -m src.validate` | `reports/validation_report.json` |
| `preprocess` | `python -m src.preprocess` | cleaned/transformed train-test data, preprocessor, preprocessing summary |
| `train` | `python -m src.train` | model artifact, metadata, model comparison, PR curve, metrics |

Perintah DVC yang umum digunakan:

```bash
# Melihat pipeline dan status dependency
 dvc dag
 dvc status

# Mengambil data dari remote DVC
 dvc pull data/raw/healthcare-dataset-stroke-data.csv.dvc

# Menjalankan ulang stage yang berubah
 dvc repro

# Melihat metrik hasil pipeline
 dvc metrics show

# Setelah memperbarui data: simpan data ke cache/remote DVC
 dvc add data/raw/healthcare-dataset-stroke-data.csv
 dvc push
```

### Konfigurasi DVC remote lokal

Repository menggunakan remote bernama `local_storage`. Konfigurasi default mengarah ke folder `../../dvc-storage`. Pada komputer atau Jenkins yang memiliki lokasi berbeda, atur URL remote secara lokal (tidak perlu meng-commit path komputer pribadi):

```bash
dvc remote modify --local local_storage url "C:/path/absolut/dvc-storage"
```

Pastikan folder remote tersebut sudah berisi data yang pernah diunggah menggunakan `dvc push` dan dapat diakses oleh akun Windows/Linux yang menjalankan Jenkins. Pada Jenkins, parameter `DVC_STORAGE_PATH` dapat diisi dengan path absolut folder remote tersebut.

## 6. Model Training dan Evaluation

Training dilakukan melalui `src/train.py` dan dijalankan sebagai stage `train` pada DVC pipeline.

### Model comparison

Kode membangun kumpulan kandidat model, antara lain Logistic Regression, K-Nearest Neighbors, Gaussian Naive Bayes, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, HistGradientBoosting, AdaBoost, SVM, dan MLP. XGBoost/LightGBM juga dimasukkan bila dependensinya tersedia.

### Metode training dan pemilihan model

- Menggunakan **Stratified 5-Fold Cross-Validation** agar proporsi target tetap terjaga pada setiap fold.
- Menghasilkan **out-of-fold (OOF) probabilities** dari data training.
- Threshold klasifikasi dioptimalkan menggunakan **F-beta dengan beta=2 (F2)** pada prediksi OOF, sehingga recall diberi bobot lebih besar.
- Pemilihan model menggunakan **CV PR-AUC**. Test set hanya digunakan untuk pelaporan evaluasi akhir dan tidak digunakan untuk memilih model atau menentukan threshold.
- Hyperparameter tuning menggunakan `RandomizedSearchCV` tersedia melalui opsi `--tune`, tetapi tidak dijalankan oleh perintah training default dalam `dvc.yaml`.

Menjalankan training langsung setelah preprocessing:

```bash
python -m src.train
```

Contoh menjalankan subset model atau tuning secara eksplisit:

```bash
python -m src.train --models logreg,gradient_boosting
python -m src.train --tune --tune-top-k 2
```

### Artefak training

| File | Keterangan |
|---|---|
| `artifacts/model.joblib` | Model terpilih yang sudah di-fit |
| `artifacts/model_meta.json` | Metadata model, threshold, fitur, CV/test metrics, dan parameter |
| `artifacts/preprocessor.joblib` | Preprocessor hasil fit |
| `reports/metrics.json` | Ringkasan metrik untuk DVC dan quality gate |
| `reports/model_comparison.csv` | Perbandingan seluruh kandidat model |
| `reports/figures/model_pr_curves.png` | Kurva Precision-Recall pada test set |

## 7. Automated Evaluation dan Quality Gate

`src/quality_gate.py` membaca metrik hasil training (`reports/metrics.json`) dan ambang yang ditetapkan pada `params/gate.yaml`. Model hanya dapat diteruskan ke registrasi jika seluruh pemeriksaan wajib lolos.

Konfigurasi ambang saat ini:

| Metrik | Batas minimal |
|---|---:|
| Test Recall | 0,70 |
| Test Precision | 0,10 |
| Test ROC-AUC | 0,75 |
| Test PR-AUC | 0,10 |
| CV PR-AUC | 0,12 |
| Regression guard | CV PR-AUC tidak boleh turun lebih dari 0,02 terhadap champion sebelumnya |

Jalankan secara manual:

```bash
python -m src.quality_gate
```

Hasil pemeriksaan disimpan pada `reports/gate_result.json`. Jika quality gate gagal, perintah mengembalikan exit code non-zero sehingga Jenkins menghentikan pipeline dan model tidak diteruskan ke deployment.

> Nilai ambang adalah konfigurasi proyek dan dapat disesuaikan melalui `params/gate.yaml`. Lolos quality gate tidak berarti model sudah tervalidasi untuk penggunaan klinis.

## 8. Experiment Tracking dan Model Versioning (MLflow)

MLflow digunakan untuk mencatat parameter, metrik, artefak eksperimen, dan versi model. Tracking store lokal menggunakan SQLite (`mlflow.db`), sedangkan model terdaftar dengan nama `stroke-risk-model`.

Informasi traceability yang dicatat mencakup:

- nomor versi model;
- nama model dan metrik evaluasi;
- threshold keputusan;
- fingerprint dataset dari `dvc.lock`;
- short Git commit SHA;
- waktu registrasi.

Konsep alias pada registry:

- `challenger`: kandidat model baru yang lolos quality gate;
- `champion`: model yang ditetapkan untuk digunakan production;
- `previous`: champion sebelumnya untuk kebutuhan pemulihan.

Perintah penting:

```bash
# Daftarkan model sebagai challenger
python -m src.register_model

# Jadikan challenger sebagai champion (setelah deployment gate lolos)
python -m src.register_model --promote-challenger

# Lihat MLflow UI lokal
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

MLflow UI secara default dapat dibuka melalui `http://127.0.0.1:5000`. File `reports/registry.json` menyimpan ringkasan riwayat versi yang dapat dibaca aplikasi/dashboard.

## 9. Continuous Integration (GitHub Actions)

Workflow CI berada di `.github/workflows/ci.yml` dan berjalan pada push, pull request, atau pemicu manual (`workflow_dispatch`). Workflow menggunakan Python 3.10 dan menjalankan:

1. Checkout repository.
2. Setup Python dan pip cache.
3. Install dependency dari `requirements.txt`.
4. Ruff untuk menangkap error sintaks dan nama yang tidak terdefinisi.
5. Pytest untuk unit/integration test.
6. Upload `pytest-report.xml` sebagai workflow artifact.

CI menggunakan data simulasi pada pengujian sehingga tidak bergantung pada remote DVC untuk menjalankan test kode.

Hasil CI dapat dilihat pada tab **Actions** di GitHub.

## 10. Continuous Delivery Lokal (Jenkins)

Continuous Delivery dijalankan di komputer lokal menggunakan Jenkins dan didefinisikan sebagai *pipeline as code* pada file `Jenkinsfile`.

### Konfigurasi job `stroke-cd`

| Pengaturan | Nilai |
|---|---|
| Job type | Pipeline |
| Definition | Pipeline script from SCM |
| SCM | Git |
| Repository URL | `https://github.com/cloudydog67/mlops-AOL.git` |
| Branch Specifier pada konfigurasi Jenkins saat ini | `*/add-model-training` |
| Script Path | `Jenkinsfile` |
| Parameter data | `DVC_STORAGE_PATH` berisi path absolut folder remote DVC |

> Branch `add-model-training` adalah branch implementasi yang dipakai oleh job Jenkins saat ini. Jika kode nantinya sudah di-merge ke `main`, Branch Specifier job dan petunjuk dokumentasi perlu disesuaikan dengan branch tujuan.

### Tahapan pipeline `stroke-cd`

1. Setup virtual environment dan install dependency.
2. Unit tests menggunakan Pytest.
3. Pull dataset dari remote DVC.
4. `dvc repro` untuk validation, preprocessing, dan training.
5. Menjalankan `python -m src.quality_gate`.
6. Mendaftarkan model sebagai `challenger` di MLflow.
7. Build Docker image kandidat, deploy ke staging, menjalankan health check dan integration test.
8. Jika deployment gate lolos, image kandidat dipromosikan dan challenger diaktifkan sebagai champion.
9. Menyimpan `reports/**` dan `artifacts/model_meta.json` sebagai build artifacts Jenkins.

Jenkinsfile memiliki polling SCM setiap lima menit. Build juga dapat dijalankan manual melalui **Build with Parameters**. Parameter `PYTHON_BIN` dapat digunakan untuk memilih interpreter Python 3.10 yang benar pada mesin lokal (misalnya `py -3.10` di Windows).

`SKIP_DOCKER` adalah opsi untuk melewati stage Docker/staging ketika Docker tidak tersedia. Jika opsi ini digunakan, pipeline tidak melakukan deployment Docker; gunakan hanya untuk kebutuhan pengujian pipeline tanpa deployment.

Lihat konfigurasi lebih lanjut di [`JENKINS_SETUP.md`](JENKINS_SETUP.md). Pastikan petunjuk branch dan versi Python dalam dokumen setup selalu mengikuti konfigurasi job yang benar-benar digunakan.

## 11. Local Deployment (Docker dan Docker Compose)

Deployment dilakukan secara lokal tanpa cloud. FastAPI berjalan sebagai service inference, sedangkan Streamlit menyediakan UI dan dashboard.

### Service dan port

| Service | Container port | Host port | Fungsi |
|---|---:|---:|---|
| Production API (`stroke-api:current`) | 8000 | 8000 | API inference yang digunakan aplikasi |
| Staging API (`stroke-api:candidate`) | 8000 | 8001 | Pengujian kandidat sebelum promosi |
| Streamlit UI (`stroke-ui:latest`) | 8501 | 8501 | UI skrining, drift dashboard, dan informasi model |

Docker API menggunakan base image **Python 3.10** dan dependency serving yang dipin di `requirements-serving.txt` agar kompatibel dengan artefak model Joblib hasil training. Docker UI menggunakan image Python 3.11 terpisah.

### Deploy otomatis dengan staging gate

Pastikan Docker Desktop/Engine sedang berjalan dan artefak hasil `dvc repro` tersedia. Kemudian jalankan:

```bash
python scripts/deploy_local.py
```

Script deployment akan:

1. Build image `stroke-api:candidate`.
2. Menjalankan API kandidat di staging (`http://localhost:8001`).
3. Menunggu endpoint `/health` merespons sukses.
4. Menjalankan integration test pada staging dengan `API_URL` mengarah ke port 8001.
5. Jika semua tes lolos, menyimpan image production lama sebagai `stroke-api:previous`, menandai kandidat menjadi `stroke-api:current`, lalu memperbarui API production dan UI.
6. Jika health check atau integration test gagal, promosi dihentikan dan production lama tidak diganti.

Untuk menjalankan service production dan UI menggunakan Docker Compose:

```bash
docker compose up -d
```

Menjalankan service staging secara terpisah:

```bash
docker compose --profile staging up -d api-staging
```

Memeriksa status dan menghentikan service:

```bash
docker compose ps
docker compose down
```

### Rollback

Jika perlu mengembalikan image produksi ke versi sebelumnya:

```bash
python scripts/deploy_local.py --rollback
```

Script akan menggunakan tag `stroke-api:previous` untuk mengembalikan API production. Tag tersebut tersedia apabila sebelumnya sudah ada image production yang disimpan saat promosi.

## 12. Inference API

API dibuat menggunakan FastAPI dan dapat diakses melalui `http://localhost:8000` setelah production deployment aktif. Dokumentasi interaktif tersedia di `http://localhost:8000/docs`.

| Method | Endpoint | Keterangan |
|---|---|---|
| `GET` | `/health` | Status API, nama model, versi model, dan threshold |
| `POST` | `/predict` | Prediksi satu pasien (real-time/request-response) |
| `POST` | `/predict/batch` | Prediksi 1–1.000 pasien dalam satu request |

### Contoh request single prediction

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "age": 72,
    "hypertension": 1,
    "heart_disease": 0,
    "ever_married": "Yes",
    "work_type": "Private",
    "Residence_type": "Urban",
    "avg_glucose_level": 215.4,
    "bmi": null,
    "smoking_status": "formerly smoked"
  }'
```

Respons mencakup `risk_probability`, `risk_flag`, `risk_label`, `threshold`, `model_version`, dan `latency_ms`. Field `bmi` dapat bernilai `null`; nilai tersebut ditangani oleh preprocessor yang sudah di-fit.

API memvalidasi input menggunakan schema Pydantic. Setiap prediksi dicatat sebagai baris JSONL di `monitoring/prediction_log.jsonl` untuk kebutuhan monitoring. Logging prediksi tidak boleh berisi informasi identitas pribadi pasien pada penggunaan nyata.

## 13. Batch Inference dan Data Drift Monitoring

Selain endpoint request-response, proyek menyediakan batch inference untuk memproses data pasien baru dari file CSV. Ini sesuai untuk skenario skrining periodik/berkelompok.

Input CSV berisi sepuluh fitur mentah. Kolom `stroke` dapat tidak tersedia pada data inference. Jika tersedia dan berlabel, label tersebut dapat digunakan dalam proses retraining setelah dikonfirmasi.

Menjalankan batch inference:

```bash
python -m src.batch_inference --input data/incoming/batch_normal.csv
```

Menjalankan batch inference sekaligus monitoring drift:

```bash
python -m src.batch_inference --input data/incoming/batch_normal.csv --monitor
```

Output ditulis ke folder `predictions/`, meliputi file prediksi berisi skor dan flag risiko, ringkasan batch, serta file baris yang ditolak apabila gagal validasi.

### Metode data drift

`src.monitor` membandingkan data baru dengan data training sebagai reference:

- Fitur numerik (`age`, `avg_glucose_level`, `bmi`): Kolmogorov–Smirnov (KS) dan Population Stability Index (PSI).
- Fitur kategorikal: Chi-square dan PSI.
- Sebuah fitur ditandai drift jika `p-value < 0.05` dan `PSI >= 0.1`.
- Retraining direkomendasikan jika batch memiliki minimal 100 baris dan setidaknya 30% fitur mengalami drift, atau fitur kritis (`age` / `avg_glucose_level`) mengalami drift signifikan dengan PSI minimal 0.25.

Hasil monitoring tersimpan di `reports/drift/`, termasuk `drift_summary.json`, `retrain_recommended.txt`, `drift_features.csv`, `history.csv`, dan laporan HTML Evidently jika dependensinya tersedia.

### Job monitoring Jenkins

Job monitoring terpisah didefinisikan di `Jenkinsfile.monitor` (Script Path: `Jenkinsfile.monitor`). Job ini dijadwalkan dengan cron Jenkins setiap Senin sekitar pukul 01:00 sesuai timezone controller, dan juga dapat dijalankan manual.

Parameter penting:

- `SIMULATE_SHIFT`: membuat batch simulasi `older`, `none`, atau `high_glucose`; `off` menggunakan file pada `BATCH_FILE`.
- `BATCH_FILE`: lokasi CSV pasien baru ketika simulasi dimatikan.
- `LABELED_FILE`: lokasi data baru yang sudah memiliki label `stroke` untuk retraining (opsional).
- `DASHBOARD_REPORTS_DIR`: lokasi reports dashboard jika hasil drift perlu dipublikasikan ke folder yang dibaca UI.
- `DVC_STORAGE_PATH`: lokasi remote DVC lokal.

**Deteksi drift tidak sama dengan retraining otomatis tanpa syarat.** Retraining membutuhkan data baru yang sudah memiliki label. Jika drift terdeteksi dan data berlabel disediakan, model dapat dilatih ulang, diperiksa melalui quality gate, dan didaftarkan sebagai challenger. Model tersebut tetap harus melalui proses CD/staging sebelum dapat menggantikan champion production.

### Dashboard Streamlit

Buka `http://localhost:8501`. Aplikasi memiliki tiga tab:

1. **Skrining Pasien:** memasukkan fitur pasien dan melihat skor/flag risiko dari FastAPI.
2. **Dashboard Monitoring (Data Drift):** menampilkan status drift, jumlah data baru, fitur yang bergeser, PSI, dan rekomendasi retraining.
3. **Model & Versi:** menampilkan informasi model registry dan hasil quality gate.

## 14. Running the Project — Quick Reference

Urutan kerja umum pada komputer pengembang:

```bash
# 1. Clone dan masuk ke repository
 git clone https://github.com/cloudydog67/mlops-AOL.git
 cd mlops-AOL

# 2. Checkout branch implementasi
 git checkout add-model-training

# 3. Buat environment Python 3.10 (Windows dapat memakai: py -3.10 -m venv .venv)
 python -m venv .venv

# 4. Aktifkan environment (Windows PowerShell)
 .\.venv\Scripts\Activate.ps1

# 5. Install dependency
 pip install -r requirements.txt

# 6. Atur remote DVC lokal sesuai lokasi folder dvc-storage
 dvc remote modify --local local_storage url "C:/path/absolut/dvc-storage"

# 7. Ambil data dan jalankan seluruh DVC pipeline
 dvc pull data/raw/healthcare-dataset-stroke-data.csv.dvc
 dvc repro

# 8. Jalankan test
 pytest -v

# 9. Jalankan quality gate
 python -m src.quality_gate

# 10. Jalankan deployment lokal (Docker harus aktif)
 python scripts/deploy_local.py

# 11. Akses aplikasi
# API      : http://localhost:8000
# API docs : http://localhost:8000/docs
# UI       : http://localhost:8501
```

> Pada Windows, gunakan `py -3.10` untuk membuat virtual environment apabila perintah `python` menunjuk ke versi lain. Aktivasi venv dan perintah path di terminal dapat berbeda antara PowerShell, Command Prompt, dan shell Linux/macOS.

## 15. Repository Structure

```text
mlops-AOL/
├── .github/
│   └── workflows/
│       └── ci.yml                 # GitHub Actions: lint + pytest
├── app/
│   ├── api.py                     # FastAPI inference service
│   └── ui.py                      # Streamlit screening & monitoring dashboard
├── artifacts/
│   ├── preprocessor.joblib        # Fitted preprocessing pipeline
│   ├── model.joblib               # Selected trained model
│   └── model_meta.json            # Model metadata and threshold
├── data/
│   ├── raw/                       # Raw dataset (DVC tracked)
│   ├── processed/                 # Cleaned and transformed datasets
│   └── incoming/                  # New / simulated batch data
├── monitoring/
│   └── prediction_log.jsonl       # Prediction log for monitoring
├── notebooks/
│   └── 01_preprocessing_walkthrough.ipynb
├── params/
│   └── gate.yaml                  # Quality gate thresholds
├── predictions/                  # Batch inference results
├── reports/
│   ├── drift/                     # Drift reports and history
│   ├── figures/                   # EDA / model figures
│   ├── metrics.json               # Evaluation metrics
│   ├── model_comparison.csv       # Model comparison
│   ├── registry.json              # Model version history
│   └── gate_result.json           # Quality gate result
├── scripts/
│   └── deploy_local.py            # Build, staging, test, promotion / rollback
├── src/
│   ├── validate.py                # Pandera schema validation
│   ├── features.py                # Feature engineering transformer
│   ├── preprocess.py              # Preprocessing pipeline
│   ├── train.py                   # Model comparison and training
│   ├── quality_gate.py            # Automated model quality gate
│   ├── register_model.py          # MLflow model registry
│   ├── inference.py               # Shared inference logic/model loading
│   ├── batch_inference.py         # CSV batch inference
│   ├── monitor.py                 # Data drift detection
│   ├── retrain.py                 # Drift-triggered retraining
│   └── simulate_data.py           # Drift simulation data generator
├── tests/
│   ├── integration/               # Staging API integration tests
│   └── ...                         # Unit tests
├── Dockerfile                     # FastAPI serving image (Python 3.10)
├── Dockerfile.ui                  # Streamlit UI image
├── docker-compose.yml             # Local production/staging/UI services
├── dvc.yaml                       # validate -> preprocess -> train
├── dvc.lock                       # Locked DVC pipeline dependencies
├── Jenkinsfile                    # Main local CD pipeline
├── Jenkinsfile.monitor            # Scheduled/manual drift monitoring pipeline
├── JENKINS_SETUP.md               # Jenkins setup notes
├── requirements.txt               # Full project dependencies
└── requirements-serving.txt       # Pinned API runtime dependencies
```

Some generated files (for example `artifacts/`, `reports/`, `predictions/`, `monitoring/`, or the local MLflow database) may be created at runtime and may not be present in a fresh clone. Re-create them by pulling the DVC data and running the pipeline.

## 16. Limitations and Future Improvements

- Dataset memiliki class imbalance; metrik recall perlu dibaca bersama precision dan PR-AUC. False positive dapat tetap tinggi pada threshold yang berorientasi recall.
- Model merupakan prototipe akademik dan belum menjalani validasi eksternal, prospective validation, calibration review, fairness assessment, maupun validasi klinis.
- Drift menunjukkan perubahan distribusi input, bukan bukti langsung bahwa akurasi model turun. Evaluasi berbasis label tetap diperlukan ketika label aktual tersedia.
- Retraining memerlukan data baru yang valid dan berlabel. Kandidat hasil retraining tetap harus melalui quality gate dan deployment gate.
- Deployment saat ini berjalan lokal menggunakan Docker; belum menggunakan layanan cloud atau high-availability infrastructure.
- Konfigurasi remote DVC lokal dan environment Jenkins harus disesuaikan dengan path dan akun pada mesin yang menjalankan pipeline.

## 17. Team and Project Context

**Course:** MLOps — AoL Project (LB84)  
**Group:** 7  
**Repository:** https://github.com/cloudydog67/mlops-AOL  
**Active implementation branch:** `add-model-training`

---

*Dokumentasi ini menjelaskan implementasi pada branch `add-model-training`. Jika struktur folder, parameter, branch Jenkins, atau workflow mengalami perubahan, README perlu diperbarui agar tetap sesuai dengan kode yang dijalankan.*
