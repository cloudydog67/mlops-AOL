// CD LOKAL dengan Jenkins (pengganti self-hosted runner). Langkah 5-19 diagram CI/CD.
//
// Kegunaan
//   Continuous Delivery di komputer sendiri: tarik data (DVC) -> validasi -> preprocessing -> training
//   -> QUALITY GATE -> daftarkan model (challenger) -> Docker build -> STAGING -> INTEGRATION TEST
//   -> produksi lokal -> promosikan model menjadi champion. Berhenti (gagal) di gerbang mana pun
//   yang tidak lolos; produksi lama tidak disentuh. (CI = GitHub Actions: .github/workflows/ci.yml)
//
// Input yang dibutuhkan
//   - Jenkins lokal berjalan (lihat JENKINS_SETUP.md), Python 3.11, Docker Desktop (opsional: SKIP_DOCKER)
//   - Parameter DVC_STORAGE_PATH = path ABSOLUT folder dvc-storage (remote DVC lokal), mis. C:/Users/kamu/dvc-storage
//   - Job bertipe "Pipeline script from SCM" menunjuk repo GitHub kelompok
//
// Output yang dihasilkan
//   - Artifact build: reports/, artifacts/model_meta.json, predictions (jika ada) -> tab "Build Artifacts"
//   - Image Docker stroke-api:current (+ :previous untuk rollback), produksi di :8000, UI di :8501
//   - Model champion baru di MLflow Registry (reports/registry.json)
//
// Cara pakai
//   Jenkins -> job "stroke-cd" -> Build with Parameters -> isi DVC_STORAGE_PATH -> Build.
//   Otomatis juga berjalan saat ada commit baru di main (pollSCM tiap 5 menit).
//
// Signifikansi / manfaat ke depan
//   Delivery yang dapat diulang tanpa langkah manual, dengan dua gerbang (quality gate & deployment gate)
//   dan rollback. Jenkinsfile ada di Git, jadi pipeline itu sendiri ikut terversi (pipeline as code).

def ml(String cmd) {
    // Jalankan perintah dengan virtualenv proyek di PATH (dvc.yaml memanggil `python` biasa).
    def bin = isUnix() ? "${env.WORKSPACE}/.venv/bin" : "${env.WORKSPACE}\\.venv\\Scripts"
    withEnv(["PATH+VENV=${bin}", 'PYTHONIOENCODING=utf-8', 'PYTHONUTF8=1', 'MLFLOW_DISABLE_AGENT_HINT=1']) {
        if (isUnix()) { sh cmd } else { bat cmd }
    }
}

pipeline {
    agent any

    options {
        timestamps()
        disableConcurrentBuilds()
        buildDiscarder(logRotator(numToKeepStr: '10'))
        timeout(time: 45, unit: 'MINUTES')
    }

    triggers {
        // Webhook GitHub butuh URL publik; polling tiap 5 menit cukup untuk lokal.
        pollSCM('H/5 * * * *')
    }

    parameters {
        string(name: 'DVC_STORAGE_PATH', defaultValue: '', description: 'Path ABSOLUT folder dvc-storage (remote DVC lokal). Kosongkan bila sudah di-set.')
        string(name: 'PYTHON_BIN', defaultValue: 'python', description: 'Perintah Python 3.10 untuk membuat venv (Windows bisa: py -3.10)')
        booleanParam(name: 'SKIP_DOCKER', defaultValue: false, description: 'Lewati stage Docker/staging bila Docker tidak tersedia (model tetap dipromosikan).')
    }

    stages {
        stage('Setup environment') {
            steps {
                script {
                    if (isUnix()) { sh "${params.PYTHON_BIN} -m venv .venv" } else { bat "${params.PYTHON_BIN} -m venv .venv" }
                }
                ml('python -m pip install --upgrade pip')
                ml('python -m pip install -r requirements.txt')
            }
        }

        stage('Unit tests') {
            steps { ml('python -m pytest -q') }
        }

        stage('Pull data (DVC)') {
            steps {
                script {
                    if (params.DVC_STORAGE_PATH?.trim()) {
                        ml("dvc remote modify --local local_storage url \"${params.DVC_STORAGE_PATH}\"")
                    }
                }
                ml('dvc pull data/raw/healthcare-dataset-stroke-data.csv.dvc')
            }
        }

        stage('Validate, preprocess, train (dvc repro)') {
            steps { ml('dvc repro') }
        }

        stage('Quality gate') {
            // Gagal di sini = model ditolak, pipeline berhenti (langkah 11-12).
            steps { ml('python -m src.quality_gate') }
        }

        stage('Register model (challenger)') {
            steps { ml('python -m src.register_model') }
        }

        stage('Docker build, staging, integration test, production') {
            when { expression { !params.SKIP_DOCKER } }
            // deploy_local.py: build -> staging :8001 -> pytest tests/integration -> promosi :8000 atau rollback.
            steps { ml('python scripts/deploy_local.py') }
        }

        stage('Promote model to champion') {
            steps { ml('python -m src.register_model --promote-challenger') }
        }
    }

    post {
        always {
            archiveArtifacts artifacts: 'reports/**, artifacts/model_meta.json', allowEmptyArchive: true, fingerprint: true
        }
        success {
            script {
                if (params.SKIP_DOCKER) { echo 'CD selesai TANPA deploy: stage Docker dilewati, model hanya dipromosikan di registry.' }
                else { echo 'CD selesai: model baru melayani produksi lokal (API :8000, UI :8501).' }
            }
        }
        failure { echo 'CD GAGAL: produksi lama tidak diubah. Lihat Console Output untuk gerbang yang gagal.' }
    }
}
