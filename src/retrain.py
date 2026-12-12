"""Retraining terpicu drift (Continuous Training): gabungkan data baru berlabel -> latih ulang -> gate -> registry.

Kegunaan
    Menutup feedback loop MLOps (Sesi 1 & 11): monitor -> deteksi -> retrain -> redeploy.
    Dijalankan manual, atau otomatis oleh workflow `monitor-retrain.yml` saat drift terdeteksi.

Input yang dibutuhkan
    - reports/drift/drift_summary.json (hasil src.monitor) -> keputusan retrain
    - CSV data baru BERLABEL (kolom stroke terisi; label biasanya datang terlambat dari
      hasil diagnosis dokter): --labeled data/incoming/labeled_batch.csv
    - Dataset mentah saat ini: data/raw/healthcare-dataset-stroke-data.csv

Output yang dihasilkan
    - Dataset mentah versi baru (data lama + data baru) -> perlu `dvc add`/commit/tag data-v1.x
    - Model baru (artifacts/), metrik, hasil gate, dan (jika lolos gate) versi baru di registry
    - Jika gate GAGAL: model lama tetap champion (tidak ada yang berubah di produksi)

Cara pakai
    python -m src.retrain --labeled data/incoming/labeled_batch.csv            # hanya jika drift
    python -m src.retrain --labeled data/incoming/labeled_batch.csv --force    # paksa untuk demo
    python -m src.retrain --labeled ... --no-dvc --models logreg,gradient_boosting   # cepat, tanpa DVC

Signifikansi / manfaat ke depan
    Model tidak "membusuk": ia belajar dari populasi pasien terbaru, dengan pengaman
    quality gate sehingga retraining tidak bisa merusak produksi.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

import pandas as pd

from src.quality_gate import main as gate_main

logger = logging.getLogger(__name__)
RAW_CSV = Path("data/raw/healthcare-dataset-stroke-data.csv")


def append_labeled(raw_csv: Path, labeled_csv: Path) -> int:
    """Tambahkan baris berlabel ke dataset mentah (id baru, hindari duplikat)."""
    raw = pd.read_csv(raw_csv, na_values=["N/A", "NA", ""])
    new = pd.read_csv(labeled_csv, na_values=["N/A", "NA", ""])
    if "stroke" not in new.columns or new["stroke"].isna().any():
        raise ValueError("Data baru harus punya kolom `stroke` terisi (label 0/1).")
    new = new.drop(columns=["id"], errors="ignore")
    new["id"] = range(int(raw["id"].max()) + 1, int(raw["id"].max()) + 1 + len(new))
    merged = pd.concat([raw, new[raw.columns]], ignore_index=True)
    merged.to_csv(raw_csv, index=False)
    return len(new)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Retraining terpicu drift.")
    p.add_argument("--labeled", type=Path, required=True)
    p.add_argument("--drift-summary", type=Path, default=Path("reports/drift/drift_summary.json"))
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-dvc", action="store_true", help="Jalankan preprocess+train langsung (tanpa dvc repro).")
    p.add_argument("--models", default=None, help="Subset model, mis. logreg,gradient_boosting")
    p.add_argument("--no-register", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if not a.force:
        if not a.drift_summary.exists():
            print("Belum ada drift_summary.json - jalankan src.monitor dulu (atau pakai --force).")
            return 0
        if not json.loads(a.drift_summary.read_text(encoding="utf-8")).get("retrain_recommended"):
            print("Drift tidak melebihi ambang: retraining TIDAK diperlukan.")
            return 0

    n = append_labeled(RAW_CSV, a.labeled)
    print(f"[1/4] {n} baris berlabel ditambahkan ke dataset mentah -> versi data baru.")

    if a.no_dvc:
        from src.preprocess import run_preprocessing
        from src.train import run_training

        run_preprocessing()
        run_training(model_names=a.models.split(",") if a.models else None, n_jobs=1)
    else:
        subprocess.run(["dvc", "repro"], check=True)
    print("[2/4] Preprocessing & training selesai.")

    if gate_main([]) != 0:
        print("[3/4] QUALITY GATE GAGAL -> model baru ditolak, champion lama tetap dipakai.")
        return 1
    print("[3/4] Quality gate lolos.")

    if not a.no_register:
        subprocess.run([sys.executable, "-m", "src.register_model"], check=True)  # challenger saja; produksi tidak berubah
    print("[4/4] Selesai: model baru terdaftar sebagai CHALLENGER (produksi belum berubah). Langkah berikut: "
          "`dvc add data/raw/healthcare-dataset-stroke-data.csv`, `dvc push`, git commit + `git tag data-v1.x`, "
          "lalu jalankan job Jenkins stroke-cd agar model baru lolos staging dan menjadi champion.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
