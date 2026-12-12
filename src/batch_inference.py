"""Batch inference: skor risiko stroke untuk banyak pasien sekaligus dari file CSV.

Kegunaan
    Cara utama kami memasukkan data baru setelah deployment (mis. hasil skrining
    satu puskesmas per minggu). Validasi dulu (Pandera), baris yang tidak valid
    dikarantina, sisanya diberi skor & diurutkan dari risiko tertinggi (triase).
    Hasilnya langsung dapat dicek drift-nya.

Input yang dibutuhkan
    - CSV pasien baru berisi 10 fitur mentah (gender, age, hypertension, heart_disease,
      ever_married, work_type, Residence_type, avg_glucose_level, bmi, smoking_status).
      Kolom id & stroke opsional (stroke = label yang datang terlambat, hanya dipakai retraining).
    - Artefak model di artifacts/ (hasil `dvc repro` atau dari Docker image).

Output yang dihasilkan (folder predictions/)
    - <nama>_predictions.csv : data + risk_probability + risk_flag + model_version (urut risiko)
    - <nama>_rejected.csv    : baris yang gagal validasi + alasannya (jika ada)
    - <nama>_summary.json    : jumlah baris, jumlah ditandai berisiko, versi model

Cara pakai
    python -m src.batch_inference --input data/incoming/batch_drift.csv
    python -m src.batch_inference --input data/incoming/batch_normal.csv --monitor

Signifikansi / manfaat ke depan
    Skrining komunitas bersifat periodik (bukan detik-ke-detik) sehingga batch
    lebih murah, mudah diaudit, dan cocok sebagai sumber data untuk monitoring
    drift & retraining terjadwal.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.inference import RAW_FEATURES, load_bundle, predict_frame
from src.validate import RAW_STROKE_SCHEMA

try:
    import pandera.pandas as pa
except ImportError:  # pragma: no cover
    import pandera as pa

logger = logging.getLogger(__name__)

# Skema raw tanpa kolom label: data produksi belum punya `stroke`.
_INFERENCE_SCHEMA = RAW_STROKE_SCHEMA.remove_columns(["stroke"])


def validate_and_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kembalikan (baris valid, baris ditolak + kolom reject_reason)."""
    work = df.copy()
    if "id" not in work.columns:
        work.insert(0, "id", range(1, len(work) + 1))
    label = work.pop("stroke") if "stroke" in work.columns else None
    extra = [c for c in work.columns if c not in ["id"] + RAW_FEATURES]
    work = work.drop(columns=extra)

    try:
        _INFERENCE_SCHEMA.validate(work, lazy=True)
        bad_idx: dict = {}
    except pa.errors.SchemaErrors as err:
        fc = err.failure_cases.dropna(subset=["index"])
        bad_idx = fc.groupby("index").apply(
            lambda g: "; ".join(sorted(set(f"{c}: {k}" for c, k in zip(g["column"], g["check"])))),
            include_groups=False,
        ).to_dict()

    if label is not None:
        work["stroke"] = label
    rejected = work.loc[list(bad_idx.keys())].copy()
    rejected["reject_reason"] = [bad_idx[i] for i in rejected.index]
    valid = work.drop(index=list(bad_idx.keys()))
    return valid, rejected


def run_batch(
    input_path: Path,
    out_dir: Path = Path("predictions"),
    artifacts_dir: Path = Path("artifacts"),
) -> dict:
    raw = pd.read_csv(input_path, na_values=["N/A", "NA", ""])
    valid, rejected = validate_and_split(raw)
    bundle = load_bundle(artifacts_dir)

    scored = predict_frame(bundle, valid).sort_values("risk_probability", ascending=False)
    scored["model_version"] = bundle.version
    scored["scored_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem
    pred_path = out_dir / f"{stem}_predictions.csv"
    scored.to_csv(pred_path, index=False)
    if len(rejected):
        rejected.to_csv(out_dir / f"{stem}_rejected.csv", index=False)

    summary = {
        "input": str(input_path),
        "rows_in": int(len(raw)),
        "rows_scored": int(len(scored)),
        "rows_rejected": int(len(rejected)),
        "flagged_high_risk": int(scored["risk_flag"].sum()),
        "flagged_rate": round(float(scored["risk_flag"].mean()), 4) if len(scored) else 0.0,
        "model_version": bundle.version,
        "threshold": bundle.threshold,
        "predictions_file": str(pred_path),
    }
    (out_dir / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Batch inference risiko stroke.")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("predictions"))
    p.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    p.add_argument("--monitor", action="store_true", help="Langsung jalankan cek data drift.")
    a = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    s = run_batch(a.input, a.out_dir, a.artifacts)
    print(json.dumps(s, indent=2))
    if a.monitor:
        from src.monitor import run_monitor

        m = run_monitor(Path(s["predictions_file"]), artifacts_dir=a.artifacts)
        print(f"Monitoring: {m['status']} (retrain_recommended={m['retrain_recommended']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
