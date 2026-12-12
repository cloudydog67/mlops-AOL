"""Monitoring data drift: bandingkan data baru (produksi) dengan data training.

Kegunaan
    Mendeteksi apakah distribusi pasien yang masuk ke sistem sudah berbeda dari
    data saat model dilatih (Sesi 11: "Running != Healthy"). Hasilnya menentukan
    apakah retraining perlu dipicu (langkah 23-24 diagram CI/CD).

Input yang dibutuhkan
    - Referensi : data/processed/train_cleaned.csv (hasil `dvc repro`)
    - Data baru : CSV hasil batch inference ATAU log prediksi API
                  (monitoring/prediction_log.jsonl). Harus berisi 10 fitur mentah.
    - Opsional  : artefak model, untuk membandingkan juga distribusi skor risiko.

Output yang dihasilkan (folder reports/drift/)
    - drift_summary.json   : keputusan (retrain_recommended), drift_share, fitur yang drift
    - retrain_recommended.txt : berisi "true"/"false" (dibaca Jenkinsfile.monitor)
    - drift_features.csv   : tabel per fitur (p-value, PSI, status)
    - history.csv          : riwayat tiap pemeriksaan (untuk grafik tren di dashboard)
    - drift_report.html    : laporan visual Evidently (jika library tersedia)

Metode (mudah dijelaskan saat presentasi)
    Numerik    -> uji Kolmogorov-Smirnov (KS) + PSI
    Kategorikal-> uji Chi-square + PSI
    Sebuah fitur dianggap DRIFT jika p-value < 0.05 DAN PSI >= 0.1.
    (p-value saja terlalu sensitif pada data besar; PSI mengukur BESAR pergeseran.)
    Retraining disarankan bila data baru >= 100 baris DAN salah satu:
      (a) >= 30% fitur drift, atau
      (b) fitur KRITIS (age, avg_glucose_level - prediktor terkuat hasil EDA) bergeser
          signifikan (PSI >= 0.25), walaupun fitur lain stabil.
    PSI: <0.1 stabil, 0.1-0.25 sedang, >0.25 signifikan (aturan praktis industri).

Cara pakai
    python -m src.monitor --current predictions/batch_drift_predictions.csv
    python -m src.monitor --current monitoring/prediction_log.jsonl --github-output

Signifikansi / manfaat ke depan
    Mengubah "model mungkin sudah usang" menjadi keputusan terukur & otomatis.
    Dalam konteks medis, populasi pasien yang bergeser (mis. lebih tua) dapat
    menurunkan akurasi tanpa ada error apa pun - monitoring menangkapnya.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.inference import RAW_FEATURES

logger = logging.getLogger(__name__)

NUMERIC = ["age", "avg_glucose_level", "bmi"]
CATEGORICAL = [
    "gender", "hypertension", "heart_disease", "ever_married",
    "work_type", "Residence_type", "smoking_status",
]
ALPHA = 0.05
PSI_THRESHOLD = 0.1
SHARE_THRESHOLD = 0.30
MIN_ROWS = 100
CRITICAL_FEATURES = ["age", "avg_glucose_level"]
CRITICAL_PSI = 0.25
EPS = 1e-4


def psi_from_proportions(ref_p: np.ndarray, cur_p: np.ndarray) -> float:
    ref_p = np.clip(ref_p, EPS, None)
    cur_p = np.clip(cur_p, EPS, None)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_p = np.histogram(ref, edges)[0] / len(ref)
    cur_p = np.histogram(cur, edges)[0] / len(cur)
    return psi_from_proportions(ref_p, cur_p)


def psi_and_chi2_categorical(ref: pd.Series, cur: pd.Series) -> tuple[float, float]:
    cats = sorted(set(ref.astype(str)) | set(cur.astype(str)))
    ref_c = ref.astype(str).value_counts().reindex(cats, fill_value=0).to_numpy()
    cur_c = cur.astype(str).value_counts().reindex(cats, fill_value=0).to_numpy()
    psi = psi_from_proportions(ref_c / ref_c.sum(), cur_c / cur_c.sum())
    table = np.vstack([ref_c, cur_c])
    table = table[:, table.sum(axis=0) > 0]
    p = 1.0 if table.shape[1] < 2 else float(stats.chi2_contingency(table)[1])
    return psi, p


def psi_level(psi: float) -> str:
    return "stabil" if psi < 0.1 else ("sedang" if psi < 0.25 else "signifikan")


def detect_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    alpha: float = ALPHA,
    psi_threshold: float = PSI_THRESHOLD,
    share_threshold: float = SHARE_THRESHOLD,
    min_rows: int = MIN_ROWS,
    score_column: str | None = None,
    reference_scores: pd.Series | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Fungsi murni: kembalikan (ringkasan, tabel per fitur)."""
    rows = []
    for col in NUMERIC:
        r = pd.to_numeric(reference[col], errors="coerce").dropna()
        c = pd.to_numeric(current[col], errors="coerce").dropna()
        if len(c) == 0:
            continue
        p = float(stats.ks_2samp(r, c).pvalue)
        psi = psi_numeric(r, c)
        rows.append(
            dict(feature=col, kind="numerik", test="KS", p_value=p, psi=psi,
                 ref_mean=float(r.mean()), cur_mean=float(c.mean()), counted=True)
        )
    for col in CATEGORICAL:
        psi, p = psi_and_chi2_categorical(reference[col], current[col])
        rows.append(
            dict(feature=col, kind="kategorikal", test="Chi2", p_value=p, psi=psi,
                 ref_mean=np.nan, cur_mean=np.nan, counted=True)
        )
    if score_column and score_column in current.columns and reference_scores is not None:
        r, c = reference_scores.dropna(), current[score_column].dropna()
        rows.append(
            dict(feature="risk_probability", kind="skor prediksi", test="KS",
                 p_value=float(stats.ks_2samp(r, c).pvalue), psi=psi_numeric(r, c),
                 ref_mean=float(r.mean()), cur_mean=float(c.mean()), counted=False)
        )

    table = pd.DataFrame(rows)
    table["drift"] = (table["p_value"] < alpha) & (table["psi"] >= psi_threshold)
    table["psi_level"] = table["psi"].map(psi_level)
    counted = table[table["counted"]]
    share = float(counted["drift"].mean()) if len(counted) else 0.0
    critical = counted[
        counted["feature"].isin(CRITICAL_FEATURES) & counted["drift"] & (counted["psi"] >= CRITICAL_PSI)
    ]["feature"].tolist()
    n_cur = int(len(current))
    enough = n_cur >= min_rows
    triggered = share >= share_threshold or bool(critical)
    summary = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_reference": int(len(reference)),
        "n_current": n_cur,
        "n_features_checked": int(len(counted)),
        "n_features_drifted": int(counted["drift"].sum()),
        "drift_share": round(share, 4),
        "drifted_features": counted.loc[counted["drift"], "feature"].tolist(),
        "share_threshold": share_threshold,
        "critical_features_drifted": critical,
        "enough_data": bool(enough),
        "retrain_recommended": bool(enough and triggered),
        "status": (
            "DATA_TIDAK_CUKUP" if not enough
            else ("DRIFT_TERDETEKSI" if triggered else "STABIL")
        ),
    }
    return summary, table


def _load_current(path: Path) -> pd.DataFrame:
    if path.suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    return pd.read_csv(path, na_values=["N/A", "NA", ""])


def _evidently_html(reference: pd.DataFrame, current: pd.DataFrame, out_html: Path) -> bool:
    """Laporan visual Evidently (opsional). Kembalikan True bila berhasil."""
    try:
        from evidently import DataDefinition, Dataset, Report
        from evidently.presets import DataDriftPreset

        cols = NUMERIC + CATEGORICAL
        definition = DataDefinition(
            numerical_columns=NUMERIC,
            categorical_columns=CATEGORICAL,
        )
        ref = Dataset.from_pandas(reference[cols].copy(), data_definition=definition)
        cur = Dataset.from_pandas(current[cols].copy(), data_definition=definition)
        snapshot = Report([DataDriftPreset()]).run(cur, ref)
        snapshot.save_html(str(out_html))
        return True
    except Exception as exc:  # Evidently berubah API antar versi; jangan gagalkan pipeline
        logger.warning("Laporan Evidently dilewati: %s", exc)
        return False


def run_monitor(
    current_path: Path,
    reference_path: Path = Path("data/processed/train_cleaned.csv"),
    out_dir: Path = Path("reports/drift"),
    artifacts_dir: Path | None = Path("artifacts"),
    use_evidently: bool = True,
) -> dict:
    reference = pd.read_csv(reference_path)
    current = _load_current(current_path)
    missing = [c for c in RAW_FEATURES if c not in current.columns]
    if missing:
        raise ValueError(f"Data baru tidak memiliki kolom: {missing}")

    score_col, ref_scores = None, None
    if "risk_probability" in current.columns and artifacts_dir and (artifacts_dir / "model.joblib").exists():
        from src.inference import load_bundle, predict_frame

        ref_scores = predict_frame(load_bundle(artifacts_dir), reference)["risk_probability"]
        score_col = "risk_probability"

    summary, table = detect_drift(reference, current, score_column=score_col, reference_scores=ref_scores)
    summary["current_source"] = str(current_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "drift_features.csv", index=False)
    (out_dir / "drift_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # penanda sederhana untuk Jenkins/skrip lain (tanpa perlu mem-parse JSON)
    (out_dir / "retrain_recommended.txt").write_text(
        "true" if summary["retrain_recommended"] else "false", encoding="utf-8"
    )

    history = out_dir / "history.csv"
    row = pd.DataFrame([{k: summary[k] for k in (
        "checked_at_utc", "current_source", "n_current", "drift_share", "n_features_drifted", "status")}])
    row.to_csv(history, mode="a", header=not history.exists(), index=False)

    summary["evidently_html"] = bool(use_evidently and _evidently_html(reference, current, out_dir / "drift_report.html"))
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Deteksi data drift (KS/Chi2 + PSI).")
    p.add_argument("--current", type=Path, required=True)
    p.add_argument("--reference", type=Path, default=Path("data/processed/train_cleaned.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("reports/drift"))
    p.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    p.add_argument("--no-evidently", action="store_true")
    p.add_argument("--github-output", action="store_true", help="Tulis retrain=true/false ke $GITHUB_OUTPUT.")
    a = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    s = run_monitor(a.current, a.reference, a.out_dir, a.artifacts, not a.no_evidently)
    print(
        f"STATUS: {s['status']} | fitur drift {s['n_features_drifted']}/{s['n_features_checked']} "
        f"({s['drift_share']:.0%}) | retrain_recommended={s['retrain_recommended']}"
    )
    if s["drifted_features"]:
        print("Fitur yang drift:", ", ".join(s["drifted_features"]))
    if a.github_output and os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as fh:
            fh.write(f"retrain={'true' if s['retrain_recommended'] else 'false'}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
