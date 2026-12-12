"""Generator data SIMULASI mirip Stroke Prediction Dataset (untuk test & demo drift).

Kegunaan
    1. Test otomatis (pytest / GitHub Actions) tanpa perlu dataset asli.
    2. Demo monitoring: membuat "data pasien baru" yang sengaja bergeser
       (lebih tua, glukosa lebih tinggi, dst.) sehingga data drift bisa didemokan.
    CATATAN PENTING: ini data BUATAN. Angka performa model untuk laporan/PPT
    harus tetap berasal dari dataset asli Kaggle (Fedesoriano).

Input yang dibutuhkan
    Tidak ada file input. Parameter: jumlah baris (--n), seed, tingkat drift
    (none | moderate | strong), dan apakah kolom label `stroke` disertakan.

Output yang dihasilkan
    File CSV dengan 12 kolom yang sama dengan dataset asli (id, gender, age, ...,
    stroke). Jika --no-labels, kolom `stroke` dihilangkan (seperti data produksi
    yang belum punya label).

Cara pakai
    # (A) Batch dari data ASLI dengan pergeseran populasi (DISARANKAN untuk demo di PPT):
    python -m src.simulate_data --real data/raw/healthcare-dataset-stroke-data.csv --shift none  --n 600 --no-labels --out data/incoming/batch_normal.csv
    python -m src.simulate_data --real data/raw/healthcare-dataset-stroke-data.csv --shift older --n 600 --no-labels --out data/incoming/batch_older.csv
    # (B) Data sintetis penuh (untuk test/CI):
    python -m src.simulate_data --n 5110 --drift none     --out data/raw/sim_baseline.csv
    python -m src.simulate_data --n 600  --drift strong   --no-labels --out data/incoming/batch_drift.csv
    python -m src.simulate_data --n 600  --drift none     --no-labels --out data/incoming/batch_normal.csv

Signifikansi / manfaat ke depan
    Membuktikan bahwa komponen monitoring & retraining benar-benar bereaksi saat
    distribusi data berubah (bukti kerja untuk slide 10-11) dan membuat CI
    bisa berjalan di mana saja tanpa data sensitif.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DRIFT_LEVELS = {
    #            age_shift, glucose_shift, bmi_shift, hypertension_mult, smoker_boost
    "none": (0.0, 0.0, 0.0, 1.0, 0.0),
    "moderate": (8.0, 20.0, 1.5, 1.6, 0.05),
    "strong": (18.0, 45.0, 4.0, 2.5, 0.12),
}

_BASE_COEF = {"age": 0.075, "glucose": 0.007, "hyp": 0.6, "hd": 0.9}
_TARGET_RATE = 0.0487
_intercept_cache: float | None = None


def _draw_features(n: int, rng: np.random.Generator, drift: str) -> pd.DataFrame:
    age_shift, glu_shift, bmi_shift, hyp_mult, smoker_boost = DRIFT_LEVELS[drift]

    age = np.clip(rng.normal(43.2 + age_shift, 22.6, n), 0.08, 82.0)
    age = np.where(age < 2, age.round(2), age.round(0))
    age = np.clip(age, 0.08, 82.0)

    old = rng.random(n) < 0.18
    glucose = np.where(old, rng.normal(175, 45, n), rng.normal(90, 13, n)) + glu_shift
    glucose = np.clip(glucose, 55.0, 270.0).round(2)

    bmi = np.clip(rng.normal(28.9 + bmi_shift, 7.5, n), 11.0, 60.0).round(1)

    hyp = (rng.random(n) < np.clip((0.01 + 0.0023 * age) * hyp_mult, 0, 0.6)).astype(int)
    hd = (rng.random(n) < np.clip(0.0012 * age, 0, 0.25)).astype(int)
    married = np.where(rng.random(n) < np.clip((age - 18) / 25, 0, 1) * 0.92, "Yes", "No")

    work = rng.choice(
        ["Private", "Self-employed", "Govt_job", "Never_worked"], n, p=[0.66, 0.19, 0.14, 0.01]
    )
    work = np.where(age < 16, "children", work)

    p_smoke = np.array([0.38, 0.20, 0.17, 0.15])  # never, Unknown, formerly, smokes
    p_smoke = p_smoke + np.array([-smoker_boost / 2, -smoker_boost / 2, 0.0, smoker_boost])
    p_smoke = np.clip(p_smoke, 0.01, None)
    p_smoke = p_smoke / p_smoke.sum()
    smoking = rng.choice(["never smoked", "Unknown", "formerly smoked", "smokes"], n, p=p_smoke)
    smoking = np.where(age < 10, "Unknown", smoking)

    return pd.DataFrame(
        {
            "gender": rng.choice(["Female", "Male"], n, p=[0.586, 0.414]),
            "age": age,
            "hypertension": hyp,
            "heart_disease": hd,
            "ever_married": married,
            "work_type": work,
            "Residence_type": rng.choice(["Urban", "Rural"], n, p=[0.508, 0.492]),
            "avg_glucose_level": glucose,
            "bmi": bmi,
            "smoking_status": smoking,
        }
    )


def _logit(df: pd.DataFrame) -> np.ndarray:
    return (
        _BASE_COEF["age"] * df["age"].to_numpy()
        + _BASE_COEF["glucose"] * (df["avg_glucose_level"].to_numpy() - 100)
        + _BASE_COEF["hyp"] * df["hypertension"].to_numpy()
        + _BASE_COEF["hd"] * df["heart_disease"].to_numpy()
    )


def _baseline_intercept() -> float:
    """Cari intercept agar rata-rata stroke baseline ~4.9% (dihitung sekali)."""
    global _intercept_cache
    if _intercept_cache is None:
        ref = _draw_features(20000, np.random.default_rng(12345), "none")
        z = _logit(ref)
        lo, hi = -15.0, 0.0
        for _ in range(60):
            mid = (lo + hi) / 2
            rate = float(np.mean(1 / (1 + np.exp(-(z + mid)))))
            lo, hi = (mid, hi) if rate < _TARGET_RATE else (lo, mid)
        _intercept_cache = (lo + hi) / 2
    return _intercept_cache


def make_stroke_like(
    n: int = 5110,
    seed: int = 42,
    drift: str = "none",
    with_labels: bool = True,
    id_start: int = 100000,
    add_other_gender: bool = False,
) -> pd.DataFrame:
    """Buat DataFrame mirip dataset stroke. `drift` in {none, moderate, strong}."""
    if drift not in DRIFT_LEVELS:
        raise ValueError(f"drift harus salah satu dari {list(DRIFT_LEVELS)}")
    rng = np.random.default_rng(seed)
    df = _draw_features(n, rng, drift)
    prob = 1 / (1 + np.exp(-(_logit(df) + _baseline_intercept())))
    stroke = (rng.random(n) < prob).astype(int)

    # bmi kosong (N/A) ~3.9%, lebih sering pada pasien stroke (pola MNAR seperti data asli)
    p_missing = np.where(stroke == 1, 0.16, 0.035)
    bmi = df["bmi"].astype(object)
    bmi[rng.random(n) < p_missing] = "N/A"
    df["bmi"] = bmi

    if add_other_gender and n > 10:
        df.loc[df.index[0], "gender"] = "Other"
    df.insert(0, "id", np.arange(id_start, id_start + n))
    if with_labels:
        df["stroke"] = stroke
    return df


def sample_from_real(
    real: pd.DataFrame, n: int = 600, shift: str = "none", seed: int = 42, with_labels: bool = True
) -> pd.DataFrame:
    """Ambil sampel dari data ASLI dengan pergeseran populasi buatan (covariate shift).

    shift: none          -> sampel acak (populasi sama dengan training)
           older         -> pasien usia >= 60 diambil 9x lebih sering (mis. skrining di posyandu lansia)
           high_glucose  -> pasien glukosa >= 140 mg/dL diambil 9x lebih sering
    Catatan: baris diambil dari data yang sama (dengan pengembalian) sehingga ini HANYA untuk
    peragaan monitoring, bukan untuk mengevaluasi model.
    """
    if shift not in ("none", "older", "high_glucose"):
        raise ValueError("shift harus none | older | high_glucose")
    df = real.copy()
    df["bmi"] = pd.to_numeric(df["bmi"], errors="coerce")
    w = np.ones(len(df))
    if shift == "older":
        w = np.where(df["age"] >= 60, 9.0, 1.0)
    elif shift == "high_glucose":
        w = np.where(df["avg_glucose_level"] >= 140, 9.0, 1.0)
    out = df.sample(n=n, replace=True, weights=w, random_state=seed).reset_index(drop=True)
    out["id"] = np.arange(200000, 200000 + n)
    if "gender" in out.columns:
        out = out[out["gender"] != "Other"].reset_index(drop=True)
    if not with_labels and "stroke" in out.columns:
        out = out.drop(columns=["stroke"])
    return out


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Buat data simulasi mirip dataset stroke.")
    p.add_argument("--n", type=int, default=5110)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--drift", choices=list(DRIFT_LEVELS), default="none")
    p.add_argument("--no-labels", action="store_true", help="Hilangkan kolom stroke.")
    p.add_argument("--id-start", type=int, default=100000)
    p.add_argument("--real", type=Path, default=None, help="CSV dataset asli untuk mode sampel-bergeser.")
    p.add_argument("--shift", choices=["none", "older", "high_glucose"], default="none")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


if __name__ == "__main__":
    a = _parse_args()
    if a.real:
        real_df = pd.read_csv(a.real, na_values=["N/A", "NA", ""])
        out = sample_from_real(real_df, a.n, a.shift, a.seed, not a.no_labels)
        a.drift = f"real/{a.shift}"
    else:
        out = make_stroke_like(a.n, a.seed, a.drift, not a.no_labels, a.id_start)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"Tersimpan {len(out)} baris -> {a.out} (drift={a.drift}, labels={not a.no_labels})")
