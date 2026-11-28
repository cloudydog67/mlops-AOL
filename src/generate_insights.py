"""Generate EDA & preprocessing figures for Report Section III."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.features import BMI_MAX_CLIP, BMI_MIN_CLIP


def generate_figures(
    raw_csv_path: Path = Path("data/raw/healthcare-dataset-stroke-data.csv"),
    output_dir: Path = Path("reports/figures"),
) -> list[Path]:
    """Create and save the 4 report figures from the raw stroke dataset."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    df = pd.read_csv(raw_csv_path, na_values=["N/A", "NA", ""])
    df["bmi"] = pd.to_numeric(df["bmi"], errors="coerce")
    saved: list[Path] = []

    n_total = len(df)
    n_stroke = int(df["stroke"].sum())
    n_no_stroke = n_total - n_stroke
    imbalance_ratio = n_no_stroke / max(n_stroke, 1)

    # 1. Class Imbalance Bar Chart
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    counts = df["stroke"].value_counts().sort_index()
    bars = ax.bar(
        ["No Stroke (0)", "Stroke (1)"],
        counts.values,
        color=["#4C72B0", "#DD514C"],
        width=0.45,
    )
    for bar, count in zip(bars, counts.values):
        pct = count / n_total * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 80,
            f"{count:,} ({pct:.2f}%)",
            ha="center",
            fontweight="bold",
        )
    ax.set_title(
        f"Distribusi Target Stroke (Class Imbalance 1 : {imbalance_ratio:.1f})",
        fontweight="bold",
    )
    ax.set_ylabel("Jumlah Pasien")
    ax.set_ylim(0, counts.max() * 1.18)
    p1 = output_dir / "01_class_imbalance.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Stroke Rate by Age Group & Comorbidity Count
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    age_groups = pd.cut(
        df["age"],
        bins=[0.0, 18.0, 40.0, 60.0, float("inf")],
        labels=["<18", "18-39", "40-59", "60+"],
        right=False,
    )
    age_rate = df.groupby(age_groups, observed=False)["stroke"].mean() * 100
    age_rate.plot(kind="bar", ax=axes[0], color="#4C72B0", width=0.5, rot=0)
    axes[0].set_title("Persentase Stroke Berdasarkan Kelompok Usia", fontweight="bold")
    axes[0].set_xlabel("Kelompok Usia (Tahun)")
    axes[0].set_ylabel("Stroke Rate (%)")
    for idx, val in enumerate(age_rate.values):
        axes[0].text(idx, val + 0.35, f"{val:.2f}%", ha="center", fontweight="bold")
    axes[0].set_ylim(0, age_rate.max() * 1.2)

    comorb = df["hypertension"] + df["heart_disease"]
    comorb_labels = {0: "Tidak Ada (0)", 1: "Salah Satu (1)", 2: "Keduanya (2)"}
    comorb_rate = df.groupby(comorb)["stroke"].mean() * 100
    comorb_rate.index = [comorb_labels[i] for i in comorb_rate.index]
    comorb_rate.plot(kind="bar", ax=axes[1], color="#DD514C", width=0.45, rot=0)
    axes[1].set_title("Persentase Stroke Berdasarkan Jumlah Komorbiditas", fontweight="bold")
    axes[1].set_xlabel("Hipertensi + Penyakit Jantung")
    axes[1].set_ylabel("Stroke Rate (%)")
    for idx, val in enumerate(comorb_rate.values):
        axes[1].text(idx, val + 0.5, f"{val:.2f}%", ha="center", fontweight="bold")
    axes[1].set_ylim(0, comorb_rate.max() * 1.2)

    p2 = output_dir / "02_age_and_comorbidity_risk.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Missing BMI MNAR Insight & Glucose Category Risk
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    n_bmi_na = int(df["bmi"].isna().sum())
    n_bmi_ok = n_total - n_bmi_na
    lbl_present = f"BMI Terisi\n(n={n_bmi_ok:,})"
    lbl_missing = f"BMI N/A\n(n={n_bmi_na:,})"

    bmi_missing = df["bmi"].isna().map({False: lbl_present, True: lbl_missing})
    bmi_rate = (
        df.groupby(bmi_missing)["stroke"]
        .mean()
        .reindex([lbl_present, lbl_missing])
        * 100
    )
    bmi_rate.plot(kind="bar", ax=axes[0], color=["#55A868", "#C44E52"], width=0.45, rot=0)
    axes[0].set_title("Temuan MNAR: Stroke Rate pada BMI Terisi vs N/A", fontweight="bold")
    axes[0].set_xlabel("Status Nilai BMI")
    axes[0].set_ylabel("Stroke Rate (%)")
    for idx, val in enumerate(bmi_rate.values):
        axes[0].text(idx, val + 0.5, f"{val:.2f}%", ha="center", fontweight="bold")
    axes[0].set_ylim(0, bmi_rate.max() * 1.2)

    glu_cat = pd.cut(
        df["avg_glucose_level"],
        bins=[0.0, 100.0, 126.0, 200.0, float("inf")],
        labels=["Normal\n(<100)", "Prediabetes\n(100-125)", "High\n(126-199)", "Very High\n(>=200)"],
        right=False,
    )
    glu_rate = df.groupby(glu_cat, observed=False)["stroke"].mean() * 100
    glu_rate.plot(kind="bar", ax=axes[1], color="#8172B2", width=0.5, rot=0)
    axes[1].set_title("Persentase Stroke Berdasarkan Kategori Glukosa", fontweight="bold")
    axes[1].set_xlabel("Average Glucose Level (mg/dL)")
    axes[1].set_ylabel("Stroke Rate (%)")
    for idx, val in enumerate(glu_rate.values):
        axes[1].text(idx, val + 0.35, f"{val:.2f}%", ha="center", fontweight="bold")
    axes[1].set_ylim(0, glu_rate.max() * 1.2)

    p3 = output_dir / "03_bmi_mnar_and_glucose.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. Before vs After BMI Clipping & Imputation Distribution
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    raw_bmi_max = df["bmi"].max()
    sns.histplot(df["bmi"].dropna(), bins=40, kde=True, ax=axes[0], color="#C44E52")
    axes[0].axvline(BMI_MAX_CLIP, color="black", linestyle="--", label=f"Upper Cap ({int(BMI_MAX_CLIP)})")
    axes[0].set_title(
        f"Distribusi BMI Sebelum Cleaning (Max = {raw_bmi_max:.1f}, {n_bmi_na} N/A)",
        fontweight="bold",
    )
    axes[0].set_xlabel("BMI")
    axes[0].set_ylabel("Jumlah Pasien")
    axes[0].legend()

    bmi_clipped = df["bmi"].clip(BMI_MIN_CLIP, BMI_MAX_CLIP)
    bmi_clean = bmi_clipped.fillna(bmi_clipped.median())
    sns.histplot(bmi_clean, bins=40, kde=True, ax=axes[1], color="#55A868")
    axes[1].set_title(
        f"Distribusi BMI Sesudah Clipping [{int(BMI_MIN_CLIP)}-{int(BMI_MAX_CLIP)}] & Imputasi Median",
        fontweight="bold",
    )
    axes[1].set_xlabel("BMI")
    axes[1].set_ylabel("Jumlah Pasien")

    p4 = output_dir / "04_bmi_before_after_cleaning.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    return saved


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate EDA and preprocessing report charts.")
    parser.add_argument(
        "--raw",
        type=Path,
        default=Path("data/raw/healthcare-dataset-stroke-data.csv"),
        help="Path to raw stroke dataset CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/figures"),
        help="Directory to save generated PNG figures.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    for path in generate_figures(raw_csv_path=args.raw, output_dir=args.output_dir):
        print(f"Saved: {path.as_posix()}")
