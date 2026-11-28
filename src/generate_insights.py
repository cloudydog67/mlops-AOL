"""Generate crisp EDA & Preprocessing figures for Report Section III."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def generate_figures(
    raw_csv_path: Path = Path("data/raw/healthcare-dataset-stroke-data.csv"),
    output_dir: Path = Path("reports/figures"),
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    df = pd.read_csv(raw_csv_path, na_values=["N/A", "NA", ""])
    df["bmi"] = pd.to_numeric(df["bmi"], errors="coerce")
    saved: list[Path] = []

    # 1. Class Imbalance Bar Chart
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["stroke"].value_counts().sort_index()
    bars = ax.bar(
        ["No Stroke (0)", "Stroke (1)"],
        counts.values,
        color=["#4C72B0", "#DD514C"],
        width=0.5,
    )
    for bar, count in zip(bars, counts.values):
        pct = count / len(df) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 80,
            f"{count:,} ({pct:.2f}%)",
            ha="center",
            fontweight="bold",
        )
    ax.set_title("Distribusi Target Stroke (Class Imbalance 1 : 19.5)", fontweight="bold")
    ax.set_ylabel("Jumlah Pasien")
    ax.set_ylim(0, counts.max() * 1.15)
    p1 = output_dir / "01_class_imbalance.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Stroke Rate by Age Group & Comorbidity Count
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    age_groups = pd.cut(
        df["age"],
        bins=[0, 18, 40, 60, 120],
        labels=["<18", "18-39", "40-59", "60+"],
        right=False,
    )
    age_rate = df.groupby(age_groups, observed=False)["stroke"].mean() * 100
    age_rate.plot(kind="bar", ax=axes[0], color="#4C72B0", rot=0)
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
    comorb_rate.plot(kind="bar", ax=axes[1], color="#DD514C", rot=0)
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
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    bmi_missing = df["bmi"].isna().map({False: "BMI Terisi\n(n=4,909)", True: "BMI N/A\n(n=201)"})
    bmi_rate = (
        df.groupby(bmi_missing)["stroke"]
        .mean()
        .reindex(["BMI Terisi\n(n=4,909)", "BMI N/A\n(n=201)"])
        * 100
    )
    bmi_rate.plot(kind="bar", ax=axes[0], color=["#55A868", "#C44E52"], rot=0)
    axes[0].set_title("Temuan MNAR: Stroke Rate pada BMI Terisi vs N/A", fontweight="bold")
    axes[0].set_xlabel("Status Nilai BMI")
    axes[0].set_ylabel("Stroke Rate (%)")
    for idx, val in enumerate(bmi_rate.values):
        axes[0].text(idx, val + 0.5, f"{val:.2f}%", ha="center", fontweight="bold")
    axes[0].set_ylim(0, bmi_rate.max() * 1.2)

    glu_cat = pd.cut(
        df["avg_glucose_level"],
        bins=[0, 100, 126, 200, 1000],
        labels=["Normal\n(<100)", "Prediabetes\n(100-125)", "High\n(126-199)", "Very High\n(>=200)"],
        right=False,
    )
    glu_rate = df.groupby(glu_cat, observed=False)["stroke"].mean() * 100
    glu_rate.plot(kind="bar", ax=axes[1], color="#8172B2", rot=0)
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
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.histplot(df["bmi"].dropna(), bins=40, kde=True, ax=axes[0], color="#C44E52")
    axes[0].axvline(60, color="black", linestyle="--", label="Upper Cap (60)")
    axes[0].set_title("Distribusi BMI Sebelum Cleaning (Max = 97.6, 201 N/A)", fontweight="bold")
    axes[0].set_xlabel("BMI")
    axes[0].legend()

    bmi_clean = df["bmi"].clip(12.0, 60.0).fillna(df["bmi"].clip(12.0, 60.0).median())
    sns.histplot(bmi_clean, bins=40, kde=True, ax=axes[1], color="#55A868")
    axes[1].set_title("Distribusi BMI Sesudah Clipping [12-60] & Imputasi Median", fontweight="bold")
    axes[1].set_xlabel("BMI")

    p4 = output_dir / "04_bmi_before_after_cleaning.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    return saved


if __name__ == "__main__":
    paths = generate_figures()
    for p in paths:
        print(f"Saved: {p}")
