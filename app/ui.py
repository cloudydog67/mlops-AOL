"""Aplikasi web (Streamlit): skrining pasien + Dashboard Monitoring Data Drift + riwayat model.

Kegunaan
    "User Application" (langkah 21) sekaligus dashboard monitoring (langkah 22-23).
    Tab 1 memanggil FastAPI untuk skrining satu pasien. Tab 2 menampilkan hasil deteksi
    drift. Tab 3 menampilkan versi model (registry) dan hasil quality gate.

Input yang dibutuhkan
    - API berjalan (env API_URL, default http://localhost:8000)
    - reports/drift/*  (dibuat src.monitor), reports/registry.json, reports/gate_result.json,
      reports/metrics.json, monitoring/prediction_log.jsonl (dibuat API)
      Folder dapat diubah lewat env REPORTS_DIR dan MONITORING_DIR.

Output yang dihasilkan
    Halaman web di http://localhost:8501 (tidak menghasilkan file).

Cara pakai
    streamlit run app/ui.py
    (atau `docker compose up` - lihat docker-compose.yml)

Signifikansi / manfaat ke depan
    Membuat sistem MLOps terlihat & dapat dipakai non-teknis (tenaga kesehatan, dosen penguji)
    dan menjadi bahan utama slide Deployment (#9) serta Monitoring (#10).
    DISCLAIMER: alat bantu skrining, bukan pengganti diagnosis dokter.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import altair as alt
import httpx
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

API_URL = os.getenv("API_URL", "http://localhost:8000")
REPORTS = Path(os.getenv("REPORTS_DIR", "reports"))
MONITORING = Path(os.getenv("MONITORING_DIR", "monitoring"))

st.set_page_config(page_title="Stroke Risk Screening - MLOps", page_icon="🩺", layout="wide")
st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1150px;}
      .banner {padding: .9rem 1.1rem; border-radius: 10px; font-weight: 600; margin-bottom: 1rem;}
      .ok {background:#e7f6ec; color:#14532d; border:1px solid #86d3a3;}
      .bad {background:#fdeaea; color:#7f1d1d; border:1px solid #f1a5a5;}
      .warn {background:#fff6e0; color:#6b4a00; border:1px solid #f2d27a;}
    </style>
    """,
    unsafe_allow_html=True,
)


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


st.title("🩺 Stroke Early-Risk Screening")
st.caption("Alat bantu skrining (decision support) berbasis MLOps - BUKAN pengganti diagnosis dokter.")
tab_screen, tab_drift, tab_model = st.tabs(["Skrining Pasien", "Dashboard Monitoring (Data Drift)", "Model & Versi"])

# ------------------------------------------------------------------ Tab 1
with tab_screen:
    with st.form("patient"):
        c1, c2, c3 = st.columns(3)
        gender = c1.selectbox("Jenis kelamin", ["Female", "Male"])
        age = c1.number_input("Usia (tahun)", 1, 120, 60)
        married = c1.selectbox("Pernah menikah", ["Yes", "No"])
        work = c2.selectbox("Pekerjaan", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
        residence = c2.selectbox("Tempat tinggal", ["Urban", "Rural"])
        smoking = c2.selectbox("Status merokok", ["never smoked", "formerly smoked", "smokes", "Unknown"])
        glucose = c3.number_input("Rata-rata glukosa darah (mg/dL)", 40.0, 400.0, 105.0)
        has_bmi = c3.checkbox("BMI diketahui", value=True)
        bmi = c3.number_input("BMI", 10.0, 100.0, 27.0, disabled=not has_bmi)
        hyp = c3.checkbox("Hipertensi")
        hd = c3.checkbox("Penyakit jantung")
        submitted = st.form_submit_button("Hitung risiko", type="primary")

    if submitted:
        payload = {
            "gender": gender, "age": age, "hypertension": int(hyp), "heart_disease": int(hd),
            "ever_married": married, "work_type": work, "Residence_type": residence,
            "avg_glucose_level": glucose, "bmi": bmi if has_bmi else None, "smoking_status": smoking,
        }
        try:
            r = httpx.post(f"{API_URL}/predict", json=payload, timeout=10)
            r.raise_for_status()
            res = r.json()
            cls = "bad" if res["risk_flag"] else "ok"
            st.markdown(f'<div class="banner {cls}">{res["risk_label"]}</div>', unsafe_allow_html=True)
            m1, m2, m3 = st.columns(3)
            m1.metric("Skor risiko", f'{res["risk_probability"]:.1%}')
            m2.metric("Ambang keputusan", f'{res["threshold"]:.1%}')
            m3.metric("Versi model", res["model_version"])
            st.progress(min(res["risk_probability"], 1.0))
            st.caption(f'Latensi inferensi: {res["latency_ms"]} ms. Ambang keputusan dipilih dengan optimasi F2 '
                       "(recall lebih diutamakan daripada precision) agar kasus stroke tidak terlewat; sebagian peringatan dapat berupa alarm palsu.")
        except httpx.HTTPError as exc:
            st.error(f"API tidak dapat dihubungi di {API_URL}: {exc}")

# ------------------------------------------------------------------ Tab 2
with tab_drift:
    summary = read_json(REPORTS / "drift" / "drift_summary.json")
    if not summary:
        st.info("Belum ada hasil monitoring. Jalankan: `python -m src.batch_inference --input <file.csv> --monitor`")
    else:
        status = summary["status"]
        cls = {"STABIL": "ok", "DRIFT_TERDETEKSI": "bad"}.get(status, "warn")
        text = {
            "STABIL": "STABIL - distribusi data baru masih mirip data training",
            "DRIFT_TERDETEKSI": "DRIFT TERDETEKSI - retraining disarankan",
            "DATA_TIDAK_CUKUP": "Data baru terlalu sedikit untuk memutuskan",
        }[status]
        st.markdown(f'<div class="banner {cls}">{text}</div>', unsafe_allow_html=True)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Baris data baru", f'{summary["n_current"]:,}')
        k2.metric("Fitur drift", f'{summary["n_features_drifted"]} / {summary["n_features_checked"]}')
        k3.metric("Drift share", f'{summary["drift_share"]:.0%}', help=f'Ambang retrain: {summary["share_threshold"]:.0%}')
        k4.metric("Retrain disarankan", "YA" if summary["retrain_recommended"] else "Tidak")
        if summary.get("critical_features_drifted"):
            st.warning("Fitur kritis bergeser signifikan: " + ", ".join(summary["critical_features_drifted"])
                       + " (prediktor terkuat risiko stroke) - cukup untuk memicu retraining.")
        st.caption(f'Diperiksa: {summary["checked_at_utc"]} · sumber: {summary.get("current_source", "-")}')

        feats = pd.read_csv(REPORTS / "drift" / "drift_features.csv")
        feats["status"] = feats["drift"].map({True: "Drift", False: "Stabil"})
        bars = alt.Chart(feats).mark_bar().encode(
            x=alt.X("psi:Q", title="PSI (makin besar = makin bergeser)"),
            y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220, labelOverlap=False)),
            color=alt.Color("status:N", scale=alt.Scale(domain=["Drift", "Stabil"], range=["#d64545", "#3b9d6b"]), legend=alt.Legend(title=None)),
            tooltip=["feature", "kind", "test", alt.Tooltip("p_value:Q", format=".2e"), alt.Tooltip("psi:Q", format=".3f")],
        )
        rule = alt.Chart(pd.DataFrame({"x": [0.1]})).mark_rule(strokeDash=[5, 4], color="#555").encode(x="x:Q")
        st.altair_chart((bars + rule).properties(height=max(260, 28 * len(feats)), title="PSI per fitur (garis putus = ambang 0,1)"), use_container_width=True)

        show = feats[["feature", "kind", "test", "p_value", "psi", "psi_level", "ref_mean", "cur_mean", "status"]]
        st.dataframe(
            show.round({"psi": 3, "ref_mean": 2, "cur_mean": 2}), use_container_width=True, hide_index=True,
            column_config={"p_value": st.column_config.NumberColumn("p_value", format="%.2e")},
        )

        hist_path = REPORTS / "drift" / "history.csv"
        if hist_path.exists():
            hist = pd.read_csv(hist_path)
            if len(hist) > 1:
                hist["pemeriksaan"] = range(1, len(hist) + 1)
                line = alt.Chart(hist).mark_line(point=True, color="#2563eb").encode(
                    x=alt.X("pemeriksaan:O", title="Pemeriksaan ke-"), y=alt.Y("drift_share:Q", title="Drift share", axis=alt.Axis(format="%")),
                    tooltip=["checked_at_utc", "n_current", alt.Tooltip("drift_share:Q", format=".0%"), "status"])
                thr = alt.Chart(pd.DataFrame({"y": [summary["share_threshold"]]})).mark_rule(strokeDash=[5, 4], color="#d64545").encode(y="y:Q")
                st.altair_chart((line + thr).properties(height=240, title="Tren drift share (garis merah = ambang retrain)"), use_container_width=True)

        live = MONITORING / "prediction_log.jsonl"
        if live.exists():
            n = sum(1 for _ in live.open(encoding="utf-8"))
            st.caption(f"Log prediksi real-time API: {n:,} permintaan tercatat di {live} (bahan pemeriksaan drift berikutnya).")

        html_path = REPORTS / "drift" / "drift_report.html"
        if html_path.exists():
            with st.expander("Laporan lengkap Evidently AI"):
                components.html(html_path.read_text(encoding="utf-8"), height=900, scrolling=True)

# ------------------------------------------------------------------ Tab 3
with tab_model:
    reg = read_json(REPORTS / "registry.json")
    gate = read_json(REPORTS / "gate_result.json")
    metrics = read_json(REPORTS / "metrics.json")
    if reg and reg.get("champion"):
        ch = reg["champion"]
        st.subheader(f'Champion saat ini: v{ch["version"]} ({ch["model"]})')
        c1, c2, c3 = st.columns(3)
        c1.metric("Recall (test)", f'{ch["metrics"].get("test_recall", float("nan")):.1%}')
        c2.metric("ROC-AUC (test)", f'{ch["metrics"].get("test_roc_auc", float("nan")):.3f}')
        c3.metric("PR-AUC (test)", f'{ch["metrics"].get("test_pr_auc", float("nan")):.3f}')
        rows = [{"versi": f'v{v["version"]}', "alias": v["alias"], "model": v["model"], "terdaftar": v["registered_at_utc"],
                 "data (md5)": v["dataset_md5"][:8], "git": v["git_sha"], "cv_pr_auc": round(v["metrics"].get("cv_pr_auc", 0), 3)}
                for v in reversed(reg["versions"])]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("Belum ada model terdaftar. Jalankan `python -m src.register_model --promote`.")
    if gate:
        st.subheader(f'Quality gate terakhir: {gate["status"]}')
        st.dataframe(pd.DataFrame(gate["checks"]), use_container_width=True, hide_index=True)
    elif metrics:
        st.json(metrics)
