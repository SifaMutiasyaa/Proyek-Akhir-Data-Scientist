import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go


st.set_page_config(
    page_title="Jaya Jaya Institut — Student Dropout Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MODEL_PATH = "model/dropout_pipeline.joblib"
DATA_PATH = "data/students_cleaned.csv"
THRESHOLD_DEFAULT = 0.5

st.markdown(
    """
    <style>
    .main { background-color: #f8fafc; }
    .block-container { padding-top: 1.2rem; padding-bottom: 1.2rem; }
    .hero {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
        color: white;
        padding: 18px 24px;
        border-radius: 14px;
        margin-bottom: 16px;
    }
    .hero h1 { font-size: 26px; margin: 0; font-weight: 800; }
    .hero p { margin: 4px 0 0; color: #dbeafe; font-size: 14px; }
    .kpi-card {
        background: white;
        border-radius: 12px;
        padding: 14px 16px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        border-left: 6px solid #3b82f6;
        height: 100%;
    }
    .kpi-card h3 { margin: 0; font-size: 13px; color: #64748b; font-weight: 600; }
    .kpi-card p { margin: 6px 0 0; font-size: 24px; font-weight: 800; color: #0f172a; }
    .section-title {
        font-size: 18px; font-weight: 700; color: #1e3a8a;
        margin: 10px 0 8px 0; border-left: 5px solid #3b82f6; padding-left: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

try:
    model = load_model()
    df = load_data()
except FileNotFoundError as e:
    st.error(f"File tidak ditemukan: {e}")
    st.stop()

DROP_COLS = [
    "Status", "is_dropout",
    "AgeBucket", "Grade1Bucket",
    "TuitionLabel", "DebtorLabel", "ScholarshipLabel", "GenderLabel",
]
FEATURES = [c for c in df.columns if c not in DROP_COLS]


DEFAULTS = {}
for c in FEATURES:
    if df[c].dtype == "object":
        DEFAULTS[c] = df[c].mode().iloc[0]
    else:
        DEFAULTS[c] = float(df[c].median())

st.markdown(
    """
    <div class="hero">
        <h1>🎓 Jaya Jaya Institut — Student Dropout Predictor</h1>
        <p>Prototype Machine Learning untuk deteksi dini siswa berisiko dropout.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


left, right = st.columns([1.15, 1], gap="large")

with left:
    st.markdown('<div class="section-title">📊 Ringkasan Data Siswa</div>', unsafe_allow_html=True)

    total = len(df)
    dropout = int((df["Status"] == "Dropout").sum()) if "Status" in df.columns else int(df["is_dropout"].sum())
    rate = dropout / total * 100 if total else 0

    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(f'<div class="kpi-card"><h3>Total Siswa</h3><p>{total:,}</p></div>', unsafe_allow_html=True)
    with k2:
        st.markdown(f'<div class="kpi-card" style="border-left-color:#e74c3c"><h3>Jumlah Dropout</h3><p>{dropout:,}</p></div>', unsafe_allow_html=True)
    with k3:
        st.markdown(f'<div class="kpi-card" style="border-left-color:#f39c12"><h3>Dropout Rate</h3><p>{rate:.2f}%</p></div>', unsafe_allow_html=True)

    # Donut distribusi status
    if "Status" in df.columns:
        status_counts = df["Status"].value_counts().reset_index()
        status_counts.columns = ["Status", "Jumlah"]
        fig_status = px.pie(
            status_counts, names="Status", values="Jumlah", hole=0.55,
            color="Status",
            color_discrete_map={"Graduate": "#2ecc71", "Dropout": "#e74c3c", "Enrolled": "#f39c12"},
            title="Distribusi Status Siswa",
        )
        fig_status.update_traces(textinfo="label+percent", textposition="inside")
        fig_status.update_layout(height=320, margin=dict(t=50, b=10, l=10, r=10), showlegend=True)
        st.plotly_chart(fig_status, use_container_width=True)

    st.markdown('<div class="section-title">📈 Faktor yang Berkaitan dengan Dropout</div>', unsafe_allow_html=True)

    def rate_by(series_dropout, series_cat):
        d = pd.DataFrame({"cat": series_cat, "drop": series_dropout})
        g = d.groupby("cat")["drop"].agg(["sum", "count"]).reset_index()
        g["DropoutRate"] = (g["sum"] / g["count"] * 100).round(2)
        return g.sort_values("DropoutRate", ascending=False)

    if "Status" in df.columns:
        is_drop = (df["Status"] == "Dropout").astype(int)
    else:
        is_drop = df["is_dropout"]

    faktor_map = {
        "Status Biaya Kuliah": df["Tuition_fees_up_to_date"].map({1: "Lunas", 0: "Belum Lunas"}) if "Tuition_fees_up_to_date" in df.columns else None,
        "Status Debitur": df["Debtor"].map({1: "Debitur", 0: "Bukan Debitur"}) if "Debtor" in df.columns else None,
        "Status Beasiswa": df["Scholarship_holder"].map({1: "Penerima Beasiswa", 0: "Bukan Penerima"}) if "Scholarship_holder" in df.columns else None,
        "Gender": df["Gender"].map({1: "Laki-laki", 0: "Perempuan"}) if "Gender" in df.columns else None,
    }

    fig_factor = go.Figure()
    colors = ["#3b82f6", "#e74c3c", "#f39c12", "#8e44ad"]
    for i, (label, ser) in enumerate(faktor_map.items()):
        if ser is None:
            continue
        g = rate_by(is_drop, ser)
        fig_factor.add_trace(
            go.Bar(
                x=g["cat"], y=g["DropoutRate"], name=label,
                text=g["DropoutRate"].astype(str) + "%",
                textposition="outside",
                marker_color=colors[i % len(colors)],
            )
        )
    fig_factor.update_layout(
        barmode="group",
        title="Dropout Rate berdasarkan Faktor Utama",
        yaxis_title="Dropout Rate (%)",
        height=380,
        margin=dict(t=50, b=50, l=30, r=10),
        legend_title="Faktor",
    )
    st.plotly_chart(fig_factor, use_container_width=True)

with right:
    st.markdown('<div class="section-title">🔍 Prediksi Risiko Dropout</div>', unsafe_allow_html=True)
    st.caption("Isi faktor utama berikut, lalu klik Prediksi.")

    with st.form("prediction_form"):
        c1, c2 = st.columns(2)

        with c1:
            tuition_label = st.selectbox(
                "Status Biaya Kuliah",
                ["Lunas", "Belum Lunas"],
                help="Apakah biaya kuliah siswa sudah lunas hingga saat ini.",
            )
            debtor_label = st.selectbox(
                "Status Debitur",
                ["Bukan Debitur", "Debitur"],
                help="Apakah siswa memiliki tunggakan/status sebagai debitur.",
            )
            scholarship_label = st.selectbox(
                "Status Beasiswa",
                ["Bukan Penerima", "Penerima Beasiswa"],
                help="Apakah siswa merupakan penerima beasiswa.",
            )

        with c2:
            age_input = st.number_input(
                "Usia Saat Enrollment",
                min_value=int(df["Age_at_enrollment"].min()) if "Age_at_enrollment" in df.columns else 17,
                max_value=int(df["Age_at_enrollment"].max()) if "Age_at_enrollment" in df.columns else 70,
                value=int(df["Age_at_enrollment"].median()) if "Age_at_enrollment" in df.columns else 20,
            )
            grade1_input = st.number_input(
                "Rata-rata Nilai Semester 1",
                min_value=0.0,
                max_value=20.0,
                value=float(df["Curricular_units_1st_sem_grade"].median()) if "Curricular_units_1st_sem_grade" in df.columns else 12.0,
                step=0.5,
                help="Rata-rata grade semester 1 (skala 0–20).",
            )
            approved2_input = st.number_input(
                "Jumlah Mata Kuliah Lulus Semester 2",
                min_value=0,
                max_value=int(df["Curricular_units_2nd_sem_approved"].max()) if "Curricular_units_2nd_sem_approved" in df.columns else 20,
                value=int(df["Curricular_units_2nd_sem_approved"].median()) if "Curricular_units_2nd_sem_approved" in df.columns else 5,
            )

        threshold = st.slider("Ambang Keputusan (threshold)", 0.10, 0.90, THRESHOLD_DEFAULT, 0.05)
        submitted = st.form_submit_button("🔮 Prediksi Sekarang", use_container_width=True)

    if submitted:
        # Bangun input lengkap: default dulu, lalu timpa faktor yang dipilih
        input_data = dict(DEFAULTS)

        if "Tuition_fees_up_to_date" in input_data:
            input_data["Tuition_fees_up_to_date"] = 1 if tuition_label == "Lunas" else 0
        if "Debtor" in input_data:
            input_data["Debtor"] = 1 if debtor_label == "Debitur" else 0
        if "Scholarship_holder" in input_data:
            input_data["Scholarship_holder"] = 1 if scholarship_label == "Penerima Beasiswa" else 0
        if "Age_at_enrollment" in input_data:
            input_data["Age_at_enrollment"] = age_input
        if "Curricular_units_1st_sem_grade" in input_data:
            input_data["Curricular_units_1st_sem_grade"] = grade1_input
        if "Curricular_units_2nd_sem_approved" in input_data:
            input_data["Curricular_units_2nd_sem_approved"] = approved2_input

        df_input = pd.DataFrame([input_data]).reindex(columns=FEATURES, fill_value=0)

        try:
            proba = model.predict_proba(df_input)[0][1]
            pred = 1 if proba >= threshold else 0

            if pred == 1:
                st.error(f"⚠️ **BERISIKO DROPOUT** — Probabilitas: **{proba*100:.2f}%**")
            else:
                st.success(f"✅ **CENDERUNG BERTAHAN** — Probabilitas dropout: **{proba*100:.2f}%**")

            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=proba * 100,
                title={"text": "Probabilitas Dropout (%)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#e74c3c" if pred == 1 else "#2ecc71"},
                    "steps": [
                        {"range": [0, threshold * 100], "color": "#eafaf1"},
                        {"range": [threshold * 100, 100], "color": "#fdecea"},
                    ],
                    "threshold": {
                        "line": {"color": "black", "width": 3},
                        "thickness": 0.75,
                        "value": threshold * 100,
                    },
                },
                number={"suffix": "%"},
            ))
            gauge.update_layout(height=240, margin=dict(t=40, b=10, l=10, r=10))
            st.plotly_chart(gauge, use_container_width=True)
        except Exception as e:
            st.error(f"Terjadi error saat prediksi: {e}")

st.markdown("---")
st.caption("© 2026 Jaya Jaya Institut — Proyek Akhir Data Science")