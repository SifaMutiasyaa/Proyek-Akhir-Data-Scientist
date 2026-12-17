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
)

MODEL_PATH = "model/dropout_pipeline.joblib"
DATA_PATH = "data/students_cleaned.csv"
THRESHOLD = 0.5

# Label ramah pengguna untuk fitur kategorikal
GENDER_OPTIONS = {"Perempuan": 0, "Laki-laki": 1}
TUITION_OPTIONS = {"Belum Lunas": 0, "Lunas": 1}
DEBTOR_OPTIONS = {"Bukan Debitur": 0, "Debitur": 1}
SCHOLARSHIP_OPTIONS = {"Bukan Penerima": 0, "Penerima Beasiswa": 1}
DISPLACED_OPTIONS = {"Tidak Displaced": 0, "Displaced": 1}

# Course: contoh label yang umum; lengkapi sesuai data
COURSE_OPTIONS = {
    "Biofuel Production Technologies (171)": 171,
    "Veterinary Nursing (9254)": 9254,
    "Informatics Engineering (9070)": 9070,
    "Management (9773)": 9773,
    "Social Service (8014)": 8014,
}

MARITAL_OPTIONS = {
    "Single": 1, "Married": 2, "Widower": 3,
    "Divorced": 4, "Facto Union": 5, "Legally Separated": 6,
}

APPLICATION_MODE_OPTIONS = {
    "General contingent (1)": 1,
    "2nd phase (17)": 17,
    "Over 23 (39)": 39,
    "Other": 0,
}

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

# Pastikan fitur form sama dengan fitur model
if hasattr(model, "feature_names_in_"):
    MODEL_FEATURES = list(model.feature_names_in_)
elif hasattr(model, "named_steps") and "prep" in model.named_steps:
    MODEL_FEATURES = list(model.named_steps["prep"].feature_names_in_)
else:
    MODEL_FEATURES = [
        "Age_at_enrollment", "Admission_grade", "Gender", "Displaced",
        "Debtor", "Tuition_fees_up_to_date", "Scholarship_holder",
        "Course", "Application_mode", "Marital_status",
        "Curricular_units_1st_sem_approved", "Curricular_units_1st_sem_grade",
        "Curricular_units_2nd_sem_approved", "Curricular_units_2nd_sem_grade",
    ]

st.title("🎓 Jaya Jaya Institut — Student Dropout Predictor")
st.caption("Prototype untuk mendeteksi siswa berisiko dropout berdasarkan faktor utama.")

left, right = st.columns([1.1, 1], gap="large")

with left:
    st.markdown("### 📊 Ringkasan Data Siswa")
    total = len(df)
    dropout = int((df["Status"] == "Dropout").sum()) if "Status" in df.columns else int(df["is_dropout"].sum())
    rate = dropout / total * 100 if total else 0

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Siswa", f"{total:,}")
    c2.metric("Jumlah Dropout", f"{dropout:,}")
    c3.metric("Dropout Rate", f"{rate:.2f}%")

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
        fig_status.update_layout(height=320, margin=dict(t=50, b=10, l=10, r=10))
        st.plotly_chart(fig_status, use_container_width=True)

    st.markdown("### 📈 Faktor yang Berkaitan dengan Dropout")

    def rate_by(col, mapping=None):
        d = df.copy()
        d["_drop"] = (d["Status"] == "Dropout").astype(int) if "Status" in d.columns else d["is_dropout"]
        if mapping:
            d["_cat"] = d[col].map(mapping)
        else:
            d["_cat"] = d[col]
        g = d.groupby("_cat")["_drop"].agg(["sum", "count"]).reset_index()
        g["DropoutRate"] = (g["sum"] / g["count"] * 100).round(2)
        return g.sort_values("DropoutRate", ascending=False)

    factors = [
        ("Status Biaya Kuliah", "Tuition_fees_up_to_date", TUITION_OPTIONS),
        ("Status Debitur", "Debtor", DEBTOR_OPTIONS),
        ("Status Beasiswa", "Scholarship_holder", SCHOLARSHIP_OPTIONS),
        ("Gender", "Gender", GENDER_OPTIONS),
    ]

    fig_factor = go.Figure()
    for i, (label, col, mapping) in enumerate(factors):
        if col not in df.columns:
            continue
        g = rate_by(col, mapping)
        fig_factor.add_trace(
            go.Bar(
                x=g["_cat"], y=g["DropoutRate"], name=label,
                text=g["DropoutRate"].astype(str) + "%",
                textposition="outside",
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
    st.markdown("### 🔍 Prediksi Risiko Dropout")
    st.caption("Isi faktor utama berikut, lalu klik Prediksi.")

    with st.form("prediction_form"):
        c1, c2 = st.columns(2)

        with c1:
            tuition_label = st.selectbox("Status Biaya Kuliah", list(TUITION_OPTIONS.keys()))
            debtor_label = st.selectbox("Status Debitur", list(DEBTOR_OPTIONS.keys()))
            scholarship_label = st.selectbox("Status Beasiswa", list(SCHOLARSHIP_OPTIONS.keys()))
            gender_label = st.selectbox("Jenis Kelamin", list(GENDER_OPTIONS.keys()))
            displaced_label = st.selectbox("Status Displaced", list(DISPLACED_OPTIONS.keys()))
            course_label = st.selectbox("Program Studi", list(COURSE_OPTIONS.keys()))

        with c2:
            age_input = st.number_input(
                "Usia Saat Enrollment",
                min_value=int(df["Age_at_enrollment"].min()) if "Age_at_enrollment" in df.columns else 17,
                max_value=int(df["Age_at_enrollment"].max()) if "Age_at_enrollment" in df.columns else 70,
                value=int(df["Age_at_enrollment"].median()) if "Age_at_enrollment" in df.columns else 20,
            )
            admission_input = st.number_input(
                "Admission Grade",
                min_value=0.0, max_value=200.0, value=float(df["Admission_grade"].median()) if "Admission_grade" in df.columns else 127.0,
                step=0.1,
            )
            grade1_input = st.number_input(
                "Rata-rata Nilai Semester 1",
                min_value=0.0, max_value=20.0, value=float(df["Curricular_units_1st_sem_grade"].median()) if "Curricular_units_1st_sem_grade" in df.columns else 12.0,
                step=0.5,
            )
            approved1_input = st.number_input(
                "Jumlah Mata Kuliah Lulus Semester 1",
                min_value=0, max_value=20, value=int(df["Curricular_units_1st_sem_approved"].median()) if "Curricular_units_1st_sem_approved" in df.columns else 5,
            )
            grade2_input = st.number_input(
                "Rata-rata Nilai Semester 2",
                min_value=0.0, max_value=20.0, value=float(df["Curricular_units_2nd_sem_grade"].median()) if "Curricular_units_2nd_sem_grade" in df.columns else 12.0,
                step=0.5,
            )
            approved2_input = st.number_input(
                "Jumlah Mata Kuliah Lulus Semester 2",
                min_value=0, max_value=20, value=int(df["Curricular_units_2nd_sem_approved"].median()) if "Curricular_units_2nd_sem_approved" in df.columns else 5,
            )
            marital_label = st.selectbox("Status Pernikahan", list(MARITAL_OPTIONS.keys()))
            app_mode_label = st.selectbox("Mode Pendaftaran", list(APPLICATION_MODE_OPTIONS.keys()))

        submitted = st.form_submit_button("🔮 Prediksi Sekarang", use_container_width=True)

    if submitted:
        input_data = {
            "Age_at_enrollment": age_input,
            "Admission_grade": admission_input,
            "Gender": GENDER_OPTIONS[gender_label],
            "Displaced": DISPLACED_OPTIONS[displaced_label],
            "Debtor": DEBTOR_OPTIONS[debtor_label],
            "Tuition_fees_up_to_date": TUITION_OPTIONS[tuition_label],
            "Scholarship_holder": SCHOLARSHIP_OPTIONS[scholarship_label],
            "Course": COURSE_OPTIONS[course_label],
            "Application_mode": APPLICATION_MODE_OPTIONS[app_mode_label],
            "Marital_status": MARITAL_OPTIONS[marital_label],
            "Curricular_units_1st_sem_approved": approved1_input,
            "Curricular_units_1st_sem_grade": grade1_input,
            "Curricular_units_2nd_sem_approved": approved2_input,
            "Curricular_units_2nd_sem_grade": grade2_input,
        }

        # Pastikan nama & urutan kolom sama dengan saat training
        input_df = pd.DataFrame([input_data]).reindex(columns=MODEL_FEATURES, fill_value=0)

        try:
            proba = model.predict_proba(input_df)[0][1]
            pred = 1 if proba >= THRESHOLD else 0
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
                        {"range": [0, THRESHOLD * 100], "color": "#eafaf1"},
                        {"range": [THRESHOLD * 100, 100], "color": "#fdecea"},
                    ],
                    "threshold": {"line": {"color": "black", "width": 3}, "thickness": 0.75, "value": THRESHOLD * 100},
                },
                number={"suffix": "%"},
            ))
            gauge.update_layout(height=240, margin=dict(t=40, b=10, l=10, r=10))
            st.plotly_chart(gauge, use_container_width=True)
        except Exception as e:
            st.error(f"Terjadi error saat prediksi: {e}")
