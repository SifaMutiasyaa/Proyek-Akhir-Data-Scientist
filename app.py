import json

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

MODEL_PATH = "model/dropout_pipeline.joblib"
META_PATH = "model/model_meta.json"

st.set_page_config(page_title="Student Dropout Early Warning", page_icon="🎓", layout="centered")


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    with open(META_PATH) as f:
        meta = json.load(f)
    return model, meta


model, meta = load_artifacts()
FEATURES = meta["model_features"]
THRESHOLD = meta["threshold"]
HIGH_THRESHOLD = meta["risk_high_threshold"]
RANGES = meta["numeric_ranges"]

# Pengecekan: fitur di form harus sama persis dengan fitur yang dilatih di notebook
if list(model.feature_names_in_) != FEATURES:
    st.error("Fitur pada model tidak sama dengan fitur pada form. Latih ulang model di notebook.")
    st.stop()

st.title("🎓 Student Dropout Early Warning")
st.caption("Jaya Jaya Institut · prototype deteksi dini siswa berisiko dropout")
st.info(
    "**Kapan dipakai:** di **akhir semester 1**, setelah hasil semester 1 keluar. "
    "Skor adalah alat bantu untuk memprioritaskan bimbingan, bukan keputusan otomatis."
)


def pick(label, options: dict, help_text=None, key=None):
    """Selectbox dengan label mudah dibaca; mengembalikan kode angka aslinya."""
    names = list(options.keys())
    chosen = st.selectbox(label, names, help=help_text, key=key)
    return options[chosen]


course_opts = {name: int(code) for code, name in meta["nominal_labels"]["Course"].items()}
mode_opts = {name: int(code) for code, name in meta["nominal_labels"]["Application_mode"].items()}
marital_opts = {name: int(code) for code, name in meta["nominal_labels"]["Marital_status"].items()}


def rng(name):
    return RANGES[name]["min"], RANGES[name]["max"], RANGES[name]["median"]


with st.form("student_form"):
    st.subheader("Data pendaftaran dan demografi")
    course = pick("Program studi (Course)", dict(sorted(course_opts.items())), key="course")
    app_mode = pick("Jalur pendaftaran (Application mode)", dict(sorted(mode_opts.items())),
                    key="mode", help_text="Contoh: 'Over 23 years old' untuk pendaftar usia dewasa.")
    marital = pick("Status pernikahan", marital_opts, key="marital")
    c1, c2 = st.columns(2)
    with c1:
        gender = pick("Jenis kelamin", {"Perempuan": 0, "Laki-laki": 1}, key="gender")
        displaced = pick("Displaced", {"Tidak": 0, "Ya": 1}, key="displaced")
    with c2:
        lo, hi, med = rng("Age_at_enrollment")
        age = st.number_input("Usia saat mendaftar (tahun)", min_value=int(lo), max_value=int(hi), value=int(med))
        lo, hi, med = rng("Admission_grade")
        admission = st.number_input("Nilai masuk (Admission grade, 0-200)", min_value=0.0, max_value=200.0,
                                    value=float(round(med, 1)), step=0.1)

    st.subheader("Kondisi finansial")
    f1, f2, f3 = st.columns(3)
    with f1:
        tuition = pick("Biaya kuliah", {"Lunas / lancar": 1, "Belum lunas": 0}, key="tuition")
    with f2:
        debtor = pick("Status debitur", {"Bukan debitur": 0, "Debitur": 1}, key="debtor")
    with f3:
        scholarship = pick("Beasiswa", {"Bukan penerima": 0, "Penerima beasiswa": 1}, key="scholar")

    st.subheader("Hasil semester 1")
    s1, s2, s3 = st.columns(3)
    with s1:
        _, hi, _ = rng("Curricular_units_1st_sem_enrolled")
        enrolled1 = st.number_input("Mata kuliah diambil", min_value=0, max_value=int(hi), value=6)
    with s2:
        _, hi, _ = rng("Curricular_units_1st_sem_approved")
        approved1 = st.number_input("Mata kuliah lulus", min_value=0, max_value=int(hi), value=5)
    with s3:
        grade1 = st.number_input("Nilai rata-rata (0-20)", min_value=0.0, max_value=20.0, value=12.0, step=0.1,
                                 help="Isi 0 jika tidak ada mata kuliah yang lulus.")

    submitted = st.form_submit_button("Prediksi risiko dropout", width="stretch")

if submitted:
    # validasi agar kombinasi input masuk akal
    problems = []
    if approved1 > enrolled1:
        problems.append("Jumlah mata kuliah **lulus** tidak boleh melebihi jumlah mata kuliah **diambil**.")
    if approved1 == 0 and grade1 > 0:
        problems.append("Jika tidak ada mata kuliah yang lulus, nilai rata-rata harus 0.")
    if approved1 > 0 and grade1 == 0:
        problems.append("Jika ada mata kuliah yang lulus, nilai rata-rata tidak boleh 0.")
    if problems:
        for p in problems:
            st.error(p)
        st.stop()

    values = {
        "Course": course, "Application_mode": app_mode, "Marital_status": marital,
        "Debtor": debtor, "Tuition_fees_up_to_date": tuition, "Scholarship_holder": scholarship,
        "Gender": gender, "Displaced": displaced, "Age_at_enrollment": age, "Admission_grade": admission,
        "Curricular_units_1st_sem_enrolled": enrolled1, "Curricular_units_1st_sem_approved": approved1,
        "Curricular_units_1st_sem_grade": grade1,
    }
    # nama dan urutan kolom sama dengan data latih; preprocessing sudah ada di dalam pipeline
    input_df = pd.DataFrame([values])[list(model.feature_names_in_)]
    proba = float(model.predict_proba(input_df)[0, 1])

    if proba >= HIGH_THRESHOLD:
        level, box = "TINGGI", st.error
    elif proba >= THRESHOLD:
        level, box = "SEDANG", st.warning
    else:
        level, box = "RENDAH", st.success
    box(f"Risiko dropout **{level}** — probabilitas **{proba * 100:.1f}%**")

    gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=proba * 100, number={"suffix": "%"},
        title={"text": "Probabilitas dropout"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#1e3a8a"},
               "steps": [{"range": [0, THRESHOLD * 100], "color": "#d1fae5"},
                         {"range": [THRESHOLD * 100, HIGH_THRESHOLD * 100], "color": "#fef3c7"},
                         {"range": [HIGH_THRESHOLD * 100, 100], "color": "#fee2e2"}]}))
    gauge.update_layout(height=260, margin=dict(t=50, b=10, l=20, r=20))
    st.plotly_chart(gauge, width="stretch")
    st.caption(
        f"Rendah < {THRESHOLD:.2f} ≤ Sedang < {HIGH_THRESHOLD:.2f} ≤ Tinggi. "
        f"Ambang {THRESHOLD:.2f} dipilih agar recall dropout tinggi (lebih baik menandai siswa yang akhirnya lulus "
        "daripada melewatkan siswa yang akan dropout)."
    )

st.divider()
m = meta["metrics_test"]
st.caption(
    f"Model: {meta['model_name']} (pipeline). Data uji: recall {m['recall']:.2f}, precision {m['precision']:.2f}, "
    f"PR-AUC {m['pr_auc']:.2f}. Model dilatih pada siswa Dropout dan Graduate saja dan perlu dievaluasi ulang secara berkala."
)
