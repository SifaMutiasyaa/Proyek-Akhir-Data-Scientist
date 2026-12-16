# Proyek Akhir: Menyelesaikan Permasalahan Perusahaan Edutech

## Business Understanding
Jaya Jaya Institut merupakan institusi pendidikan perguruan yang telah berdiri sejak tahun 2000 dan telah mencetak banyak lulusan dengan reputasi baik. Namun, masih terdapat banyak siswa yang tidak menyelesaikan pendidikannya (dropout). Tingginya dropout menjadi masalah besar bagi institusi; oleh karena itu, Jaya Jaya Institut ingin mendeteksi sedini mungkin siswa yang berisiko dropout agar dapat diberi bimbingan khusus.

### Permasalahan Bisnis
1. Berapa proporsi siswa yang mengalami dropout?
2. Faktor-faktor apa yang paling berkaitan dengan tingginya dropout?
3. Bagaimana pihak institusi dapat memonitor performa siswa secara berkala?
4. Bagaimana mengidentifikasi siswa yang berisiko dropout lebih awal?

### Cakupan Proyek
- Data Understanding & Cleaning
- Exploratory Data Analysis
- Data Preparation (train–test split stratified, preprocessing dalam Pipeline)
- Modeling & Evaluation (Logistic Regression, Random Forest, Gradient Boosting)
- Dashboard (Looker Studio / Metabase)
- Prototype Machine Learning (Streamlit) + deployment Streamlit Community Cloud
- Rekomendasi Action Items

### Persiapan

Sumber data: [Students' Performance — Jaya Jaya Institut] (https://github.com/dicodingacademy/dicoding_dataset/tree/main/students_performance)

Setup environment:
**Setup Environment - Anaconda:**
```
conda create --name main-ds python=3.9
conda activate main-ds
pip install -r requirements.txt
```
**Setup Environment - Shell/Terminal:**
``` 
pip install pipenv
pipenv install
pipenv shell
```
**Menjalankan notebook:**
```
jupyter notebook notebook.ipynb
```
**Menjalankan prototype Streamlit (lokal):**
```
streamlit run app.py
```

## Business Dashboard
Dashboard dibuat di Looker Studio dengan judul “JAYA JAYA INSTITUT — STUDENT DROPOUT MONITORING” untuk membantu institusi memahami data dan memonitor performa siswa, khususnya risiko dropout. Dashboard disusun dalam formasi 3–1–3 dengan 5 scorecard KPI dan 7 chart.

Link Dashboard: [https://datastudio.google.com/reporting/cfaed4a8-3511-4b66-a719-ae0e70ce5ab4].

**Komponen dashboard dan insight**
**KPI (5 Scorecard):**
1. Total Siswa: 4.424
2. Jumlah Dropout: 1.421
3. Dropout Rate: 32,12%
4. Rata-rata Usia Saat Enrollment: 23,3 tahun
5. Rata-rata Admission Grade: 127

**Chart faktor dropout (dropout rate per kategori):**
- Distribusi Status Siswa (Donut): Graduate 2.209 (49,93%), Dropout 1.421 (32,12%), Enrolled 794 (17,95%).
- Dropout Rate per Status Biaya Kuliah (%): belum lunas 86,55% (457 dari 528) vs lunas 24,74% (964 dari 3.896).
- Dropout Rate per Status Debitur (%): debitur 62,03% (312 dari 503) vs bukan debitur 28,28% (1.109 dari 3.921).
- Dropout Rate per Kelompok Usia Saat Enrollment (%): usia rata-rata 23,27 tahun (median 20, - min 17, max 70); kelompok usia lebih tua cenderung lebih tinggi.
- Dropout Rate per Status Beasiswa (%): bukan penerima 38,71% (1.287 dari 3.325) vs penerima 12,19% (134 dari 1.099).
- Dropout Rate per Gender (%): kategori 1 45,05% (701 dari 1.556) vs kategori 0 25,10% (720 dari 2.868).
- Dropout Rate per Kelompok Grade Semester 1 (%): kelompok grade rendah memiliki dropout rate lebih tinggi.

**Filter interaktif: Kategori untuk menelusuri faktor per segmen.**

## Menjalankan Sistem Machine Learning

Prototype sistem machine learning dibuat menggunakan **Streamlit** dan di-deploy ke **Streamlit Community Cloud**.

**Link Prototype:** [isi link Streamlit Community Cloud]

**Model terpilih:** **GradientBoosting** dalam satu `Pipeline` (preprocessing + SMOTE + classifier), dipilih karena F1 validasi silang tertinggi dibandingkan Logistic Regression dan Random Forest.

**Lokasi berkas model:** `model/dropout_pipeline.joblib`

**Hasil evaluasi pada data uji asli (885 siswa, proporsi kelas asli):**

| Metrik (kelas Dropout) | Nilai |
|---|---|
| Recall | 0,8063 |
| Precision | 0,8297 |
| F1 | 0,8179 |
| ROC-AUC | 0,9307 |
| PR-AUC | 0,8999 |

**Ringkasan classification report:**
- **Tidak Dropout (0):** precision 0,91; recall 0,92; F1 0,92 (support 601).
- **Dropout (1):** precision 0,83; recall 0,81; F1 0,82 (support 284).
- **Accuracy:** 0,88.
- **Confusion matrix:** `[[554, 47], [55, 229]]` — False Negative 55, False Positive 47.

**Arti bagi institusi:** model menangkap sekitar **8 dari 10** siswa yang benar-benar dropout (recall 0,8063; 229 dari 284), dengan precision 0,8297. Kesalahan yang terjadi: 55 siswa dropout tidak terdeteksi (False Negative) dan 47 siswa ditandai berisiko tetapi tidak dropout (False Positive). Skor probabilitas digunakan untuk **memprioritaskan pemberian bimbingan khusus**, bukan keputusan otomatis.

**Cara menjalankan prototype (lokal):**
```
pip install -r requirements.txt
streamlit run app.py
```

Cara menjalankan pada cloud: buka link Streamlit Community Cloud di atas, isi faktor utama pada form (status biaya kuliah, status debitur, status beasiswa, usia saat enrollment, rata-rata nilai semester 1, jumlah mata kuliah lulus semester 2), atur threshold, lalu klik Prediksi Sekarang.

## Conclusion
Berdasarkan hasil analisis data, dashboard, dan pemodelan Machine Learning, dapat disimpulkan:
1. Proporsi dropout: dari 4.424 siswa, sebanyak 1.421 siswa (32,12%) berstatus Dropout, 2.209 (49,93%) Graduate, dan 794 (17,95%) Enrolled.
2. Faktor yang paling berkaitan dengan dropout:
- Tuition_fees_up_to_date: belum lunas 86,55% (457 dari 528) vs lunas 24,74% (964 dari 3.896).
- Debtor: debitur 62,03% (312 dari 503) vs bukan debitur 28,28% (1.109 dari 3.921).
- Scholarship_holder: bukan penerima 38,71% (1.287 dari 3.325) vs penerima 12,19% (134 dari 1.099).
- Gender: kategori 1 45,05% (701 dari 1.556) vs kategori 0 25,10% (720 dari 2.868).
- Displaced: tidak displaced 37,64% (752 dari 1.998) vs displaced 27,58% (669 dari 2.426).
- Usia saat enrollment: rata-rata 23,27 tahun (median 20, min 17, max 70); kelompok Dropout cenderung berusia lebih tinggi. P
- Performa akademik: siswa Dropout cenderung memiliki jumlah mata kuliah lulus dan grade semester 1 & 2 lebih rendah.
3. Monitoring berkala: dashboard menyajikan KPI dan dropout rate per kategori sehingga institusi dapat memantau performa siswa secara berkala.
4. Identifikasi siswa berisiko: model Machine Learning (Pipeline + SMOTE) dievaluasi pada data uji asli; skor probabilitas dropout digunakan untuk memprioritaskan pemberian bimbingan khusus, bukan keputusan otomatis.

### Rekomendasi Action Items
- Penanganan tunggakan biaya kuliah (Tuition_fees_up_to_date): dropout rate 86,55% pada siswa yang belum lunas; buat skema cicilan/keringanan dan peringatan dini.
- Dukungan bagi siswa berstatus debitur (Debtor): dropout rate 62,03%; sediakan konseling keuangan dan bantuan.
- Perluasan beasiswa (Scholarship_holder): penerima beasiswa memiliki dropout rate jauh lebih rendah (12,19% vs 38,71%); pertimbangkan perluasan penerima.
- Bimbingan khusus siswa dengan performa akademik rendah: pantau jumlah mata kuliah lulus dan grade semester 1 & 2 sejak dini.
- Perhatian pada siswa usia lebih tua saat enrollment dan siswa yang tidak displaced/tidak didukung.
- Monitoring berkala via dashboard dan pemanfaatan prototype Streamlit untuk skrining awal siswa berisiko.
