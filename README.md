# Prediksi Keinginan Pindah Kerja Peserta Pelatihan

Aplikasi web berbasis **Machine Learning** dan **Streamlit** untuk memprediksi potensi keinginan pindah kerja peserta pelatihan data science, dibangun sebagai Capstone Project mata kuliah **Bengkel Koding Data Science — Universitas Dian Nuswantoro**.

## Ringkasan Proyek

Perusahaan penyelenggara pelatihan membutuhkan sistem prediksi dini untuk mengidentifikasi peserta yang berpotensi mencari pekerjaan baru (`ingin_pindah_kerja = 1`) dibandingkan yang bertahan (`0`). Proyek ini membandingkan **3 kategori model** pada **3 skenario eksperimen** (total **9 model**), menangani ketidakseimbangan kelas dan masalah kualitas data, serta mencegah *data leakage* sebelum model terbaik di-deploy ke **Streamlit Cloud**.

## Hasil Evaluasi Model

| Skenario | Kategori | Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---:|---:|---:|---:|
| Direct Modeling | Konvensional | Logistic Regression | 0.7956 | 0.6691 | 0.3647 | 0.4721 |
| Direct Modeling | Ensemble Bagging | Random Forest | 0.9414 | 0.9020 | 0.8595 | 0.8803 |
| Direct Modeling | Ensemble Voting | Voting Classifier | 0.8674 | 0.8307 | 0.5914 | 0.6909 |
| Preprocessing | Konvensional | Logistic Regression | 0.7948 | 0.5656 | 0.7813 | 0.6562 |
| Preprocessing | Ensemble Bagging | Random Forest | 0.8986 | 0.8723 | 0.6975 | 0.7752 |
| Preprocessing | Ensemble Voting | Voting Classifier | 0.8748 | 0.7593 | 0.7326 | 0.7457 |
| Hyperparameter Tuning | Konvensional | Logistic Regression | 0.7924 | 0.5620 | 0.7781 | 0.6526 |
| **Hyperparameter Tuning** | **Ensemble Bagging** | **Random Forest** | **0.8940** | **0.8196** | **0.7398** | **0.7777** |
| Hyperparameter Tuning | Ensemble Voting | Voting Classifier | 0.8428 | 0.6731 | 0.7247 | 0.6979 |

### Model Terbaik (Bebas *Data Leakage*)
- **Model:** `RandomForestClassifier` (*Ensemble Bagging* — Hyperparameter Tuning)
- **Parameter Optimal:** `n_estimators=400`, `max_depth=20`, `min_samples_split=2`, `min_samples_leaf=2`, `max_features='log2'`, `class_weight='balanced_subsample'`
- **Performa Data Uji:** `Accuracy = 0.8940` | `Precision = 0.8196` | `Recall = 0.7398` | `F1-Score = 0.7777` | `ROC-AUC = 0.9334`

> **Catatan Metodologi:** Skenario *Direct Modeling* menghasilkan skor tinggi secara semu akibat fitur `sudah_ajukan_resign` (*target leakage*). Pada skenario *Preprocessing* dan *Hyperparameter Tuning*, fitur tersebut dihapus bersama fitur tidak relevan lainnya agar model dapat digunakan secara realistis untuk prediksi dini.

## Fitur Aplikasi Web (`app.py`)
- **Prediksi Peserta:** Formulir input interaktif untuk 21 fitur, menampilkan kelas prediksi, probabilitas, tingkat risiko (*Rendah / Sedang / Tinggi*), dan rekomendasi HR.
- **Evaluasi 9 Model:** Ringkasan metrik model terbaik, tabel perbandingan 9 model, dan visualisasi interaktif per metrik.
- **Feature Importance & Info:** Grafik *Permutation Importance* serta dokumentasi penghapusan fitur anti-*leakage*.

## Struktur Repository

```text
├── UAS_Bengkod.ipynb        # Notebook EDA, pemodelan 9 model, tuning, & evaluasi
├── app.py                   # Aplikasi web Streamlit
├── best_model.joblib        # Pipeline model terbaik + preprocessing
├── model_metadata.joblib    # Metadata fitur, batas clipping, metrik, & feature importance
├── requirements.txt         # Daftar dependensi Python
└── README.md                # Dokumentasi proyek
```

## Menjalankan Secara Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Teknologi yang Digunakan
- **Bahasa:** Python 3
- **Analisis & Pemodelan:** `pandas`, `numpy`, `scikit-learn`, `joblib`
- **Visualisasi:** `matplotlib`, `seaborn`
- **Deployment:** Streamlit Cloud
