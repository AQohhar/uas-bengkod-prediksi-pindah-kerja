# Prediksi Keinginan Pindah Kerja Peserta Pelatihan

Proyek UAS mata kuliah **Bengkel Koding Data Science** (Universitas Dian Nuswantoro) untuk memprediksi apakah peserta pelatihan berpotensi ingin pindah kerja (`ingin_pindah_kerja = 1`) atau tidak (`0`), lengkap dengan deployment aplikasi web menggunakan **Streamlit**.

## Ringkasan Dataset & Pembersihan Data

Dataset awal (`UAS_DS_BENGKOD.csv`) terdiri dari **25.000 baris** dan **27 kolom**. Beberapa masalah kualitas data yang ditemukan saat EDA dan ditangani pada tahap preprocessing:
- **Duplikasi tanpa ID:** Setelah kolom `id_peserta` dihapus, ditemukan **5.842 baris duplikat identik**, sehingga data unik sebenarnya adalah **19.158 baris** (dibagi 80:20 menjadi 15.326 data latih dan 3.832 data uji).
- **Ketidakseimbangan kelas (~75% : 25%):** Ditangani menggunakan **SMOTE** di dalam `imblearn` `Pipeline` khusus pada data latih (`11.504 : 3.822` → `11.504 : 11.504`), sementara data uji dibiarkan sesuai distribusi asli (`2.877 : 955`).
- **Data leakage:** Kolom `sudah_ajukan_resign` dihapus pada skenario preprocessing dan tuning karena merupakan indikator pasca-keputusan (~71% target `1` pada yang sudah resign vs ~4.7% pada yang belum).
- **Perbaikan format & outlier:** Mengganti `'Oct-49'` → `'10-49'` pada `ukuran_perusahaan`, merapikan placeholder (`'?'`, `'-'`, `'tidak diisi'`) dan spasi/huruf besar-kecil, mengubah `lama_pengalaman_thn` dan `jeda_pindah_kerja_thn` ke numerik, memperbaiki `indeks_pembangunan_kota > 1` (dibagi 10), mengubah nilai sentinel `skor_tes_awal > 100` menjadi `NaN`, serta menangani `jam_pelatihan` negatif dan membatasi outlier berdasarkan IQR `X_train` (`[0.00, 190.50]`).

## Hasil Perbandingan 9 Model

| Skenario | Kategori | Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---:|---:|---:|---:|
| 1. Direct Modeling | Konvensional | Logistic Regression | 0.7956 | 0.6691 | 0.3647 | 0.4721 |
| 1. Direct Modeling | Ensemble Bagging | Random Forest | 0.9414 | 0.9020 | 0.8595 | 0.8803 |
| 1. Direct Modeling | Ensemble Voting | Voting Classifier | 0.8674 | 0.8307 | 0.5914 | 0.6909 |
| 2. Preprocessing + SMOTE | Konvensional | Logistic Regression | 0.7941 | 0.5636 | 0.7707 | 0.6510 |
| 2. Preprocessing + SMOTE | Ensemble Bagging | Random Forest | 0.8439 | 0.7098 | 0.6325 | 0.6689 |
| 2. Preprocessing + SMOTE | Ensemble Voting | Voting Classifier | 0.7897 | 0.5636 | 0.6911 | 0.6209 |
| 3. Hyperparameter Tuning | Konvensional | Logistic Regression | 0.8278 | 0.6471 | 0.6796 | 0.6629 |
| **3. Hyperparameter Tuning** | **Ensemble Bagging** | **Random Forest** | **0.8455** | **0.6966** | **0.6733** | **0.6848** |
| 3. Hyperparameter Tuning | Ensemble Voting | Voting Classifier | 0.8340 | 0.6581 | 0.6953 | 0.6762 |

### Model Terbaik (Bebas Duplikat & Bebas Data Leakage)
- **Model:** `RandomForestClassifier` (Hyperparameter Tuning, `StratifiedKFold` 5-fold, `scoring='f1'`)
- **Best Parameters:** `smote__sampling_strategy=1.0`, `n_estimators=300`, `max_depth=18`, `min_samples_split=10`, `min_samples_leaf=4`, `max_features='log2'`
- **Evaluasi Data Uji:** `Accuracy = 0.8455` | `Precision = 0.6966` | `Recall = 0.6733` | `F1-Score = 0.6848` (CV F1 `0.6857`) | `ROC-AUC = 0.8783`
- **5 Fitur Paling Berpengaruh (*Permutation Importance*):** `akses_lamaran_linkedin` (0.1590), `skor_kepuasan_kerja` (0.1010), `indeks_pembangunan_kota` (0.0843), `persentase_kenaikan_gaji` (0.0306), `ukuran_perusahaan` (0.0231).

> **Catatan:** Skor tinggi pada *Direct Modeling* disebabkan oleh 5.842 baris duplikat yang belum dihapus dan kolom `sudah_ajukan_resign` (*data leakage*), sehingga model yang di-deploy dipilih dari skenario bersih.

## Fitur Aplikasi Streamlit (`app.py`)
- **Prediksi Peserta:** Form input 21 fitur yang menampilkan kelas prediksi, probabilitas pindah vs bertahan, serta tingkat risiko.
- **Perbandingan 9 Model:** Ringkasan metrik model terbaik, tabel perbandingan 9 model, dan grafik interaktif per metrik.
- **Feature Importance & Info:** Grafik *Permutation Importance* serta daftar kolom yang dihapus saat preprocessing.

## Struktur File

```text
├── UAS_Bengkod.ipynb        # Notebook utama (EDA, 9 model, tuning, feature importance, export model)
├── app.py                   # Aplikasi web Streamlit
├── best_model.joblib        # Pipeline preprocessing + model terbaik (8.06 MB)
├── model_metadata.joblib    # Metadata fitur, batas IQR, hasil 9 model, dan feature importance
├── requirements.txt         # Daftar dependensi Python
└── README.md                # Dokumentasi proyek
```

## Menjalankan Aplikasi di Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```
