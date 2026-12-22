"""
Aplikasi Streamlit — Prediksi Keinginan Pindah Kerja Peserta Pelatihan
UAS Bengkel Koding Data Science (Ganjil 2026/2027)
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(
    page_title="Prediksi Pindah Kerja — UAS Bengkod DS",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = "best_model.joblib"
META_PATH = "model_metadata.joblib"


@st.cache_resource
def load_artifacts():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(META_PATH):
        return None, None
    model = joblib.load(MODEL_PATH)
    metadata = joblib.load(META_PATH)
    return model, metadata


def get_risk_level(prob: float):
    if prob >= 0.65:
        return "Tinggi", "#C44E52", "Prioritas tinggi untuk program retensi & evaluasi kompensasi/kepuasan kerja."
    if prob >= 0.35:
        return "Sedang", "#DD8452", "Perlu pemantauan berkala, diskusi karier (1-on-1), dan penguatan engagement."
    return "Rendah", "#2A9D8F", "Risiko pindah kerja rendah; pertahankan kepuasan kerja dan peluang pengembangan."


# Load artifacts
model, meta = load_artifacts()

# Header
st.title("🎯 Prediksi Keinginan Pindah Kerja Peserta Pelatihan")
st.caption(
    "Capstone Project UAS Bengkel Koding Data Science — "
    "Universitas Dian Nuswantoro (2026/2027)"
)

if model is None or meta is None:
    st.error(
        "File artefak model (`best_model.joblib` dan `model_metadata.joblib`) belum ditemukan "
        "di direktori yang sama dengan `app.py`."
    )
    st.info(
        "Langkah cepat:\n"
        "1. Jalankan seluruh cell di notebook `UAS_Bengkod.ipynb` pada Google Colab.\n"
        "2. Download file `best_model.joblib` dan `model_metadata.joblib` dari cell terakhir.\n"
        "3. Simpan kedua file tersebut di folder proyek (sejajar dengan `app.py`), lalu jalankan ulang aplikasi."
    )
    st.stop()

# Sidebar
with st.sidebar:
    st.header("Navigasi")
    page = st.radio(
        "Pilih Halaman:",
        ["🔮 Prediksi Peserta", "📊 Evaluasi 9 Model", "🧠 Feature Importance & Info"],
    )
    st.divider()
    st.subheader("Ringkasan Model Aktif")
    st.markdown(f"**Model:** {meta['model_name']}")
    st.markdown(f"**Kategori:** {meta['category']}")
    st.markdown(f"**Skenario:** {meta['scenario']}")
    m = meta["metrics"]
    st.metric("F1-Score (Test)", f"{m['f1_score']:.4f}")
    st.metric("ROC-AUC (Test)", f"{m['roc_auc']:.4f}")
    st.caption(
        "Catatan: Fitur `sudah_ajukan_resign` tidak digunakan pada model "
        "untuk menghindari *data leakage* (indikator pasca-keputusan)."
    )

# ==============================================================================
# PAGE 1: PREDIKSI PESERTA
# ==============================================================================
if page == "🔮 Prediksi Peserta":
    st.subheader("Formulir Input Data Peserta")
    st.write(
        "Masukkan karakteristik peserta pelatihan di bawah ini untuk memprediksi "
        "apakah peserta **berpotensi ingin pindah kerja** (`1`) atau **tidak** (`0`)."
    )

    defaults = meta["feature_defaults"]
    ranges = meta["feature_ranges"]
    ord_opts = meta["ordinal_options"]
    nom_opts = meta["nominal_options"]
    jam_cap = meta["jam_pelatihan_cap"]

    def opt_index(options, value):
        try:
            return options.index(value)
        except ValueError:
            return 0

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("#### 👤 Profil & Pendidikan")
            jenis_kelamin = st.selectbox(
                "Jenis Kelamin",
                nom_opts["jenis_kelamin"],
                index=opt_index(nom_opts["jenis_kelamin"], defaults["jenis_kelamin"]),
            )
            pendidikan = st.selectbox(
                "Jenjang Pendidikan",
                ord_opts["pendidikan"],
                index=opt_index(ord_opts["pendidikan"], defaults["pendidikan"]),
            )
            jurusan = st.selectbox(
                "Jurusan Pendidikan",
                nom_opts["jurusan"],
                index=opt_index(nom_opts["jurusan"], defaults["jurusan"]),
            )
            status_kuliah = st.selectbox(
                "Status Perkuliahan",
                nom_opts["status_kuliah"],
                index=opt_index(nom_opts["status_kuliah"], defaults["status_kuliah"]),
            )
            sertifikasi_it = st.selectbox(
                "Sertifikasi IT",
                nom_opts["sertifikasi_it"],
                index=opt_index(nom_opts["sertifikasi_it"], defaults["sertifikasi_it"]),
            )
            kegiatan_ekstrakurikuler = st.selectbox(
                "Kegiatan Ekstrakurikuler",
                nom_opts["kegiatan_ekstrakurikuler"],
                index=opt_index(nom_opts["kegiatan_ekstrakurikuler"], defaults["kegiatan_ekstrakurikuler"]),
            )
            sumber_info = st.selectbox(
                "Sumber Info Program",
                nom_opts["sumber_info"],
                index=opt_index(nom_opts["sumber_info"], defaults["sumber_info"]),
            )

        with col2:
            st.markdown("#### 💼 Pengalaman & Perusahaan")
            pengalaman_relevan = st.selectbox(
                "Pengalaman Relevan",
                nom_opts["pengalaman_relevan"],
                index=opt_index(nom_opts["pengalaman_relevan"], defaults["pengalaman_relevan"]),
            )
            lama_pengalaman_thn = st.slider(
                "Lama Pengalaman Kerja (tahun)",
                min_value=0,
                max_value=21,
                value=int(round(defaults["lama_pengalaman_thn"])),
                help="0 = <1 tahun, 21 = >20 tahun",
            )
            jeda_pindah_kerja_thn = st.slider(
                "Jeda Pindah Kerja Sebelumnya (tahun)",
                min_value=0,
                max_value=5,
                value=int(round(defaults["jeda_pindah_kerja_thn"])),
                help="0 = Belum pernah, 5 = >4 tahun",
            )
            tipe_perusahaan = st.selectbox(
                "Tipe Perusahaan Saat Ini",
                nom_opts["tipe_perusahaan"],
                index=opt_index(nom_opts["tipe_perusahaan"], defaults["tipe_perusahaan"]),
            )
            ukuran_perusahaan = st.selectbox(
                "Ukuran Perusahaan (Jumlah Karyawan)",
                ord_opts["ukuran_perusahaan"],
                index=opt_index(ord_opts["ukuran_perusahaan"], defaults["ukuran_perusahaan"]),
            )
            indeks_pembangunan_kota = st.slider(
                "Indeks Pembangunan Kota (0–1)",
                min_value=0.0,
                max_value=1.0,
                value=float(np.clip(defaults["indeks_pembangunan_kota"], 0.0, 1.0)),
                step=0.01,
            )
            jarak_rumah_ke_kantor_km = st.slider(
                "Jarak Rumah ke Kantor (km)",
                min_value=1.0,
                max_value=60.0,
                value=float(defaults["jarak_rumah_ke_kantor_km"]),
                step=1.0,
            )

        with col3:
            st.markdown("#### 📈 Pelatihan, Kompensasi & Perilaku")
            jam_pelatihan = st.number_input(
                "Jam Pelatihan",
                min_value=0.0,
                max_value=350.0,
                value=float(defaults["jam_pelatihan"]),
                step=1.0,
                help=f"Nilai di atas {jam_cap['upper']:.1f} jam akan di-clip otomatis sesuai IQR data latih.",
            )
            skor_tes_awal = st.slider(
                "Skor Tes Awal (0–100)",
                min_value=0.0,
                max_value=100.0,
                value=float(defaults["skor_tes_awal"]),
                step=0.5,
            )
            jumlah_modul_selesai = st.slider(
                "Jumlah Modul Selesai",
                min_value=0,
                max_value=45,
                value=int(round(defaults["jumlah_modul_selesai"])),
            )
            skor_kepuasan_kerja = st.slider(
                "Skor Kepuasan Kerja (30–90)",
                min_value=30.0,
                max_value=90.0,
                value=float(defaults["skor_kepuasan_kerja"]),
                step=0.5,
            )
            persentase_kenaikan_gaji = st.slider(
                "Persentase Kenaikan Gaji (%)",
                min_value=0.0,
                max_value=20.0,
                value=float(defaults["persentase_kenaikan_gaji"]),
                step=0.1,
            )
            estimasi_gaji_bulanan_juta = st.number_input(
                "Estimasi Gaji Bulanan (Juta Rp)",
                min_value=0.0,
                max_value=50.0,
                value=float(defaults["estimasi_gaji_bulanan_juta"]),
                step=0.5,
            )
            akses_lamaran_linkedin = st.selectbox(
                "Frekuensi Akses Lamaran LinkedIn",
                ord_opts["akses_lamaran_linkedin"],
                index=opt_index(ord_opts["akses_lamaran_linkedin"], defaults["akses_lamaran_linkedin"]),
            )

        submitted = st.form_submit_button("🔍 Prediksi Keinginan Pindah Kerja", use_container_width=True)

    if submitted:
        # Terapkan clipping jam_pelatihan identik dengan training
        jam_pelatihan_clipped = float(
            np.clip(jam_pelatihan, jam_cap["lower"], jam_cap["upper"])
        )

        input_dict = {
            "indeks_pembangunan_kota": float(indeks_pembangunan_kota),
            "lama_pengalaman_thn": float(lama_pengalaman_thn),
            "jeda_pindah_kerja_thn": float(jeda_pindah_kerja_thn),
            "jam_pelatihan": jam_pelatihan_clipped,
            "skor_tes_awal": float(skor_tes_awal),
            "jumlah_modul_selesai": float(jumlah_modul_selesai),
            "skor_kepuasan_kerja": float(skor_kepuasan_kerja),
            "persentase_kenaikan_gaji": float(persentase_kenaikan_gaji),
            "jarak_rumah_ke_kantor_km": float(jarak_rumah_ke_kantor_km),
            "estimasi_gaji_bulanan_juta": float(estimasi_gaji_bulanan_juta),
            "pendidikan": pendidikan,
            "ukuran_perusahaan": ukuran_perusahaan,
            "akses_lamaran_linkedin": akses_lamaran_linkedin,
            "jenis_kelamin": jenis_kelamin,
            "pengalaman_relevan": pengalaman_relevan,
            "status_kuliah": status_kuliah,
            "jurusan": jurusan,
            "tipe_perusahaan": tipe_perusahaan,
            "sumber_info": sumber_info,
            "kegiatan_ekstrakurikuler": kegiatan_ekstrakurikuler,
            "sertifikasi_it": sertifikasi_it,
        }

        input_df = pd.DataFrame([input_dict])[meta["feature_order"]]
        pred_class = int(model.predict(input_df)[0])
        pred_proba = model.predict_proba(input_df)[0]
        prob_leave = float(pred_proba[1])
        prob_stay = float(pred_proba[0])
        risk_label, risk_color, advice = get_risk_level(prob_leave)

        st.divider()
        st.subheader("Hasil Prediksi")

        res_col1, res_col2, res_col3 = st.columns([1.4, 1, 1])
        with res_col1:
            if pred_class == 1:
                st.error("### ⚠️ Prediksi: **INGIN PINDAH KERJA (1)**")
            else:
                st.success("### ✅ Prediksi: **TIDAK INGIN PINDAH KERJA (0)**")
            st.markdown(f"**Rekomendasi HR:** {advice}")

        with res_col2:
            st.metric("Probabilitas Ingin Pindah", f"{prob_leave * 100:.2f}%")
            st.progress(prob_leave)

        with res_col3:
            st.metric("Probabilitas Bertahan", f"{prob_stay * 100:.2f}%")
            st.markdown(
                f"Tingkat Risiko: <span style='color:{risk_color}; font-weight:bold; font-size:1.1em;'>{risk_label}</span>",
                unsafe_allow_html=True,
            )

        with st.expander("Lihat Data Input yang Diproses Model"):
            st.dataframe(input_df, use_container_width=True)

# ==============================================================================
# PAGE 2: EVALUASI 9 MODEL
# ==============================================================================
elif page == "📊 Evaluasi 9 Model":
    st.subheader("Performa Model Terbaik & Perbandingan 9 Model")

    m = meta["metrics"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{m['accuracy']:.4f}")
    c2.metric("Precision", f"{m['precision']:.4f}")
    c3.metric("Recall", f"{m['recall']:.4f}")
    c4.metric("F1-Score", f"{m['f1_score']:.4f}")
    c5.metric("ROC-AUC", f"{m['roc_auc']:.4f}")

    st.divider()
    comp_df = pd.DataFrame(meta["comparison_table"])
    st.markdown("#### Tabel Perbandingan 9 Model (3 Kategori × 3 Skenario)")
    st.dataframe(
        comp_df.style.format(
            {"Accuracy": "{:.4f}", "Precision": "{:.4f}", "Recall": "{:.4f}", "F1-Score": "{:.4f}"}
        ).background_gradient(subset=["Accuracy", "Precision", "Recall", "F1-Score"], cmap="YlGn"),
        use_container_width=True,
    )

    st.markdown("#### Visualisasi Perbandingan Metrik")
    selected_metric = st.selectbox(
        "Pilih Metrik:",
        ["F1-Score", "Accuracy", "Precision", "Recall"],
    )

    pivot_df = comp_df.pivot(index="Model", columns="Skenario", values=selected_metric)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    pivot_df.plot(kind="bar", ax=ax, color=["#E76F51", "#2A9D8F", "#264653"], width=0.72)
    ax.set_title(f"Perbandingan {selected_metric} — 3 Kategori Model × 3 Skenario", fontweight="bold")
    ax.set_ylabel(selected_metric)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("")
    plt.xticks(rotation=0)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    ax.legend(title="Skenario", fontsize=8.5)
    plt.tight_layout()
    st.pyplot(fig)

    st.info(
        "**Catatan Analisis Penting:** Skenario *1. Direct Modeling* masih menyertakan "
        "`sudah_ajukan_resign` (potensi *target leakage* tinggi), sehingga metriknya dapat tampak "
        "tinggi secara semu. Model yang di-deploy dipilih dari skenario **bebas *data leakage*** "
        "(*Preprocessing / Hyperparameter Tuning*) berdasarkan **F1-Score** tertinggi."
    )

# ==============================================================================
# PAGE 3: FEATURE IMPORTANCE & INFO
# ==============================================================================
else:
    st.subheader("Interpretasi Model Terbaik — Feature Importance")
    imp_df = pd.DataFrame(meta["feature_importance"])
    top_k = st.slider("Jumlah fitur teratas ditampilkan:", min_value=5, max_value=len(imp_df), value=min(15, len(imp_df)))

    plot_imp = imp_df.head(top_k).sort_values("Importance_Mean", ascending=True)
    fig, ax = plt.subplots(figsize=(9.5, max(4.2, top_k * 0.35)))
    ax.barh(
        plot_imp["Fitur"],
        plot_imp["Importance_Mean"],
        xerr=plot_imp["Importance_Std"],
        color="#2A9D8F",
        alpha=0.9,
    )
    ax.set_title(
        f"Top {top_k} Permutation Importance — {meta['model_name']} ({meta['scenario']})",
        fontweight="bold",
    )
    ax.set_xlabel("Mean Decrease in F1-Score")
    plt.tight_layout()
    st.pyplot(fig)

    st.dataframe(
        imp_df.round(4),
        use_container_width=True,
    )

    st.divider()
    st.markdown("#### Penjelasan Fitur yang Dihapus (Anti-Leakage & Kualitas Data)")
    st.markdown(
        """
| Kolom yang Dihapus | Alasan |
|---|---|
| `id_peserta` | Identitas unik tiap baris, tidak memiliki nilai prediktif. |
| `kode_departemen_asal` | Kardinalitas sangat tinggi (14.944 nilai unik) dengan pemisah campur (`_` / `-`). |
| `kode_kota` | Kardinalitas tinggi (>120 nilai unik setelah normalisasi); informasi kota sudah diwakili oleh `indeks_pembangunan_kota`. |
| `tanggal_daftar` | Proporsi target antar tahun hampir identik (2023: 25.16% vs 2024: 24.93%). |
| `sudah_ajukan_resign` | **Data Leakage kuat** (indikator pasca-keputusan: 71.0% vs 4.7%). |
"""
    )
