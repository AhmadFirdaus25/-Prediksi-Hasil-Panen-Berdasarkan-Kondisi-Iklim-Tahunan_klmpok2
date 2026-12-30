# Prediksi Hasil Panen Berdasarkan Kondisi Iklim Tahunan — Kelompok 2 (`klmpok2`)

Repositori proyek **Pemelajaran Mesin (Semester Ganjil 2026/2027)** — Dosen Pengampu: Mustikasari.

## Anggota Kelompok 2
1. Ahmad Firdaus
2. Dirham Raihan
3. Andi Egi Viandra Dwi Satya
4. Andi Muh Ashar
5. Abdul Azis

---

## Ringkasan Proyek
Proyek ini membangun model regresi (*supervised learning*) untuk memprediksi produktivitas hasil panen pangan skala negara (`hg/ha_yield`, konversi `ton/ha = hg/ha ÷ 10.000`) berdasarkan jenis komoditas (`Item`), negara (`Area`), tahun (`Year`), curah hujan tahunan (`average_rain_fall_mm_per_year`), suhu rata-rata (`avg_temp`), dan penggunaan pestisida (`pesticides_tonnes`).

- **Dataset:** Crop Yield Prediction Dataset (`yield_df.csv`, Kaggle / FAO–World Bank, 1990–2013) — 28.242 baris mentah → **25.932 baris bersih** (100 negara termasuk Indonesia: 816 baris, 10 komoditas).
- **Pembagian Data:** Kronologis 1x di awal (`<= 2008` latih: 20.182 baris / 77,8%; `> 2008` uji: 5.750 baris / 22,2%).
- **Model Final:** `DecisionTreeRegressor` Tuned (`max_depth=8`, `min_samples_leaf=5`, `min_samples_split=40`) dalam `ColumnTransformer + Pipeline` bebas kebocoran data (`RANDOM_STATE=42`).
- **Hasil Data Uji (2009–2013):**
  - **MAE:** `22.938,3 hg/ha` (`2,29 ton/ha`, 95% CI: `2,22–2,37 ton/ha`) — turun **64,74%** dibanding baseline `DummyRegressor` (`6,50 ton/ha`).
  - **RMSE:** `36.522,4 hg/ha` (`3,65 ton/ha`) | **R²:** `0,8516` | **Waktu inferensi:** `12,00 ms` (5.750 baris).
  - **Indonesia (`n = 174`):** MAE `2,953 ton/ha`, R² `0,689`.

---

## Struktur Repositori
```text
-Prediksi-Hasil-Panen-Berdasarkan-Kondisi-Iklim-Tahunan_klmpok2/
├── .gitignore                                # Pengecualian berkas sementara & cache lokal
├── README.md                                 # Deskripsi proyek, cara menjalankan, lokasi video demo, peta notebook & uji keterbacaan
├── requirements.txt                          # Versi pustaka Python untuk reproduksibilitas & aplikasi demo Streamlit
├── data/
│   ├── README.md                             # Sumber dataset, lisensi, dan cara unduh
│   ├── download_data.py                      # Skrip otomatis unduh yield_df.csv dari Kaggle
│   └── yield_df.csv                          # Dataset publik Kaggle (FAO–World Bank)
├── notebooks/
│   └── proyek_ml.ipynb                       # Notebook utama (lolos Restart & Run All dalam ~23 detik di CPU)
├── models/
│   ├── README.md                             # Penjelasan artefak model tersimpan
│   ├── model_final.joblib                    # Pipeline model final tersimpan (0,03 MB)
│   └── model_metadata.json                   # Versi Python & pustaka saat model disimpan
├── app/
│   ├── README.md                             # Panduan menjalankan aplikasi demo Streamlit
│   ├── app.py                                # Aplikasi demo Streamlit (3 skenario wajib: tipikal, tepi, tidak valid)
│   ├── predictor.py                          # Modul inferensi & validasi input
│   └── test_demo_scenarios.py                # Skrip pengujian otomatis 3 skenario demo
├── results/
│   └── experiments.csv                       # Tabel eksperimen E01–E04
└── docs/
    ├── Laporan_Proyek_ML_Kelompok2.pdf       # Laporan proyek Minggu 1 & Minggu 2 (PDF)
    ├── poster_a3_klmpok2.png                 # Poster A3 Portrait (300 dpi, Plot Residu & QR klmpok2)
    ├── diagram_alur_solusi.png               # Diagram alur solusi 7 tahap untuk pembaca awam
    ├── slide_presentasi.pdf                  # Slide presentasi Minggu 3 (12 slide, PDF)
    ├── slide_presentasi.pptx                 # Slide presentasi Minggu 3 (PowerPoint editable)
    ├── pernyataan_kontribusi.pdf             # Lampiran pernyataan kontribusi & integritas akademik
    ├── bank_qa_minggu3.md                    # Bank 10 pertanyaan & jawaban berbasis bukti untuk sesi tanya jawab
    └── video demo dengan narasi.mp4          # Video demo aplikasi cadangan (dengan narasi, 3 skenario uji)
```

---

## Video Demo Aplikasi (Cadangan) `[e1]`
Rekaman video demo aplikasi Streamlit (lengkap dengan narasi) tersedia di folder `docs/`:

- **Lokasi berkas:** [`docs/video demo dengan narasi.mp4`](docs/video%20demo%20dengan%20narasi.mp4)
- **Isi video:**
  1. Memperlihatkan aplikasi memuat langsung model tersimpan (`models/model_final.joblib`, `0,03 MB`) beserta versi pustaka tanpa melatih ulang.
  2. **Skenario 1 (Kasus Tipikal):** Indonesia, `Rice, paddy` (2012) → prediksi `3,26 ton/ha` dengan rentang konservatif `1,74 – 4,78 ton/ha`.
  3. **Skenario 2 (Kasus Tepi / *Edge Case*):** Belgium, `Potatoes` (2025 ekstrem) → prediksi `23,03 ton/ha` disertai 4 peringatan *edge case* & potensi *data drift*.
  4. **Skenario 3 (Input Tidak Valid):** Tahun `1800`, curah hujan `-450 mm`, pestisida `-120 ton`, suhu `95 °C` → ditolak otomatis dengan 4 pesan galat jelas per kolom.

---

## Cara Menjalankan Proyek & Aplikasi Demo
1. Pasang dependensi (Python ≥ 3.10):
   ```powershell
   pip install -r requirements.txt
   ```
2. *(Opsional jika `data/yield_df.csv` belum ada)* Unduh dataset otomatis:
   ```powershell
   python data/download_data.py
   ```
3. Jalankan ulang `notebooks/proyek_ml.ipynb` (**Restart & Run All**) untuk memverifikasi seluruh eksperimen dan mengekspor ulang `models/model_final.joblib`, `models/model_metadata.json`, serta `results/experiments.csv`.
4. Jalankan **aplikasi demo Streamlit** (memuat model tersimpan tanpa melatih ulang):
   ```powershell
   python -m streamlit run app/app.py
   ```
5. Jalankan pengujian otomatis 3 skenario demo:
   ```powershell
   python app/test_demo_scenarios.py
   ```

---

## Lampiran 1 — Peta Konsistensi Diagram Alur ↔ Notebook `[c3]`

Setiap kotak pada diagram alur solusi 7 tahap (`docs/diagram_alur_solusi.png`) terhubung langsung ke bagian sel dan fungsi pada `notebooks/proyek_ml.ipynb`:

| Tahap Diagram | Judul Bagian / Sel Notebook | Fungsi / Variabel Kunci | Angka Kunci yang Cocok |
|---|---|---|---|
| 1. Kumpulkan Data Panen & Iklim | Sel 1 & Sel 2–3: Setup & Profil Dataset `[a2]` | `find_yield_csv()`, `df_raw` | 28.242 baris, 100 negara, 10 komoditas (1990–2013) |
| 2. Bersihkan Data Ganda | Sel 3: Pembersihan Deterministik Pra-Split `[a2]` | `drop('Unnamed: 0')`, `drop_duplicates()` | 2.310 duplikat (8,18%) dihapus → 25.932 baris bersih |
| 3. Pisahkan Data Masa Lalu & Masa Depan | Sel 4–5: Pembagian Data Kronologis `[b1]` | `cutoff_year=2008`, `train_df`, `test_df` | Latih 20.182 (77,8%) \| Uji 5.750 (22,2%) |
| 4. Rapikan Format Data (Pra-pemrosesan) | Sel 9–10: Pipeline & ColumnTransformer `[b1]` | `preprocessor`, `build_pipeline()` | Median+StandardScaler (Num), Modus+OHE (Cat) |
| 5. Latih, Bandingkan & Setel Model | Sel 11–14: CV 5-Fold, Uji Signifikansi & Tuning `[b2, b3]` | `TimeSeriesSplit(5)`, `cross_validate()`, `RandomizedSearchCV` | MAE CV: Dummy 5,58 \| Ridge 2,76 \| DT 2,20 \| DT Tuned 1,84 t/ha |
| 6. Uji Akurasi pada Data Masa Depan | Sel 15–18: Evaluasi Uji, Bootstrap & Galat `[b4, d2]` | `eval_metrics()`, bootstrap 1.000x, `permutation_importance()` | MAE uji 2,29 t/ha (-64,74%), R² 0,852; Indonesia 2,95 t/ha (R² 0,689) |
| 7. Gunakan Model untuk Prediksi Baru | Sel 19–20: Ekspor Artefak Reproduksibilitas `[b5]` | `joblib.dump(final_model)`, `experiments.csv`, `requirements.txt` | `models/model_final.joblib` (0,03 MB), rentang ±2,29 t/ha |

---

## Lampiran 2 — Catatan Uji Keterbacaan Diagram Alur (Minimal 2 Orang Non-TI) `[c2]`

> *Lengkapi tabel berikut setelah melakukan uji keterbacaan poster & diagram alur pada minimal 2 responden non-TI.*

| Responden | Latar Belakang (Non-TI) | Umpan Balik Utama | Perubahan yang Dilakukan |
|---|---|---|---|
| Responden 1 | *(isi bidang non-TI)* | *(isi komentar keterbacaan)* | *(isi revisi pada diagram/poster)* |
| Responden 2 | *(isi bidang non-TI)* | *(isi komentar keterbacaan)* | *(isi revisi pada diagram/poster)* |
