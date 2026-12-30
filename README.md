# Prediksi Hasil Panen Berdasarkan Kondisi Iklim Tahunan — Kelompok 2 (`klompok2`)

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
  - **RMSE:** `36.522,4 hg/ha` (`3,65 ton/ha`) | **R²:** `0,8516`.
  - **Indonesia (`n = 174`):** MAE `2,953 ton/ha`, R² `0,689`.

---

## Struktur Repositori
```text
-Prediksi-Hasil-Panen-Berdasarkan-Kondisi-Iklim-Tahunan_klompok2/
├── README.md                                 # Deskripsi, cara menjalankan, peta diagram↔notebook, uji keterbacaan
├── requirements.txt                          # Versi pustaka Python untuk reproduksibilitas
├── data/
│   ├── README.md                             # Sumber dataset, lisensi, dan cara unduh
│   └── download_data.py                      # Skrip otomatis unduh yield_df.csv dari Kaggle
├── notebooks/
│   └── proyek_ml.ipynb                       # Notebook utama (lolos Restart & Run All < 1 menit di CPU)
├── models/
│   └── README.md                             # Lokasi artefak model_final.joblib & model_metadata.json
├── app/
│   └── README.md                             # Lokasi aplikasi demo inferensi (Minggu 3)
├── results/
│   └── experiments.csv                       # Tabel eksperimen E01–E04
└── docs/
    ├── Laporan_Proyek_ML_Kelompok2.docx      # Laporan gabungan Minggu 1 & Minggu 2
    ├── poster_a3_klompok2.png                # Visual Poster A3 portrait (dengan Plot Residu & QR klompok2)
    └── diagram_alur_solusi.png               # Diagram alur solusi 7 tahap untuk pembaca awam
```

---

## Cara Menjalankan Notebook
1. Pastikan Python ≥ 3.10 terpasang, lalu pasang dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Unduh dataset `yield_df.csv` ke folder `data/` menggunakan skrip berikut (atau unduh manual dari Kaggle sesuai petunjuk di `data/README.md`):
   ```bash
   python data/download_data.py
   ```
3. Buka dan jalankan `notebooks/proyek_ml.ipynb` dengan **Restart & Run All**. Notebook akan mengekspor otomatis:
   - `results/experiments.csv`
   - `models/model_final.joblib` (0,02 MB)
   - `models/model_metadata.json`
   - `requirements.txt`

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
| 7. Gunakan Model untuk Prediksi Baru | Sel 19–20: Ekspor Artefak Reproduksibilitas `[b5]` | `joblib.dump(final_model)`, `experiments.csv`, `requirements.txt` | `models/model_final.joblib` (0,02 MB), rentang ±2,29 t/ha |

---

## Lampiran 2 — Catatan Uji Keterbacaan Diagram Alur (Minimal 2 Orang Non-TI) `[c2]`

> *Lengkapi tabel berikut setelah melakukan uji keterbacaan poster & diagram alur pada minimal 2 responden non-TI.*

| Responden | Latar Belakang (Non-TI) | Umpan Balik Utama | Perubahan yang Dilakukan |
|---|---|---|---|
| Responden 1 | *(isi bidang non-TI)* | *(isi komentar keterbacaan)* | *(isi revisi pada diagram/poster)* |
| Responden 2 | *(isi bidang non-TI)* | *(isi komentar keterbacaan)* | *(isi revisi pada diagram/poster)* |
