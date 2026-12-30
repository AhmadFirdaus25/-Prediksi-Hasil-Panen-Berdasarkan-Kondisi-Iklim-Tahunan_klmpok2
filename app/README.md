# Aplikasi Demo Prediksi Hasil Panen (`app/`) — Minggu 3 `[e1]`

Aplikasi web interaktif berbasis **Streamlit** yang memuat model tersimpan (`models/model_final.joblib`) dan metadata versi pustaka (`models/model_metadata.json`) secara langsung tanpa melatih ulang saat demo.

## Cara Menjalankan
Dari folder akar repositori:
```powershell
streamlit run app/app.py
```

## Pengujian Otomatis 3 Skenario Wajib
```powershell
python app/test_demo_scenarios.py
```

## 3 Skenario Demo yang Disiapkan (Tersedia Tombol Preset di Aplikasi)
1. **Kasus Tipikal:** `Indonesia`, `Rice, paddy`, tahun `2012`, curah hujan `2.702 mm`, pestisida `1.597 ton`, suhu `26,5 °C` → menampilkan estimasi `ton/ha`, satuan asli `hg/ha`, rentang prediksi konservatif `±MAE`, dan waktu inferensi (`ms`).
2. **Kasus Tepi (*Edge Case*):** `Belgium`, `Potatoes`, tahun `2025` (di luar rentang latih 1990–2013), curah hujan `3.600 mm`, pestisida `350.000 ton`, suhu `33,5 °C` → menampilkan prediksi beserta peringatan kasus tepi & potensi *data drift*.
3. **Input Tidak Valid:** Tahun `1800`, curah hujan `-450 mm`, pestisida `-120 ton`, suhu `95 °C` (atau input kosong/teks) → ditolak dengan daftar pesan kesalahan yang jelas per kolom.

## Panduan Video Demo Cadangan (`≤ 2 menit`)
Rekam layar aplikasi `streamlit run app/app.py` dengan alur berikut (durasi ~90 detik) lalu simpan ke `docs/video_demo_cadangan.mp4`:
1. `0:00–0:20` — Tunjukkan sidebar (model tersimpan `model_final.joblib` & versi pustaka, tanpa latih ulang).
2. `0:20–0:45` — Klik **Skenario 1 (Tipikal)** → klik *Hitung Prediksi* → jelaskan hasil `ton/ha` & rentang `±MAE`.
3. `0:45–1:15` — Klik **Skenario 2 (Tepi)** → klik *Hitung Prediksi* → tunjukkan peringatan *edge case*.
4. `1:15–1:45` — Klik **Skenario 3 (Tidak Valid)** → klik *Hitung Prediksi* → tunjukkan penolakan input dengan pesan galat jelas.
