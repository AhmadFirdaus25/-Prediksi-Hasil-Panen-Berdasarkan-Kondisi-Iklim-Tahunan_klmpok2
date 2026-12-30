# Bank Persiapan Tanya Jawab (Sesi Q&A 5 Menit — Butir `e3`)

Setiap anggota wajib mampu menjawab **minimal satu pertanyaan** dengan tepat sambil **merujuk bukti konkret** (angka tabel, grafik, atau nama sel/fungsi kode). Berikut 10 pertanyaan kunci yang dibagi merata untuk 5 anggota Kelompok 2.

---

## 1. Ahmad Firdaus (Slide 1–2: Masalah, Data & Pipeline)

### Q1. Mengapa baris duplikat dihapus *sebelum* pembagian data, sedangkan imputasi dan scaling dimasukkan ke dalam `Pipeline`?
- **Jawaban berbasis bukti:**
  - Penghapusan kolom `Unnamed: 0` dan `2.310` baris duplikat identik (`8,18%`) adalah operasi deterministik yang tidak mempelajari statistik distribusi. Jika dilakukan *setelah* split, baris identik bisa muncul di data latih sekaligus data uji (kebocoran data).
  - Sebaliknya, `SimpleImputer(strategy='median')`, `StandardScaler()`, dan `OneHotEncoder(handle_unknown='ignore')` mempelajari parameter dari data sehingga dibungkus dalam `ColumnTransformer` + `build_pipeline()` (**Sel 10** `notebooks/proyek_ml.ipynb`) agar hanya di-`fit` pada fold latih.

### Q2. Mengapa memakai pembagian data kronologis (`<= 2008` vs `> 2008`) dan `TimeSeriesSplit`, bukan `KFold` acak?
- **Jawaban berbasis bukti:**
  - Dataset mencakup deret waktu tahunan `1990–2013` (**Tabel 1 & 2**). Pembagian acak akan membuat model mempelajari kondisi iklim/tren tahun 2012 untuk menebak tahun 2011 (kebocoran temporal).
  - Dengan `cutoff_year = 2008` (**Sel 5**), data latih `1990–2008` (`20.182` baris / `77,8%`) dipisah 1x dari data uji `2009–2013` (`5.750` baris / `22,2%`), dan validasi silang memakai `TimeSeriesSplit(n_splits=5)` (**Sel 12**).

---

## 2. Dirham Raihan (Slide 3–4: Pembelaan Model Akhir `e2`)

### Q3. Mengapa memilih `DecisionTreeRegressor` daripada `Ridge Regression` atau ensemble berat seperti `RandomForest`?
- **Jawaban berbasis bukti:**
  - Korelasi linear fitur numerik tunggal sangat lemah (`|ρ| ≤ 0,16`; **Tabel 3** & **Gambar 1 panel 3**), sedangkan `Item` menjelaskan `60,0%` variansi (`η² = 60,0%`).
  - Pada validasi silang 5-fold (**Tabel 5**), `DecisionTreeRegressor` (`MAE 2,20 ± 0,17 t/ha`, `R² 0,816`) mengungguli `Ridge Regression` (`MAE 2,76 ± 0,22 t/ha`, `R² 0,750`) secara signifikan (`paired t-test t = -15,7789, p = 0,0001`).
  - Dibanding ensemble berat, `DecisionTreeRegressor Tuned` (`max_depth=8, min_samples_leaf=5, min_samples_split=40`) sudah memangkas MAE uji **64,74%** (`6,50 → 2,29 ton/ha`), sangat ringan (**`0,03 MB`**), inferensi **`12,00 ms`** untuk `5.750` baris, dan aturannya mudah ditafsirkan pembuat kebijakan.

### Q4. Mengapa uji Wilcoxon menghasilkan `p = 0,0625` padahal kalian mengklaim model unggul signifikan?
- **Jawaban berbasis bukti:**
  - Pada **Sel 12**, `W = 0,0000` artinya `DecisionTreeRegressor` menang di **seluruh 5 fold** tanpa satu pun kekalahan.
  - Secara matematis, untuk uji Wilcoxon dua arah dengan ukuran sampel `n = 5`, nilai p minimum yang mungkin dicapai adalah $2 \times (0{,}5)^5 = 0{,}0625$. Karena keterbatasan `n = 5`, kami melaporkannya secara jujur bersama `paired t-test` (`p = 0,0001 < 0,05`).

---

## 3. Andi Egi Viandra Dwi Satya (Slide 5: Demo Aplikasi `e1`)

### Q5. Bagaimana membuktikan aplikasi demo tidak melatih ulang model saat presentasi?
- **Jawaban berbasis bukti:**
  - Di `app/predictor.py` fungsi `load_model_and_metadata()` hanya memanggil `joblib.load("models/model_final.joblib")` dan membaca `models/model_metadata.json` (`Python 3.14.6`, `scikit-learn 1.10.0`, ukuran `0,03 MB`). Tidak ada pemanggilan `.fit()` di seluruh folder `app/`.
  - Waktu inferensi yang tampil di UI hanya **~4–120 ms** (untuk 1 baris), jauh lebih cepat dibanding waktu pelatihan penuh.

### Q6. Apa yang terjadi jika pengguna memasukkan negara baru atau nilai negatif pada aplikasi?
- **Jawaban berbasis bukti:**
  - **Nilai negatif / tak wajar** (Skenario 3, mis. curah hujan `-450 mm`, suhu `95 °C`, tahun `1800`): ditolak sebelum inferensi oleh `validate_inputs()` di `app/predictor.py` dengan daftar pesan galat spesifik per kolom.
  - **Negara baru / tahun > 2013 / iklim ekstrem** (Skenario 2): tetap diproses aman oleh `OneHotEncoder(handle_unknown='ignore')`, namun UI menampilkan **peringatan *edge case*** eksplisit beserta rentang ketidakpastian `±MAE`.

---

## 4. Andi Muh Ashar (Slide 6–7: Makna Evaluasi, Galat & Keterbatasan `f1`)

### Q7. Mengapa MAE data uji (`2,29 ton/ha`) lebih besar dibanding MAE CV terbaik (`1,84 ton/ha`), dan mengapa galat terbesar mencapai `31,30 ton/ha`?
- **Jawaban berbasis bukti:**
  - Memprediksi 5 tahun masa depan (`2009–2013`) lebih menantang karena adanya lonjakan produktivitas historis baru; oleh karena itu metrik data uji (`2,29 ton/ha`, 95% CI `2,22–2,37`) dijadikan acuan utama kinerja aktual (**Tabel 7**).
  - Sepuluh galat terbesar (`24,63–31,30 ton/ha`; **Tabel 8**) seluruhnya terjadi pada kentang dan ubi jalar berproduktivitas ekstrem (`33–50 ton/ha`) di Senegal, Belgium, Switzerland, dan El Salvador, karena pohon berkedalaman 8 bersifat *piecewise constant* (mengambil rata-rata daun) dan tidak dapat mengekstrapolasi nilai ekstrem.

### Q8. Mengapa nilai `R²` pada `Maize` (`-0,009`) dan `Rice, paddy` (`0,013`) sangat rendah padahal `R²` global `0,852`?
- **Jawaban berbasis bukti:**
  - `R²` global tinggi (`0,852`) karena variasi antar-komoditas (umbi vs biji-bijian) sangat besar (`η² Item = 60,0%`).
  - Di dalam satu komoditas biji-bijian yang rentang panennya sempit (padi median `3,3 t/ha`, jagung `2,4 t/ha`), pembatasan `max_depth=8` membuat split pohon lebih banyak terpakai untuk memisahkan komoditas umbi bervariansi besar. Meski demikian, MAE absolut biji-bijian tetap kecil (`Soybeans 0,67`, `Sorghum 1,25`, `Wheat 1,47`, `Rice 1,52 ton/ha`; **Tabel 9**).

---

## 5. Abdul Azis (Slide 8–12: Risiko `f2`, UU PDP & Monitoring `f3`)

### Q9. Apakah proyek ini melanggar UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi (UU PDP)?
- **Jawaban berbasis bukti:**
  - Pada cakupan saat ini **tidak melanggar**, karena dataset berasal dari statistik agregat publik tingkat negara (FAO–World Bank/Kaggle) dan tidak memuat satu pun data pribadi individu (PII).
  - Namun kami memasukkannya sebagai **Risiko R3 (Skor 1×3 = 3)** di Slide 8 karena jika sistem ke depan diperluas ke data petani/lahan individu (NIK, koordinat kebun pribadi, hasil panen per petani), maka wajib memenuhi UU No. 27 Tahun 2022 melalui persetujuan eksplisit (*consent*), anonimisasi, dan agregasi minimal tingkat kabupaten/provinsi.

### Q10. Kapan model ini harus dilatih ulang (*retraining*) setelah diterapkan?
- **Jawaban berbasis bukti:**
  - Sesuai **Slide 10**, kami menetapkan dua ambang pemicu objektif:
    1. **Pergeseran fitur input:** `Population Stability Index (PSI) > 0,25` pada variabel iklim (curah hujan, suhu, pestisida) dibandingkan distribusi data latih baseline.
    2. **Penurunan akurasi aktual:** MAE pasca-panen naik lebih dari **+15%** di atas batas atas 95% CI uji (`> 2,65 ton/ha`) selama **2 musim berturut-turut**, atau proporsi permintaan *edge case* melebihi `15%/bulan`.
