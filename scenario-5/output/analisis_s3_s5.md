# Eksperimen S3 dan S5

Jalankan dari direktori utama proyek. Gunakan Python 3.12 dengan pustaka di
`requirements.txt`. Jalankan kedua skenario secara bergantian agar pengukuran
waktu tidak saling mengganggu.

```bash
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=-1
export TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=2
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4
python scenario-3/main.py
python scenario-5/main.py
```

Kedua skrip mendefinisikan CNN dan evaluasi masing-masing mengikuti S1.
Pra-pemrosesan dasar memakai `shared_pipeline.py`.
Jika `scenario-1/output/best_hyperparams.json` belum tersedia, skrip memakai
konfigurasi percobaan pertama S1. Periksa `parameter_source` dan `parameters`
di kedua berkas `metadata.json` sebelum membandingkan hasil. Saat hasil tuning tersedia, jalankan
`python scenario-3/main.py --report-only` lalu
`python scenario-5/main.py --report-only` untuk memverifikasi enam parameter. Latih ulang jika
parameter berbeda. Eksekusi ulang menimpa hasil sebelumnya.

## Cara membaca hasil

- Pipeline bersama menyisihkan 20% data untuk pengujian. Imputasi numerik
  dan MinMaxScaler memakai 80% data latih sebelum pemisahan validasi.
- Kedua skenario menyisihkan 20% dari bagian latih untuk validasi.
  S5 mempelajari PCA dari bagian latih yang tersisa dengan ambang varians 95%.
  S3 memakai semua fitur hasil normalisasi.
- SMOTE hanya menyeimbangkan bagian latih setelah pemisahan validasi.
  Metrik latih dihitung pada sampel asli tanpa data sintetis atau validasi.
  Presisi, recall, dan F1 mengukur kelas padat dengan ambang probabilitas 0,5.
- Waktu training mengukur pemanggilan `model.fit` termasuk validasi.
  Waktu testing mengukur prediksi data uji. Keduanya mengecualikan preprocessing.
- Masing-masing folder `output/` berisi model, scaler, metadata, prediksi,
  metrik, dan grafik. S5 juga menyimpan PCA. Tabel perbandingan tersimpan di
  `scenario-5/output/s3_vs_s5_comparison.csv`. Git menyertakan folder output.

## Perbandingan dengan baseline

Hasil tuning terbaik S1 adalah percobaan pertama, sehingga parameter S3 dan S5
sudah cocok. Grafik metrik, kurva ROC, dan tabel `s1_vs_s3_vs_s5_comparison.csv`
tersedia di `scenario-5/output/`. Laporan dapat dibuat ulang dengan
`python scenario-3/main.py --report-only` lalu
`python scenario-5/main.py --report-only` tanpa mengubah bobot model.

| Skenario | Akurasi uji | Presisi padat | Recall padat | F1 padat | AUC |
|---|---:|---:|---:|---:|---:|
| S1 | 94,52% | 88,11% | 88,73% | 88,42% | 0,9854 |
| S3 | 94,03% | 83,76% | 92,65% | 87,98% | 0,9846 |
| S5 | 92,97% | 80,84% | 91,94% | 86,03% | 0,9793 |

Dari 2.271 jam padat, S3 mengenali 2.104 dan S1 mengenali 2.015. S3 juga
menghasilkan 408 alarm palsu dibanding 272 pada S1. S5 mempertahankan 95,86%
varians dalam 15 komponen dan mengenali 2.088 jam padat.

### Batas perbandingan

- Semua skrip memakai pembagian uji 20% berstrata dengan seed 42. Pembagian
  acak per baris memungkinkan jam yang sama muncul di bagian latih dan uji.
  Hasil ini mengukur klasifikasi historis, bukan peramalan masa depan.
- S1 dan S2 menyisihkan 20% terakhir data latih lewat Keras saat pelatihan
  akhir. S3–S6 memisahkan validasi berstrata sebelum penyeimbangan.
  S2 mempelajari PCA sebelum pemisahan validasi, S5 dan S6 setelahnya.
  Perbedaan ini membatasi kesimpulan tentang pengaruh SMOTE atau PCA saja.
- Metrik latih S1, S2, S4, S6 mencakup data validasi. Gunakan metrik uji
  untuk perbandingan utama. Seluruh skenario menggunakan data uji yang sama
  untuk memilih model sehingga skor pemenang bukan estimasi independen baru.
- S1/S2, S3/S5, dan S4/S6 dijalankan pada tiga lingkungan berbeda. Ukur
  ulang di perangkat yang sama sebelum menyimpulkan metode tercepat.

## Simulasi Streamlit

Dari direktori utama, jalankan `.venv/bin/streamlit run app/main.py`.
Model S1 dipilih berdasarkan akurasi uji tertinggi. Aplikasi memuat
`cnn_s1_baseline.keras` dan `scaler.pkl` dari `scenario-1/output/`.
Tanggal mengikuti periode dataset. Pilih kondisi cuaca, hari libur, dan jam
setempat untuk membandingkan skor padat sepanjang hari dengan cuaca tetap.
Tab evaluasi membaca enam CSV metrik dan menyediakan unduhan gabungannya.
