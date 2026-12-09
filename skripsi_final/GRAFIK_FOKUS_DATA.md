# Grafik dan revisi skripsi fokus data

[Download paket lengkap](https://github.com/MalikHariyanto/Automated_Essay_Scoring/raw/refs/heads/codex/aes-learning/downloads/skripsi/Paket_Skripsi_Fokus_Data_Motto_Grafik_LMF.zip) · [Buka Colab satu cell](https://colab.research.google.com/github/MalikHariyanto/Automated_Essay_Scoring/blob/codex/aes-learning/skripsi_final/notebook/Grafik_AES_Instan_Tanpa_Training.ipynb)

Paket berisi DOCX dari naskah Motto terbaru, PDF pratinjau, gambar, daftar sumber,
daftar rujukan dan kegunaan sitasi, serta kode satu cell. Bab IV menekankan data
serta evaluasi model; tampilan Streamlit hanya penyajian pendukung.

## Nama grafik dan sumber data

| Nama PNG (SVG juga tersedia) | Sumber |
|---|---|
| `Distribusi_Skor_Acuan_Development_Uji.png` | Excel04, Semua Jawaban: skor acuan per partisi |
| `Loss_MSE_CV_S1_S2_S3.png` | Excel05, Riwayat CV: Loss MSE 4 trait |
| `Kurva_CV_S1_Lima_Fold.png` | Excel05 S1, Riwayat CV |
| `Kurva_CV_S2_Lima_Fold.png` | Excel05 S2, Riwayat CV |
| `Kurva_CV_S3_Lima_Fold.png` | Excel05 S3, Riwayat CV |
| `Kurva_Refit_S1_S2_S3.png` | Excel05, Riwayat Refit |
| `QWK_Uji_Per_Trait_S1_S2_S3.png` | Ringkasan, Metrik per Trait |
| `Perbandingan_Metrik_Uji_Makro.png` | Ringkasan, Ringkasan |
| `Matriks_Kesalahan_S3_Uji.png` | Excel04 S3: skor acuan/kategori |
| `Distribusi_Acuan_dan_Prediksi_S3_Uji.png` | Excel04 S3: skor acuan/kategori |

Kurva latih adalah online; validasi memakai EMA. Refit tidak mempunyai kurva
validasi. Makro berarti mean metrik empat trait, bukan metrik dari total/flatten.

## Jalankan cepat

1. Buka notebook grafik di Colab. CPU cukup; tidak perlu membuka notebook training.
2. Jalankan satu cell. `SUMBER` kosong memakai `ROOT` bila masih ada, atau folder
   Drive asli notebook final. Izinkan mount Drive jika diminta Colab.
3. Alternatif: isi `SUMBER` dengan path folder run atau ZIP hasil lengkap di Drive.
   Hanya Excel yang dibaca; bobot/cache tidak diekstrak dan encoder tidak diunduh.
4. Satu ZIP grafik otomatis diunduh. Tidak menjalankan ulang CV, refit atau TEST.

Bahan lengkap: satu Ringkasan_Penelitian.xlsx, tigaExcel05, tigaExcel04.
Enam workbook dengan nama sama tetap berada dalam subfolder skenarionya.
Tanpa Excel04, hanya grafik yang mempunyai data sumber dibuat. Cell yang sama
tersedia sebagai TXT di paket. Uji lokal CPU sekitar17detik; waktuDrive bisa berbeda.

## Rujukan dan dokumen

Daftar_Rujukan_dan_Kegunaan_Sitasi.xlsx memisahkan paper, buku dan dokumentasi,
menuliskan APA lengkap dan kegunaan tiap sumber. Tahun sumber tidak direkayasa.
Sumber klasik dipisahkan dari hitungan paper2022–2026. PDF adalah pratinjau dengan
substitusi font; untuk cetak buka DOCX di Word dengan Times New Roman, perbarui
field dan ekspor ulang. Diagram BabII/III serta Motto sumber dipertahankan.
