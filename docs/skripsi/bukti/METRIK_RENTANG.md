# Metrik berbasis rentang rubrik

Di Excel 04, tab **Metrik Utama per Trait** menampilkan batas rubrik,
NRMSE, NMAE dan akurasi dengan toleransi setengah rentang. NRMSE dan NMAE
membagi RMSE dan MAE dengan maksimum dikurangi minimum. Angka 0,20
berarti error sebesar 20% rentang rubrik. Pembagi berasal dari rubrik
dan berlaku sama pada OOF serta test.

| Trait | Skala | Pembagi |
|---|---|---:|
| Isi | 1–4 | 3 |
| Organisasi | 1–2 | 1 |
| Kebahasaan | 1–2 | 1 |
| Mekanik | 1–2 | 1 |

Untuk membandingkan besaran error antartrait, gunakan NRMSE dan NMAE.
Kolom accuracy_tolerance_half_range memakai batas 0,50 pada error ternormalisasi.
Kolom accuracy_tolerance_05 masih memakai batas 0,50 poin mentah.
RMSE, MAE, QWK, AC2, Pearson dan akurasi kategori tetap tersedia.
Ringkasan normalized_RMSE_4traits mempertahankan cara agregasi sebelumnya.

Perubahan berada di lapisan laporan. Folder run, kontrak checkpoint, dan
identitas training memakai hash training yang telah dipublikasikan. Hash
notebook yang baru dicatat terpisah. Nama ZIP memakai
_Normalisasi_Rentang untuk menjaga arsip keluaran terdahulu.
Notebook yang sudah terbuka perlu dimuat dari revisi baru untuk memakai
format ini. Checkpoint fold dan refit yang sudah selesai dapat dipakai ulang.

Jika meregenerasi dari builder training, jalankan
    python scripts/add_multitrait_range_report.py E56
dengan ID notebook pada branch yang sedang dibangun.

## Contoh verifikasi dari E53

Prediksi test E53 dipakai untuk memeriksa perhitungan baru dan memastikan
kolomnya terbaca kembali dari workbook yang diekspor.

| Trait | RMSE dalam poin rubrik | Rentang | NRMSE | NMAE |
|---|---:|---:|---:|---:|
| Isi | 0,5308 | 3 | 0,1769 | 0,1460 |
| Organisasi | 0,2465 | 1 | 0,2465 | 0,1007 |
| Kebahasaan | 0,2857 | 1 | 0,2857 | 0,1261 |
| Mekanik | 0,2913 | 1 | 0,2913 | 0,1363 |

Pada contoh ini, Isi memiliki RMSE mentah paling besar dan NRMSE paling kecil.
Angka tersebut berasal dari E53. Revisi laporan E54–E56 belum menghasilkan
angka training baru.
