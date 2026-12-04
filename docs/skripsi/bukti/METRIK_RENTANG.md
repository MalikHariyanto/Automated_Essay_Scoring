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
