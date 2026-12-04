# E55 multi-trait · Bobot tambahan skor 1

Pembanding utama adalah kandidat CE E54. E55 menaikkan rasio skor 1:2
organisasi dari 1,2 ke 1,5 dan kebahasaan dari 1,0 ke 1,5. Bobot
dinormalisasi dengan frekuensi data latih masing-masing fold atau refit.
Loss isi, mekanik, subtotal, arsitektur concat, split, seed dan aturan
seleksi mengikuti E54. Dataset dan rubrik tetap diunduh dari commit
GitHub yang sama. E55 memakai folder Drive terpisah dan satu resep.

Hipotesis: penalti yang lebih besar meningkatkan recall skor 1 dan QWK
organisasi serta kebahasaan. Cek juga tambahan salah prediksi skor 2
sebagai 1. Rasio 1,5 adalah setelan pilot lokal.

Audit statis memeriksa schema notebook, kompilasi sel, identitas input,
dan perubahan rasio bobot. Hasil training GPU belum tersedia.

## Laporan berbasis rentang rubrik

Di Excel 04, buka tab **Metrik Utama per Trait** untuk melihat NRMSE dan
NMAE per trait pada OOF dan test. Pembagi untuk Isi adalah 3 (rubrik 1–4).
Pembagi untuk Organisasi, Kebahasaan dan Mekanik adalah 1 (rubrik 1–2).
Nilai yang lebih rendah menunjukkan error yang lebih kecil relatif terhadap
rentang rubrik. QWK tetap dipakai untuk evaluasi kesepakatan kategori.

Ekspor revisi ini memakai akhiran `_Normalisasi_Rentang`. Checkpoint
fold dan refit yang sudah selesai bisa digunakan kembali melalui notebook
revisi terbaru. Verifikasi laporan memakai ulang prediksi E53 untuk
menguji perhitungan dan ekspor Excel. Hasil uji laporan ini tidak
menetapkan metrik training eksperimen ini.

[Panduan metrik dan contoh verifikasi](../METRIK_RENTANG.md)
