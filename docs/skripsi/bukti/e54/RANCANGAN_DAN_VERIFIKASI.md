# E54 multi-trait · Cross-entropy organisasi dan kebahasaan

Dua resep memakai concat, split dan seed E48 serta seleksi macro QWK empat
trait dari kontrol E50, dengan NRMSE sebagai pemecah seri. Kontrol memakai
weighted MSE. Kandidat mengganti MSE pada organisasi dan kebahasaan dengan
cross-entropy dari logit dua kelas. Rasio bobot lokal dari kontrol E50
tetap 1,2 untuk organisasi dan 1,0 untuk kebahasaan. Bobot rata-rata satu
dihitung dari bagian latih tiap fit. Isi, mekanik dan subtotal memakai loss
kontrol. Kedua resep menjalankan lima fold. Pemenang OOF menjalani satu refit
dan evaluasi eksploratif pada holdout yang sudah ditinjau.

Sumber dataset dan rubrik dipin ke commit 8f1fd236. Kedua URL dan SHA-256
diperiksa. Notebook disusun dari source E50 pada commit 35b79a09, divalidasi
dengan nbformat, dan seluruh sel kode dikompilasi. Setelan loss dan bobot
merupakan desain lokal. Hasil GPU sudah diterima dan diaudit 4 Desember 2026: kontrol menang OOF
0,528981 vs CE0,526158, test kontrol0,407270; belum mengalahkan E48.
Baca [analisis final](ANALISIS_HASIL.md) dan [rekap seluruh chat](REKAP_SELURUH_CHAT_2026-12-04.md).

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
