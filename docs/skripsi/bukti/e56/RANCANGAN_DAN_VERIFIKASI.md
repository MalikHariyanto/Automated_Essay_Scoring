# E56 multi-trait · Dropout cabang BGE

## Hipotesis

Menutup proyeksi BGE untuk sebagian jawaban saat training dapat membuat
representasi RoBERTa lebih berguna ketika kedua encoder aktif saat evaluasi.
Pembanding utama ialah kandidat CE E54. Uji ini mengukur regularisasi
sumber fitur, dengan peluang 0,10 sebagai setelan pilot lokal.

Audit register dan source multi-trait menemukan bobot kelas E50/E55,
gated concat E51/E53 dan loss konsistensi subtotal E52. E55 tetap tercatat
sebagai uji lanjutan pembobotan kelas. E56 menguji satu intervensi berbeda
berupa masking BGE256 pascaproyeksi per jawaban. Semua trait dan subtotal
pada jawaban itu menerima mask yang sama. Generator CPU tersendiri menjaga
RNG dropout model dan urutan sampler. Validasi, test, dan inferensi memakai
kedua encoder tanpa masking. Resep CE dan bobot kelas mengikuti kandidat E54.

Bandingkan macro QWK OOF, QWK per trait, dan NRMSE terhadap kandidat CE E54.
Split, seed, input GitHub dan aturan seleksi sama. Test memakai holdout lama
dan bersifat eksploratif. Pelaporan tidak mengasumsikan E54 CE punya hasil
test karena refit E54 dilakukan untuk pemenang OOF saja.

Skema notebook dan kompilasi sel diperiksa. Kontrak kontrol CE, hash kode,
mirror, pemisahan RNG, dan penjagaan mode evaluasi diperiksa sebelum publikasi.
Training GPU belum dijalankan.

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

## Perbaikan unduhan dataset

Builder lama mengganti potongan heksadesimal `e55` menjadi `e56` di
dalam checksum dataset saat mengganti nama eksperimen. Builder kini
mempertahankan checksum dan commit yang dipin. Dataset dan rubrik
tetap berasal dari commit GitHub yang sama.

Sel unduhan dan pembacaan kedua workbook dijalankan ulang dengan cache
kosong. Kedua SHA-256 dan hash deskriptor rubrik cocok. Pembagian
2.148 development dan 540 test, lima fold, serta hash split sama dengan
acuan. Cache terverifikasi juga diuji. Pengujian ini selesai sebelum
tahap GPU.
