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
