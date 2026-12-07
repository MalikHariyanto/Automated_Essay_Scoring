# AES Final Dual Rubrik — transfer hyperparameter ke S3

[Notebook Colab](notebook/AES_Final_Dual_Rubrik_S1S2S3_HP_Transfer.ipynb) merupakan
varian dari `AES_Final_Dual_Rubrik_S1S2S3.ipynb`, commit
`0dbf35a693c23346a628a31a1ab80693dc192066`. Versi lama tetap tersedia.
Basisnya **multi-trait**, bukan ST3 single-score dari ZIP laporan terakhir.

## Yang berubah pada S3

| Pengaturan | S3 sebelumnya | S3 varian ini |
|---|---:|---:|
| LR RoBERTa | 5e-6 | 1.640743321580258e-5 |
| LR projection, head, ScalarMix/norm, subtotal | 1e-4 | 3.345252006826264e-5 |
| LR modul rubrik | 3e-5 | 3.345252006826264e-5 |
| Weight decay | 0.01 | 0.03 |
| Warmup ratio | 0.10 | 0.10 |
| Dropout head trait dan subtotal | 0.20 | 0.30 |
| Bobot loss subtotal | 0.50 | 0.25 |
| Rasio loss Organisasi skor1:skor2 | 1.20:1 | 1:1 |

LR encoder mengikuti S1; LR modul serta pengaturan training mengikuti S2.
Angka S1/S2 identik untuk komponen yang sepadan. Asalnya tetap transfer konfigurasi
hasil HPO S3 E17E Trial60 historis, bukan tuning baru pada arsitektur ini.
Warmup tidak berubah karena nilai sebelumnya sudah sama.

Yang ditransfer adalah paket pengaturan training, termasuk bobot loss. Tidak menyalin
dimensi MLP S1/S2 ke S3: bentuk fitur/layer kedua jenis model berbeda. Dropout head
S3 berubah, tetapi dropout rubric attention tetap0.10 dan dropout bawaan pretrained
encoder tetap. ScalarMix mempertahankan4layer+gamma; LR-nya berubah bersama kelompok
modul non-encoder. Ini membandingkan paket konfigurasi, sehingga perubahan hasil
tidak boleh dinyatakan disebabkan satu hyperparameter tertentu.

## Yang dipertahankan

- S1 dan S2 persis resep multi-trait dual rubrik sebelumnya, tanpa perubahan konfigurasi.
- S1: RoBERTa untuk esai dan empat rubrik; S2: BGE-M3 frozen untuk keduanya.
- S3: jalur encoder RoBERTa/BGE terpisah; esai768+projection256→concat1024,
  rubrik768+1024→concat1792→query64. Vektor BGE tidak masuk encoder RoBERTa.
- ScalarMix, projection, LayerNorm, prompt/rubric/intertrait attention, head kategori,
  head subtotal terpisah dan EMA tetap. Jumlah/bentuk parameter model tetap.
- Max25epoch, patience5, batch8/micro1, seed44, lima fold dan aturan refit tetap.
- Input GitHub otomatis: dataset sumber2690 termasuk2nol tetap utuh. Validasi label
  memisahkan2record, menghasilkan2688 aktif, split2148 development/540 TEST tetap.
- Output empat trait + subtotal; empat metrik utama RMSE/Pearson/QWK/Gwet AC2.
  Ringkasan utama mean empat trait, bukan QWK skor total siswa. RMSE memakai skor
  skala0–1 dengan rentang aktif Isi3/trait lain1. Koefisien lain tetap asli.
- Excel04/05, history, grafik, prediksi, ZIP laporan dan ZIP bobot terpisah tetap.

## Run

Pilih GPU di menu Colab, lalu jalankan14 section berurutan. Notebook lengkap menjalankan
S1/S2/S3: total15fold CV,3refit, dan TEST per skenario. Folder baru
`/content/AES_Final_Dual_HP_Transfer` mencegah bentrok dengan run sebelumnya.
Hasil varian ini tidak diisi dari laporan ST3 atau hasil historis lain.

Jika ingin menjalankan hanya S3, section01–09 menyiapkan fungsi/data lalu section12
menjalankan S3. Section13 perbandingan ketiga skenario memerlukan hasil S1/S2/S3;
jangan menjalankannya untuk run S3 saja. Permintaan saat ini tetap notebook lengkap
ketiga skenario, tanpa mekanisme impor hasil baseline baru.

Varian ini perlu training baru. Belum ada hasil pretrained GPU atau jaminan peningkatan.
TEST telah diamati berulang dalam pengembangan; hasil selanjutnya tetap eksploratif.

Builder: `scripts/build_final_dual_hp_transfer.py`.
Runtime terbaca: `scripts/final_dual_hp_transfer.py`.
Pemeriksaan: `scripts/check_final_dual_hp_transfer.py`, mencakup konfigurasi/rate
optimizer aktual, arsitektur tetap, serta semua14 cell dengan model sintetis.
