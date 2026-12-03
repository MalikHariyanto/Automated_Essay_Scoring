# E50: weighted MSE dan seleksi QWK empat trait

Diotorisasi penulis 3 Desember 2026 setelah E49. E49 hanya mengubah ambang:
recall1 naik tetapi macro QWK test turun0,434555→0,421495. E50 menguji training
dengan pembobotan kelas. Belum ada hasil penelitian GPU E50 saat kode dibuat.

Pembaruan setelah publikasi: ZIP final E50 diterima dan diaudit. Rasio1,5
terpilihOOF0,541953, refit6/test540: macroQWK4 0,418662,1823/2160benar.
Belum mengungguliE48 secara keseluruhan. Lihat [analisis hasil](ANALISIS_HASIL.md).
[Rekap chat](UPDATE_CHAT_2026-12-03.md) menyimpan diskusi sebelum ZIP diterima.

## Unit evaluasi utama

Empat pasangan skor guru/prediksi per jawaban: Isi1–4; Organisasi, Kebahasaan,
Mekanik1–2. RMSE/Pearson dari prediksi kontinu; QWK/AC2 dari kategori terdekat,
tie ke skor lebih rendah. Formula QWK sama seperti sebelumnya. Perubahan
pelaporan adalah pemisahan evaluasi utama per dimensi dari agregasi nilai siswa.

Seleksi checkpoint setiap fold: maksimum rata-rata QWK keempat trait, tie
minimum pooled RMSE empat trait setelah masing-masing dibagi rentang3/1/1/1.
Kriteria diterapkan identik pada kontrol dan kandidat. Jika QWK validasi suatu
trait undefined, rata-rata tidak dihitung dari tiga trait saja dan tidak
diisi0: fallback NRMSE4 ditandai di riwayat. Seleksi akhir meminta keempat
QWK pooled OOF terdefinisi. Kandidat dipilih dari pooled OOF, bukan meanfold.

Head subtotal tetap dilatih dengan lambda0,50. Subtotal4–10 dan total100
siswa10soal hanya analisis tambahan, tidak masuk early stopping atau seleksi.
Karena kriteria checkpoint berubah dari E48, kontrol E50 dilatih ulang;
cache CV E48 tidak dianggap fit baru yang setara.

## Resep dan hipotesis

| Kandidat | Rasio penalti skor1:2 Org/Lang/Mech |
|---|---|
| E50_00_control | 1,2 / 1 / 1, sama loss kontrol E48 |
| E50_01_ratio_150 | 1,5 / 1,5 / 1,5 |
| E50_02_ratio_200 | 2 / 2 / 2 |

Dengan n1/n2 dari TRAINING fold saja, average=(r*n1+n2)/(n1+n2),
w1=r/average dan w2=1/average. Bobot rata-rata pada training setiap trait=1.
Tidak melakukan normalisasi ulang per batch; microbatch1 tetap menerima
perbedaan bobot kelas. Isi tetap tanpa pembobotan kelas baru.

Loss=(mean weighted MSE empat trait +0,50*MSE subtotal)/1,50, pada target0–1.
Hipotesis: penalti yang lebih besar untuk kesalahan kelas1 membantu pembelajaran
fitur kelas minoritas. Risiko: model lebih sering menebak1, menurunkan recall2
dan kesepakatan keseluruhan. Keberhasilan harus diperiksa melalui empat metrik,
akurasi, recall kedua kelas dan confusion; kenaikan recall1 saja tidak cukup.

Arsitektur dua encoder/ScalarMix/attention/rubrik/LayerNorm/EMA/head distribusi
berasal dari kontrol E48. BGE frozen, RoBERTa full fine-tuning5e-6; LR head/
proyeksi1e-4, rubrik3e-5, MLPdropout0,2, WD0,01, warmup0,10, batch8/micro1.
Tidak menambah CE, sampler, fusion atau normalisasi fitur baru. S1/S2 tidak
dilatih ulang. Variabel yang diuji antarkandidat adalah paket rasio tiga trait.

## Input dan pelaksanaan

- Dataset/rubrik otomatis GitHub commit8f1fd236, checksum sama E48; tidak perlu
  ZIP atau kode lama. Konfigurasi dasar diambil builder dari E48.json publik
  dan ditanam ke notebook, bukan mengambil workbook privat saat running.
- Workbook asli2690jawaban tetap utuh; preprocessing mengecualikan dua jawaban
  berskor0 sesuai instruksi penulis:2688jawaban/269siswa.
- Split siswa/duplikat kelompok dan lima fold sama E47/E48. Hash
  180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc;
  development2148/test540. Label guru hanya target, bukan fitur.
- 3kandidat×5fold=15fit baru, maksimum25epoch/patience5 untuk kriteria baru.
  Seed45–49 per fold sama antarkandidat. Satu refit pemenang pada seluruh
  development, seed44, epochceil median epochterbaik lima fold.
- Seluruh kandidat/OOF/konfigurasi/epoch terikat selection_locked.json sebelum
  refit/test. Test hanya pemenang; tidak menyaring ulang kandidat dari test.
- Fit lengkap direuse lewat checksum dan kontrak kode/config/indeks; fit
  terputus diulang. Tidak ada checkpoint per epoch untuk resume parsial.
  EMA final disimpan terpisah di Drive; loader memakai weights_only=True.
- Hasil CV disimpan dulu pada ZIP _CV_SELESAI; finalZIP tidak menimpa cadangan
  OOF. Semua workbook/ID/bobot tetap privat.

## Keluaran

Excel04: `Metrik Utama per Trait`, `Ringkasan Utama`, `Recall per Skor`,
`Confusion Biner`, prediksi; kemudian `Metrik Subtotal Tambahan`,
`Metrik Total100 Tambahan` dan total siswa tambahan. Excel05: seluruh kandidat,
riwayat CV/refit, bobot aktual per kelas/fold, konfigurasi, seleksi dan split.
Inferensi baru menerima tiga teks atau Excel Pertanyaan/Kunci_Jawaban/Jawaban,
tanpa label guru, menggunakan model refit yang tersimpan.

OOF dipakai seleksi sehingga post-selection. Holdout lama sudah diperiksa
pada E47/E48/E49: hasil test E50 berikutnya eksploratif, bukan estimasi
independen pada siswa baru. Tidak menjamin target RMSE0,1 atau QWK0,9.

## Sumber dan provenance

ProTACT: Do, Kim, Lee2023, *Prompt- and Trait Relation-aware Cross-prompt Essay
Trait Scoring*, https://aclanthology.org/2023.findings-acl.98/ dan kode penulis
https://github.com/doheejin/ProTACT: dasar AES multi-trait/MSE, bukan rasioE50.
KuartilFindings belum terverifikasi. Cui dkk.2019,
https://arxiv.org/abs/1901.05555: fondasi pembobotan kelas, di luar5tahun,
bukanAES dan rumus effective-number tidak direplikasi oleh rasio tetap ini.
Rasio1,5/2, normalisasi bobot, kriteria seleksi dan budget adalah pilot lokal.
Tidak mengklaim resep ini berasal dari paper yang lolos seluruh filter indeks
penulis. Audit literatur E49 tetap menjadi catatan keterbatasan bukti.

## Verifikasi teknis

Perintah dari root repository:

```sh
HF_HOME=/tmp/e50-huggingface /tmp/aes-e48-env/bin/python scripts/check_reset_e50.py --download
```

Pemeriksaan mencakup schema/hash/mirror notebook dan eksekusi cell definisi
native; unduhan GitHub aktual; data/split/rubrik; mean1 dan rasio bobot semua
fold; parity loss/gradien kontrol E48 dan microbatch1; kriteria empat trait
yang tidak dipengaruhi subtotal; fallbackundefined; CV15fit dengan fixture;
seal/tamper; manifest/Excel dan pemisahan tabel utama/tambahan; ekspor agregat
tanpa ID; modelS3 dengan encoderRoBERTa4layer acak, forward/backward3resep,
training CPU/AdamW/EMA, pemilihan checkpoint, early stopping, cache/refit/reload/
test dan inferensi tanpa label. Trajektori validasi sintetis menguji bahwa
epoch QWK lebih tinggi dipertahankan walau RMSE berikutnya lebih rendah.

Fixture teknis tidak dipublikasikan sebagai hasil penelitian. Tidak menjalankan
training pretrained GPU, setup Colab interaktif atau mount Drive di lingkungan
CPU ini. Status akhir dan fingerprint dicatat setelah seluruh pemeriksaan selesai.

Pemeriksaan akhir selesai **exit0**, fingerprint kode notebook
`198d0155f7ba17cafc7b971286060e4002b263ad05577bb903f26dfe69b04a5e`.
Versi CPU: Torch2.6.0+cpu, Transformers4.48.3, PEFT0.14.0, NumPy2.3.5,
pandas2.2.3, scikit-learn1.8.0, openpyxl3.1.5, nbformat5.11.1.
Ekspor agregat dari ZIP fixture diuji di folder sementara, tanpa memublikasikan
angka fixture sebagai checkpoint penelitian. Register dibaca ulang dan E50
tetap berstatus resep tersedia, bukan hasil GPU.
