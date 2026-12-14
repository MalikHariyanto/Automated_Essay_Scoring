# Contoh encoding S1, S2, dan S3

[Buka notebook di Colab](https://colab.research.google.com/github/MalikHariyanto/Automated_Essay_Scoring/blob/codex/aes-learning/skripsi_final/notebook/Visualisasi_Encoding_S1_S2_S3_Otomatis_GitHub.ipynb).

Notebook baru mengambil kode, dataset dan rubrik secara otomatis dari GitHub.
Kode dan input memakai versi tetap serta pemeriksaan SHA-256. Checkpoint final
S1, S2 dan S3 tetap diambil dari hasil run yang telah selesai pada Google Drive.
Model dasar RoBERTa dan BGE diunduh dari Hugging Face sesuai revisi konfigurasi.

## Cara menjalankan

1. Buka tautan Colab, lalu pilih Runtime → Change runtime type → T4 GPU jika tersedia.
2. Pastikan hasil Kode2 masih ada di Drive. Default foldernya
   `MyDrive/AES_Empat_Trait_Linear/AES_Kode_2_Residual_LMF_Empat_Head_Linear`.
3. Pilih Runtime → Run all dan izinkan akses Google Drive ketika diminta.
4. Jika hasil dipindahkan, ubah `RUN_ROOT` atau `SCENARIO_FOLDERS` di bagian 03.
5. Tunggu progress S1, S2 dan S3 selesai. Notebook menampilkan contoh gambar dan
   mengunduh satu `Contoh_Encoding_AES.zip`. Salinannya tetap ada di Drive.

Setiap folder skenario memerlukan `reports/configuration.json`,
`reports/split.json`, `refit/complete.json` dan `refit/model_final_refit.pt`.
`test.npz`, `test.json` dan `selection_locked.json` bersifat opsional untuk
membandingkan prediksi dengan cache TEST lama. Jika tiga file referensi tidak
lengkap, statusnya tercatat sebagai referensi tidak tersedia.

Bobot hasil training tidak tersedia di GitHub. Hilangnya bobot bukan alasan
menjalankan training secara otomatis. Program berhenti dengan keterangan file
yang diperlukan. Opsi HF pada bagian 04 mendukung repo yang menyimpan susunan
reports/refit lengkap. Repo aplikasi yang hanya berisi tiga file di folder
utama belum memenuhi susunan tersebut.

## Isi ZIP

| Berkas | Isi |
| --- | --- |
| Hasil_Encoding.xlsx | Sheet utama empat kolom Teks dan Embedding, ditambah sembilan sheet pendukung |
| Gambar/ | Sembilan gambar encoding/fusion, masing-masing PNG 300 dpi dan SVG |
| Vektor_Lengkap/ | Tiga puluh NPZ, satu per skenario dan soal; seluruh komponen tersedia |
| Metadata.json | Versi kode, checksum input/checkpoint, perangkat, revisi encoder dan alpha |
| Manifest.json | Checksum dan ukuran file hasil |
| Panduan_Membaca.txt | Penjelasan tahap representasi dan batas pembacaan |

Default memakai siswa demo pertama dengan 10 soal lengkap pada TEST historis,
diurutkan berdasarkan ID siswa. Pemilihan tidak melihat skor atau hasil model.
Aturan ini sesuai script demo satu siswa pada aplikasi. Output mengganti ID
siswa pada tabel dengan label demo, tetapi masih memuat teks jawaban asli.
Simpan hasil secara privat. Notebook publik tidak berisi output siswa.

## Sheet utama empat kolom

| Soal, Kunci, dan Jawaban Siswa | Embedding S1 | Embedding S2 | Embedding S3 |
| --- | --- | --- | --- |
| Soal 1, trait Isi, beserta soal+kunci+jawaban | Seluruh 768 komponen | Seluruh 1024 komponen | Seluruh 1024 komponen |
| Soal 1, trait Organisasi, teks yang sama | Vektor Organisasi S1 | Vektor Organisasi S2 | Vektor Organisasi S3 |
| Soal 1, trait Kebahasaan, teks yang sama | Vektor Kebahasaan S1 | Vektor Kebahasaan S2 | Vektor Kebahasaan S3 |
| Soal 1, trait Mekanik, teks yang sama | Vektor Mekanik S1 | Vektor Mekanik S2 | Vektor Mekanik S3 |

Pola berulang untuk soal 2–10 sehingga sheet utama berisi 40 baris data.
Empat baris diperlukan karena setiap trait mempunyai representasi tersendiri.
Seluruh komponen berada di satu sel per skenario/trait. Presisi teks sembilan
digit signifikan diperiksa dapat mengembalikan nilai float32 yang identik
dengan vektor NPZ. Tidak memotong vektor menjadi preview pada sheet utama.

Vektor utama merupakan fitur masukan head setelah pooling/pengolahan terkait:
S1 `roberta_norm`, S2 `bge_norm`, S3 `S3_fusion_features`. Untuk lookup token
dan hidden token kontekstual, lihat Token Vektor serta NPZ.

Gambar memakai soal pertama untuk penjelasan utama. Sembilan jawaban lainnya
tersedia dalam Excel/NPZ. Heatmap token menampilkan maksimum 20 token valid pada
window pertama dan 32 komponen. Fitur per trait di Excel menampilkan 32 komponen
sebagai preview. Nilai lengkap disimpan dalam NPZ, tanpa menambahkan komponen
buatan untuk menyamakan dimensi encoder.

## Arti tahap representasi

- `token_embedding` adalah lookup token sebelum proses transformer.
- `token_last_hidden` adalah encoding token pada hidden layer terakhir.
- `*_CLS_pool` dan `*_context_pool` mengikuti ScalarMix, attention dan rata-rata
  antarwindow dari checkpoint masing-masing.
- Fitur head S1 berukuran 768. S2 berukuran 1024. S3 memproyeksikan BGE menjadi
  256 lalu menggabungkannya dengan RoBERTa 768 menjadi 1024.
- S3 menyimpan concat dasar, residual yang benar-benar ditambahkan, dan fitur
  akhir Residual LMF. Alpha berasal dari checkpoint.

Warna menunjukkan angka aktual, dan skala antar gambar dapat berbeda. Komponen
bernomor sama pada encoder berbeda belum tentu mempunyai arti yang sama. Norma
besar atau pola warna tertentu tidak membuktikan akurasi yang lebih baik.
Inspeksi jawaban TEST historis ini tidak menjadi evaluasi independen baru.

## Pemeriksaan teknis

Hook hanya merekam tensor. Bobot tidak diperbarui, tanpa optimizer, backward,
CV atau refit. Untuk semua jawaban, prediksi head dibandingkan dengan head
tanpa hook pada input pooled yang sama. Pada jawaban pertama tiap skenario,
prediksi juga dibandingkan dengan forward engine asli secara penuh.
Versi parameter/buffer diperiksa tetap. Skor guru hanya pembanding laporan.

Pengujian otomatis memakai encoder/tokenizer sintetis pada CPU. Pengujian ini
memeriksa multiwindow, tiga jalur, residual LMF nonnol, label tidak masuk
prediksi, parity, integritas ZIP/NPZ/Excel dan penolakan cache referensi rusak.
Checkpoint penelitian privat belum dijalankan dalam pembuatan notebook ini.

Source memakai helper ekstraksi yang telah disalin dari Kode2 final terpin
`7287f040fe2fcad48f3d1e5b0e9b757a6822c89d`, tanpa mengubah fungsi model asli.
Builder notebook mematok commit modul dan checksumnya agar isi yang diunduh
dapat diperiksa.
