# Audit konsep materi belajar E48

Diperbarui 4 Desember 2026 setelah koreksi penulis.

## Koreksi inti

Versi sebelumnya menempatkan pertanyaan tentang gabungan encoder sebagai
masalah awal. Urutan yang digunakan sekarang adalah masalah penilaian esai
manual dan potensi subjektivitas, research gap dari literatur, rancangan
solusi S1/S2/S3, pertanyaan pengujian, metode, lalu hasil dan simpulan.

Gap dijelaskan sebagai gap yang diajukan naskah, dengan kebutuhan sintesis
sumber pendukungnya. S3 E48_00_control menjadi satu acuan implementasi model
dan hyperparameter. Pencarian hyperparameter dalam E48 dibedakan dari
perbandingan sistem S1/S2/S3. Metrik prediksi dibandingkan dengan skor guru.
Manfaat mengurangi subjektivitas serta waktu kerja guru mempunyai indikator
evaluasi penggunaan tersendiri.

## Cakupan pembacaan ulang

Audit meliputi definisi, 42 penerapan konsep, 56 langkah, 14 contoh dan
kuis, teori 14 bab, 64 contoh jawaban, roadmap, peta kode dan sumber.

| Bab | Konsep yang diperiksa dan penyesuaian |
|---|---|
| 1 | Masalah manual, gap, solusi, pertanyaan, metode, kontribusi dan manfaat dijelaskan berurutan. Contoh sidang serta kuis diganti. |
| 2 | Satu jawaban sebagai observasi, empat target dan subtotal turunan. Skor guru disebut acuan; reliabilitas manusia memerlukan bukti tersendiri. |
| 3 | Primary key, foreign key dan constraint dibedakan dari validasi workbook. Identitas atau versi soal dibutuhkan bila nomor sama merujuk redaksi berbeda. |
| 4 | Parameter, hyperparameter dan generalisasi mengikuti resep E48. Split grup siswa tidak langsung menguji soal atau sekolah baru. |
| 5 | Shape satu forward microbatch 1 dibedakan dari batch efektif 8 melalui akumulasi gradien. Ilustrasi batch 8 diberi arti. |
| 6 | Attention mask padding dibedakan dari question_mask dan answer_mask. Batas token dibedakan dari dimensi embedding. |
| 7 | Concat, ScalarMix dan head mengikuti source E48. Attention internal memerlukan evaluasi tambahan untuk klaim penjelasan nilai. |
| 8 | Loss, update parameter, EMA, seleksi dan refit dibaca dari kode dan konfigurasi terpilih E48. |
| 9 | RMSE, NRMSE, Pearson, QWK dan AC2 dibedakan menurut makna dan cara menghitung. Normalisasi rentang tidak menyamakan dataset lintas paper. |
| 10 | OOF, test dan post-selection dibedakan. Kuis rasio kelas eksperimen lain diganti dengan proses seleksi E48. |
| 11 | Contoh menjawab masalah dimulai dari penilaian manual. Alasan memilih model diturunkan dari solusi dan gap. |
| 12 | Presentasi memuat masalah, gap, solusi dan pertanyaan sebelum metode serta hasil. |
| 13 | Landasan teori, studi terdahulu, sintesis gap dan provenance dipisahkan menurut fungsinya. |
| 14 | Audit data/kode/klaim memeriksa hubungan masalah sampai simpulan dan unit angka hasil. |

Bank pertanyaan juga memperbaiki definisi unit analisis, pemisahan
forward/loss/backward/optimizer dan contoh RMSE yang kini memakai E48.

## Bukti yang diperiksa

- Koreksi langsung penulis tentang masalah penilaian manual dan potensi subjektivitas.
- Naskah Skripsi-Malik-Revisi.docx, bagian latar belakang, solusi, pertanyaan dan tujuan. Naskah lama memakai versi data 1.340 jawaban.
- Manifest dataset empat sekolah untuk versi 2.690 sumber dan 2.688 jawaban valid.
- Notebook dan arsip hasil E48 untuk konfigurasi, alur kode, refit dan metrik.
- Uji browser untuk navigasi semua kartu, keutuhan teks, keyboard, offline, catatan, timer dan tampilan mobile.
- ZIP dibaca ulang dan HTML di dalamnya dicocokkan dengan hasil builder.

Pemeriksaan ini adalah audit isi dan perangkat lunak belajar. Pengukuran
reliabilitas guru, penghematan waktu dan uji penggunaan belum tersedia pada
artefak E48 yang dipakai sebagai sumber.
