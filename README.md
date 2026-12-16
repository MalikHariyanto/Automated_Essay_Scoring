[**Notebook revisi — S1/S2 baseline256 dan S3 Residual LMF**](https://colab.research.google.com/github/MalikHariyanto/Automated_Essay_Scoring/blob/codex/aes-learning/skripsi_final/notebook/AES_Revisi_Baseline256_S3_Residual_LMF.ipynb) · [Download kode dalam ZIP](downloads/embedding/Paket_Notebook_Revisi_Baseline256_S3_LMF.zip) · [Panduan](skripsi_final/PANDUAN_REVISI_BASELINE256.md). Native per bagian, proyeksi/head learnable, EMA hanya S3, checkpoint per fold di Drive, Excel/encoding/grafik dan confusion matrix gabungan dalam satu ZIP hasil. Uji teknis CPU lulus; training pretrained GPU belum dijalankan.

[Bukti kode untuk 25 komponen arsitektur AES](docs/Bukti_Arsitektur_Kode2.html) · [Download HTML dalam ZIP](downloads/embedding/Paket_Bukti_Arsitektur_Kode2.zip). Penjelasan dan source notebook ditampilkan berdampingan, dengan nomor cell, baris penting, dan pilihan cell lengkap. Bekerja offline.

[Download ZIP notebook encoding S1/S2/S3](downloads/embedding/Paket_Notebook_Encoding_S1_S2_S3.zip). Ekstrak, lalu unggah notebook ke Colab.

[Contoh encoding S1/S2/S3 — buka Colab](https://colab.research.google.com/github/MalikHariyanto/Automated_Essay_Scoring/blob/codex/aes-learning/skripsi_final/notebook/Visualisasi_Encoding_S1_S2_S3_Otomatis_GitHub.ipynb). Kode, dataset dan rubrik otomatis dari GitHub; gunakan checkpoint final lama di Drive. Ekspor Excel, heatmap dan vektor lengkap dalam satu ZIP, tanpa training. [Cara menjalankan](skripsi_final/PANDUAN_ENCODING_GITHUB.md).

[Ruang Belajar AES — Jawaban fundamental dan bukti alasan implementasi S3](https://github.com/MalikHariyanto/Automated_Essay_Scoring/raw/c0c15842860a9f1f9590fa6071f1875efe080738/belajar/Paket-Belajar-Sidang-HTML.zip). Menu khusus menyediakan jawaban sidang, tujuh pertanyaan lanjutan, hasil uji 560 jawaban, dan anotasi. Ekstrak ZIP lalu buka ruang-belajar-aes/index.html.

**[Revisi skripsi Motto dengan grafik hasil aktual](https://github.com/MalikHariyanto/Automated_Essay_Scoring/raw/refs/heads/codex/aes-learning/downloads/skripsi/Paket_Skripsi_Fokus_Data_Motto_Grafik_LMF.zip)** · [Colab grafik satu cell tanpa training](https://colab.research.google.com/github/MalikHariyanto/Automated_Essay_Scoring/blob/codex/aes-learning/skripsi_final/notebook/Grafik_AES_Instan_Tanpa_Training.ipynb) · [Nama gambar dan sumber](https://github.com/MalikHariyanto/Automated_Essay_Scoring/blob/codex/aes-learning/skripsi_final/GRAFIK_FOKUS_DATA.md).

[Buku kode Spider LMF](https://github.com/MalikHariyanto/Automated_Essay_Scoring/blob/f7cbeb5b01f6d224ecee5ff9a570aaf237098747/docs/Belajar_Kode_AES_Residual_LMF.html) · penjelasan source dan sticky note. Untuk materi belajar gunakan Ruang Belajar AES terbaru di bawah.

[Ruang Belajar Skripsi AES terbaru — model, rubrik, metode dan hasil](https://github.com/MalikHariyanto/Automated_Essay_Scoring/raw/7b3d6ce00564207e51b2a98341da248bc5c023a9/belajar/Paket-Belajar-Sidang-HTML.zip).14bab/81pertanyaan mengikuti naskah terbaru. Kini42topik teori utuh dengan35cuplikan source asli,49jawaban teknis dengancontoh kode/tabel/angka, serta JSON/CSVagregat untuk mengecek hasil. Ekstrak seluruhZIP; tampilan,timer,catatan tetap.

Pembaruan aplikasi: [isi Dashboard versi06 diterapkan](https://github.com/MalikHariyanto/Aplikasi-AES/commit/4800cc23e36f7046781f836b3350d5d5433c9a1a); bar kiri dan halaman lain tetap.

**[Download paket skripsi revisi 9 Desember: DOCX, PDF, dan gambar](https://github.com/MalikHariyanto/Automated_Essay_Scoring/raw/refs/heads/codex/aes-learning/downloads/skripsi/Paket_Skripsi_Multi_Trait_LMF_Streamlit_9Desember.zip)** — diunggah atas permintaan pengguna ke repo penelitian AES.

Pembaruan naskah 9 Desember 2026: revisi multi-trait/LMF dan implementasi UI Streamlit selesai dalam paket privat DOCX/PDF. [Rincian dan batas verifikasi](https://github.com/MalikHariyanto/Automated_Essay_Scoring/blob/codex/aes-learning/SERAH_TERIMA_AI.md). Model penelitian tetap; integrasi bobot privat/parity belum terverifikasi.

Pembaruan aplikasi 9 Desember: [Panel hasil ringkas tanpa label prediksi kontinu](https://github.com/MalikHariyanto/Aplikasi-AES/commit/3819877); 9 tes UI teknis lulus, verifikasi model privat masih terpisah.

Pembaruan aplikasi 9 Desember: [UI sesuai referensi dan hasil diagram donat](https://github.com/MalikHariyanto/Aplikasi-AES/commit/9390192); 7 tes UI teknis lulus, verifikasi model privat masih terpisah.

# Automated Essay Scoring

## Baca dahulu: status lintas chat

[**SERAH_TERIMA_AI.md — status lintas chat, diperbarui 9 Desember 2026**](SERAH_TERIMA_AI.md)
memuat hasil E50, kode E51/E52, modul belajar visual, aturan pengguna, dan tautan
ke branch yang tepat. Status “terbaru” pada catatan lama di bawah merupakan
riwayat. Baca serah terima sebelum memilih kode atau melanjutkan penelitian.


**Aplikasi Streamlit:** [MalikHariyanto/Aplikasi-AES](https://github.com/MalikHariyanto/Aplikasi-AES) · [Serah terima teknis aplikasi](https://github.com/MalikHariyanto/Aplikasi-AES/blob/main/SERAH_TERIMA_AI.md). Source aplikasi sudah dikomit; pengujian end-to-end, parity notebook, dan deployment masih perlu diverifikasi.


Hasil Kode 1 concat S1/S2/S3 sudah diaudit dari workbook pengguna; lihat
[ringkasan audit dan batas interpretasinya](SERAH_TERIMA_AI.md#audit-hasil-pengguna-kode-1-concat-s1s2s3-lengkap--8-desember-2026).

Panduan unduh ulang ZIP LMF setelah download batal tersedia pada bagian terbaru serah terima.

[Audit hasil residual LMF dan perbandingan concat](SERAH_TERIMA_AI.md#audit-hasil-pengguna-kode-2-residual-lmf-dan-perbandingan-concat--8-desember-2026) sudah tersedia dalam serah terima.

[Revisi naskah ke LMF final dan rencana luaran Streamlit](SERAH_TERIMA_AI.md#naskah-skripsi-direvisi-ke-lmf-final-streamlit-menjadi-luaran-lanjutan--8-desember-2026) dicatat pada serah terima. Naskah dan berkas hasil siswa tetap privat.

[Konteks penelitian dan naskah skripsi terbaru](docs/skripsi/README.md)

Eksperimen dipisahkan menjadi tiga kelompok. Buka folder kelompok untuk notebook Colab, source code, dan hasilnya.

| Kelompok | Buka |
| --- | --- |
| 1 variabel · eksperimen awal | [Notebook, source dan HTML](eksperimen/01_satu_variabel/README.md) |
| 3 variabel · single-trait | [Notebook, source dan HTML](eksperimen/02_tiga_input_single_trait/README.md) |
| 3 variabel · multi-trait | [Eksperimen reset, E16–E17C, source dan progres](eksperimen/03_tiga_input_multi_trait/README.md) |

## Status eksperimen multi-trait · 24 November 2026

**Jalur aktif: E17C concat dengan dropout MLP 0,1.** Notebook E17C tersedia pada branch default ini. E17C menggunakan RoBERTa full fine-tuning, BGE-M3 frozen, proyeksi BGE 1.024→256, concat dengan RoBERTa 768 dimensi, lalu MLP bersama 256 unit. Cosine similarity tidak digunakan.

| Eksperimen | Posisi | Ringkasan |
| --- | --- | --- |
| E17C | Jalur aktif | S3 concat; dropout MLP 0,1; RoBERTa full fine-tuning; BGE-M3 frozen. Hasil training/test E17C belum tercatat di repository. |
| E17A | Pembanding terpisah | Partial fine-tuning RoBERTa: embedding dan 8 layer bawah frozen, 4 layer atas trainable. |
| E17B | Alternatif terpisah | E17A + tempered LDS khusus loss Isi. PR [#1](https://github.com/MalikHariyanto/Automated_Essay_Scoring/pull/1) masih draft; belum ada klaim full GPU run atau kenaikan akurasi. |
| E18A | Dinonaktifkan | Jalur BGE relevance/cosine tidak digunakan; pengembangan diarahkan kembali ke E17C. |

[Notebook E17C](eksperimen/03_tiga_input_multi_trait/notebooks/AES_Reset_E17C_S3_Concat_Dropout01_Native_Learnable_GPU.ipynb) · [Katalog eksperimen](eksperimen/03_tiga_input_multi_trait/README.md) · [Progres dan batas bukti](eksperimen/03_tiga_input_multi_trait/PROGRES.md) · [Acuan Referensi Kedua](docs/skripsi/Acuan_Referensi_2_AES_E17A_E17B_E17C.md)

## Hasil historis

E1–E4 reset sudah selesai training dan evaluasi. E4 terbaik secara nominal pada RMSE, tetapi selisih test terhadap E2 sangat kecil (0,000101 poin atau 0,022%); hasil satu run belum membuktikan keunggulan yang meyakinkan. E3 membantu kebahasaan/mekanik, tetapi memburuk secara gabungan.

[Empat Excel hasil historis](eksperimen/03_tiga_input_multi_trait/hasil/) · [HTML perbandingan](eksperimen/03_tiga_input_multi_trait/html/Hasil_E1_E4_Reset.html)

Excel publik mempertahankan skor dan prediksi anonim, metrik, konfigurasi, serta riwayat training. Identitas/teks siswa dan vektor besar tidak dipublikasikan; workbook asli tetap privat. Notebook tetap menghasilkan keluaran privat lengkap.

## Pengembangan dan arsip

Folder notebooks/scripts/src pada root mempertahankan jalur dependensi builder dan tautan sumber lama. Salinan yang dikelompokkan tersedia di tiga folder eksperimen. Notebook Colab mandiri tidak memerlukan folder src terpisah. [Eksperimen multi-trait sebelum reset](arsip/multitrait_sebelum_reset/) dipisahkan dari kelompok aktif. Jangan mengubah salinan source tanpa menyinkronkan sumber builder.
