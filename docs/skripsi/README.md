[Mulai di sini: serah terima seluruh alur chat linear dan Residual LMF](SERAH_TERIMA_ALUR_CHAT_LINEAR_LMF.md). Memuat keputusan terbaru dan riwayat perubahan, hasil aktual revisi, artefak, serta batas verifikasi dan tugas tertunda. Ringkasan ini mendahului status historis di bawah.

[Hasil aktual revisi Baseline256 dan S3: laporan analisis](../../skripsi_final/hasil/analisis_revisi_baseline256/Laporan_Analisis.md). S3 unggul macro empat metrik; keterbatasan kategori minoritas dan perbandingan sistem lengkap dijelaskan dalam laporan.

[Revisi baseline256 dan S3 lengkap](../../skripsi_final/PANDUAN_REVISI_BASELINE256.md). S1/S2 tanpa ScalarMix/attention/EMA, proyeksi learnable256 dan empat head. S3 mempertahankan fusion1024 dan EMA. Sistem lengkap dibandingkan pada split yang sama, tanpa klaim isolasi pengaruh dimensi atau jaminan S3 unggul. Hasil GPU baru belum tersedia.

[Contoh encoding S1/S2/S3 untuk penjelasan skripsi](../../skripsi_final/PANDUAN_ENCODING_GITHUB.md). Notebook mengambil kode/input dari GitHub dan memakai checkpoint lama di Drive. Menyediakan tokenisasi, angka embedding, fitur per trait, serta diagram Residual LMF. Contoh TEST historis hanya untuk inspeksi representasi.

**[Revisi skripsi Motto dengan grafik hasil aktual](https://github.com/MalikHariyanto/Automated_Essay_Scoring/raw/refs/heads/codex/aes-learning/downloads/skripsi/Paket_Skripsi_Fokus_Data_Motto_Grafik_LMF.zip)** · [Colab grafik satu cell tanpa training](https://colab.research.google.com/github/MalikHariyanto/Automated_Essay_Scoring/blob/codex/aes-learning/skripsi_final/notebook/Grafik_AES_Instan_Tanpa_Training.ipynb) · [Nama gambar dan sumber](https://github.com/MalikHariyanto/Automated_Essay_Scoring/blob/codex/aes-learning/skripsi_final/GRAFIK_FOKUS_DATA.md).

**[Download paket skripsi revisi 9 Desember: DOCX, PDF, dan gambar](https://github.com/MalikHariyanto/Automated_Essay_Scoring/raw/refs/heads/codex/aes-learning/downloads/skripsi/Paket_Skripsi_Multi_Trait_LMF_Streamlit_9Desember.zip)** — diunggah atas permintaan pengguna ke repo penelitian AES.

Pembaruan naskah 9 Desember 2026: revisi multi-trait/LMF dan implementasi UI Streamlit selesai dalam paket privat DOCX/PDF. [Rincian dan batas verifikasi](https://github.com/MalikHariyanto/Automated_Essay_Scoring/blob/codex/aes-learning/SERAH_TERIMA_AI.md). Model penelitian tetap; integrasi bobot privat/parity belum terverifikasi.

[Materi belajar LMF final dan latihan sidang data SI](../../downloads/Paket_Belajar_AES_LMF_Final.zip): dua HTML offline, source Kode2 utuh, 180 sticky note, 43 pertanyaan dengan bukti dan ringkasan hasil audit. Instruksi naskah terbaru tetap mengikuti SERAH_TERIMA_AI.md dan DOCX terakhir milik pengguna.

## Status luaran Streamlit terbaru · 9 Desember 2026

Prototipe awal aplikasi Streamlit kini sudah diimplementasikan pada repository terpisah [Aplikasi-AES](https://github.com/MalikHariyanto/Aplikasi-AES). Aplikasi menggunakan source inferensi S3 Residual LMF Kode 2 dan menyediakan input manual, upload dokumen, hasil empat aspek, riwayat sesi, serta ekspor Excel. Status ini memperbarui rencana pada catatan 8 Desember di bawah: **source aplikasi sudah dibuat, tetapi pengujian end-to-end, parity terhadap notebook, benchmark runtime, dan deployment belum terverifikasi**.

Lihat [serah terima teknis aplikasi](https://github.com/MalikHariyanto/Aplikasi-AES/blob/main/SERAH_TERIMA_AI.md) dan [serah terima lintas proyek](../../SERAH_TERIMA_AI.md).

# Konteks penelitian AES multi-trait

## Acuan percakapan final · 8 Desember 2026

Pengguna memilih **Kode 2 residual LMF** sebagai model final. Revisi naskah
terbaru bersumber dari unggahan privat `Skripsi-Malik-Revisi (1).docx` dan
`PANDUAN SKRIPSI REAL.pdf`; dokumen revisi tetap privat dan tersedia dalam
paket yang diberikan di chat. Jangan menyebut proposal lama di bawah sebagai
deskripsi implementasi atau hasil final terbaru.

- Data final: 2.690 jawaban dari 269 siswa pada empat sekolah; 2.130 development,
  560 uji; 264 kelompok terhubung. Seed 42 dan indeks sama pada S1/S2/S3.
- Rubrik hanya acuan kategori, tidak dienkode. Isi 0–4 dan tiga trait lain 0–2;
  skor nol sah. Masukan encoder: soal, kunci, jawaban sesuai jalur masing-masing.
- Semua skenario: ScalarMix dan attention, mean antarjendela, empat MLP hidden
  256/GELU/dropout 0,30/output linear dan attention antardimensi. S3 menambah
  proyeksi BGE 256 serta concat + alpha LMF rank 4. Tidak ada head/loss total.
- Final TEST S3: mean RMSE 0,319913; Pearson 0,524900; QWK 0,441157; AC2
  0,970685; 324/560 jawaban dengan seluruh trait tepat. Keunggulan atas S1
  tidak konsisten pada seluruh metrik. Satu seed dan riwayat penggunaan TEST
  membatasi klaim konfirmasi.
- **Streamlit adalah luaran lanjutan yang diminta, belum diimplementasikan.**
  Rancangan terdapat pada Bab III dan status bukti pada Bab IV. Gunakan model
  refit EMA S3 serta konfigurasi yang cocok; jangan melatih ulang atau membuat
  screenshot/hasil uji aplikasi fiktif. Saat aplikasi selesai, lengkapi bukti nyata.

[Rincian sumber, revisi, pemeriksaan, dan batas akses Instagram](../../SERAH_TERIMA_AI.md).
Bagian berikut dipertahankan sebagai riwayat konteks proposal dan eksperimen lama.


[Naskah proposal historis yang diserahkan penulis](PROPOSAL-MALIK-HARIYANTO-TANPA-NRMSE.docx) menjadi rujukan untuk rumusan masalah, hipotesis, dan rancangan awal penelitian. Naskah disimpan sesuai berkas kiriman. Gunakan catatan berikut saat membaca bagian metode yang masih menggambarkan rencana sebelumnya.

## Rumusan penelitian

- §1.2–1.3 menguji hipotesis bahwa gabungan RoBERTa Indonesia dan BGE-M3 memperbaiki prediksi skor esai argumentasi Bahasa Indonesia dibanding masing-masing encoder tunggal. Analisis juga membahas pola kesalahan terhadap skor guru pada isi, organisasi, kebahasaan, dan mekanik.
- §3.5–3.6 mendefinisikan S1 sebagai RoBERTa yang di-fine-tune, S2 sebagai BGE-M3 frozen, dan S3 sebagai gabungan keduanya. Rancangan S3 memproyeksikan fitur BGE 1.024→256 lalu menerapkan LayerNorm dan concat dengan 768 fitur RoBERTa. Naskah merancang MLP 256 unit, GELU, dan dropout yang sama untuk ketiga skenario.
- §3.7–3.8 merancang MSE pada target yang dinormalisasi ke 0–1, lima fold dalam data pengembangan, pemilihan hyperparameter sebelum evaluasi test, dan konfirmasi lintas seed. RMSE dan Pearson dihitung dari prediksi kontinu pada skala rubrik asli. QWK dan Gwet AC2 berbobot kuadratik memakai kategori rubrik.

## Data dan eksperimen

- Naskah masih menyebut rencana 300–400 esai dari satu sekolah, satu esai per siswa, dengan teks esai sebagai masukan. Untuk E13 reset, metadata evaluasi mencatat dataset semi-final dengan 1.340 jawaban, 1.070 development, 270 test, dan 134 kelompok. Masukannya adalah pertanyaan, kunci jawaban, dan jawaban siswa. Gunakan metadata run untuk mendeskripsikan data eksperimen. Identitas dan cakupan sekolah perlu dikonfirmasi saat merevisi naskah.
- E13 melaporkan skala isi 1–4 dan skala organisasi, kebahasaan, serta mekanik 1–2. Gunakan rubrik dan metadata eksperimen saat membaca empat metrik. Skor guru menjadi target.
- Gunakan konfigurasi notebook dan workbook evaluasi untuk mendeskripsikan resep yang benar-benar dijalankan. Misalnya, E13 memakai satu seed pelatihan dan head per trait berukuran 64, sedangkan naskah merancang konfirmasi tiga seed dan MLP 256. [Katalog eksperimen multi-trait](../../eksperimen/03_tiga_input_multi_trait/README.md)

## Status eksperimen per 24 November 2026

- **E17C adalah jalur aktif repository.** S3 memakai RoBERTa 768 dimensi full fine-tuning dan BGE-M3 1.024 dimensi frozen. Fitur BGE diproyeksikan ke 256 dimensi, lalu di-concat dengan RoBERTa menjadi 1.024 dimensi. Head bersama memakai Linear 256, GELU, dropout 0,1, dan empat output. Kontrol E14 S3 menggunakan dropout 0,2. E17C tidak memakai cosine similarity.
- **E17-A** merupakan eksperimen partial fine-tuning: embedding dan delapan layer bawah RoBERTa frozen, empat layer atas trainable.
- **E17-B** mempertahankan partial fine-tuning E17-A dan menguji tempered LDS khusus loss Isi. PR #1 masih draft; belum ada klaim full GPU training atau peningkatan akurasi.
- **E18A** dinonaktifkan. Jalur BGE relevance/cosine tidak digunakan untuk eksperimen aktif.
- Status notebook/kode tidak sama dengan hasil. Hasil E17C perlu diverifikasi melalui training GPU, CV, refit, test, dan ekspor workbook/ZIP sebelum dilaporkan.

## Implikasi untuk pengembangan S3

Konfigurasi Colab seri reset menjadi acuan eksperimen. E14 mengikuti resep E13, termasuk maksimal 25 epoch, patience 5, dan satu refit per skenario. Tabel hyperparameter di naskah yang masih berkembang digunakan untuk konteks penelitian. Catatan LR A/B di workbook brainstorming mendokumentasikan rancangan E14 sebelum koreksi ini.

Pertahankan S1 dan S2 sebagai pembanding pada split yang sama. Gunakan S3 concat sebagai pembanding untuk perubahan fusion dan hyperparameter. Pilih konfigurasi melalui data development, laporkan empat metrik per trait, dan bedah kesalahan pada skor rendah. Untuk teknologi baru, gunakan rujukan yang langsung membahas AES multi-trait, terbit dalam lima tahun terakhir, dengan status Scopus Q1–Q3 atau SINTA 1–2 yang sudah diverifikasi. Catat setiap perubahan dari rancangan naskah agar hasil bisa ditelusuri ke konfigurasi run.

## Acuan referensi

- [Acuan Referensi Pertama: Brainstorming AES Multi-Trait](Brainstorming_Referensi_AES_MultiTrait.xlsx)
- [Acuan Referensi Kedua: evaluasi E17-A/E17-B/E17C, status E18A, roadmap, dan daftar pustaka](Acuan_Referensi_2_AES_E17A_E17B_E17C.md)
