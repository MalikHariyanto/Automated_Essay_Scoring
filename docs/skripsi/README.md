# Dua paper lengkap: Wang & Yu dan Doi dkk.

[Perbandingan untuk target Organisasi/Kebahasaan ≥0,50](bukti/e48/PERBANDINGAN_DUA_PAPER_DAN_ARAH_TREATMENT.md).
Full-PDF telah dibaca. Temuan penting: TCLsendiri menurunkanOrg/Lang;
Doi meningkatkanholistik tetapigrammarauxiliary hampirnol. BelumtrainingE57.

# E48 dan rencana setelah melewati E56

[Seluruh metrik E48, jumlah prediksi benar dan hipotesis kandidat GroupDRO](bukti/e48/EVALUASI_ULANG_DAN_RENCANA_SETELAH_SKIP_E56.md).
Pengguna melewati E56; belum ada hasil E56 dan belum ada training E57 baru.

# Audit riwayat hipotesis multi-trait E1–E56

[Hasil dan arah berikutnya](bukti/audit_hipotesis/HASIL_AUDIT_DAN_ARAH_BERIKUTNYA.md) ·
[Register64 kasus dengan sumber](bukti/audit_hipotesis/REGISTER_HIPOTESIS_E1_E56.md).
Sebelum menamai metode baru, cocokkan mekanisme dengan riwayat ini. Audit
sumber tidak berarti semua kode mempunyai hasil run. E56 belum ada hasil,
acuan belajar tetap E48. Status terbaru di SERAH_TERIMA_AI.md default.

# Status terbaru E54 dan serah terima · 4 Desember 2026

E54 sudah selesai, kandidat CE kalah OOF (0,526158 vs kontrol0,528981).
Test kontrol QWK4 0,407270/NRMSE4 0,253557; E48 tetap acuan.
Test kandidat CE tidak tersedia. Bagian lama tentang E54 belum ada hasil
adalah riwayat sebelum unggahan final. Baca SERAH_TERIMA_AI.md default dan
[analisis E54](bukti/e54/ANALISIS_HASIL.md) serta
[rekap seluruh chat](bukti/e54/REKAP_SELURUH_CHAT_2026-12-04.md).
E55/E56 belum ada hasil pada chat ini. Aturan improvement berikutnya satu
resep S3; acuan materi belajar tetap E48_00_control.

# Konteks penelitian AES multi-trait

**Hasil ZIP E50 sudah diaudit (3 Desember 2026):** rasio1,5 terpilih OOF macroQWK4 0,541953; refit6epoch, test540jawaban. Test macroQWK4 **0,418662**, NRMSE4 **0,255335**, benar **1823/2160=84,3981%**. Dibanding E48, skor1 binary benar tetap72 dan skor2 salahjadi1 naik73→80; belum peningkatan menyeluruh. [Analisis lengkap](bukti/e50/ANALISIS_HASIL.md). Tabelchat0,531715/7191benar kini teridentifikasi sebagai kontrolE50, bukan pemenang. OOF post-selection dan testlama eksploratif. Tidakmengubah training/ambang/skor guru.

**Riwayat sebelum ZIP E50 diterima:** [Rekap keputusan, hasil OOF E50 yang ditempel, evaluasi dan resume](bukti/e50/UPDATE_CHAT_2026-12-03.md). E50 sudah menghasilkan log GPU dan tabel OOF2148; kandidat tabel belum diketahui, ZIP lengkap dan hasil test E50 belum diterima. Evaluasi utama empat trait per jawaban; total siswa tambahan.

**Preplan fusion, 3 Desember 2026:** [Peta kandidat dan protokol eksperimen](bukti/PREPLAN_FUSION_AES.md).
Concat saat ini sebagai kontrol; prioritas sum, weighted sum dan gated fusion,
kemudian Hadamard/low-rank/FiLM. Alignment dimensi memerlukan kontrol tersendiri.
Ini rencana awal, belum implementasi atau perubahan pada E50.

**E50, 3 Desember 2026:** [Notebook S3 weighted MSE](../../eksperimen/03_tiga_input_multi_trait/notebooks/AES_Reset_E50_S3_WeightedMSE_QWK_PerTrait_GPU.ipynb).
Tiga resep rasio kelas,15fitCVbaru dan1refit. Early stopping/seleksi maksimum
QWK empat trait per jawaban; subtotal/total100 hanya tambahan. Dataset/rubrik
GitHub otomatis, tanpa ZIP lama. [Rancangan dan verifikasi](bukti/e50/RANCANGAN_DAN_VERIFIKASI.md).
Belum hasil GPU E50; OOF dipakai seleksi dan holdout lama eksploratif.

**Hasil E49, 3 Desember 2026:** [Analisis hasil kalibrasi](bukti/e49/ANALISIS_HASIL.md).
Macro QWK test turun 0,434555 → 0,421495; accuracy 84,44% → 82,87%.
Recall skor 1 naik, tetapi tambahan kesalahan skor 2 lebih besar. RMSE/Pearson
dan total100 tetap. E49 bukan pengganti menyeluruh E48; OOF dipakai fitting
kalibrator dan holdout lama bersifat eksploratif. [Agregat aman E49](../../eksperimen/03_tiga_input_multi_trait/output/checkpoints/E49.json).

**E49, 3 Desember 2026:** [Notebook kalibrasiambangCPU](../../eksperimen/03_tiga_input_multi_trait/notebooks/AES_Reset_E49_S3_Kalibrasi_Ambang_CPU.ipynb), tanpa trainingbaru. Dataset/rubrik GitHub,ZIPE48Drive. Tiga ambang dariOOF dikunci sebelumtest; RMSE/Pearson/Isi/subtotal tetap. OOF adalahfitkalibrator, testlama eksploratif. [Rancangan/verifikasi](bukti/e49/RANCANGAN_DAN_VERIFIKASI.md).

**2 Desember 2026 — E48:** [Notebook tuning Bayesian S3](../../eksperimen/03_tiga_input_multi_trait/notebooks/AES_Reset_E48_S3_Bayesian_MultiTrait_Total_GPU.ipynb),
delapan konfigurasi termasuk kontrol E47 lambda0,50; lima fold sama, empat
hyperparameter training. Dataset/rubrik otomatis dari GitHub; ZIP E47 dicari di Drive. S1/S2 tidak dilatih
ulang; satu refit/test setelah seleksi. [Rancangan dan batas](bukti/e48/RANCANGAN_DAN_VERIFIKASI.md).
Hasil E48 sudah diaudit 3 Desember: kontrol tetap menang objective OOF,
accuracytest84,44% hanya+1skor vsE47; belum bukti gain akibatHPO.
[Agregat E48](../../eksperimen/03_tiga_input_multi_trait/output/checkpoints/E48.json).
Hasil GPU E47 sudah diterima dan diperiksa:
S3 lambda0,50 terpilih OOF0,227205485; subtotal penjumlahan lebih baik daripada
head langsung. [Agregat aman E47](../../eksperimen/03_tiga_input_multi_trait/output/checkpoints/E47.json).
Test E47 sudah ditinjau; perbandingan holdout berikutnya bersifat eksploratif.

**E47 tersedia:** [Notebook S1/S2/S3 dengan lima keluaran](../../eksperimen/03_tiga_input_multi_trait/notebooks/AES_Reset_E47_S1S2S3_MultiTrait_Total_GPU.ipynb). Pengguna memilih eksklusi dua jawaban berskor0 di Colab:2688jawaban,269siswa. [Provenance dan rancangan](bukti/e47/RANCANGAN_DAN_VERIFIKASI.md). Hasil CV/refit/test sudah diaudit 2 Desember; naskah lama tidak otomatis diberi hasil E47.

**Dataset acuan terbaru:** [Dataset_AES_4Sekolah.xlsx](../../datasets/penelitian/Dataset_AES_4Sekolah.xlsx), **269 siswa / 2.690 jawaban / empat sekolah**, ditetapkan penulis 1 Desember 2026. [Asal data, skor nol, dan batas penggunaan](../../datasets/penelitian/README.md). Hasil dan naskah E41 di bawah masih memakai data lama; hasil E47 pada dataset gabungan sudah diaudit 2 Desember 2026.

**Status 1 Desember 2026:** naskah membandingkan S1/S2/S3; metode S3 memakai implementasi E41 sebagai metode final. Hasil CV tersedia, sedangkan refit dan test S3 belum dijalankan. E45 MoE dan E46 sudah dianalisis dan tidak menggantikan metode final tersebut. Baca [rekap penelitian dan status terakhir](KONTEKS_PENELITIAN_AES_MULTI_TRAIT.md).

- Skripsi revisi: [Word](Skripsi-Malik-Revisi.docx) · [PDF](Skripsi-Malik-Revisi.pdf). Label eksperimen dihapus dari naskah; tema dan susunan tiga diagram mengikuti gambar semula. Angka hasil tetap sesuai bukti yang tersedia.
- [Notebook lanjutan refit, test, dan prediksi](../../eksperimen/03_tiga_input_multi_trait/notebooks/AES_Reset_E41_Lanjut_Refit_Test_Prediksi_GPU.ipynb): empat input, tanpa CV ulang, satu refit 7 epoch pada 1.070 jawaban development, kemudian test 270 jawaban. [Bukti pemeriksaan teknis dan batasnya](bukti/e41_final/RANCANGAN_DAN_VERIFIKASI.md).
- [Register bukti dan konfigurasi](Register_Bukti_AES_MultiTrait.xlsx).

## Konteks rancangan awal dan riwayat

[Proposal asli penulis](PROPOSAL-MALIK-HARIYANTO-TANPA-NRMSE.docx) dan catatan di bawah mendokumentasikan rancangan awal serta eksperimen historis. Untuk metode naskah saat ini, gunakan skripsi revisi dan rekap terbaru di atas.

## Rumusan penelitian

- §1.2–1.3 menguji hipotesis bahwa gabungan RoBERTa Indonesia dan BGE-M3 memperbaiki prediksi skor esai argumentasi Bahasa Indonesia dibanding masing-masing encoder tunggal. Analisis juga membahas pola kesalahan terhadap skor guru pada isi, organisasi, kebahasaan, dan mekanik.
- §3.5–3.6 mendefinisikan S1 sebagai RoBERTa yang di-fine-tune, S2 sebagai BGE-M3 frozen, dan S3 sebagai gabungan keduanya. Rancangan S3 memproyeksikan fitur BGE 1.024→256 lalu menerapkan LayerNorm dan concat dengan 768 fitur RoBERTa. Naskah merancang MLP 256 unit, GELU, dan dropout yang sama untuk ketiga skenario.
- §3.7–3.8 merancang MSE pada target yang dinormalisasi ke 0–1, lima fold dalam data pengembangan, pemilihan hyperparameter sebelum evaluasi test, dan konfirmasi lintas seed. RMSE dan Pearson dihitung dari prediksi kontinu pada skala rubrik asli. QWK dan Gwet AC2 berbobot kuadratik memakai kategori rubrik.

## Data dan eksperimen

- Naskah masih menyebut rencana 300–400 esai dari satu sekolah, satu esai per siswa, dengan teks esai sebagai masukan. Untuk E13 reset, metadata evaluasi mencatat dataset semi-final dengan 1.340 jawaban, 1.070 development, 270 test, dan 134 kelompok. Masukannya adalah pertanyaan, kunci jawaban, dan jawaban siswa. Gunakan metadata run untuk mendeskripsikan data eksperimen. Identitas dan cakupan sekolah perlu dikonfirmasi saat merevisi naskah.
- E13 melaporkan skala isi 1–4 dan skala organisasi, kebahasaan, serta mekanik 1–2. Gunakan rubrik dan metadata eksperimen saat membaca empat metrik. Skor guru menjadi target.
- Gunakan konfigurasi notebook dan workbook evaluasi untuk mendeskripsikan resep yang benar-benar dijalankan. Misalnya, E13 memakai satu seed pelatihan dan head per trait berukuran 64, sedangkan naskah merancang konfirmasi tiga seed dan MLP 256. [Katalog eksperimen multi-trait](../../eksperimen/03_tiga_input_multi_trait/README.md)

## Resep historis per 24 November 2026

- **E17C adalah pembanding historis.** S3 memakai RoBERTa 768 dimensi full fine-tuning dan BGE-M3 1.024 dimensi frozen. Fitur BGE diproyeksikan ke 256 dimensi, lalu di-concat dengan RoBERTa menjadi 1.024 dimensi. Head bersama memakai Linear 256, GELU, dropout 0,1, dan empat output. Kontrol E14 S3 menggunakan dropout 0,2. E17C tidak memakai cosine similarity.
- **E17-A** merupakan eksperimen partial fine-tuning: embedding dan delapan layer bawah RoBERTa frozen, empat layer atas trainable.
- **E17-B** mempertahankan partial fine-tuning E17-A dan menguji tempered LDS khusus loss Isi. PR #1 masih draft; belum ada klaim full GPU training atau peningkatan akurasi.
- **E18A** dinonaktifkan. Jalur BGE relevance/cosine tidak digunakan untuk eksperimen aktif.
- Status notebook/kode tidak sama dengan hasil. Hasil E17C perlu diverifikasi melalui training GPU, CV, refit, test, dan ekspor workbook/ZIP sebelum dilaporkan.

## Acuan eksperimen historis

[Dashboard progres](progres/Progress_AES_MultiTrait.html) · [Pratinjau flowchart](progres/Progress_AES_MultiTrait.png)

E21-B pernah menjadi acuan test S3 untuk implementasi historis; hasilnya tidak mengisi test metode final. E23 seed 43 merupakan kandidat historis bobot loss isi 2×. Status konfirmasi seed 44 dan konfigurasi efektif ada di [register bukti](Register_Bukti_AES_MultiTrait.xlsx).

## Implikasi untuk pengembangan S3

Konfigurasi Colab seri reset menjadi acuan eksperimen. E14 mengikuti resep E13, termasuk maksimal 25 epoch, patience 5, dan satu refit per skenario. Tabel hyperparameter di naskah yang masih berkembang digunakan untuk konteks penelitian. Catatan LR A/B di workbook brainstorming mendokumentasikan rancangan E14 sebelum koreksi ini.

Pertahankan S1 dan S2 sebagai pembanding pada split yang sama. Gunakan S3 concat sebagai pembanding untuk perubahan fusion dan hyperparameter. Pilih konfigurasi melalui data development, laporkan empat metrik per trait, dan bedah kesalahan pada skor rendah. Untuk teknologi baru, gunakan rujukan yang langsung membahas AES multi-trait, terbit dalam lima tahun terakhir, dengan status Scopus Q1–Q3 atau SINTA 1–2 yang sudah diverifikasi. Catat setiap perubahan dari rancangan naskah agar hasil bisa ditelusuri ke konfigurasi run.

## Acuan referensi

- [Register bukti AES multi-trait](Register_Bukti_AES_MultiTrait.xlsx) menghubungkan paper, bukti indeks, angka lokal, versi notebook, dan keluaran terverifikasi. [Arsip checkpoint agregat](../../eksperimen/03_tiga_input_multi_trait/output/checkpoints/README.md)

- [Acuan Referensi Pertama: Brainstorming AES Multi-Trait](Brainstorming_Referensi_AES_MultiTrait.xlsx)
- [Acuan Referensi Kedua: evaluasi E17-A/E17-B/E17C, status E18A, roadmap, dan daftar pustaka](Acuan_Referensi_2_AES_E17A_E17B_E17C.md)
