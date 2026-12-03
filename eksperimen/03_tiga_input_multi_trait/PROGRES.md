# Progres eksperimen multi-trait

## 3 Desember 2026 · Hasil final E50 dari ZIP

Rasio kelas1:2 **1,5** terpilih dari OOF: macroQWK4 **0,541953** (kontrol0,531715). Selesai15CV/172epoch, refit6epoch, test540jawaban. TestmacroQWK4 **0,418662**, NRMSE4 **0,255335**, accuracy **1823/2160=84,3981%**, joint313/540. Evaluasi utama tetap empat trait per jawaban.

E48testmacroQWK4 0,434555/NRMSE4 0,249730/1824benar; E50 belum mengungguli secara menyeluruh. Skor1binary benar tetap72, skor2salahjadi1 naik73→80. Tabelchat7191/8592 dan0,531715 ternyata kontrolE50. Seluruh metrik utama dihitung ulang dari prediksi dan cocok. OOFpostselection/testlamaeksploratif; tidak memilih ulang dari test.

[Analisis](../../docs/skripsi/bukti/e50/ANALISIS_HASIL.md) · [Agregat aman](output/checkpoints/E50.json). ZIP/workbook/prediksi individu/bobot tetap privat. Keputusan eksperimen berikut: satu perubahan per langkah. Preplanfusion belum implementasi.

## 3 Desember 2026 · Pembaruan log dan OOF E50 dari chat

Tabel OOF2148 yang ditempel: macroQWK4 **0,531715**, NRMSE4 **0,246202**, accuracy **7191/8592=83,6941%**, joint1120/2148. Identitas kandidat tidak tercantum; belum ZIP E50 lengkap dan belum hasil test/refit akhir yang diaudit. Log sebelumnya berhenti dengan KeyboardInterrupt pada fold4 kontrol setelah fold1–3 selesai; tabel berikutnya menunjukkan progres lebih lanjut.

Evaluasi utama pertrait/perjawaban, bukan total100. RMSEmentah dibedakan dari NRMSE rentang3/1/1/1 dan kategori pembulatan. [Rekap seluruh pembaruan chat](../../docs/skripsi/bukti/e50/UPDATE_CHAT_2026-12-03.md) · [Preplan fusion, belum implementasi](../../docs/skripsi/bukti/PREPLAN_FUSION_AES.md).

## 3 Desember 2026 · E50 kode tersedia, hasil E49 diaudit

E49 kalibrasiCPU: macroQWKtest0,434555→0,421495, accuracy84,44%→82,87%.
Recall1naik +12benar, tetapi +46salah skor2; bukan pengganti menyeluruh E48.
[Analisis](../../docs/skripsi/bukti/e49/ANALISIS_HASIL.md).

[E50 weightedMSE](notebooks/AES_Reset_E50_S3_WeightedMSE_QWK_PerTrait_GPU.ipynb)
menguji rasio kelas1:2 pada tiga traitbinary: kontrol[1,2;1;1], kandidat1,5dan2.
Semua model kini memilih epoch/kandidat dengan macroQWK empat trait perjawaban,
tieNRMSE4; kontrol dilatih ulang,15fitCV+1refit/test. Dataset/rubrik GitHub,
tanpaZIP lama. Bobot dihitungtrainfold saja; subtotalλ0,50 tetapditraining,
total100tambahan tidakmasukseleksi. Belumhasil penelitianGPU E50.
[Rancangan/batas](../../docs/skripsi/bukti/e50/RANCANGAN_DAN_VERIFIKASI.md).

## 3 Desember 2026 · E48 hasil aktual

Delapan konfigurasi/40fitCV,411epoch padaTeslaT4; satu refit4epoch/test540.
Kontrol OOFnormalized5RMSE0,228224754 tetapmenang; tujuhtrialbaru tidak
mengalahkanobjective. Trial6 QWK0,528104 lebihbaik kontrol0,521772, tetapi
RMSE0,229478478 lebihburuk; belumditest. Tidakmenggantiobjective sesudahhasil.
Testkontrol normalized5RMSE≈0,235277627,macroQWK0,434555; correct1824/2160
=84,44%,hanya+1skor dariE47. Joint315vs317. HardwareT4vsL4 dan epochrefit4vs6
berbeda, sehingga gain testtidakdiklaim efekBayesianoptimization. Bootstrap
clusterpaired95%deltaNRMSEtest[-0,007335;0,000011] melintasi0.
Subtotal sumtraitRMSE0,923108 vshead0,991679; total100sum4,971356 vshead5,794581.
[Agregat aman E48](output/checkpoints/E48.json). Workbook/ID/prediksi tetapprivat.

## 2 Desember 2026 · E47 selesai, E48 kode tersedia

E47:2688jawaban empat sekolah;2148development/540test, lima fold bersama.
Enam kandidat selesai CV, tiga skenario refit/test; runtime tercatat NVIDIA L4.
Kontrol S3 OOF normalized5RMSE0,227995425; lambda subtotal0,50 terpilih0,227205485.
LoRA0,227644920; tanpa fusionLN0,228556886. Perbedaan global kecil.
Test S3 normalized5≈0,238846 vsS1≈0,242364; bootstrapkelompok melintasi0.
Empat trait benar serentak317/540 vsS1 300/540; menambah syarat headsubtotal
benar membuat244vs260. Total100 S3 sumtraitRMSE5,117178 vshead6,057501.
Arsip hanya agregat: [E47.json](output/checkpoints/E47.json). Data prediksi
individual/workbook asli tetap privat. Hasil lama1340jawaban bukan pembanding
numerik langsung dengan data baru. Catatan24November di bawah merupakan riwayat.

E48 disetujui: [TPE S3](notebooks/AES_Reset_E48_S3_Bayesian_MultiTrait_Total_GPU.ipynb),
delapan konfigurasi termasukkontrol,empat hyperparameter,35CVbaru atau40jika
runtimebeda membutuhkan kontrolfresh. Satu refit/test; belumhasil penelitian.
Pemilihan development saja; OOF postHPO dan holdout E47 yang sudahditinjau
tidak diklaim evaluasi independen baru. E49 belum diimplementasikan.

## Hasil historis E1–E4 reset

Keempat eksperimen telah selesai training dan evaluasi pada Tesla T4; hasil diambil dari workbook pengguna. Dataset sama: 1.340 jawaban, 134 kelompok, 10 soal; development 1.070/test 270. Keanggotaan split dan lima fold dicocokkan langsung, tidak hanya hash metadata. RMSE test dihitung ulang dari prediksi dan cocok. E3/E4 diverifikasi terhadap checksum seluruh pecahan dan manifest.

E4 terbaik nominal: CV 0,425284/test 0,466443. E2 CV 0,425449/test 0,466544 tetap kontrol; perbaikan test E4 hanya 0,000101 poin (0,022%), belum bukti keunggulan yang meyakinkan dari satu run. E3 CV 0,425778/test 0,472422; membantu kebahasaan/mekanik tetapi mengorbankan isi/organisasi. E1 CV 0,426831/test 0,468598.

| Trait | RMSE E2 | RMSE E3 | RMSE E4 |
| --- | ---: | ---: | ---: |
| Isi | 0,667898 | 0,693697 | 0,667114 |
| Organisasi | 0,328005 | 0,335481 | 0,328252 |
| Kebahasaan | 0,417080 | 0,406660 | 0,417389 |
| Mekanik | 0,378184 | 0,365508 | 0,378514 |

E3 best epoch 3/5/5/3/5; E4 2/10/5/3/5. Refit keduanya 5 epoch. Loss training turun sementara validasi memburuk setelah checkpoint terbaik, konsisten dengan overfitting. Menambah patience saja belum didukung hasil.

Attention E4 aktif: diagonal 0, baris berjumlah 1, norma regresor konteks dari 0 menjadi 0,0176–0,0189. Prediksi berubah rata-rata 0,00372 poin dari E2. Ini inspeksi checkpoint final, bukan penjelasan kausal atau OOF.

Skor rendah masih sulit dikenali. Organisasi skor 1 dikenali E2 11/35, E3 9/35, E4 11/35; kebahasaan 19/70, 22/70, 20/70; mekanik 19/56, 24/56, 19/56. Ini menjadi alasan menguji penanganan distribusi skor timpang dengan bobot yang dihitung hanya dari training fold.

## Status terbaru · 24 November 2026

### Jalur aktif: E17C concat + dropout 0,1

Notebook E17C ditambahkan ke branch default agar tautan jalur aktif tidak hanya menunjuk ke branch eksperimen. Konfigurasi yang tercantum di notebook:

- S3 saja; input soal, kunci jawaban, dan jawaban siswa.
- RoBERTa 768 dimensi di-fine-tune penuh; BGE-M3 1.024 dimensi frozen.
- BGE diproyeksikan 1.024→256 dan dinormalisasi; hasilnya di-concat dengan RoBERTa menjadi 1.024 dimensi.
- MLP bersama 256 unit, GELU, dropout 0,1, dan empat output.
- MSE pada target rubrik 0–1; loss relasi antartrait 0.
- Lima fold, maksimum 25 epoch, patience 5, train seed 42, split seed 2026, effective batch 8, microbatch 1.
- Kontrol E14 S3 memakai dropout MLP 0,2. Perubahan E17C yang dirancang adalah dropout 0,2→0,1; tetapi E17C dan E17-A/B tidak boleh dianggap satu rangkaian ablation yang identik karena strategi fine-tuning berbeda.

**Status bukti:** notebook/kode tersedia. Belum ada workbook hasil E17C yang dapat diverifikasi pada branch repository yang diperiksa. Jangan menyatakan E17C sudah lolos full training, test, atau ekspor.

### E17-A dan E17-B tetap eksperimen terpisah

- E17-A memakai partial fine-tuning: embedding dan delapan layer bawah RoBERTa frozen; empat layer atas trainable.
- E17-B mempertahankan konfigurasi E17-A dan mengubah loss Isi menjadi tempered LDS inverse-square-root (power 0,5). Tiga loss trait lain tetap MSE biasa. Bobot dihitung dari indeks training pada setiap fit; validasi dan test tidak berbobot.
- E17-B berada pada branch `codex/e17b-isi-tempered-lds`; PR #1 masih draft. Synthetic preflight dan inspeksi kode bukan bukti training GPU atau peningkatan akurasi.

### E18A dinonaktifkan

E18A BGE relevance/cosine tidak menjadi jalur aktif. README repository mengarahkan pengembangan ke E17C concat tanpa cosine similarity. Branch E18A dipertahankan sebagai riwayat, bukan digabungkan ke jalur aktif.

## Keputusan dan batas interpretasi

1. Jalankan E17C pada T4 dan verifikasi lima fold, refit, test, workbook, manifest, dan ZIP sebelum menulis hasil.
2. Bandingkan E17C dengan E14 S3 pada split yang sama. Fokus pada RMSE OOF gabungan/per trait, Pearson, QWK, Gwet AC2, confusion matrix, serta deteksi skor rendah.
3. E17-B adalah alternatif untuk masalah kelas Isi yang timpang. Perbandingannya terhadap E17C bukan ablation satu faktor karena E17-B memakai partial fine-tuning, sedangkan E17C full fine-tuning.
4. Jangan memakai test untuk memilih hyperparameter berulang kali. Hasil satu seed tidak membuktikan signifikansi statistik.
5. Identitas, teks jawaban siswa, dan vektor besar tetap privat; hanya hasil yang sudah dianonimkan yang boleh dipublikasikan.

[Notebook E17C](notebooks/AES_Reset_E17C_S3_Concat_Dropout01_Native_Learnable_GPU.ipynb) · [Katalog eksperimen](README.md) · [Acuan Referensi Kedua](../../docs/skripsi/Acuan_Referensi_2_AES_E17A_E17B_E17C.md)
