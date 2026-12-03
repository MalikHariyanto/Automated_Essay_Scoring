# E53: gated concatenation dan router khusus tiap trait

Pengguna meminta dua pembaruan sekaligus dalam satu kode. E53 menjalankan
**satu konfigurasi gabungan**, bukan dua kandidat. Lima fit CV dan satu refit
melatih model baru, input dataset dan rubrik GitHub otomatis seperti E51.

## Komponen dan hipotesis

| Komponen | E48 | E53 | Hipotesis |
|---|---|---|---|
| Fusion encoder | Concat RoBERTa768 + BGE256 | Gated concat dengan softmax dua sumber | Bobot sesuai jawaban dapat membantu saat reliabilitas fitur berbeda |
| Router fusion | Tidak ada | Empat router independen, Linear1024→2 per trait | Isi dan mekanik tidak harus belajar aturan pemilihan encoder yang sama |
| Awal fusion | Concat | Logit nol, 2×0,5 → persis concat | Fungsi awal dipertahankan sebelum model mempelajari gate |
| Parameter tambahan | 0 | 8200 | Kapasitas kecil tetapi masih berisiko overfit |
| Loss subtotal | Head dan lambda0,50 | Tetap | Mempertahankan tugas bantu yang diminta pengguna |
| Seleksi | E48 objective RMSE lima output | QWK empat trait, tie RMSE relatif seperti E51/kontrol E50 | Selaras dengan fokus evaluasi utama; perubahan protokol harus dicatat |

Hyperparameter, EMA, WD, warmup, backbone, split dan loss kelas mengikuti
kontrol E48/E51. Tambahan consistency E52 tidak diadopsi. Gate mengikuti LR
grup pooling_norm; daftar LR aktual tersedia di workbook riwayat.

## Dasar paper dan batas bukti

Jiong Wang dan Shengquan Yu (2025). *Improving Prompt Generalization for
Cross-prompt Essay Trait Scoring from the Scoring-invariance Perspective*.
Findings of EMNLP 2025, 2633–2646.
DOI: [10.18653/v1/2025.findings-emnlp.142](https://aclanthology.org/2025.findings-emnlp.142/).

Ada pada `Brainstorming_Referensi_AES_MultiTrait.xlsx`, Identitas Paper WAN,
serta `Register_Bukti_AES_MultiTrait.xlsx`, Paper dan indeks WAN. Bukti yang
tercatat adalah metadata/abstrak penerbit mengenai routing per trait.
Akses ulang penerbit gagal HTTP403, termasuk percobaan akses yang disetujui.
**Kuartil Q1–Q3 belum terverifikasi.** Jangan menyebut E53 sudah memenuhi
syarat paper inti pengguna. Ini implementasi eksploratif yang dapat ditinjau,
bukan dasar final skripsi yang telah lolos filter indeks.

Paper mendasari konsep routing menurut trait. Empat Linear1024→2, penggunaan
dua encoder Indonesia, faktor2, nol awal, dan seluruh nilai hyperparameter
adalah adaptasi proyek, bukan resep yang diverifikasi dari full paper.

## Output dan pembacaan

`Hasil_AES_Reset_E53_04_05.zip`: Excel04, Excel05 dan manifest.
Metrik utama per trait memakai semua pasangan skor guru/prediksi per jawaban;
ringkasan macro bukan metrik atas rata-rata skor guru. NRMSE memakai rentang
3/1/1/1. Subtotal/total100 terpisah sebagai tambahan. `Audit Fusion` berisi
mean/std/min/max bobot RoBERTa untuk masing-masing trait dan fold.

E51 ZIP yang diterima hanya `E51_weighted`: test QWK0,412399,
NRMSE0,253349. E52 hanya consistency: QWK0,399734, NRMSE0,253397.
Keduanya belum mengalahkan E48. Gated belum ada hasil penelitian yang diterima.
OOF digunakan memilih epoch; holdout lama sudah dilihat, sehingga hasil
lanjutan eksploratif. Dua perubahan bersamaan tidak mengisolasi sebab kenaikan.

## Verifikasi sebelum publikasi

`scripts/check_reset_e53.py`: kompilasi semua cell, checksum dan mirror;
gate awal identik concat; 8200 parameter; gradien hanya router trait aktif;
router berbeda dapat menghasilkan gate berbeda; forward/backward model
RoBERTa acak, dua epoch CPU dan EMA; lima fold fixture, seleksi terkunci dan
ekspor Excel/ZIP. Lulus. Ini pengujian perangkat lunak, bukan hasil pretrained
GPU atau bukti kenaikan metrik penelitian.
