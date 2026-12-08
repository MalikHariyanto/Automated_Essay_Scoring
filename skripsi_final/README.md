## Buku HTML Spider · kode linear terbaru

[Unduh satu paket duaHTML + dua notebook](../downloads/Paket_Belajar_AES_Empat_Trait.zip).
EkstrakseluruhZIP, buka Belajar_Kode_AES_Empat_Trait.html untukconcat atau
Belajar_Kode_AES_Residual_LMF.html untukresidualLMF. FormatSpider/stickynote/fullscreen
mengikuti bukuE48; source mengikuti notebookcheckpointDrive commit7287f04.
Keduabuku menjelaskan empatheadlinear, tanpaencoderRubrik/headtotal, macro4trait,
LMF dan cara reconnectDrive. Hasilpenelitian menyusul. HTML bekerjaoffline.

## Checkpoint Google Drive · versi terbaru 8 Desember 2026

Kedua notebook linear di bawah sekarang menyimpan bobot terbaik, prediksi, riwayat
serta pemeriksaan hash setelah setiap fold langsung ke
`MyDrive/AES_Empat_Trait_Linear/<nama notebook>/`.
Setelah reconnect, buka notebook yang sama, mount Drive, lalu Run all; fit yang
sudah selesai dimuat dan dilewati. Fold yang terputus diulang dari awal fold itu.
Ini bukan checkpoint optimizer tengah epoch. Paket ZIP kode sudah diperbarui.

## Terbaru · dua model empat trait linear · 8 Desember 2026

- [Kode 1: concat, empat head linear](notebook/AES_Kode_1_Concat_Empat_Head_Linear.ipynb).
- [Kode 2: concat + residual LMF, empat head linear](notebook/AES_Kode_2_Residual_LMF_Empat_Head_Linear.ipynb).
- [Unduh dua notebook dalam satu ZIP](../downloads/AES_Dua_Kode_Linear_Concat_dan_Residual_LMF.zip).

Kedua notebook memakai S1 RoBERTa, S2 BGE frozen dan S3 dua jalur encoder;
ScalarMix/attention/mean window, empat MLP256/GELU/keluaran linear. Tidak ada sigmoid
atau head/loss skor total. Rubrik hanya acuan kategori, bukan teks input encoder.
Metrik utama per trait dan rata-rata empat trait; RMSE poin serta normalisasi terpisah.
Kode2 mengubah hanya fusion S3 menjadi concat+alpha×LMF rank4. Hasil belum tersedia.

Gunakan runtime GPU baru dan jalankan 14 cell berurutan. Seluruh hasil S1/S2/S3 tiap
notebook otomatis dikemas menjadi satu ZIP dengan satu download. Lulus uji teknis CPU
sintetis sampai CV/refit/TEST/Excel/ZIP; belum full training pretrained GPU.
[Keputusan dan verifikasi terbaru](../SERAH_TERIMA_AI.md).

---

# Kode final skripsi AES

[Buka notebook di Colab](https://colab.research.google.com/github/MalikHariyanto/Automated_Essay_Scoring/blob/codex/skripsi-final-e48/skripsi_final/notebook/AES_Final.ipynb) · [Download notebook](https://github.com/MalikHariyanto/Automated_Essay_Scoring/raw/refs/heads/codex/skripsi-final-e48/skripsi_final/notebook/AES_Final.ipynb)

Pilih runtime GPU di Colab dan jalankan berurutan. Setiap section memuat kode dan pemanggilan prosesnya. Dataset dan rubrik otomatis diambil dari `input/`; tidak ada upload wajib atau mount Drive.

## Dua file input

| File | Isi |
|---|---|
| [Dataset_AES.xlsx](input/Dataset_AES.xlsx) | **Dataset asli 2.690 jawaban**, termasuk dua record berskor nol; soal, kunci jawaban dan jawaban siswa sudah di dalamnya. |
| [Rubrik_AES.xlsx](input/Rubrik_AES.xlsx) | File rubrik arsip yang sama dengan input E48. |

Kedua file disalin byte-identik dari sumber GitHub commit `8f1fd236b9b53dd08e0547914dc39bb1ab312e79`. Dataset SHA256 `9889f3e4046a87af89a2477648016fbf1ccb41051054cde45e55b152d4b341ad`; rubrik SHA256 `5e36066dfa31d8b158bd54a14211046099ea752ef6f1156866f4c6a34ecf87e3`. Notebook memakai commit input terkunci, bukan file yang dapat berubah diam-diam.

**Tidak ada baris yang dihapus dari file input.** Kode memvalidasi label sebelum pembagian data dan memisahkan dua skor nol yang belum terverifikasi untuk protokol kategori aktif. Semua269siswa menyerahkan10jawaban; setelah penyaringan,267siswa memiliki10jawaban yang dianalisis dan2siswa memiliki9jawaban yang dianalisis. Record asli dan alasan pengecualian tetap tersedia. Total10soal dua siswa tersebut tidak diisi dari9jawaban.

File rubrik arsip ternyata memuat deskriptor skor0. File ini dipertahankan agar representasi rubrik model tidak berubah dari E48; kategori aktif model tetap Isi1–4 dan tiga trait lain1–2, sesuai protokol analisis yang dipilih. Pengecualian nol tidak boleh dijelaskan dengan klaim bahwa file rubrik tidak mempunyai skor0. Penetapan label nol secara substantif tetap memerlukan konfirmasi guru.

## Model yang dijalankan

S3 menggunakan resep **E48_00_control**: RoBERTa Indonesia fine-tuned, BGE-M3 frozen, proyeksi BGE1024→256, concat768+256, ScalarMix per trait, head trait/prompt/rubrik/relasi dan head subtotal. Weighted MSE, EMA, LR, seed, batch, aturan minimum error validation dan scheduler refit tetap E48 asli. Bukan graph E62, CORN ST5 atau horizonrefit25 E61. Tidak melakukan HPO baru.

Lima CV baru → kunci epochrefit dari median → refit → satu evaluasi TEST. S1/S2 adalah pembanding historis E47 dan tidak dilatih ulang. Parameternya merupakan transfer Trial60 hasil HPO S3 E17E menggunakan Optuna TPE, bukan tuning independen masing-masing baseline. Perbandingan adalah tiga konfigurasi sistem, bukan isolasi efek encoder/fusion saja.

## Membaca hasil

- Empat metrik: **RMSE, Pearson, QWK, Gwet AC2**. Tidak ada recall, precision atau MAE.
- RMSE utama menggunakan skor pada skala rubrik0–1: rentang Isi3, traitlain1, subtotal6, total10soal60. Koefisien lainnya menggunakan nilai asli; negatif sah dan `NA` berarti tidak terdefinisi.
- Pembagian rentang ini berbeda dari laporan lama yang memakai span penuh4/2/2/2; perubahan angka RMSE akibat penyajian bukan peningkatan model. Pemilihan checkpoint tetap aturan lima keluaran E48 asli.
- Log epoch menampilkan RMSE gabungan lima keluaran; tabel utama empat trait. Subtotal dan total siswa adalah hasil tambahan, tidak masuk rata-rata empat trait.
- **TRAIN online** adalah prediksi selama update. **TRAIN model final** adalah inferensi checkpoint EMA final pada development. Keduanya bukan OOF atau TEST.
- CVmean±SD dihitung per fold; pooledOOF dihitung dari gabungan prediksi validation. TEST adalah holdout historis yang sudah berulang diperiksa, sehingga hasil bersifat eksploratif.
- Running ulang menghasilkan laporan baru; kesamaan hasil penelitian bit-identik dengan arsip E48 tidak dijanjikan pada runtime/library berbeda.

## File hasil

`04_Prediksi_dan_Evaluasi.xlsx`: empat metrik, ringkasan, prediksi OOF/TEST, semua2.690jawaban dengan status, pengecualian, jumlah benar/salah, TRAIN model final/online, per-soal, total siswa lengkap dan baseline historis.

`05_Riwayat_Pelatihan.xlsx`: lima fold, CVmeanSD, loss/metricsTRAINonline/VALIDATION per epoch, refit, TESTfinal, bobot lossTRAIN, konfigurasi, asal parameter S1/S2/S3, rubrik, split dan pemilihan model. Kurva SVG menyertai laporan; metadata JSON/NPZ menyimpan hasil yang dapat diperiksa ulang.

ZIP laporan mandiri≤30MB berisi file laporan utuh. Bobot terpisah sebagai paket tensor `.pt`≤30MB beserta ZIPindex dan scriptrekonstruksi. Satu laporan auto-download; gunakan dropdown+tombol untuk satu file per klik. Simpan semua paket bobot+index bila membutuhkan model utuh. Nilai tensor diverifikasi; hash container `.pt` yang diserialisasi ulang dapat berbeda.

Folder hasil: `/content/AES_Skripsi_Final/hasil_.../reports/portable_output`. Gunakan panel Files sebagai fallback download. Training yang terputus diulang untuk fit tersebut; completedfold/refit/TEST dapat dipakai ulang jika identitas dan hash cocok. Download atau ekspor ulang tidak melatih/menguji TEST ulang.

Hasil runtime memuat data siswa dan tetap privat. Jangan unggah workbook perjawaban, embeddings atau bobot ke repo publik. Source/checker/builder tersedia di `scripts/skripsi_e48_*` dan `scripts/build_skripsi_e48_final.py`.

Pemeriksaan teknis memakai encoder sintetis dan input asli untuk verifikasi data/split. Hasil uji teknis tidak dipakai sebagai hasil penelitian pretrainedGPU.
