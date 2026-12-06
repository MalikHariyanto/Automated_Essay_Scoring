# ST3 — S1, S2, S3 — dual rubrik

Notebook: [AES_ST3_Dual_Rubrik_S1S2S3.ipynb](notebook/AES_ST3_Dual_Rubrik_S1S2S3.ipynb).
Ini varian baru; notebook ST3 refit-only lama dan final multi-trait tidak diganti.

**Pilihan terbaru pengguna:** [ST3 Sigmoid S1/S2/S3](notebook/AES_ST3_Dual_Rubrik_S1S2S3_Sigmoid.ipynb).
Pada versi sigmoid, keluaran MLP dibatasi0–1 saat training/prediksi lalu dikembalikan ke subtotal0–10.
Catatan head linear di bawah hanya berlaku untuk varian historis tanpa akhiran `Sigmoid`.

Notebook kini terdiri dari **16 cell kode berdasarkan proses**, masing-masing dengan heading:
setup; import/hyperparameter; data/validasi; split; tokenisasi/window; fitur BGE/rubrik;
arsitektur; metrik; training satu fit; alur CV/refit/TEST; fungsi laporan; run S1; run S2;
run S3; perbandingan/download; prediksi baru. Fungsi yang satu proses dikumpulkan,
bukan satu cell untuk setiap import/fungsi. Section S1/S2/S3 langsung menjalankan dan mengekspor hasilnya.
`ipywidgets` bersifat opsional: versi bawaan tidak diperiksa/diganti oleh setup.
Jika widget tidak tersedia atau gagal, satu laporan tetap diunduh dan file lain tersedia lewat panel Files.

| Skenario | Jalur model | Jalur rubrik |
|---|---|---|
| S1 | RoBERTa fine-tuned → ScalarMix4 + gamma → BiGRU64/arah → co-attention → fitur768 → MLP256 → satu skor | RoBERTa pretrained frozen768, mengikuti baseline ST2 |
| S2 | BGE frozen1024 → projection256 → MLP256 → satu skor | BGE frozen1024 mengondisikan fitur256, mengikuti baseline ST2 |
| S3 | RoBERTa768 dan BGE1024→projection256 → concat1024 → MLP256 → satu skor | BGE frozen1024 dan RoBERTa online768 → concat1792 → query128 → perhatian token jawaban + residual |

Target **satu `Skor_Total` guru per jawaban**, jumlah empat aspek, skala rubrik0–10.
Tidak menghasilkan empat prediksi trait atau total nilai per siswa.
Teks rubrik guru tetap sama; dua encoder membuat dua representasi vektor, bukan rubrik baru.
Fitur BGE tidak masuk encoder RoBERTa. Kedua vektor rubrik terbentuk sebelum concat;
query gabungan mengondisikan attention token RoBERTa seperti jalur rubrik ST3 sebelumnya.
Selanjutnya fitur esai RoBERTa dan proyeksi BGE di-concat untuk scoring.

Rubrik RoBERTa S3 memakai **encoder yang sama dengan esai**, bobot terkini setiap forward.
Token/window rubrik ditokenisasi sekali; embedding tidak dicache atau detach saat training.
Mean CLS seluruh window rubrik dan L2 pooling mempertahankan cakupan seluruh deskriptor.
Tidak menambah encoder ketiga. BGE tetap frozen/cache.
Linear query lama1024→128 menjadi1792→128 tanpa bias: blok BGE disalin,
blok768 RoBERTa mulai nol. Tambahan **98.304 parameter** terhadap S3 ST3.
Residual lama juga mulai nol; gradien encoding rubrik dapat nol di awal hingga jalur aktif.
Ini inisialisasi netral, bukan bukti perbaikan QWK.

## Jalankan

Pilih GPU pada menu Colab, gunakan runtime baru, kemudian Run all.
Tidak ada upload manual atau mount Drive.
Dua input otomatis pada `skripsi_final/input`, commit
`c52626e674486bf8503bd6486774cd79a6dffd5c`, SHA256 diperiksa:
`Dataset_AES.xlsx` dan `Rubrik_AES.xlsx`.
Dataset sumber tetap2690, termasuk2label nol pending. Kode validasi label memisahkan
dua record sehingga2688aktif; tidak relabel atau mengubah file sumber.
Rubrik sumber memuat kategori0 dan tidak diubah.
269siswa tetap menyerahkan10jawaban masing-masing; dua siswa memiliki9record analisis.

Masing-masing skenario menjalankan **5CV baru → refit → satu TEST**.
Total15CV+3refit, bukan kelanjutan bobot/CV ST3 lama.
Arsitektur rubrik berubah sehingga keputusan epoch CV lama tidak dipakai.
Setiap skenario memiliki folder/cache/kontrak/bobot/hasil sendiri.
Fold yang selesai boleh direuse setelah verifikasi; fit terputus diulang.

Split siswa+duplikat tetap sama ST3:2148development/540TEST,
SHA `180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc`.
Seed42, foldseed43–47, refit142; maksimal25epoch, patience5,
refit ceil median bestepoch masing-masing skenario, **horizon scheduler25** seperti ST3.
MSE target0–1 dari skor dibagi10; AdamW, encoderLR5e−6/lain1e−4,
weight decay0,01/warmup0,10/batch8micro1/clip1/dropoutMLP0,1.
Semua mengikuti resep single-trait ST2/ST3, **bukan transfer Trial60 multi-trait**,
bukan HPO baru. Tanpa EMA/LLM/graph/ordinal treatment.

## Laporan

Kolom evaluasi hanya **RMSE, Pearson, QWK, Gwet AC2**.
RMSE dihitung dari skor dibagi10 sesuai rubrik ST3 penuh0–10.
Tiga koefisien lain tetap asli; negatif sah dan undefined bukan nol.
Head linear asli tidak dibatasi: keluaran di luar0–10 dicatat utuh;
RMSE secara teori bisa>1. Clip hanya salinan kategori untuk agreement/count,
nearest integer dengan tie0,5ke kategori bawah. Tidak clip untuk RMSE/Pearson.

Ini berbeda dari pelaporan multi-trait final yang memakai spans aktif3/1/1/1:
jangan membandingkan angka RMSE tanpa menyebut target/rentang yang sama.
TRAIN online bukan evaluasi satu checkpoint; TRAIN final in-sample dipisahkan dari
OOF/TEST. CV mean±SD dihitung dari lima metrik fold, pooledOOF terpisah.
Benar/salah berarti kategori model sama dengan guru; tidak menambah toleransi/recall/MAE.

Setiap skenario menghasilkan Excel04 prediksi/empat metrik/benar-salah/pending,
Excel05 history/CVmeanSD/epoch/LR/parameter/refit/split; grafik SVG per fold/refit, JSON kontrak/prediksi,
NPZ rubrik final dan bobot standar `.pt`.
S3 NPZ menyimpan rubrikBGE1×1024, RoBERTa1×768, concat1×1792 dari checkpoint final;
ini inspeksi final, bukan OOF atau bukti makna semantik.
`Perbandingan_S1_S2_S3.xlsx` berisi9baris model×OOF/TEST/TRAINfinal dari run baru.

ZIP laporan mandiri terpisah dari ZIP bobot, setiap ZIP≤30MB.
Pilih file unduhan satu per satu; hanya satu laporan auto-download.
Bobot tensor dipisah ke `.pt` standar dalam ZIP, disertai index dan helper
rekonstruksi yang memeriksa hash/dtype/shape/urutan seluruh tensor.
Simpan paket tiap model dalam folder sendiri. Cell ekspor/download aman diulang
tanpa training/TEST ulang. Hasil siswa/teks/bobot tetap privat.

Kode dikelompokkan per proses dan section pemanggilan S1/S2/S3, tanpa remote worker.
Builder `scripts/build_st3_dual_three.py`; template `scripts/st3_dual_sections.py`;
runtime `scripts/st3_dual_three.py`; pemeriksaan `scripts/check_st3_dual_three.py`.
Untuk varian sigmoid tambahkan `--sigmoid` pada builder/checker. Pengelompokan proses
diatur oleh `scripts/process_notebook_layout.py`; runtime sigmoid `scripts/st3_dual_three_sigmoid.py`.
Uji teknik menggunakan encoder/label sintetis dan input GitHub asli;
belum ada hasil training pretrained GPU atau bukti keunggulan varian.

## Dasar metode

Liu dkk.(2019), RoBERTa, arXiv:1907.11692; Chen dkk.(2024), BGE-M3,
arXiv:2402.03216; Peters dkk.(2018), ELMo/ScalarMix, NAACL;
Zhang & Litman(2018), *Co-Attention Based Neural Network for Source-Dependent Essay Scoring*, BEA;
Loshchilov & Hutter(2019), AdamW, ICLR; Cohen(1968), weighted kappa;
Gwet(2014), AC2. Queryconcat/zero-init adalah adaptasi lokal, bukan replikasi penuh
paper atau optimum terbukti. Perbandingan konfigurasi sistem ini tidak mengisolasi
seluruh efek encoder/fusion. TEST historis telah dibaca sehingga run baru eksploratif.
