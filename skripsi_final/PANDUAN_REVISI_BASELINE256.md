# Notebook revisi baseline 256 dan S3 Residual LMF

[Buka Colab](https://colab.research.google.com/github/MalikHariyanto/Automated_Essay_Scoring/blob/codex/aes-learning/skripsi_final/notebook/AES_Revisi_Baseline 256_S3_Residual_LMF.ipynb).

[Download notebook dalam ZIP](../downloads/embedding/Paket_Notebook_Revisi_Baseline 256_S3_LMF.zip).

## Rancangan yang dijalankan

| Komponen | S1 | S2 | S3 |
| --- | --- | --- | --- |
| Encoder | Indonesian RoBERTa fine-tuning | BGE-M3 frozen | RoBERTa fine-tuning + BGE frozen |
| Ringkasan | CLS layer terakhir, mean antarwindow | CLS layer terakhir, mean antarwindow, L2 | ScalarMix/prompt attention per trait, mean antarwindow |
| Proyeksi | Linear 768→256 | Linear 1024→256 | BGE 1024→256 dengan LayerNorm, RoBERTa 768 |
| Fitur sebelum head | Satu vektor256 bersama | Satu vektor256 bersama | Residual LMF1024 per trait |
| Empat head | 256→256→1, GELU/dropout | 256→256→1, GELU/dropout | 1024→256→1, GELU/dropout dan intertrait |
| Prompt/intertrait attention | Tidak digunakan | Tidak digunakan | Digunakan |
| EMA | Tidak digunakan | Tidak digunakan | Digunakan |
| Bobot final | Online | Online | EMA |

Proyeksi dan empat head baseline termasuk parameter yang dilatih. Backbone BGE
tetap di luar optimizer. RoBERTa dilatih pada S1/S3. Modul S3 berasal dari source
induk Kode2 tanpa perubahan definisi ScalarMix, pooling, attention, fusion atau EMA.
Loss dan empat metrik juga mempertahankan definisi induk.

## Input dan parameter

Dataset serta rubrik diambil otomatis dari GitHub pin input c52626 e6 dan diperiksa
SHA-256. Skor guru hanya menjadi target. Deskriptor rubrik tidak masuk encoder.
Seluruh2690 jawaban, termasuk nol, tetap dibaca. Seed42 menghasilkan split asli
2130 development/560TEST dan lima CV kelompok yang sama untuk semua skenario.

RoBERTa memakai tokenizer sendiri, window512/overlap128. BGE memakai tokenizer
sendiri, window1024/overlap128. LR encoder5 e-6, modul baru1 e-4, dropout0,30,
weight decay0,03 (alpha LMF tanpa weight decay), batch efektif8, microbatch1,
max25 epoch, patience5. Empat target dinormalisasi menurut rentang rubrik.
Best epoch memakai pooled RMSE normalisasi empat trait. Refit memakai ceil median
lima best epoch. TEST tidak dipakai untuk early stopping.

## Menjalankan di Colab

1. Ekstrak ZIP kode, lalu unggah notebook ke Colab atau buka tautan Colab di atas.
2. Gunakan runtime GPU bila tersedia. Kode memilih perangkat otomatis dan mencatatnya.
3. Jalankan dari atas per bagian atau Runtime → Run all. Izinkan akses Drive.
4. Folder baru berada di `MyDrive/AES_Empat_Trait_Linear/AES_Revisi_Baseline 256_S3_Residual_LMF`.
5. Bagian10–12 menjalankan training S1/S2/S3. Bagian15 membuat grafik dan bagian16 encoding.
6. Bagian17 mengunduh tepat satu `Hasil_AES_Revisi.zip`. Salinan tetap di Drive.

Notebook mempunyai17 bagian utama, ditambah06B untuk mempelajari baseline.
Semua fungsi ditampilkan dalam cell native, tanpa menjalankan kode tersembunyi
melalui download helper. Bagian14 bersifat opsional dan dilewati saat teks kosong.

Setiap fold yang selesai mempunyai checkpoint, prediksi validasi dan marker
checksum. Reconnect lalu Run all pada kode/konfigurasi yang sama melewati fold
selesai. Fold yang terputus diulang, tanpa resume optimizer tengah epoch.
Perubahan source/konfigurasi menghasilkan identitas baru, sehingga hasil lama
tidak salah dimuat sebagai hasil revisi.

## Keluaran

Satu ZIP hasil berisi folder S1/S2/S3, Ringkasan_Penelitian.xlsx, Grafik, Encoding,
input dan manifest. Tidak ada ZIP bertumpuk atau unduhan terpisah tiap skenario.
Bobot lima fold/refit ikut disimpan sehingga ZIP hasil dapat besar. Kegagalan
download browser tidak menghapus file Drive.

- `04_Prediksi_dan_Evaluasi.xlsx` berisi skor guru/model, metrik tiap trait, macro,
  ketepatan pertrait dan semua trait, distribusi, confusion matrix dan prediksi
  OOF/TEST/train final. Total hanya penjumlahan informasi.
- `05_Riwayat_Pelatihan.xlsx` berisi CV/refit, best epoch, durasi, label online/EMA,
  learning rate, audit arsitektur dan parameter yang dilatih.
- Grafik training/validasi per fold menandai best epoch dan menjelaskan bahwa
  training memakai prediksi online selama update, sedangkan validasi memakai
  bobot online S1/S2 atau EMA S3. Refit tidak mempunyai validasi.
- Grafik TEST mencakup metrik pertrait/macro, skor guru vs prediksi, histogram
  selisih dan distribusi kategori. Tidak membuat kurva TEST per epoch.
- `Confusion_Matrix_Gabungan` adalah satu gambar3×4 panel, jumlah dan persentase
  per skor guru. Rentang kategori mengikuti trait. Baris tanpa contoh ditandai.
  Data angka tersedia di `Grafik/Data_Grafik.xlsx`.
- Semua gambar tersedia sebagai PNG 300 dpi dan SVG.

## Encoding

Siswa TEST historis lengkap pertama menurut urutan ID dipilih tanpa melihat skor.
Sepuluh jawaban yang sama diproses ketiga model. Ini inspeksi representasi dan
tidak menambah evaluasi independen baru.

Sheet pertama `Encoding/Hasil_Encoding.xlsx` mempunyai empat kolom. Kolom pertama
memuat trait, soal, kunci dan jawaban. Kolom berikutnya menyimpan vektor lengkap
S1/S2/S3 dalam satu sel. Empat trait setiap jawaban menghasilkan40 baris.
S1/S2 memakai satu vektor256 bersama sehingga pengulangan vektor antartrait
disengaja. S3 mempunyai vektor1024 pertrait. Serialisasi9 digit signifikan
diperiksa dapat mengembalikan float32 yang identik.

Tiga puluh NPZ menyimpan seluruh array token, embedding lookup, hidden token,
pooling dan head. S3 juga menyimpan concat dasar, residual, fusion akhir dan alpha.
Gambar token hanya preview20 token×32 komponen yang diberi label. Gambar fitur,
tahap fusion dan diagram S3 membantu penjelasan. Komponen bernomor sama pada
encoder berbeda tidak dijamin bermakna sama; alpha bukan persentase kausal.

## Pemeriksaan dan batas hasil

Tiga pengujian CPU memakai encoder/tokenizer sintetis. Alur meliputi lima CV
setiap skenario, refit, reload, cache hit, penolakan config/jenis bobot salah,
evaluasi, laporan, encoding, gambar dan ZIP. Gradien mengalir ke proyeksi/head,
BGE tetap frozen, dan perubahan skor guru tidak mengubah forward.120 vektor
sel Excel dicocokkan exact float32 dengan NPZ. AST S3/loss/metrik sama dengan
induk. NBFormat, sintaks, satu pemanggilan download, dan output kosong diperiksa.

Cell setup/data/split juga dijalankan dengan input GitHub asli. Checksum,
kategori nol,2690 baris dan splitSHA asli cocok. Training pretrained pada GPU
belum dijalankan dalam pembuatan notebook ini. Tidak mengklaim S3 pasti menang.

Perbandingan mengevaluasi sistem utuh. Mengubah dimensi sekaligus beberapa
modul tidak mengisolasi sebab perubahan performa. Holdout historis telah
pernah diamati dan revisi setelah hasil awal harus dilaporkan.

Checkpoint revisi mempunyai code/config baru. Jika dipakai untuk Streamlit,
loader aplikasi perlu diselaraskan dan parity input sama perlu diperiksa.
Notebook training lama dan aplikasi saat ini tidak diubah.

File hasil yang memuat teks siswa/bobot tetap privat. ZIP kode publik hanya
memuat notebook kosong dan panduan, tanpa output atau data siswa.
