# E47: S1/S2/S3, empat trait dan subtotal

Diotorisasi penulis 1 Desember 2026 setelah seri E46. Dataset resmi2690jawaban
empat sekolah tetap disimpan utuh. Preprocessing E47 membuang dua JAWABAN yang
memiliki skor0, bukan seluruh siswa:2688jawaban/269siswa. Minimum target menjadi
Isi1–4 dan traitlain1–2; subtotal4–10. Ini pilihan eksklusi penulis, bukan
konfirmasi bahwa dua skor sumber salah. Sumber/pemetaan dibuang dicatat diExcel.
Dua siswa hanya9jawaban sehingga total100 untuk267siswa lengkap secara global.

## Teks dan target

Semua skenario menyusun satu urutan: `Soal: ...\nJawaban referensi: ...` lalu
`\nJawaban siswa:\n...`, dengan token khusus tokenizer. Konteks soal/referensi
diulang setiap window jawaban. BatasRoBERTa512/BGE1024, overlap128, konteks192
dan soal64 mengikuti acuan. Tidak menggabungkan label guru ke teks, fitur,
attention, atau masukan prediksi. RoBERTa bidirectional; urutan penyusunan teks
tidak berarti tiga tahap pelatihan sekuensial. Target masuk hanya loss/metrik.

## Tiga sistem dan empat kandidat S3

S1: RoBERTa trainable→CLS mean antarwindow→LayerNorm→MLP256→5sigmoid.
S2: BGEfrozen, CLS mean antarwindow/L2→LayerNorm→MLP256→5sigmoid.
S1/S2 mentransfer hyperparameter S3 Trial60: LRencoder1,640743321580258e-5,
LRhead3,345252006826264e-5, dropout0,30, WD0,03, warmup0,10. BGE tidak memiliki
LR optimizer aktif. Perubahan lima output/sigmoid/EMA adalah adaptasi tugas;
bukan klaim mereplikasi skor HPO atau optimum terpisah S1/S2.

S3 mempertahankan empat jalur ScalarMix/attention/rubrik/intertrait/head kategori
E41. Tambahan head subtotal memakai rerata empat fitur fusion1024→64→1sigmoid.
Bobot total guru adalah jumlah empat label, bukan holistic rating independen.

1. Kontrol: resep E41 + head total; lambda subtotal0,25 lokal.
2. Lambda subtotal0,50: hanya perubahan keseimbangan dua loss dari kontrol.
3. Tanpa fusion LayerNorm: hapus dua normalisasi cabang RoBERTa/proyeksi;
   BGE L2, normalisasi target, dan normalisasi internal encoder tetap.
4. LoRA pilot: adapter query/value semua layer RoBERTa, r8/alpha16/dropout0,
   LRadapter1e-4; basis encoderfrozen, komponen lain tetap. Ini perubahan rezim
   adaptasi plus LR, bukan ablasi satu angka. Tidak ada LLM teacher.

ScalarMix adalah agregasi layer terlatih, bukan optimizer. Weight decay dan
warmup adalah hyperparameter training. LoRA/nilai lambda adalah pilot lokal;
tidak diklaim angka optimum paper PaSTO-GNN. S1/S2 head256 dan S3pertrait64
berbeda, sehingga perbandingan adalah tiga sistem, bukan ablasi encoder murni.

## Loss, split, dan seleksi

Target tiap trait dipetakan min–max0–1; subtotal memakai(hasil−4)/6. Loss adalah
`(MSE_empat_trait + lambda*MSE_subtotal)/(1+lambda)`; S3 mempertahankan bobot
organisasi1,2 yang dinormalisasi memakai data TRAINING fold saja. Koefisien
lambda0,25 memberi tiap task bobot dasar sama sebelum bobot organisasi.
CE tidak ditambahkan. EMA/jadwal AdamW/clip1 mengikuti E41 untuk semua sistem.

Split siswa dan teks jawaban identik digabung sebagai connectedgroups. Test20%
kelompok, seed2026; lima fold development yang sama dipakai seluruh kandidat.
Pada workbook resmi:2148development/540test; jumlah dihitung dari split, tidak
dipaksakan dengan potongbaris. Tidak memakai cache/split1070/270 hasil lama.

Default enam kandidat keseluruhan×5fold=30fitCV, maksimum25epoch/patience5,
seed45–49. Pilih epoch dan kandidat S3 berdasarkan pooled normalized RMSE lima
output, development saja. Ini objective multi-task baru, bukan checkpointA/B
E41. Kunci daftar kandidat/OOF/split sebelum test. Satu refit/skema, epochceil
medianCV, seed44, kemudian test. Total tiga refit. Tidak menambah kandidat
setelah melihat test. Bukan pencarian Bayesian baru untuk S3.

Fit selesai menyimpan OOF+history+hash; bobot fold tidak disimpan permanen.
Fit yang terputus diulang; tidak ada checkpoint tiapepoch. Refit menyimpan EMA
state-dict tersendiri, diverifikasiSHA256 dan dimuat denganweights_only=True.
Cache test lengkap dipakai ulang. Identitasrun mencakup kode, dataset, split,
rubrik, seluruh resep, versi library/Python dan jenisGPU/dukunganBF16. Semua bobot/datahasil tetap diDrive.

## Keluaran dan metrik

Lima prediksi: empat trait dan subtotal langsung. Subtotal agregat adalah jumlah
empat prediksi mentah, bukan jumlah kategori bulat. Laporkan keduanya serta
selisih konsistensinya. Total100 hanya untuk siswa sepuluhsoal lengkap.

RMSE/MAE/Pearson/QWK/AC2 pada skala asli tiap output. Kategori memakai integer
terdekat dengan tie ke bawah. Tambahkan exactcategoryaccuracy, accuracy error
mentah≤0,5, balancedaccuracy kelas yang hadir, majoritybaseline serta recall
dan support setiap kategori; jumlah prediksi benar kategori dan toleransi ditulis
bersama persentasenya. Koefisien undefined dikosongkan, bukan diisi0.
OOF dan TEST dipisahkan, tidak menggabungkan prediksi guru/validasi sebagai test.

Excel04: prediksi, metrik, recall, total100, dan pembersihan. Excel05: CV/refit,
konfigurasi, seleksi dan split. Inferensi baru cukup tiga teks; tidak menjalankan
training/test lagi. Data siswa/bobot tidak diunggah keGitHub bersama kode.

## Referensi dan batasnya

- HPO: Bischl dkk.2023, DOI10.1002/widm.1484, Q1SJR2023; metodologi umum,
  bukan bukti angka lokal optimum atau topik AES multi-trait langsung.
- PaSTO-GNN, DOI10.3389/frai.2026.1842542: ide LoRA/normalisasi pada AESholistik;
  jurnalQ1SJR2025, artikel2026, bukan verifikasi kuartil2026/indeksartikel.
  Cuplikan yang sebelumnya ditelaah tidak mengonfirmasi angka rank/alpha/LR.
- Peters dkk.2018/ELMo: dasar ScalarMix; di luar rentang5tahun.
- ProTACT2023: dasar adaptasi prompt/intertrait; kuartil belum terverifikasi.
- EMA2024: metode umum, bukan bukti keunggulan pada data penulis.

Penggabungan lima head dan seluruh angka pilot diberi provenance adaptasi lokal.
Tidak mengklaim setiap komponen memenuhi filterpaperinti5tahun/Q1–Q3/SINTA1–2.

## Pemeriksaan teknis

`scripts/check_reset_e47.py` menggunakan dataset resmi untuk pemeriksaan
pembersihan/split/267total lengkap, lalu encoderRoBERTa empatlayer acak dan
fitur sintetis untuk forward/backward enam kandidat, optimizercoverage, gradien
LoRA/headsubtotal, no-label-leakage, reloadstate, optimizer/EMA, CV/refit/test,
reuse/tamperrejection, ExcelZIP lengkap dan inferensi tanpa skor guru.
Lingkungan CPU Torch2.6/Transformers4.48.3/PEFT0.14.0. Exit0.
Fixture bukan runpretrained atau hasil penelitian. Pada publikasi kode awal belum ada hasilGPU E47; hasil aktual sudah diterima dan diaudit 2 Desember 2026, lihat checkpoint publik E47.json.
