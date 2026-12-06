# AES Final — rubrik sesuai skenario

Notebook baru: [AES_Final_Dual_Rubrik_S1S2S3.ipynb](notebook/AES_Final_Dual_Rubrik_S1S2S3.ipynb).
Versi sebelumnya tetap tersedia. Notebook ini belum mempunyai hasil training pretrained GPU.

| Skenario | Fitur esai | Representasi rubrik | Model aktual di kode |
|---|---|---|---|
| S1 | RoBERTa fine-tuned768 | RoBERTa yang sama, empat vektor768 | `RubricSingleEncoderJoint` |
| S2 | BGE-M3 frozen1024 | BGE yang sama, empat vektor1024 frozen | `RubricSingleEncoderJoint` |
| S3 | RoBERTa768 dan BGE1024→256, concat1024 | RoBERTa768 dan BGE1024, concat1792 per trait | `FusionJoint` |

Empat teks rubrik adalah Isi, Organisasi, Kebahasaan, Mekanik. Teks guru tidak diubah
atau dibuat ulang. Dua encoder berarti dua representasi, bukan dua standar penilaian.
Pada S3, setiap encoder membaca teks di jalurnya sendiri. Vektor BGE tidak menjadi
input encoder RoBERTa; keduanya berinteraksi pada projection/fusion/attention setelah
representasinya terbentuk. Pada S1 tidak ada fitur BGE di forward, checkpoint, artefak
rubrik atau prediksi baru. Pada S2 tidak ada model RoBERTa saat scoring.

## Mekanisme rubrik

**S1:** fitur dasar CLS/mean window768 → LayerNorm → MLP256 menghasilkan lima logit.
Empat vektor rubrik dihasilkan oleh encoder RoBERTa yang sama dengan esai menggunakan
bobot terkini. Rubrik768→query64 dan token jawaban768→key64; dot-product attention
membobot token jawaban saja. Konteks768→readout1 per trait menambah empat logit trait.
Hasilnya memakai sigmoid, lalu dikembalikan ke rentang skor rubrik. Token rubrik disimpan,
tetapi embedding tidak dicache/detach selama training. Tidak ada encoder ketiga/frozen
RoBERTa kedua khusus rubrik S1.

**S2:** fitur BGE1024→LayerNorm→MLP256 menghasilkan logit dasar. Hidden256 diproyeksikan
menjadi64. Setiap rubrik BGE1024→query64, kemudian `fitur_esai64 × tanh(query_rubrik64)`
→readout1 menambah logit trait terkait. BGE tetap frozen; projection/query/readout/MLP
yang belajar. Ini interaksi fitur, bukan token attention BGE atau cosine sebagai skor.

**S3:** mekanisme dual-rubrik sebelumnya dipertahankan. RoBERTa memakai ScalarMix per
trait; fitur esai768 dan proyeksi BGE256 di-concat1024. Rubrik RoBERTa768 dan BGE1024
di-concat1792→query64, menyorot token jawaban RoBERTa, masuk hidden trait melalui
residual. Prompt attention, relasi antartrait, head distribusi kategori dan head subtotal
tetap resep sebelumnya. Prompt attention tambahan tetap dilewati untuk Organisasi,
sementara konteks tetap dibaca encoder dan rubric attention tetap tersedia.

Readout rubrik S1/S2 dimulai nol, sedangkan query/proyeksi memakai inisialisasi standar.
Karena itu, output awal eval cocok dengan baseline dalam toleransi numerik, dan
pengaruh rubrik dipelajari bertahap. Ini pilihan inisialisasi, bukan bukti optimum.
Tambahan parameter terhadap baseline E47: S1 **248.832**, S2 **278.784**.
Tambahan S3 dual-rubrik terhadap E48 awal tetap196.608; S3 tidak ditambah treatment baru.

Lima keluaran adalah **empat trait + satu head subtotal per jawaban**, bukan lima window.
Head subtotal S1/S2 tetap memakai fitur dasar; rubrik langsung menambah logit empat trait.
Perubahan encoder/hidden bersama dapat memengaruhi subtotal secara tidak langsung.
Subtotal head dan jumlah empat prediksi trait disimpan terpisah; tidak dipaksa identik.
Skor guru hanya target loss/evaluasi. Tidak ada LLM, voting guru baru, atau relabel.

## Run dan struktur belajar

Notebook berisi **14 cell kode, satu cell untuk satu proses**, dengan heading jelas:
setup/import/config; data/validasi; split; tokenisasi/window; BGE/rubrik; arsitektur;
training/loss/EMA/metrik; fungsi laporan; konfigurasi skenario; run S1; run S2;
run S3; perbandingan/download; prediksi baru. Semua fungsi ditampilkan, bukan remote worker.
S1/S2 memakai class dasar `SingleEncoderJoint` hanya sebagai pondasi MLP; class dasar
itu bukan model keempat yang ikut dilatih.

Pilih GPU di menu Colab, buka runtime baru, lalu Run all berurutan. Input dataset dan
rubrik otomatis dari `skripsi_final/input`, commit
`c52626e674486bf8503bd6486774cd79a6dffd5c`, SHA256 diperiksa.
Dataset sumber tetap2690 jawaban/269 siswa×10 soal, termasuk dua record nol.
Kode memisahkan dua label pending sehingga2688 aktif. File rubrik arsip memang memuat
deskriptor0 dan tidak diubah. Split siswa/duplikat tetap2148 development/540 TEST,
SHA180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc.

Masing-masing skenario **fresh5CV → ceil median best epoch → refit → satu TEST**:
total15CV+3refit, tanpa HPO baru. Max25epoch/patience5, batch8micro1, seed44 dan
offset CV45–49/refit44. Refit scheduler mengikuti durasi refit aktual seperti E48,
bukan horizon25 ST3/E61. Semua memakai EMA sesuai resep. Completed fit dapat direuse
setelah verifikasi; fit terputus diulang. Folder baru
`/content/AES_Final_Rubrik_Per_Skenario`; checkpoint versi lama tidak direuse.

S1/S2 mempertahankan angka training transfer Trial60: encoderLR1.640743321580258e−5
(S1), head/modul rubrikLR3.345252006826264e−5, weight decay0,03, warmup0,10,
dropout0,30, bobot subtotal0,25. Angka berasal dari HPO S3 E17E historis, bukan tuning
optimal independen pada arsitektur baru. **Kini S1/S2 bukan baseline E47 yang identik**,
karena ditambah modul rubrik.
S3 tetap encoder5e−6/head1e−4/rubrik3e−5/weight decay0,01/dropout0,20/Org1,2/subtotal0,50.
Ini perbandingan tiga konfigurasi sistem dengan rubrik, bukan isolasi satu efek concat.

## Evaluasi dan laporan

Hasil utama: **mean empat metrik per trait** untuk RMSE, Pearson, QWK dan Gwet AC2.
RMSE memakai skor skala0–1 sesuai rentang aktif Isi3/trait lain1; tiga koefisien lain
tetap asli, negatif sah dan undefined adalah NA. Pemilihan epoch tetap minimum pooled
RMSE lima output sesuai resep, bukan QWK total siswa atau jumlah benar.
Mean±SD lima fold dan pooled OOF berbeda dan disimpan terpisah.
TRAIN online, TRAIN EMA final in-sample, OOF, dan TEST dibedakan.
Subtotal dan total siswa hanya evaluasi tambahan; tidak masuk macro empat trait.
Dua siswa dengan9 jawaban aktif tidak diberi total palsu untuk10 soal.

Setiap skenario memiliki Excel04/05, grafik, JSON/NPZ, checkpoint dan folder sendiri.
Artefak rubrik final `rubric_representations_final.npz` berisi:
S1 hanya RoBERTa4×768/query4×64; S2 hanya BGE4×1024/query4×64;
S3 keduanya/concat4×1792/query4×64. Scope final EMA, bukan OOF atau bukti makna semantik.
S1 tidak mengekspor `frozen_bge_for_audit.npz` karena modelnya tidak memakai fitur BGE.
Perbandingan Excel berisi hasil baru ketiganya, tidak diisi tabel historis.

ZIP laporan mandiri≤30MB terpisah dari ZIP bobot `.pt` standar/index/helper rekonstruksi.
Satu laporan otomatis; sisanya tombol satu file atau panel Files. `ipywidgets` opsional,
versi bawaan tidak diblokir. Formatter pengecualian label sudah mencakup perbaikan
`isi_benar`; record tanpa prediksi tetap utuh. Hasil siswa/bobot tetap privat.

Acuan run AES_Final yang sudah diterima: TESTmacroQWK0,433512; itu **bukan hasil varian ini**.
Hipotesis varian baru: conditioning rubrik sesuai encoder dapat memberi konteks kriteria
untuk skor per trait. Rubrik konstan antarjawaban dan proyeksi dapat diabaikan model;
gradien nonzero atau norma vektor tidak membuktikan QWK naik. Evaluasi holdout historis
tetap eksploratif. Jangan menjanjikan target0,55–0,60 sebelum hasil run tersedia.

## Sumber dan pemeriksaan

Fondasi: Liu dkk.(2019), RoBERTa; Chen dkk.(2024), BGE-M3; Peters dkk.(2018),
ScalarMix/ELMo; Vaswani dkk.(2017), scaled dot-product attention; Loshchilov & Hutter(2019),
AdamW. Untuk gagasan modulasi fitur: Perez dkk.(2018), *FiLM: Visual Reasoning with a
General Conditioning Layer*, AAAI, arXiv:1709.07871. S2 merupakan adaptasi interaksi
element-wise lokal, **bukan replika FiLM penuh atau bukti standar indeks/hasil AES**.
Dimensi64, readout residual dan inisialisasi bukan klaim optimum universal paper.

Builder `scripts/build_final_rubric_scenarios.py`, template
`scripts/final_rubric_scenarios_sections.py`, runtime
`scripts/final_rubric_scenarios.py`, QA `scripts/check_final_rubric_scenarios.py`.
QA memakai input GitHub asli dan model/label sintetis; tidak menjalankan training pretrained GPU.
