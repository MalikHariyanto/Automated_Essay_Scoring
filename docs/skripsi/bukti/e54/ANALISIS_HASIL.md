# Audit hasil E54 · 4 Desember 2026

**E54 belum meningkatkan hasil utama.** Kandidat CE Organisasi/Kebahasaan
kalah dari kontrol pada macro QWK OOF: **0,526158 vs 0,528981**. Kontrol
`E54_00_control` dipilih, direfit enam epoch, lalu menghasilkan macro QWK
test **0,407270**, di bawah E48 **0,434555**. Jadi hasil test E54 ini milik
**kontrol weighted MSE**, bukan hasil test kandidat CE. Target QWK 0,60 belum
tercapai. E48 tetap acuan pembelajaran dan acuan hasil utama dalam seri ini.

## Sumber dan integritas

Unggahan penulis `Hasil_AES_Reset_E54_04_05.zip`, 1.330.598 byte, SHA-256:
`0fe6e114b209dc38a1d997043897192a374c263facea756639aae3d79896f331`. Dua workbook 04/05 dan manifest lengkap; CRC,
ukuran, SHA-256 workbook serta ukuran setiap sheet cocok. Sumber mentah
berisi identitas/hasil individual dan tetap privat; publikasi hanya agregat.

Source yang cocok dengan kode run adalah [notebook E54 awal](https://github.com/MalikHariyanto/Automated_Essay_Scoring/blob/f3813cfdda737d5a138e975a79a5091e6d5d1fbf/notebooks/multitrait_reset/AES_Reset_E54_S3_Concat_WeightedCE_GPU.ipynb)
pada commit `f3813cfdda737d5a138e975a79a5091e6d5d1fbf`. Byte notebook publik
pada commit itu identik dengan notebook awal yang tersedia di workspace. Fingerprint kode **398674e2…** dihitung ulang menggunakan
placeholder builder dan cocok dengan metadata ZIP. Bukan hanya mencocokkan
nama file. Source terbaru yang memakai akhiran `_Normalisasi_Rentang` adalah
revisi pelaporan; unggahan ini masih format lama tanpa kolom NRMSE/NMAE
per trait. Nama metadata `E54_S3_WeightedMSE_FourTraitQWK` adalah warisan dan
mencakup kedua kandidat; keberadaan CE dipastikan dari `org_lang_ce=True`
pada konfigurasi serta implementasi `joint_loss` source yang cocok.

Data 2.690 sumber → **2.688 jawaban valid**, 269 siswa, 264 connected groups.
Development **2.148 jawaban / 215 siswa / 211 grup**, test **540 jawaban /
54 siswa / 53 grup**. Jangan menyamakan jumlah grup dengan jumlah siswa.
Siswa/grup development dan test tidak beririsan. Split serta skor guru
pada jawaban test identik dengan arsip E48 yang dibandingkan.
Dataset, rubrik dan split memakai hash yang sama dengan acuan E47/E48.
Runtime tercatat Tesla T4; seed dasar 44, split seed 2026. Ini metadata
run, bukan hasil re-eksekusi GPU oleh audit.

## Rancangan yang benar-benar dijalankan

Dua konfigurasi sama pada seluruh field selain `candidate` dan
`org_lang_ce`. Keduanya concat S3, EMA, batch efektif 8/micro 1,
encoder LR 5e-6, proyeksi/head 1e-4, rubric LR 3e-5, subtotal weight 0,50,
rasio bobot label Organisasi 1,2 dan Kebahasaan/Mekanik 1,0.

- Kontrol memakai MSE empat trait pada target normal 0–1 dan MSE subtotal.
- Kandidat mengganti MSE Organisasi serta Kebahasaan dengan CE dari logit
  dua kategori; Isi, Mekanik dan subtotal tetap MSE. CE merupakan pengganti
  kedua suku tersebut, bukan tambahan CE kecil ke semua trait.
- Bobot kategori dinormalisasi rata-rata satu pada populasi training fit,
  bukan pada setiap microbatch. Tabel bobot sesuai hitungan label training.
- Setiap resep punya lima fold; pemenang dipilih dari macro QWK empat trait
  OOF, tie NRMSE pooled empat trait. Hanya pemenang yang masuk refit/test.

E54 sudah telanjur berjalan dengan dua resep dan penulis memilih meneruskan.
Aturan notebook improvement berikutnya berubah menjadi **satu resep S3**
dari acuan terbaik + treatment hipotesis yang dipilih. Tidak mengedit
rancangan E54 historis agar seolah-olah sejak awal hanya satu resep.

## Ringkasan OOF dan test

| Kandidat | Tahap | Macro QWK4 ↑ | NRMSE4 pooled ↓ | Kategori tepat | Empat trait sekaligus tepat |
|---|---|---:|---:|---:|---:|
| E54_00_control | OOF | 0,528981 | 0,244998 | 7161/8592 | 1098/2148 |
| E54_01_org_lang_ce | OOF | 0,526158 | 0,247540 | 7171/8592 | 1107/2148 |
| E54_00_control | TEST | 0,407270 | 0,253557 | 1821/2160 | 309/540 |

Kandidat CE mempunyai **10 kategori tepat lebih banyak** dan **9 jawaban
joint tepat lebih banyak** di OOF, tetapi macro QWK turun **0,002823** dan
NRMSE4 naik **0,002542**. Pemilihan kontrol sesuai kriteria yang sudah
tercantum. Accuracy dan QWK mengukur hal berbeda; lebih banyak kategori
tepat tidak otomatis menaikkan kesepakatan yang dikoreksi peluang.

Perubahan QWK OOF kandidat CE terhadap kontrol: Isi −0,003542;
Organisasi +0,011335; Kebahasaan −0,003213; Mekanik −0,015875.
Manfaat hanya tampak pada Organisasi dalam run ini. Ini tidak mendukung
klaim bahwa penggantian loss meningkatkan empat trait secara menyeluruh.

Loss numerik training kedua resep tidak bisa dibandingkan langsung sebagai
besar error yang sama, karena sebagian MSE telah diganti CE. Shared encoder
memungkinkan treatment dua trait memengaruhi trait lain, tetapi ZIP ini tidak
menyediakan rincian gradien/CE per trait untuk menetapkan mekanisme penyebab.
Jangan menyatakan penyebab tunggalnya sudah terbukti.

## Test per trait dalam satuan yang jelas

| Trait | Skala | RMSE poin rubrik ↓ | NRMSE ↓ | Pearson | QWK | Gwet AC2 |
|---|---|---:|---:|---:|---:|---:|
| Isi | 1–4 | 0,528090 | 0,176030 | 0,565202 | 0,526733 | 0,912279 |
| Organisasi | 1–2 | 0,242687 | 0,242687 | 0,348319 | 0,296193 | 0,910213 |
| Kebahasaan | 1–2 | 0,284828 | 0,284828 | 0,410181 | 0,330579 | 0,874728 |
| Mekanik | 1–2 | 0,293520 | 0,293520 | 0,528334 | 0,475575 | 0,859039 |

NRMSE = RMSE / (maksimum − minimum): Isi dibagi 3, tiga trait lain dibagi 1.
Karena itu **error relatif Isi paling kecil**, meskipun RMSE poin rubriknya
paling besar. NRMSE4 pooled **0,253557** adalah akar mean seluruh kuadrat
error ternormalisasi pada jawaban × empat trait; bukan mean biasa empat
NRMSE. Error relatif ini tidak otomatis sepadan dengan persen error paper
lain tanpa definisi, skala, unit dan protokol yang sesuai.

## Dibanding E48 pada test yang sama

| Trait | QWK E48 | QWK E54 kontrol | Δ E54−E48 | Kategori tepat E48 → E54 |
|---|---:|---:|---:|---:|
| Isi | 0,522346 | 0,526733 | 0,004387 | 358 → 361 |
| Organisasi | 0,309824 | 0,296193 | -0,013631 | 496 → 497 |
| Kebahasaan | 0,377567 | 0,330579 | -0,046989 | 485 → 483 |
| Mekanik | 0,528482 | 0,475575 | -0,052906 | 485 → 480 |

Macro QWK turun **0,027285**; NRMSE4 naik sekitar **0,003827**
(0,249730 → 0,253557); kategori tepat **1.824 → 1.821 dari 2.160**
(84,4444% → 84,3056%); joint tepat **315 → 309 dari 540**.
Isi sedikit membaik. Organisasi mempunyai RMSE lebih kecil dan satu kategori
tepat lebih banyak, tetapi QWK lebih rendah. Penurunan Kebahasaan dan
Mekanik paling besar. Jangan membuat model hibrida per trait berdasarkan
hasil test yang sudah dilihat.

E54 kontrol bukan reproduksi E48 yang identik: checkpoint/epoch dipilih
berdasarkan QWK4 dan refit enam epoch, sedangkan E48 memilih minimum
normalized RMSE lima output dan refit empat epoch. Maka penurunan test
kontrol **bukan bukti efek CE pada test**, karena CE tidak diuji di sana.

Paired bootstrap 2.000 kali pada 53 connected groups test, seed 20261204,
memberi 95% percentile CI Δ macro QWK E54−E48
**[-0,058077; 0,006444]**.
Interval melintasi nol. Laporkan arah penurunan deskriptif, bukan klaim
penurunan signifikan atau konfirmasi independen. Holdout E47/E48 telah
digunakan untuk inspeksi berulang; seluruh perbandingan lanjutan eksploratif.
OOF yang dipakai pemilihan model juga bukan evaluasi independen pemenang.

## Kelas minoritas dan angka agreement

Pada test, deteksi label 1:

| Trait | Benar label 1 / jumlah label 1 | Recall label 1 | Salah label 2 menjadi 1 |
|---|---:|---:|---:|
| Organisasi | 11/31 | 35,48% | 23 |
| Kebahasaan | 18/53 | 33,96% | 22 |
| Mekanik | 35/69 | 50,72% | 26 |

Label 1 benar pada tiga trait biner turun **72 → 64** dibanding E48.
Label 2 salah menjadi 1 turun **73 → 71**. Ini membuat jumlah kategori
biner tepat turun enam, sementara Isi naik tiga: net turun tiga.
Isi label 1 tidak terdeteksi, tetapi test hanya memiliki satu contoh;
OOF juga 0/19. Jangan menyimpulkan efek populasi dari satu contoh test.

Organisasi akurasi 92,04% masih di bawah majority baseline 94,26%;
Kebahasaan 89,44% di bawah 90,19%; Mekanik 88,89% di atas 87,22%.
AC2 tinggi bukan persentase kategori tepat dan tidak membuktikan kelas
minoritas sudah ditangani. Macro balanced accuracy test empat trait 0,623143.

## Total100 sebagai hasil tambahan

Pada 54 siswa test lengkap, penjumlahan empat trait memiliki RMSE
**4,951322** dan QWK **0,795131**. Head Total100 langsung memiliki RMSE
**5,559590** dan QWK **0,748699**. Dibanding E48, penjumlahan trait berubah
4,971356 → 4,951322 dan QWK 0,789962 → 0,795131. Perubahan kecil pada total
siswa ini tidak menggantikan hasil utama per trait dan bukan pencapaian
target macro QWK4 0,60. Total100 berada pada rentang 40–100, berbeda dari
skor satu trait atau subtotal satu jawaban.

## Training dan verifikasi fold

Terdapat **10 kelompok fit CV / 112 epoch CV**, lalu **1 refit / 6 epoch**:
kontrol 52 epoch CV dan kandidat CE 60 epoch CV. Best epoch kontrol
[6,6,4,8,3], kandidat [12,6,7,4,6]. Ceil median keduanya enam; sesuai tabel
seleksi dan panjang riwayat refit. Patience lima konsisten dengan setiap
akhir fit. Ini jumlah fit/epoch pada rekaman, bukan pengukuran ulang waktu GPU.

| Kandidat | Fold | Jawaban validasi | Epoch selesai | Best epoch | Best QWK4 |
|---|---:|---:|---:|---:|---:|
| E54_00_control | 1 | 430 | 11 | 6 | 0,508040 |
| E54_00_control | 2 | 430 | 11 | 6 | 0,529527 |
| E54_00_control | 3 | 430 | 9 | 4 | 0,508887 |
| E54_00_control | 4 | 429 | 13 | 8 | 0,556647 |
| E54_00_control | 5 | 429 | 8 | 3 | 0,506913 |
| E54_01_org_lang_ce | 1 | 430 | 17 | 12 | 0,492357 |
| E54_01_org_lang_ce | 2 | 430 | 11 | 6 | 0,531734 |
| E54_01_org_lang_ce | 3 | 430 | 12 | 7 | 0,511967 |
| E54_01_org_lang_ce | 4 | 429 | 9 | 4 | 0,543814 |
| E54_01_org_lang_ce | 5 | 429 | 11 | 6 | 0,517411 |

Keanggotaan fold tidak diekspor eksplisit sebagai kolom per prediksi.
Audit merekonstruksi batas fold dari urutan OOF concatenation source dan
jumlah validasi per fold; lalu mengecek kesesuaian metrik epoch terbaik,
jumlah kelas training pada tabel bobot, dan ketiadaan irisan grup/siswa.
Semua cocok. ZIP merekam hash penguncian, tetapi tidak berisi
`selection_locked.json` atau checkpoint model. Waktu penguncian dan byte
bobot final tidak dapat diverifikasi independen dari workbook saja.

Seluruh metrik utama, summary, recall, confusion, subtotal dan Total100
berhasil dihitung ulang dari pasangan skor yang disimpan. Selisih numerik
maksimum sekitar **5,29e-8**, sesuai pembulatan Float32/Excel.
Audit tidak menjalankan training baru.

## Keputusan dan langkah berikutnya

1. Catat E54 selesai. Kandidat CE belum terbukti meningkatkan macro QWK OOF;
   kontrol tetap terpilih, dan E54 belum menggantikan E48.
2. Jangan menambah test kandidat CE atau memilih resep ulang setelah melihat
   holdout ini. Pertahankan fakta bahwa test CE **belum tersedia**.
3. Jika E56 tetap dijalankan sesuai rencana, pembanding OOF treatment branch
   dropout adalah kandidat CE E54 **0,526158**, bukan kontrol E54 0,528981.
   Perbandingan test E56 terhadap E54 kontrol/E48 berbeda dari isolasi efek
   dropout pada resep CE, karena pasangan test CE E54 tidak tersedia.
4. Audit E55/E56 bila hasilnya datang. Jangan menamai variasi bobot, ambang,
   seed atau mekanisme yang sudah diuji sebagai hipotesis baru tanpa audit
   seluruh seri tiga input multi-trait. Tidak membuat kode eksperimen baru
   pada pembaruan dokumentasi ini.
5. Acuan modul belajar tetap E48_00_control. Jangan otomatis mengganti isi
   HTML dengan E54 atau seluruh seri eksperimen.

Agregat JSON: `eksperimen/03_tiga_input_multi_trait/output/checkpoints/E54.json`.
Tabel raw/normalisasi: [CSV](METRIK_MENTAH_DAN_NORMALISASI.csv).
Audit dapat direproduksi dengan `scripts/audit_multitrait_e54_results.py`
dan ZIP privat E54, ZIP E48, serta notebook E54 awal. ZIP/teks/ID/pasangan
skor individual tidak dipublikasikan.
