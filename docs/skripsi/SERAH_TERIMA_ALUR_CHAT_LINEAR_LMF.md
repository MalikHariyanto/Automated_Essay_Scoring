# Serah terima seluruh alur chat: AES empat trait, linear dan Residual LMF

Dokumen ini merangkum keputusan berurutan dalam percakapan sampai audit hasil
revisi Baseline256. Gunakan keputusan terakhir di bawah untuk pekerjaan lanjutan.
Riwayat lengkap pada `SERAH_TERIMA_AI.md` tetap dipertahankan. Jangan mencampur
angka antarversi atau menganggap semua pekerjaan yang pernah diminta sudah selesai.

## 1. Fokus penelitian dan cara bekerja dengan pengguna

- Skripsi membahas automated essay scoring Bahasa Indonesia empat trait terhadap
  skor guru. Sistem Informasi hanya konteks program studi, bukan topik materi utama.
- Rumusan masalah pertama membandingkan model gabungan dengan RoBERTa fine-tuned
  dan BGE frozen; kedua menelusuri performa dan pola kesalahan model gabungan per trait.
- Bahasa penjelasan sederhana, konkret, bertahap; jelaskan istilah dengan contoh
  angka dan potongan kode asli beserta lokasi cell/baris. Pengguna lemah coding,
  tidak terbantu definisi abstrak seperti “memetakan fitur ke keluaran” tanpa contoh.
- Notebook harus native, per bagian, learnable dan tersambung dengan kode aktual.
  Jangan menginisiasi variabel/model asal atau menjamin bebas error tanpa bukti uji.
- Bila informasi wajib kurang dan harus bertanya, pengguna meminta proses terkait
  dijeda sampai menjawab. Jangan menjalankan langkah yang bergantung pada jawaban.
- Excel sederhana, judul manusiawi, sedikit sheet bila cukup; fold, jumlah data,
  best epoch, CV/refit, durasi dan metrik jelas. Unduhan satu ZIP, bukan banyak ZIP.
- Repo penelitian: `MalikHariyanto/Automated_Essay_Scoring`, branch `codex/aes-learning`.
  Repo aplikasi berbeda: `MalikHariyanto/Aplikasi-AES`. Dokumen penelitian di repo AES.
- Jangan menimpa pekerjaan chat lain, force-push, atau mempublikasikan teks/identitas
  siswa dan notebook terisi. Publikasi terbaru hanya agregat analisis yang diminta.

## 2. Perjalanan keputusan arsitektur dan keputusan yang berlaku

Awalnya rubrik pernah diproses terpisah, kemudian pengguna meminta rubrik bersama
soal/kunci/jawaban dengan encoder sesuai skenario. Setelah hasil buruk dan audit
arsitektur, pengguna memilih rubrik sebagai acuan penilaian saja. Permintaan lama
agar teks rubrik ikut di-encode sudah digantikan. Rubrik tetap dibaca untuk kategori
dan laporan, bukan fitur encoder atau aturan otomatis pemberian skor.

Pengguna menolak satu MLP bersama lima keluaran: wajib empat head independen.
Subtotal/total tidak memilih epoch dan tidak masuk loss. Pengguna kemudian memilih
GELU pada hidden dan output Linear tanpa sigmoid. Sigmoid pernah ada di versi lama;
QWK nol tidak boleh disimpulkan disebabkan sigmoid semata. Versi linear terbaru
juga menunjukkan prediksi kategori konstan pada S2.

Pernah dibuat dua rancangan Concat dan Residual LMF. Pengguna memilih Kode 2 Residual
LMF sebagai final saat itu; jangan menambah pembanding keempat tanpa diminta.
Kode 2 lama menyamakan ScalarMix/attention/EMA pada ketiga skenario. Revisi dosen
terbaru menghapus tambahan tersebut dari S1/S2, mempertahankan sistem lengkap S3,
serta memberi proyeksi learnable256 pada baseline. Keputusan terbaru ini berlaku.

| Skenario revisi | Alur yang berlaku |
|---|---|
| S1 | Tiga teks → tokenizer RoBERTa → RoBERTa fine-tuned → last-layer CLS per window → mean antarwindow → Linear768→256 → empat MLP256→256→1, GELU/dropout0,30 |
| S2 | Tiga teks → tokenizer BGE → BGE frozen → last-layer CLS per window → mean antarwindow → L2 → Linear1024→256 → empat MLP256→256→1, GELU/dropout0,30 |
| S3 | RoBERTa fine-tuned dan BGE frozen, ScalarMix4 per trait serta prompt attention → mean antarwindow; RoBERTa768 dan proyeksi BGE256 → concat1024 + alpha×Residual LMF rank4 → empat hidden256/GELU, prompt residual/intertrait attention → empat Linear256→1; inferensi EMA |

S1/S2 tanpa ScalarMix, prompt attention, prompt residual, intertrait attention,
LMF/alpha dan EMA; inferensi bobot online. LayerNorm tidak mengubah jumlah dimensi.
S3 masukan head tetap1024 (768+256), hidden head256. Encoder bukan “ditambah menjadi
dua atau tiga” pada baseline; S1 hanya RoBERTa, S2 hanya BGE, S3 keduanya.

Perbandingan terbaru adalah tiga sistem lengkap. Banyak komponen berbeda, sehingga
hasil tidak mengisolasi efek LMF atau membuktikan dimensi256 menyebabkan penurunan.
Tujuan penelitian tidak membenarkan mengubah evaluasi agar S3 menang.

## 3. Input, target, split, hyperparameter dan metrik

- X berupa soal, kunci/acuan dan jawaban siswa; skor guru adalah y, tidak masuk
  forward/tokenisasi. Tokenisasi mengikuti encoder masing-masing. Semua token
  teks dicakup lewat window, bukan memotong jawaban menjadi satu window saja.
- Dataset2.690 jawaban,269 siswa,4 sekolah. Isi0–4, Organisasi/Kebahasaan/Mekanik0–2.
  Pengguna mengonfirmasi skor0 sah, tetap digunakan normal, tanpa penghapusan khusus.
- Seed42. Kelompok terhubung berdasarkan siswa dan duplikasi teks ternormalisasi;
  2.130 development,560 TEST,5fold development, split sama antar skenario.
- Data/rubrik otomatis GitHub pin `c52626e674486bf8503bd6486774cd79a6dffd5c` pada
  `skripsi_final/input/Dataset_AES.xlsx` dan `Rubrik_AES.xlsx`.
- LR encoder RoBERTa5e-6 dan modul baru1e-4; AdamW, WD0,03 (alpha0), warmup0,1,
  gradient clip1, effective batch8/micro1, maksimal25epoch, patience5.
  Pengguna meminta LR sederhana, bukan angka hasil pencarian sangat presisi.
- Loss MSE seragam empat target dinormalisasi menurut rentang [4,2,2,2].
  Epoch dipilih RMSE normalisasi gabungan empat trait validasi, tanpa subtotal.
  Refit memakai ceil median best epoch lima fold; TEST tidak memilih epoch otomatis.
- RMSE/Pearson dari skor kontinu pada skala rubrik asli, tanpa clipping. QWK dan AC2
  berbobot kuadratik dari kategori legal setelah clipping dan pembulatan terdekat,
  tie ke bawah. Linear bisa melewati batas; jelaskan kebijakan yang digunakan.
- Ringkasan macro adalah rata-rata metrik empat trait, bukan flatten semua pasangan
  dan bukan metrik skor total. Total tampilan hanya penjumlahan empat skor.
- RMSE normalisasi bukan persentase error/akurasi. AC2 juga bukan akurasi.
  QWK0 dapat muncul pada prediksi kategori konstan meski banyak kategori tepat.
  AC2 membutuhkan pasangan penilaian; guru dan model dapat menjadi dua pihak yang
  dibandingkan, bukan satu deret penilaian tanpa pasangan sebagai agreement.

## 4. Notebook revisi, checkpoint dan output

Source `skripsi_final/notebook/AES_Revisi_Baseline256_S3_Residual_LMF.ipynb`.
Builder `scripts/build_revisi_baseline256_notebook.py`, komponen di
`scripts/revisi_baseline256_components.py`, mirror `scripts/revisi_baseline256_native.py`.
Fingerprint kode `c3d0a96135047445272e428b5f68c5bc44b525ef4211552370aa3dfea92c83a5`.
Pin publik notebook `c01f7050c1c7a6262c286c833ae870ea905b1c79`.
Panduan `skripsi_final/PANDUAN_REVISI_BASELINE256.md`.

17 bagian utama dan06B,18cell kode. Tiga uji CPU dengan encoder/tokenizer sintetis
lulus; input/split asli juga diperiksa. Uji sintetis bukan hasil penelitian.
Hasil penelitian terbaru berasal dari berkas pengguna yang diaudit, bukan training
GPU yang dijalankan asisten atau inferensi ulang checkpoint.

Folder Drive baru:
`MyDrive/AES_Empat_Trait_Linear/AES_Revisi_Baseline256_S3_Residual_LMF`.
Setiap fold selesai disimpan dengan prediksi/checkpoint/marker dan pemeriksaan hash.
Run All dengan config/kode/data sama dapat melewati fold yang sudah lengkap.
Fold yang terputus di tengah harus diulang: tidak ada resume optimizer tengah epoch.
Disconnect jaringan tidak otomatis mem-pause server Colab dan tidak menjamin runtime
tetap hidup. File Drive tersimpan bertahan; RAM runtime tidak boleh diandalkan.
Kode rescue traceback lama pernah gagal fingerprint/frame; jangan menyarankan
menjalankannya lagi sebagai pengganti mekanisme checkpoint yang sekarang.

Output satu `Hasil_AES_Revisi.zip` tanpa nested ZIP berisi ringkasan penelitian,
folder S1/S2/S3, Excel04/05, konfigurasi, checkpoint CV/refit dan metadata.
Grafik mencakup loss/training-validasi per fold dengan best epoch, refit tanpa
validasi palsu, metrik TEST, scatter, distribusi dan error. Confusion matrix satu
gambar3×4panel, bukan12 berkas terpisah. Tidak ada TEST per epoch.

Encoding/Hasil_Encoding.xlsx mempunyai sheet utama tepat4kolom: gabungan soal,
kunci dan jawaban di satu kolom, diikuti embedding S1/S2/S3. Sepuluh jawaban siswa
TEST lengkap, empat trait per jawaban=40baris. Vektor256/256/1024 lengkap; baseline
berbagi vektor input antarempat head sehingga pengulangan memang disengaja.
Ada30NPZ seluruh array dan grafik token/fitur/fusion. Jangan menukar istilah token
embedding, output pooling, input head dan skor akhir.

## 5. Hasil terbaru yang sudah diaudit

Pengguna mengirim10file: Ringkasan_Penelitian.xlsx dan masing-masing S1/S2/S3 berkas
04_Prediksi_dan_Evaluasi.xlsx,05_Riwayat_Pelatihan.xlsx,configuration.json.
Bobot.pt dan embedding tidak diperlukan untuk audit laporan ini. Nama file sama
diidentifikasi lewat isi, bukan urutan unggahan semata.

| Uji560 jawaban, macro4trait | RMSE poin | Pearson | QWK | AC2 |
|---|---:|---:|---:|---:|
| S1 | 0,336721 | 0,447106 | 0,357858 | 0,968740 |
| S2 | 0,345963 | 0,390200 | 0,159867 | 0,968004 |
| S3 | 0,319890 | 0,524998 | 0,439638 | 0,970523 |

S3 unggul macro empat metrik pada run revisi ini. Jangan memakai narasi hasil Kode2
lama “S1 unggul RMSE/Pearson/AC2, S3 unggul QWK sangat tipis” untuk tabel baru ini.

| QWK uji per trait | S1 | S2 | S3 |
|---|---:|---:|---:|
| Isi | 0,548659 | 0,336722 | 0,519683 |
| Organisasi | 0,273142 | 0 | 0,260806 |
| Kebahasaan | 0,264706 | 0,156627 | 0,334008 |
| Mekanik | 0,344926 | 0,146121 | 0,644054 |

Mekanik skor guru1: S3 tepat44/70, S1 18/70, S2 3/70. Organisasi guru1:
S3 dan S1 hanya5/29. Jadi S3 belum menyelesaikan masalah kategori minoritas.

Organisasi S2 seluruh560TEST menjadi kategori2, kontinu1,512274–2,271004.
Guru:0=2,1=29,2=529. Kategori tepat529/560=94,46%, QWK0, AC2 0,982541.
Seluruh2.130OOF juga kategori2; QWK Organisasi lima best fold semuanya0.
Ini bukti nyata kategori konstan, bukan hanya dugaan karena label imbalance.

| Ketepatan kategori uji | Sel trait benar/2240 | Empat trait sekaligus/560 |
|---|---:|---:|
| S1 | 1907 (85,13%) | 329 (58,75%) |
| S2 | 1879 (83,88%) | 294 (52,50%) |
| S3 | 1913 (85,40%) | 324 (57,86%) |

Pembanding konstan mayoritas TRAIN [4,2,2,2] sudah82,59% sel trait benar dan295/560
semua trait benar. Jangan menyebut80-an% sebagai bukti kuat tanpa pembanding ini.
Dua jawaban skor0 seluruh trait semuanya TEST; tidak ada label0 di development.
Semua model gagal kategori0, dengan hanya2contoh kesimpulan kategori tersebut terbatas.
Jangan memindahkan data atau menghapus skor0 sesudah melihat hasil.

Best epoch S1=[1,7,7,8,4], refit7; S2=[17,18,25,24,23],refit23;
S3=[5,5,4,4,4],refit4. Total fit CV+refit tercatat154,97/423,28/343,23menit.
S2 fold3–5 mencapai batas25; tidak semuanya berhenti karena early stopping.

Hitung ulang36kombinasi tahap/trait/skenario cocok toleransi1e-10; kategori cocok;
ID/teks/label/split identik antar skenario, tidak ada overlap ID siswa dev–TEST.
Ini bukan bukti bebas seluruh kebocoran atau verifikasi model checkpoint.
TEST yang sama pernah dilihat pada eksperimen terdahulu; revisi pascahasil harus
diungkapkan. Satu seed/fold tidak membuktikan signifikansi atau kausalitas.

Analisis publik pin `41d407419df57f09cc1f0ce689f91c152ab5dc75`:
- `skripsi_final/hasil/analisis_revisi_baseline256/Laporan_Analisis.md`.
- `skripsi_final/hasil/analisis_revisi_baseline256/Analisis_Hasil_AES_Revisi.xlsx`.
- `downloads/hasil/Paket_Analisis_Hasil_AES_Revisi.zip`.

## 6. Streamlit, GitHub, Hugging Face dan file satu siswa

Aplikasi tetap prototipe **S3 saja** sesuai tujuan model usulan dan rumusan masalah2.
Rencana menambah tiga model di aplikasi pernah dibatalkan. Perbandingan S1/S2/S3
tetap wajib di pembahasan penelitian. Jangan menyamakan pilihan prototipe dengan
klaim S3 selalu terbaik. Perubahan UI terakhir hanya dashboard; sidebar dan menu lain
yang disukai pengguna tetap. Hasil ringkas dengan diagram lingkaran, tanpa label
prediksi kontinu di UI. Angka kontinu tetap sah untuk metrik internal/analisis.

Source aplikasi root `app.py`, `inference.py`, `model.py`; bobot tidak berada di
folder source GitHub. ModelHub `Mahasena/AES-LMF` menyimpan model_final_refit.pt,
configuration.json,complete.json. Backbone HF RoBERTa/BGE diunduh dan dijalankan
lokal server dengan from_pretrained; bukan panggilan berbayar Inference Providers.
Docker menyediakan lingkungan Python/Streamlit, HF Spaces Docker Blank menjalankan
aplikasi, ModelHub menyimpan artefak, GitHub menyimpan kode.

401 dapat berarti token tidak sah/tidak berizin atau repo salah/privat; jangan
meminta pengguna mengirim token. HF_TOKEN environment mendahului st.secrets pada
loader lama; local secrets dan HF Spaces secrets berbeda. Error402 milik teman
berasal dari router Inference Providers/kredit, tidak selesai hanya mengganti token.

Alur satu siswa10soal: soal/kunci preset `data/soal_kunci.json`; unggah jawaban siswa
serta skor guru opsional untuk perbandingan guru–model per trait dan jumlah skor.
Template publik kosong di `examples/Template_Satu_Siswa_10_Soal.xlsx`; contoh nyata
siswa tetap privat. Jangan upload jawaban siswa untuk memenuhi permintaan source.

Versi aplikasi terakhir yang tercatat34bb9f6 memakai fingerprint Kode2 lama dan EMA.
Checkpoint revisi Baseline256/S3 memiliki fingerprint baru; belum disinkronkan ke
loader aplikasi, belum parity checkpoint nyata. Jangan klaim aplikasi sudah memakai
hasil run terbaru. Local pengguna memiliki Dockerfile modified dan .venv untracked;
jangan reset/hapus. Git pull ff-only sebelumnya berhasil.

## 7. Skripsi, sitasi, materi belajar dan presentasi

- BabIV fokus data, eksperimen dan kesalahan, bukan daftar status integrasi aplikasi.
  Streamlit luaran pendukung. Pertahankan struktur naskah dan bentuk diagram lama,
  ikuti PANDUAN SKRIPSI REAL; contoh skripsi AES hanya acuan, bukan disalin.
- Grafik dapat diambil dari keluaran Excel/checkpoint atau Colab instan tanpa
  training ulang. Screenshot harus cocok UI aktual; jangan mengarang tampilan/model.
- Sitasi utama5tahun terakhir, relevan AES/multi-trait, ScopusQ1–Q3 atau Sinta1–2;
  teori dasar boleh20tahun, minimal5buku termasuk Sugiyono. Audit kepatuhan belum
  boleh dinyatakan lengkap tanpa verifikasi referensi/indeks. Pengguna meminta
  struktur field Mendeley, bukan sekadar link modelcard. Jangan mengarang tahun HF.
- Materi Ruang Belajar AES/Paket-Belajar-Sidang-HTML harus menjelaskan skripsi AES,
  teori dengan bukti, rumus, contoh numerik/kode; bukan uraian umum SI atau kuis saja.
  Menu Jawaban fundamental menjelaskan alasan prototipe S3 dengan hasil dan batasnya.
- HTML Spiderman dan Bukti_Arsitektur_Kode2.html bersumber Kode2 lama; belum otomatis
  sesuai baseline256. Jangan menyatakan bukti source lama sebagai source revisi.
  Pin paket bukti b2ed55ebe128d04d8e2583c5e0548eb364685531.
- Pengguna juga pernah meminta Word rapi untuk pembelajaran/HF; artefak historis
  tercatat di serah terima utama. Status mutakhir setiap artefak perlu dibaca sebelum
  menjanjikan sinkronisasi. Pembuatan notebook revisi tidak mengubah DOCX/HTML/app.
- Permintaan Canva BabIV/V maksimal15slide belum selesai pada desain yang ditautkan:
  https://www.canva.com/design/DAHVSd--Hm0/97UyLUS62gwolPHXDuVVrw/edit .
  Akses/integrasi tidak tersedia saat itu; jangan klaim telah mengedit desain tersebut.
- Permintaan paper QWK/AC2 selain QWK Is Not Enough pernah dibahas; jangan menganggap
  seluruh daftar paper atau verifikasi jurnal sudah selesai dari audit hasil ini.

## 8. Prioritas setelah serah terima ini

Permintaan terakhir hanya pembaruan MD dan publikasi sesuai alur repo. Jangan mulai
training, mengubah split/loss/threshold, atau merombak UI/DOCX tanpa instruksi baru.
Jika diminta menyelaraskan skripsi, pakai hasil run revisi pada bagian5, pertahankan
hasil lama sebagai riwayat, jelaskan kelemahan per trait dan batas penggunaan TEST.
Jika diminta deploy model baru, selaraskan kontrak loader dan uji parity empat skor
terlebih dahulu; jangan menganggap tiga file lama otomatis cocok.
