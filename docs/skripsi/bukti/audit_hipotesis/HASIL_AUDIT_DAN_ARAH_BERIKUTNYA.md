# Audit hipotesis multi-trait: temuan dan keputusan

4 Desember 2026. Acuan materi belajar tetap E48_00_control. Target penelitian
macro QWK empat trait 0,60 belum tercapai pada evaluasi independen.

## Hasil audit utama

Audit mencakup **75 notebook bernama unik**:70 reset dan5 prototipe sebelum
reset, ditambah bukti ensemble E26 yang tidak mempunyai notebook training
baru. Register memuat **64 kasus reset** untuk nomor E1–E56 beserta varian
huruf dan dua E45. Ada45 kasus dengan snapshot metrik scorer,11 kasus yang
sumber kodenya ada tetapi hasil tidak ditemukan dalam bundle audit,3 pilot
inferensi,1 ensemble,1 stub dinonaktifkan,1 teacher preflight terhenti, serta
E55kode tanpa hasil dan E56masih berjalan menurut keterangan pengguna.
Kategori ini tidak menghitung jumlah run GPU dan tidak menyatakan semua
kode pernah dijalankan.

**Koreksi penting:** gate encoder per trait E53 sudah memiliki pendahulu
E6/E15/E16. Fitur khusus kebahasaan/mekanik pun sudah E43; ordinal dan CE
punya beberapa tahap; “coba gate/fitur grammar/ordinal lagi” tidak otomatis
memenuhi syarat pengguna tentang hipotesis baru. Sebaliknya, tidak semua
hal bernama gate atau dropout identik: E33 mengatur residual ANTARTRAIT,
sementara E56 mematikan seluruh cabang BGE, bukan neuron MLP biasa.

[Register semua kasus](REGISTER_HIPOTESIS_E1_E56.md) ·
[JSON dengan commit/hash/source dan metrik](REGISTER_HIPOTESIS_E1_E56.json).

## Keluarga yang sudah punya riwayat

| Keluarga | Riwayat | Keputusan novelty |
|---|---|---|
| Gate fusion encoder per trait | E6, E15, E16, E53 | Keluarga sudah ada sejak awal; E53 adalah penerapan ulang pada fondasi E48, bukan ide gate per trait pertama. |
| Bobot fusion tetap/shared | E7, E51 | Bedakan bobot global per trait E7, dua bobot global lintas trait E51 dan mode gated-shared yang tersedia dalam kode. |
| Gate/residual attention antartrait | E4, E9–E13, E33, E34 | E33 gate residual berbeda dari gate dua encoder; mematikan relasi juga pernah diuji. |
| Pooling, BiGRU dan co-attention | E3, legacy, E27 | Penggantian CLS/attention/urutan token bukan ruang kosong. |
| ScalarMix dan EMA | E28–E31 | Shared→per-trait dan EMA sudah diimplementasikan; pengaturan ulang bukan keluarga baru. |
| Bobot minoritas/LDS | E5, E17B, E19, E23, E25, E50, E55 | Rasio lain atau trait sasaran lain adalah variasi keluarga yang sama; jelaskan perbedaannya. |
| Ordinal dan CE | E32, E40–E42, E54–E55 | BCE batas scalar, logits expected-score+CE tambahan dan CE pengganti MSE adalah submekanisme berbeda tetapi sudah tercatat. |
| Kalibrasi kategori | E49 | Pernah fit ambang OOF; gain fit tidak bertahan menyeluruh di test. Per-soal harus diakui ekstensi, bukan ide kalibrasi pertama. |
| Rubrik dan query kontekstual | E35, E37–E39 | Rubric attention, LR per trait dan query bergantung input sudah ada. |
| Fitur kebahasaan/ortografi dan struktur kalimat | E43, E44 | Delapan fitur bahasa, sepuluh indikator mekanik dan sentenceBiGRU Organisasi sudah pernah diimplementasikan dan memiliki hasil. |
| Mixture of Experts | E45-MOE | Ada hasil scorer, berbeda dari E45 teacher LLM. |
| Teacher pairwise/ranking | E45-LLM, E46 | Kodenya ada; preflight v1 gagal, perbaikan v2 belum mempunyai bukti hasil student pada bundle ini. |
| Bukti isi regex/NLI/QA | E8, E18A, E22, E24/B/C | NLI/QA adalah pilot bukti; E18A dinonaktifkan. Jangan menyebut pilot sebagai peningkatan scorer. |
| Ensemble/checkpoint/refit/HPO | E17D/E, E18B, E20/21, E26, E30, E48 | Ini perubahan protokol, pencarian atau kombinasi prediksi yang sudah tercatat. |
| Tugas bantu subtotal | E47, E52 | Head subtotal dan consistency penjumlahan trait sudah ada; angka lambda baru bukan otomatis hipotesis baru. |
| Dropout seluruh cabang BGE | E56 | Berbeda dari dropout neuron MLP E17C. Kode aktif; run terakhir dilaporkan masih berjalan, hasil belum diterima. |

## Benturan label yang berhasil dibedakan

### E45 bukan satu mekanisme

Snapshot `E45.json` mempunyai fingerprint `c7c2c629…`, konfigurasi
`moe_shared_experts=2`, `moe_width=64`, dan tabel `MoE Validasi B`. Ini
**MoE** dengan OOF-B macro QWK 0,526882 pada 1.070 development lama. Jangan
menempelkan hasil itu pada teacher LLM pairwise.

E45 LLM memiliki source tersendiri. Dokumen teacher zero menyatakan128 pasangan
v1 ditolak (87 order-inconsistent,41 low-confidence), sehingga student belum
mulai. Ada source perbaikan v2; tidak ada bukti skor student setelah perbaikan
pada bundle ini. E46 adalah kontrol tanpa teacher/pairwise. Maka “LLM sudah
terbukti menurunkan QWK sebesar angka MoE” tidak sah.

### E14/E16 tidak dapat dibedakan dari metadata saja

File bernama E14 shared-head dan E16 gated+attention mempunyai penanda
metadata `9b104dad…` yang diwariskan, tetapi byte notebook serta isi
kodenya berbeda. E14 current mempunyai shared concat; E16 mempunyai empat
router dinamis dan attention. Snapshot E14 mencatat `bbf4d90c…`, yang tidak
cocok dengan revisi E14 yang diperiksa, termasuk arsip publik commit 9f064029.
Sumber yang persis mengeksekusi snapshot tersebut belum dipastikan. Audit
mencatat gap ini, tidak memperbaiki/menjalankan notebook lama atau mengarang
kecocokan source. Ini bukan klaim terjadi tabrakan SHA-256 kriptografis.

E17E juga mewarisi sebagian label `Reset_E17C`, meskipun isi menjalankan
Optuna TPE. Karena itu register memeriksa isi, nama/path, konfigurasi,
penanda source dan bukti hasil bersama, bukan satu field metadata.

## Hasil historis harus dibaca dalam rezimnya

Mayoritas snapshot sebelum E47 memakai 1.340 jawaban/1.070 development/270 test;
E47 ke atas memakai 2.690 sumber, 2.688 valid/2.148 development/540 test. Beberapa
split historis pun berbeda. Nilai QWK lama tidak boleh diurutkan bersama
nilai baru sebagai leaderboard yang sepadan. Aturan minimum RMSE5 output,
checkpoint B dalam margin RMSE, dan maksimum QWK4 juga berbeda.

Dalam kelompok data baru, test yang tercatat antara lain:

| Run | Macro QWK4 test | Catatan |
|---|---:|---|
| E48 kontrol | 0,434555 | Acuan yang dipilih pengguna; minimum RMSE5 untuk seleksi. |
| E49 kalibrasi | 0,421495 | OOF fitting kalibrator 0,545125 bukan evaluasi independen. |
| E50 rasio 1,5 | 0,418662 | OOF 0,541953; kontrol test E50 tidak tersedia. |
| E51 weighted | 0,412399 | Hanya mode weighted terbukti pada snapshot, bukan run gated-shared. |
| E52 consistency | 0,399734 | Head subtotal tetap aktif. |
| E53 gate per trait | 0,410835 | ZIP privat diverifikasi; keluarga gate lama pada fondasi baru. |
| E54 kontrol | 0,407270 | CE kalah OOF 0,526158 vs kontrol 0,528981; test CE tidak tersedia. |
| E55 | Belum tersedia | Variasi rasio CE 1,5. |
| E56 | Belum tersedia | Status terakhir masih berjalan; baseline adalah kandidat CE E54. |

E54 diagnosis baru menunjukkan gangguan lintas trait: Org +3 kategori tepat,
Lang −2, Mekanik −7, Isi +16 yang terutama datang dari skor 4. Ini alasan mengukur
mekanisme berikutnya, bukan bukti penyebabnya sudah diketahui. Tetap hindari
pemilihan model/ambang per trait dari holdout yang sudah dilihat.

## Ruang bukti yang masih kosong: arah gradien tiap tugas

Tidak ditemukan `PCGrad`, `CAGrad`, `GradNorm`, `autograd.grad`, backward
`retain_graph=True`, `register_hook`, atau akses langsung `parameter.grad`
pada75 source notebook yang diperiksa. Source training yang relevan
menggabungkan loss lalu melakukan backward gabungan. Hasil pencarian
beserta cakupan query disimpan dalam JSON. Ini bukti terbatas sumber yang
diperiksa, bukan klaim seluruh dunia/percakapan di luar repo belum pernah
menggunakan metode tersebut.

E33/E34/E43/MoE sudah menguji gagasan mengurangi kompromi antartrait melalui
representasi atau pertukaran hidden. Jadi **hipotesis besar “interferensi
antartrait” bukan baru**. Yang belum ditemukan adalah pengukuran langsung
arah gradien tiap loss pada parameter bersama. PCGrad adalah contoh
mekanisme optimisasi berbeda, bukan otomatis hipotesis baru yang memenuhi
syarat pengguna. Audit ini belum memverifikasi paper AES/indeks yang sesuai
standar untuk memilih metode tersebut; jangan menjanjikan sebagai E57.

## Rekomendasi audit berikutnya yang konkret

1. Pertahankan run E56. Saat hasilnya datang, bandingkan OOF terhadap kandidat
   CE E54 **0,526158**, lalu kontrol **0,528981**, dan baca per trait/per-soal.
   Test CE E54 tidak tersedia sehingga efek dropout tidak bisa diisolasi
   dari pasangan test itu. Tidak menambah test CE setelah melihat holdout.
2. Jika diperlukan setelah hasil E56, lakukan **probe gradien tanpa
   optimizer.step** pada data TRAIN saja: norma gradien tiap trait,
   cosine pasangan pada parameter bersama, serta hubungan dengan soal dan
   label. Subtotal sebagai tugas bantu juga harus dicatat. Satu arah rata-rata
   saja tidak cukup; laporkan distribusi antarbatch/soal dan ukuran sampel.
3. Probe memerlukan bobot model+konfigurasi+subset TRAIN yang sesuai. ZIP Excel
   E54/diagnostik tidak menyimpan bobot. Jika hanya bobot EMA akhir tersedia,
   hasilnya adalah diagnosis lokal di titik EMA akhir, bukan rekonstruksi
   gradien online yang benar-benar terjadi selama training. Jangan mengklaim
   sejarah gradien dapat dipulihkan dari tabel error.
4. Bila bukti konflik tidak mendukung, jangan otomatis memasang gradient
   surgery. Periksa kesesuaian rubrik/label dan perbedaan soal 2/3/10 pada
   development; perubahan label memerlukan keputusan guru, bukan model.
5. Treatment baru baru dipilih setelah bukti mekanisme, pembanding, kebaruan
   terhadap register dan sumber paper dinilai. Paper inti tetap lima tahun,
   Scopus Q1–Q3 atau SINTA 1–2 dan relevansi multi-trait, dengan batas sumber
   fondasi lama disebut jelas. Tidak ada klaim metode baru telah lolos filter.

Audit ini tidak membuat atau menjalankan E57, tidak mengubah E56, label,
training, hasil, atau HTML belajar. Bila nanti ada improvement, tetap
**satu resep S3 terpilih+treatment pilihan, 5CV+1 refit/test**, perangkat
otomatis dan input GitHub. Register bukan alasan memasukkan semua E ke
materi belajar yang tetap memakai E48_00_control.

## Batas dan pemeriksaan

Source GitHub dicatat dengan commit dan SHA-256 byte, mirror dikeluarkan
agar tidak menghitung file sama dua kali. Varian CPU, seed, launcher dan
MoE/LLM tetap dipisahkan sesuai perannya. Hasil numerik berasal dari agregat
repo dan E53 ZIP privat yang CRC/manifest/workbook-nya diperiksa; audit ini
bukan penghitungan ulang seluruh prediksi privat E1–E56. Metrik OOF macro
empat trait yang bisa direkonstruksi dihitung dari empat koefisien terkait,
bukan dari Total100 atau mean QWK seluruh soal. Semua status tersedia/tidak
tersedia diberi batas; tidak ada data/ID/prediksi individual dipublikasikan.
