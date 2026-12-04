# Audit pustaka belajar dan buku kode E48

4 Desember 2026. Perubahan hanya materi, pembaca HTML dan dokumentasi.
Notebook, dataset, label, model serta hasil training tidak diubah.

## Ruang pustaka

`belajar/sidang-7-hari/index.html#literature` memisahkan research gap,
dasar hyperparameter, hasil evaluasi multi-trait, dan standar/sumber.
21 sumber disusun dari register metadata dan catatan pembacaan PDF proyek.
Setiap sumber memiliki penulis, tahun, venue, URL/DOI, temuan, penerapan
pada penelitian, batas relevansi dan keterangan bukti. Kategori/tahun SJR,
ISSN dan Source ID ditambahkan bila bukti tersedia.

- Masalah dimulai dari penilaian manual dan potensi subjektivitas.
- Gap merupakan sintesis koleksi; tidak mengklaim pencarian literatur global lengkap.
- S1/S2/S3 adalah solusi/rancangan pembanding yang diturunkan dari gap.
- Model, nilai konfigurasi dan hasil pembelajaran hanya E48_00_control.
- Paper umum/fondasi menjelaskan mekanisme, bukan membuktikan nilai lokal sebagai optimum.

Standar penulis: lima tahun, Scopus Q1–Q3 atau SINTA 1–2, dengan relevansi
AES multi-trait diperiksa terpisah. Snapshot SJR dipin ke
`ikashnitsky/sjrdata@f7ed8273edd350cfd36db0a4832a5ce1542cf77f`.
Nama file 2026 mengandung data sampai 2025; tahun bukti ditampilkan sesuai isi.
Ini bukti kuartil venue dari mirror, bukan verifikasi rekam artikel di Scopus.
Fondasi sebelum jendela lima tahun diberi status tersendiri. Paper ACL yang
relevan belum dianggap memenuhi syarat kuartil. Tidak mengklaim SINTA bila
buktinya tidak tersedia. Penerbit/ACL yang ditolak proxy CONNECT 403 tidak
dianggap telah dibaca ulang; catatan PDF lokal dan source penulis diberi asal.

Ada 39 entri konfigurasi yang nilainya dicocokkan dengan konfigurasi kandidat
E48 terpilih. Status pemakaian dibedakan: key yang dibaca pipeline,
konstanta literal pada source, dan metadata/key yang tidak mengatur S3.
Contoh penting: `trait_relation_weight=0` bukan sakelar attention antartrait;
source tetap memanggil attention tersebut, tanpa loss relasi tambahan.
`distribution_ce_weight=0` juga bukan bukti ada implementasi CE aktif dalam
`joint_loss` E48. `simple_hidden` adalah jalur single-encoder, bukan head S3.

Tabel evaluasi berisi empat trait test E48 dan delapan baris benchmark
multi-trait dari catatan tabel TRATES, termasuk pembanding ProTACT.
QWK rerata trait dan QWK satu trait diberi unit. Dataset, protokol dan
skala dicantumkan. RMSE/NRMSE/Pearson/AC2 eksternal yang belum diekstrak
bernilai null, tidak diisi dengan perkiraan. Tidak ada rerata RMSE lintas
paper atau klaim bahwa error proyek lebih unggul berdasarkan skala berbeda.
Angka benchmark masih perlu pemeriksaan tabel primer dan indeks artikel
sebelum menjadi bukti perbandingan final skripsi.

## Buku kode tersendiri

`downloads/Belajar_Kode_E48_MultiTrait.html` dan mirror `docs/` identik.
Builder memakai template, CSS, ilustrasi dan pembaca kode buku tiga input
single-trait milik repo. Dashboard eksperimen lama diganti isi E48.

Source dipin pada commit `bf29723a6da5ab00ee81944a20b1331023599919`:
`notebooks/multitrait_reset/AES_Reset_E48_S3_Bayesian_MultiTrait_Total_GPU.ipynb`.
SHA-256 notebook: `9b9a343c8067296310fc72f9dea7e5779950f3b2004568c50f7ae720646995be`.
Seluruh 22 cell kode/2.210 baris dipertahankan, termasuk baris kosong akhir
cell. Setiap cell memiliki SHA-256 dan 121 catatan menunjuk anchor asli.
Ada 22 bagian navigasi, pencarian kode, salin kode/anchor, mode satu catatan,
catatan sejajar, layar penuh dan baca semua blok. Catatan mendalam meliputi
argumen, keluaran, tensor, head aktif setelah assignment ulang, contoh loss,
normalisasi rentang, pembentukan kategori, EMA, CV dan final test.

Definisi satu encoder dan nama peran historis memang ada di source E48
utuh; catatan menandai jalur yang dipakai S3. Tidak menyisipkan source
notebook E-series lain. Satu kontrol+tujuh trial adalah pencarian historis
E48, bukan aturan eksperimen improvement berikutnya. Notebook publik tidak
berisi log eksekusi: tab output menjelaskan ketidaktersediaannya. Hasil
agregat ditampilkan terpisah dari arsip E48, bukan sebagai output cell palsu.
Tidak meng-embed esai, identitas atau pasangan skor individual siswa.

## Verifikasi

- `python scripts/check_e48_learning_expansion.py`: 21 metadata sumber,
  39 nilai konfigurasi tepat, empat set metrik test tepat, normalisasi
  rentang, delapan baris eksternal tanpa error yang direka; semua cell dan
  baris source serta anchor cocok. Uji offline, empat tab pustaka, paging,
  pencarian/filter status dan kelompok, empat pilihan metrik, accordion,
  22 bagian kode, pencarian, dua mode catatan dan layar penuh. Lebar
  320–1.440 px tanpa overflow dokumen; tabel/kode punya gulir sendiri.
- `python scripts/check_visual_lessons.py`: 14 bab, 140 interaksi,
  70 pemeriksaan responsif, simulator, keyboard, offline, tanpa error JS.
- `python scripts/check_aes_study_site.py`: kesamaan ZIP/HTML, 14 bab,
  64 Q&A, 84 blok, timer, catatan/backup, tema, pencarian, fallback storage,
  50 pemeriksaan route/viewport offline, tanpa error JS.
- Screenshot sticky note desktop dan tabel mobile dibaca secara visual.
- Kompilasi Python dan `git diff --check` lulus.

Rebuild: `python scripts/build_e48_code_study.py`, lalu
`python scripts/build_aes_study_site.py` (memerlukan paket Markdown).
Source pustaka di `templates/aes_study/literature.json`; narasi sticky note
di `scripts/e48_code_notes.py`. Katalog diperbarui tanpa mengubah training.

## Pembaruan All code layar penuh · 4 Desember 2026

Atas permintaan penulis, mode semua kode dibagi menjadi 18 bagian proses.
Blok definisi pendukung terpanjang dipecah pada batas fungsi/class untuk
teks/window, encoder/BGE, rubrik, arsitektur, EMA/optimizer dan utilitas
metrik/ekspor. Bagian berikutnya mengikuti data/split, model joint,
training/CV, pembentukan laporan, pencarian/kontrak, lalu pemanggilan input,
fitur, pencarian/seleksi, refit/test, ekspor dan inferensi opsional.
Label membedakan definisi helper/model/training dari eksekusinya.

Navigasi proses tetap terlihat di atas area gulir dan memuat pilihan
bagian, sebelumnya/berikutnya, serta posisi proses/blok/cell/baris.
Penanda mengikuti scroll manual, pencarian kode, dan perpindahan bagian.
Urutan source tidak diubah untuk membuat alur buatan. Seluruh 2.210 baris
muncul tepat sekali, 22 cell dan 121 catatan tetap utuh. Kedua mode
catatan didukung. Mode per blok tetap tersedia.

Source pembagian: `scripts/e48_code_processes.py`; perilaku/tampilan
khusus E48 ada di `scripts/templates/e48_code_processes.js` dan `.css`.
Template buku single-trait bersama tidak diubah.

`python scripts/check_e48_code_processes.py` lulus: 18 bagian, kesamaan
urutan semua pasangan cell/baris, seluruh catatan, 18 tujuan navigasi,
batas tombol sebelumnya/berikutnya, scroll manual, pencarian, dua mode
catatan, perpindahan per-blok/semua, tutup/buka layar penuh, offline,
lebar 320/390/768/1024/1440 px, tanpa error JavaScript. Screenshot desktop
serta mobile dibaca. Pemeriksaan ekspansi E48 lama juga lulus.
ZIP gabungan diperbarui dengan kedua HTML; buku Ruang Belajar tetap sama.
