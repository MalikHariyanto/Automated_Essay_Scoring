# Ruang Belajar AES — verifikasi HTML, 3 Desember 2026

Permintaan: jadikan paket belajar sidang sebuah HTML sederhana dengan warna lembut, pemetaan mudah diikuti, serta visual yang membantu pemahaman. Materi tetap mengikuti enam dokumen Markdown `belajar/sidang-7-hari`, bukan mengganti isi penelitian atau mengaktifkan ulang aplikasi lama.

## Hasil

Satu HTML mandiri dengan CSS/JS/data materi inline. ZIP hanya berisi `ruang-belajar-aes/index.html` dan `Buka-Dulu.txt`. Ekstrak lalu buka HTML di browser; tidak perlu server atau internet untuk membaca. Link keluar ke referensi memerlukan internet bila diklik. Progres dan catatan disimpan lokal jika browser mengizinkan; fallback memori dan ekspor/impor JSON tersedia.

Navigasi: beranda, roadmap tujuh hari, 14 bab, peta pemahaman, 64 tanya jawab, peta kode E50, catatan, sumber. Diagram: piramida kerangka belajar tanpa klaim retensi, peta enam cabang dan alur AES. Timer 10/5, jeda panjang 20/25/30 menit setelah tiga fokus. Timer menunggu pengguna memulai fase berikutnya.

## Pemeriksaan yang dilakukan

`python scripts/check_aes_study_site.py` lulus:

- Kesamaan byte HTML di ZIP dan hasil builder; 14 bab, 64 pertanyaan, 12 blok/hari.
- Penanda blok/bab, catatan dan tema bertahan setelah reload.
- Teks catatan mirip HTML tetap teks; ekspor/impor backup, penolakan format salah dan penyaringan kunci/rentang yang tidak sah.
- Pencarian global, filter pertanyaan/fungsi, tautan diagram dan navigasi bab.
- Timer mulai/jeda/reset, transisi fokus→jeda singkat, fokus ketiga→jeda panjang, pengaturan durasi, kembali fokus. Pengujian deadline disimulasikan agar tidak menunggu tiga sesi nyata.
- Pintasan pencarian, menu ponsel/Escape, navigasi tersembunyi tidak dapat difokuskan, mode baca.
- Sepuluh rute pada lima lebar 1440/1024/768/390/320 piksel, tanpa halaman melebar keluar viewport; tabel/diagram dapat digeser di dalam panel.
- Navigasi materi saat jaringan browser dinonaktifkan: tidak ada permintaan jaringan baru. Penyimpanan ditolak tetap dapat membaca/menulis catatan sementara dengan pemberitahuan.
- Tidak ada error JavaScript. Screenshot desktop, ponsel dan peta konsep diperiksa secara visual; screenshot teknis tetap di `outputs/` yang diabaikan Git.

`node --check templates/aes_study/app.js` juga lulus. Browser dikelola memblokir `file://`; pemeriksaan browser memakai server HTTP lokal untuk menjalankan file identik. Tidak mengklaim telah menguji pembukaan `file://` pada semua perangkat. HTML tidak memuat fetch, import, CDN, font, atau aset jaringan. Tidak ada training/GPU baru.

## Bangun ulang

```bash
python -m pip install 'Markdown>=3.7,<4'
python scripts/build_aes_study_site.py
# Pemeriksaan opsional: paket playwright dan Chromium lokal dibutuhkan.
python scripts/check_aes_study_site.py
```

Pembaca tidak perlu menginstal dependensi di atas. Dependensi hanya untuk membangun/menguji. `CHROMIUM_PATH` dapat menunjuk binary Chromium selain `/usr/bin/chromium`.

## Batas materi

E50 dipakai untuk peta kode terbaru; angka OOF dari chat tidak diklaim hasil test final/pemenang. Naskah lama 1.340 jawaban dan eksperimen baru 2.690/2.688 dibedakan. Evaluasi empat trait per jawaban tetap utama. Instagram/YouTube gagal diakses (403), sehingga tidak ada atribusi isi postingan/video. Tidak menyertakan teks, identitas atau skor individual siswa. Enam sumber Markdown tidak diubah pada revisi antarmuka ini.

## Versi alat dan artefak

```json
{
  "tools": {
    "chromium": "Chromium 156.0.8078.79 built on Debian GNU/Linux 13 (trixie)",
    "playwright": "1.62.0"
  },
  "artifacts": {
    "belajar/sidang-7-hari/index.html": {
      "bytes": 207327,
      "sha256": "912ae398f98a5fe7d12f2a0fe8b7e1f9a45d1f1465c45e1b76edcd1974d3bbfa"
    },
    "belajar/Paket-Belajar-Sidang-HTML.zip": {
      "bytes": 49523,
      "sha256": "f1dd5d2f73eef6905f5ef8ef75118591c805cc0d9f3178f5eb5472a65a61873c"
    }
  }
}
```

## Pembaruan 3 Desember 2026 · hasil final dan kandidat baru

PaketMDunggahan pengguna dicocokkan: keenamMD identik denganbaseGitHubsebelum
edit. Jadwal10/5,84blok,14bab,64Q&A,peta kodeE50 danfiturcatatan tetap.
MaterihasilsekarangmenggunakanZIPfinalE50:kontrolOOF0,531715,rasio1,5
pemenangOOF0,541953,testmacroQWK4=0,418662/NRMSE4=0,255335/1823benar.
E48tetaplebihbaiktestglobal;tidakmembawailustrasimenjadihasilpenelitian.
Tambahkanpenjelasanweighted/gatedconcatenation danconsistencysubtotal sebagai
hipotesisE51/E52yangbelumhasilGPU,termasukbataspaper/lokalitasangka.

Build:`PYTHONPATH=/tmp/aes-html-deps python scripts/build_aes_study_site.py`.
Markdown dependencydipasangterpisahdi/tmp. Browsercheck:
`python scripts/check_aes_study_site.py` PASS:50route/viewportofflinechecks,
ZIPparity,14bab/64Q&A/84blok,search/filter,diagrams,timer,themes,mobile/keyboard,
notes/progress/importexport/storagefallback,tanpaJSerror.
PaketMD6filejugadibangunulangdanZIPintegritydicek. TidakmengubahtrainingE50.

## Materi Inti visual · 4 Desember 2026 · Asia/Bangkok

Permintaan penulis: penjelasan lengkap dari fundamental ke teori spesifik,
namun efektif, visual, interaktif dan nyaman; gunakan gambar pertanyaan sidang
sebagai acuan susunan topik. Bukan sekadar memindahkan narasi panjang ke HTML.

Implementasi:

- 14 pelajaran terkurasi dari dasar penelitian sampai audit kode/sidang.
- 42 kartu definisi dalam peta konsep yang bisa dipilih; 56 langkah proses
  dengan penjelasan, tombol sebelumnya/berikutnya dan status langkah.
- 14 contoh serta peringatan konsep yang sering tertukar;14 latihan pilihan
  dengan feedback untuk jawaban kosong/salah/benar dan alasan substantif.
- Rincian teori dari MD tetap disajikan lengkap dalam accordion per topik;
  pencarian tetap mengindeks teks lengkap serta konsep baru.
- ERD ilustratif siswa/soal/jawaban, peta AI/ML/DL/NLP, arsitektur RoBERTa+BGE,
  dua simulasi lima fold, lab konversi RMSE dan roadmap presentasi sidang.
- Rumus jumlah subtotal normalized mengikuti rentang3/1/1/1; contoh sintetis
  dibedakan dari angka agregatE50. Tidak mengklaim hasil eksperimen baru.
- Materi visual terpusat `templates/aes_study/visual-lessons.json`;
  interaksi `lessons.js`, style dan build tetap standalone tanpa CDN.

Pemeriksaan aktual:

`python scripts/check_visual_lessons.py`: PASS14bab,112interaksi konsep/alur/
quiz/teori,70pemeriksaanresponsif(1440/1024/768/390/320),keyboard,simulatorfold,
labRMSE,offline,modegelap,tanpaJSerror. Overflow judul rumus pada390/320 ditemukan
lalu diperbaiki dengan pembungkusan teks sebelumkelulusan. Pemeriksaan visual
screenshot desktop dilakukan. Teks label kemudian dirapikan untuk keterbacaan.

`python scripts/check_aes_study_site.py`: PASS50route/viewportchecks lama,
ZIPparity,14bab/64Q&A/84blok,notes/progress/backup/safeimport/search/timer/themes/
mobilekeyboard/storagefallback/offline,tanpaJSerror.

Build `PYTHONPATH=/tmp/aes-html-deps python scripts/build_aes_study_site.py`.
KeduaZIPdibacaulangdanintegritasdicek. HalamanHTML334KB,beroperasitanpanetwork.

Sumber eksternal: YouTube @buiramiraofficial dan Instagram @darmalaksana
sudah dicoba lagi,keduanyaCONNECT403. Tidak ada postingan/video tertentu yang
berhasil dibaca pada taskini;tidakmengatribusikan materi sebagai kutipan akun.
Roadmapabstrak/pustaka/metode/hasil/diskusi/simpulan/referensi/lampiran berasal
struktur gambar pengguna,bukanverifikasi asal gambar atau ketentuan kampus.

## Penerapan konsep pada penelitian E48

Materi visual memuat penjelasan penerapan untuk 42 konsep di 14 bab.
Setiap kartu menampilkan definisi lalu bagian Dalam penelitianmu dengan
data, proses dan contoh yang sesuai E48_00_control. Bab metode mencakup
pengumpulan Google Form menurut naskah/keterangan penulis, penggabungan
data empat sekolah, rancangan pembanding, training, refit dan evaluasi.
Jumlah 2.690 sumber, 2.688 valid, 2.148 development dan 540 test mengikuti
workbook serta split. Rincian lapangan yang belum tercatat tetap ditandai.

Konfigurasi dan hasil memakai arsip E48. Peta kode dibangun dari fungsi
aktual pada notebook E48. Semua sumber dipasang pada kartu konsep agar
angka dan alur dapat diperiksa.

Verifikasi mencakup 42 pergantian konsep dengan teks penerapan yang cocok
dengan JSON, tautan sumber E48, tampilan metode pada lebar 320–1440 piksel,
112 interaksi lama dan 70 pemeriksaan responsif. Pengujian aplikasi juga
mencakup 50 kombinasi route/viewport, penyimpanan catatan, timer, tema dan
penggunaan offline. ZIP dibaca ulang dan isinya identik dengan HTML hasil
builder. Pengujian ini memeriksa aplikasi belajar.
