# Belajar penelitian dan persiapan sidang

## Ruang belajar HTML terbaru

Rincian teori kini berupa42topik utuh: definisi,mekanisme/rumus,contohhitung,
cuplikankode asli danrujukan. JSONagregat danCSVangka hasil ikutdiZIP untuk
pengecekan. Ekstrak **seluruh isi** agar tautan bukti lokal dapat dibuka.

49jawaban teknis juga dilengkapi contohkode,tabelukuran tensor danalurangka:
N/D,MLP,forward/loss/backward/optimizer,aktivasi,normalisasi,encoder,LMFdan
metrik. Contohmini adalah ilustrasibelajar;cuplikansourceasli danhasilrun
tetap diberi penanda sumber yang berbeda.

Pembaruan11Desember2026 mengikuti **SKRIPSI MALIK HARIYANTO.docx** terbaru:
AES multi-trait Bahasa Indonesia, perbandingan S1/S2/S3, residual LMF, empat
rubrik, metode, hasil dan81pertanyaan sidang. Program studi hanya konteks akademik;
materi tidak diarahkan menjadi pelajaran Sistem Informasi atau database umum.

**[Unduh aplikasi belajar HTML (ZIP)](Paket-Belajar-Sidang-HTML.zip)** → ekstrak → buka `index.html`.
Jangan membuka tampilan kode HTML di GitHub sebagai aplikasi. Buka file hasil ekstraksi di browser.

Satu file HTML, tanpa instalasi, library eksternal, atau koneksi internet untuk membaca materi:

- Roadmap tujuh hari dengan 84 blok yang bisa ditandai.
- Materi lengkap 14 bab, 64 pertanyaan/contoh jawaban, dan peta fungsi kode E50.
- Piramida pemahaman, peta enam cabang, serta alur satu jawaban AES; bagian diagram dapat diklik.
- Timer fokus 10 menit, jeda 5 menit, jeda panjang 20–30 menit setelah tiga blok.
- Pencarian, mode baca, tema terang/gelap, dan tampilan ponsel.
- Catatan per halaman dan ekspor/impor backup JSON. Catatan disimpan di browser/perangkat, bukan GitHub.

Jika penyimpanan browser dibatasi, catatan hanya bertahan di tab tersebut. Ekspor catatan sebelum menutup atau pindah perangkat.
Materi memisahkan hasil aktual, rencana, contoh, dan batas akses sumber. Aplikasi ini tidak menjalankan model/training.

[Sumber HTML](sidang-7-hari/index.html) · [Catatan pembangunan dan pemeriksaan](../docs/verifikasi/ruang_belajar_sidang_html.md)

## Paket belajar tujuh hari dalam Markdown

[Paket materi sidang 4–13 Desember](sidang-7-hari/README.md):jadwal84blok,14bab materi,64pertanyaan/jawaban dan peta65fungsi/class+22metodeE50. Naskahlama/data baru dipisahkan, serta aksesIG/YouTube yangditolak403 dicatat. [Unduh ZIP](Paket-Belajar-Sidang-7-Hari.zip), lalu ekstrakMD untukdibaca/diunggah ke aplikasi belajar.

Materi lama di bawah adalah arsip. Ruang belajar HTML terbaru di atas dibangun dari paket materi tujuh hari; tidak mengaktifkan kembali aplikasi peta pikiran lama.

## Aplikasi peta pikiran interaktif

**Unduhan yang disarankan:** [ZIP aplikasi](Aplikasi-Peta-Pikiran-AES.zip). Ekstrak lalu buka HTML di browser. Tautan HTML mentah GitHub dapat menampilkan kode.

[Download satu file HTML](https://github.com/MalikHariyanto/Automated_Essay_Scoring/raw/refs/heads/codex/belajar-sidang/belajar/Peta-Pikiran-AES.html)

Buka file `.html` di browser modern. Seluruh CSS, JavaScript, dan 54 node
tersimpan di file ini; tidak ada library/font eksternal. Ukuran sekitar54KB.
Teks peta dipertahankan sesuai permintaan penulis; penjelasan lengkap awal kosong.

- Delapan tab, kartu, petaSVG seluruh cabang, paneldetail, tema gelap/terang.
- Statusempattingkat, catatan/penjelasan pribadi, progres, dan ekspor/imporJSON.
- Penyimpanan lokal otomatis jika tersedia; fallbackmemori jika ditolak.
  EksporJSON untuk memindahkan catatan atau menyimpan saat mode memori.
- Fokus, kartuhafalan, acak, pencarianglobal, timer25/5 yang dapat diubah,
  dan hitungmundur tanggal sidang.
- Buka tombol `?` untuk daftar pintasan: `/`, panah/J/K,
  Enter, angka1–4, F danEsc. Pintasan tidak mengganggu ketikan catatan.
- Desktop1366×768: seluruh delapan kartu cabang terbesar tanpa scrollhalaman.
  Ponsel memakai tabhorizontal dan detailbottomsheet; daftar kartu boleh scroll
  di dalam area aplikasi. Peta ringkas dapat dibuka juga.

Catatan tersimpan di browser/perangkat yang digunakan, bukan diGitHub.
SimpanJSON sebelum pindah perangkat atau membersihkan data browser.
Objek `DATA` di sumberHTML memuat cabang/node yang bisa diedit; field
`explanation` kosong dapat diisi atau gunakan editorpenjelasan di aplikasi.


**Versi ringan:** [Download ZIP](Bahan-Belajar-Ringan.zip), [ringkasan dataset](Ringkasan-Dataset-AES.md), dan [prompt ringkas](Prompt-Belajar-Ringkas.txt). Gunakan ini jika dataset CSV lengkap tidak dapat diunggah. Ringkasan bukan pengganti data lengkap untuk menghitung eksperimen.

[Download ZIP bahan belajar E47](Bahan-Belajar-Sidang-AES-E47.zip)

Ekstrak ZIP terlebih dahulu. Folder `belajar` di dalamnya berisi:

- Kode E47 dalam TXT, tanpa output running penelitian.
- Dataset sumber2.690jawaban dalam CSV; preprocessing E47 membuang2jawaban berskor0.
- Total nilai guru per siswa dalam CSV, bukan prediksi model.
- Rubrik guru dalam MD.
- Rancangan/verifikasi E47 dalam MD.
- Baca-Dahulu.md.

Unggah file TXT/CSV/MD hasil ekstraksi ke aplikasi belajar. Tambahkan naskah
skripsi DOCX/PDF dan output running E47 aktual sendiri. ZIP tidak berisi
hasil training GPU atau metrik penelitian E47. Kode berasal dari versi
notebook yang dipublikasikan di branch `codex/e47-joint-trait-total`.

[Manifest dan checksum ZIP](manifest.json)
