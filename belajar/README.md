# Belajar penelitian dan persiapan sidang

## Ikuti Jawabannya — E47, Fase 1

**Versi terbaru:** [Download ZIP aplikasi Fase 1](Ikuti-Jawabannya-E47-Fase-1.zip).
Ekstrak ZIP, lalu buka `Ikuti-Jawabannya-E47.html` di browser modern.
HTML mentah di GitHub dapat tampil sebagai kode; gunakan unduhan ZIP.

Satu file HTML sekitar 80KB, dengan CSS, JavaScript dan konten tertanam.
Tidak ada library, font atau layanan jaringan yang dibutuhkan untuk belajar.
Tautan audit sumber GitHub bersifat opsional dan memerlukan internet.

- Tiga stasiun aktif: Masalah dan Data; Teks Menjadi Angka; Encoder dan S1/S2/S3.
- Satu jawaban ilustrasi diikuti melalui tiga lapisan penjelasan, diagram,
  tebakan sebelum membaca, latihan hitung dan penjelasan dengan kata sendiri.
- Lab tokenisasi memakai token/ID ilustrasi, bukan tokenizer model asli.
  Diagram encoder mengikuti kode; browser tidak menjalankan Transformer.
- Progres, catatan, keyakinan, tema, ukuran teks dan tanggal sidang disimpan
  di browser. Jika penyimpanan ditolak, aplikasi memakai memori sesi.
- Desktop memakai scroll di dalam kartu; ponsel memakai pita geser dan panel
  contoh/catatan yang bisa dibuka. Mode fokus menyembunyikan pita dan panel.
- Stasiun 4–9 dan lima mode berikutnya ditandai belum tersedia. Pengembangan
  menunggu instruksi `lanjut`, sesuai pembagian empat fase dalam brief.

E47 menjadi acuan utama. E41 hanya sumber arsitektur dasar kontrol S3.
Konten memisahkan sumber repo, kode, brief, ilustrasi dan yang perlu verifikasi.
Belum ada hasil lengkap E47 yang disajikan sebagai hasil CV/refit/test.
Naskah proposal lama pada branch `codex/aes-learning` ditandai tidak selaras
dengan dataset empat sekolah, bukan diam-diam disamakan dengan versi terbaru.

Verifikasi Fase 1: alur tiga stasiun, penyimpanan setelah muat ulang,
penolakan localStorage, reset dengan konfirmasi, pintasan, tanggal sidang,
lab, dan viewport 1366×768, 1920×1080, 360×800 serta 360×640 diperiksa
di Chromium tanpa error JavaScript atau permintaan dependensi eksternal.
Potongan `SingleEncoderJoint` cocok dengan AST sumber E47.
Hitungan diperiksa: 269×10=2690; 2690−2=2688;
2477/2688×100≈92,15%; 768×256+256=196864;
8 token dengan kapasitas 4 dan overlap 1 menghasilkan 3 window.

Catatan aplikasi ini terpisah dari aplikasi peta pikiran lama di bawah.
Cadangkan catatan secara manual sebelum membersihkan browser atau pindah
perangkat; ekspor/impor belum termasuk Fase 1.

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
