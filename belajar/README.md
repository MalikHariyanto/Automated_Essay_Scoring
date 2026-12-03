# Belajar penelitian dan persiapan sidang

## Paket belajar tujuh hari terbaru

[Paket materi sidang 4–13 Desember](sidang-7-hari/README.md):jadwal84blok,14bab materi,64pertanyaan/jawaban dan peta65fungsi/class+22metodeE50. Naskahlama/data baru dipisahkan, serta aksesIG/YouTube yangditolak403 dicatat. [Unduh ZIP](Paket-Belajar-Sidang-7-Hari.zip), lalu ekstrakMD untukdibaca/diunggah ke aplikasi belajar.

Materi lama di bawah adalah arsip; paket terbaru tidak mengaktifkan ulang HTML lama yang tidak dipilih penulis.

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
