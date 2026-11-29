# Rubrik guru untuk E35

[Unduh Excel khusus rubrik](Rubrik_AES_Guru_E35.xlsx).

Satu sheet `Rubrik` dengan kolom `Aspek`, `Skor`, `Deskriptor`. Empat aspek
memuat 14 deskriptor: Isi 5 kategori, Organisasi 3, Kebahasaan 3, Mekanik 3.
Seluruh deskriptor dan nilai kategori disalin persis dari sheet Rubrik pada
workbook pengguna. Identitas, jawaban dan nilai individual siswa tidak disalin.
Pemeriksaan pembaca pada workbook asli dan file khusus ini menghasilkan empat
teks rubrik yang identik. SHA-256 file khusus:
`5e36066dfa31d8b158bd54a14211046099ea752ef6f1156866f4c6a34ecf87e3`.

Buka notebook E35 terbaru, pilih T4 dan Run all. Saat diminta rubrik, unggah
file ini. Pembaca XLSX hanya membaca sheet Rubrik dan memisahkan empat aspek
langsung dari kolom; tidak memerlukan form JavaScript. File/pemetaan disimpan
privat di Drive. Default FORCE_RUBRIC_UPLOAD=True meminta upload baru setiap Run all;
ubah ke False untuk memakai file tersimpan. Cache pembaca lama diproses ulang dari
file asli yang tersimpan, sehingga teks sheet jawaban tidak dipakai sebagai rubrik.

## Pemeriksaan sebelum publikasi

- Upload, pemisahan kategori, checksum/versioning cache, dan penolakan data sheet lain.
- Cell encoding BGE jawaban identik dengan E31; encoding rubrik mempunyai cell sendiri.
- Engine notebook dengan tokenisasi/window/mask asli serta Transformer kecil acak empat layer diuji pada lima fold, EMA, pemakaian ulang fold dan ekspor ZIP04/05.
- Total 19 pemeriksaan teknis lulus. Ini bukti teknis CPU, belum training pretrained T4.

Rubrik asli memuat kategori 0. File ini mempertahankannya; skala target dan
normalisasi training tetap mengikuti E31 agar perbandingan eksperimen terjaga.
Menggunakan teks deskriptor tidak mengubah label dataset atau memperluas kategori
keluaran secara otomatis. Hasil validasi E35 tersedia di [arsip agregat](../output/checkpoints/E35.json);
ini tidak mengubah deskriptor atau label dataset.
