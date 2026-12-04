# Dua paper lengkap: mana yang lebih berguna untuk target Org/Lang ≥ 0,50?

4 Desember 2026. Pengguna mengunggah Wang & Yu 2025 lalu Doi dkk. 2024 saat breakdown berlangsung. Kedua PDF telah dibaca penuh, termasuk appendix. Pekerjaan ini analisis, bukan instruksi/hasil training E57.

| Aspek | Wang & Yu 2025: SICTS | Doi dkk. 2024: Grammar/MTL/IRT |
|---|---|---|
| Tugas utama | Cross-prompt multi-trait | Holistik per prompt; grammar tugas bantu |
| Bahasa/data | Inggris ASAP/ASAP++ | Inggris ASAP/ASAP++ |
| Backbone | POS/CNN/LSTM, GloVe prompt | bert-base-uncased + fitur grammar |
| Bukti untuk Organization | Tabel 2:0,518→0,548 vsProTACT | Bukan keluaran utama terpisah |
| Bukti untuk Language/grammar | Tabel 2:0,596→0,587 vsProTACT; kenaikan tidak seragam | AppendixA:QWK grammar auxiliary rerata−0,001 sampai0,039 pada model Table 4 |
| Ablation relevan | SIL saja:Org 0,534→0,540, Lang 0,577→0,587; TCL saja menurunkan keduanya | Holistik0,760→0,779, tetapi kandidat terbaik total memiliki grammar auxiliary −0,001 |
| Hambatan pemindahan ke E48 | Perlu definisi dua view aware/agnostic; microbatch1 tidak cukup untuk statistik std; rumus TCL ambigu | Perlu ekstraktor item grammar/koreksi Indonesia yang tervalidasi; IRT tidak diperoleh dari skor trait saja |
| Status novel terhadap seri lama | Gate/relasi sudah memiliki riwayat; objective SIL dua view belum tercatat eksplisit | Fitur bahasa sudah E43/E44; item-levelIRT tidak identik, tetapi manfaat grammar-target belum terbukti |
| Prioritas saat ini | **Telaah adaptasi SIL saja**, tidak membundel TCL/routing | Referensi konstruk/fitur/MTL; **bukan treatment utama untuk menaikkan Kebahasaan** |

## Implikasi praktis

1. Jangan menyalin seluruh arsitektur/loss kedua paper. E48 tetap fondasi lokal, satu S3+treatment,5CV+1 refit/test, input/perangkat otomatis, E56 dilewati.
2. Jika berikutnya pengguna memilih implementasi SIL, itu calon adaptasi E48 dengan regularisasi dual-view untuk Org/Lang; bukan replikasi penuhSICTS. Dua forward parameter bersama tidak berarti dua resepS3/kandidat. Belum ada code/training yang dibuat.
3. Kedua encoder E48 sama-sama membaca soal+referensi+jawaban. Menyamakan embedding RoBERTa dan BGE bukan objective aware/agnostic paper. View harus dirancang agar dapat dibandingkan, konteks tidak bocor kembali melalui rubrik/fitur lain, label tetap sah, dan informasi relevan tidak dibuang.
4. Koefisien/std axis/constraint harus ditetapkan sebagai pilihan adaptasi yang transparan. Tabelpaperα/β tidak otomatis berlaku pada skala loss E48. RumusTCL cetak memiliki potensi masalah tanda; jangan menyalinnya begitu saja.
5. Kedua paper tidak membuktikan target lokalOrg/Lang≥ 0,50 akan tercapai. Jangan meminjam hasilholistik0,779 atau averageprompt0,602 sebagai prediksi macro4trait lokal. Holdout lama tetap eksploratif.
6. Membaca PDF tidak memverifikasi indeks kuartil. Findings/BEA belum dinyatakan lolosQ1–Q3/SINTA1–2 sesuai standar pengguna.

## Penjelasan lengkap dan bukti

- [Wang & Yu: metode, rumus, parameter, hasil dan ablation](BREAKDOWN_WANG_YU_2025.md).
- [Doi dkk.: grammar/IRT, target utama dan hasil auxiliary](BREAKDOWN_DOI_GRAMMAR_MTL_IRT_2024.md).
- [Angka terstruktur, SHA256 PDF dan pencarian riwayat](BUKTI_PDF_WANG_YU_DOI_2026-12-04.json).

Sumber adalah PDF unggahan pengguna dan kode historis lokal; tidak memublikasikan ulang PDF atau data/prediksi individu. Penjelasan berbasis abstrak sebelumnya digantikan oleh dokumen baru ini. Menyebut kelemahan appendix merupakan pembacaan hasil yang relevan dengan target lokal, bukan klaim semua metodegrammar/IRT atau TCL di semua setting gagal.
