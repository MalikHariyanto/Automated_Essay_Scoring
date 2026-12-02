# Dataset acuan penelitian AES

## Versi ringkas satu sheet — 3 Desember 2026

[Download Dataset_AES_4Sekolah_Ringkas.xlsx](Dataset_AES_4Sekolah_Ringkas.xlsx).
Berisi hanya `Sheet1`, 2.690 jawaban dari 269 siswa, dengan 11 kolom:
`ID_Siswa`, `Nama Sekolah`, `No_Soal`, `Pertanyaan`, `Kunci_Jawaban`, `Jawaban`,
`Skor_Isi`, `Skor_Organisasi`, `Skor_Tata_Bahasa`, `Skor_Mekanik`, `Skor_Total`.

Kunci gabungan **(`ID_Siswa`, `No_Soal`)** unik untuk setiap baris. `ID_Siswa`
sendiri adalah pengenal siswa, bukan primary key tabel jawaban karena muncul
sepuluh kali. `ID_Jawaban` dan kolom `Email Address` yang menduplikasi ID siswa
dilepas. Kolom status penilaian, sumber, baris sumber dan konfirmasi nol serta
sheet `Total_per_Siswa`/`Metadata` juga dilepas. Teks dan skor guru pada seluruh
baris dipertahankan persis; dua jawaban berskor nol tetap ada dalam salinan ini.
`Skor_Total` tetap subtotal turunan penjumlahan empat trait, bukan skor holistik
yang diberikan secara independen.

File asli di bawah tetap menjadi sumber yang dikunci checksum oleh E47/E48.
Versi ringkas berbeda skema dan checksum; jangan menggantikan file input run
E48 yang sedang berjalan dengannya. Notebook saat ini tetap mengunduh sumber
asli. Versi ringkas disediakan untuk penyajian dataset dan tidak mengubah run.
Reproduksi: `python scripts/build_research_dataset_ringkas.py`.

## Sumber lengkap untuk kompatibilitas E47/E48

**Acuan terbaru, ditetapkan penulis pada 1 Desember 2026:**
[Dataset_AES_4Sekolah.xlsx](Dataset_AES_4Sekolah.xlsx).
Identitas versi: `AES_4SEKOLAH_2026_12_01`.

| Sekolah | Siswa | Jawaban |
|---|---:|---:|
| SMAN 1 Porong | 21 | 210 |
| SMAN 3 Pamekasan | 103 | 1.030 |
| SMK Krian 1 Sidoarjo | 135 | 1.350 |
| SMKN 55 Jakarta | 10 | 100 |
| **Total** | **269** | **2.690** |

Setiap siswa memiliki sepuluh jawaban. Satu workbook memuat:

- `Sheet1`: satu baris per jawaban, tiga teks masukan, empat skor trait,
  subtotal, ID siswa anonim, dan provenance sumber.
- `Total_per_Siswa`: jumlah sepuluh subtotal, maksimum 100 per siswa.
- `Metadata`: identitas versi, sumber, pemeriksaan, dan batas penggunaan.

## Asal dan cara penggabungan

Seluruh 259 siswa dalam `dataset-essai-scoring-2026-11-28.xlsx` dipertahankan.
Dari `data_cleaned_3sekolah.xlsx`, hanya 100 jawaban milik sepuluh siswa SMKN 55
Jakarta ditambahkan. Sebanyak 1.240 jawaban sekolah lain pada file lama tidak
ditambahkan, sehingga bukan penggabungan seluruh isi kedua file.

Teks soal, kunci, jawaban, dan skor mengikuti sumber masing-masing. Redaksi soal
tidak diseragamkan: file baru memakai awalan nomor soal dan redaksi soal 10 juga
berbeda dari sumber Jakarta. Jawaban identik milik siswa berbeda tetap disimpan;
ada 18 kelompok teks jawaban berulang. Pada evaluasi berikutnya, pertimbangkan
pengelompokan siswa serta duplikasi teks saat membentuk split agar tidak bocor.

ID, email, dan timestamp sumber tidak dipublikasikan. ID siswa diganti kode
`AES-Sxxxx`; kolom `Email Address` juga berisi kode yang sama untuk pengelompokan
dan bukan alamat email. Penulis secara eksplisit mengizinkan publikasi dataset
gabungan ini. Pemetaan ke identitas sumber tidak dimasukkan ke workbook publik.

## Skor dan hal yang belum diputuskan

Skor Isi maksimum 4; tiga trait lain maksimum 2. Subtotal adalah jumlah keempat
trait, maksimum 10; total siswa adalah jumlah sepuluh subtotal, maksimum 100.
Semua subtotal dan total sudah dicocokkan dengan sumber dan nilainya sesuai.
Total ini bukan skor holistik yang dinilai guru secara independen.

Dua jawaban dari file baru memiliki empat skor 0: `AES-S0011-Q06` dan
`AES-S0026-Q10`. Nilai tersebut dipertahankan, ditandai
`Perlu_Konfirmasi_Nol=True`, dan belum dikonfirmasi apakah sah menurut guru.
Tidak ada penggantian ke 1, penghapusan baris, atau penetapan otomatis minimum
rubrik baru. **Keputusan lanjutan penulis untuk E47:** dua jawaban tersebut
dikeluarkan saat preprocessing Colab, sehingga2688jawaban tetap mencakup269siswa.
Ini bukan koreksi skor sumber atau konfirmasi kategori0. Dua siswa tinggal9soal;
total100 hanya dievaluasi pada siswa dengan sepuluhsoal lengkap. File acuan ini
tetap menyimpan2690jawaban agar provenance dan keputusan eksklusi dapat diaudit.

## Hubungan dengan eksperimen sebelumnya

Dataset ini menggantikan acuan data untuk pekerjaan penelitian berikutnya.
Hasil E41 dan eksperimen historis tetap milik dataset lama 1.340 jawaban; tidak
boleh disebut hasil pada 2.690 jawaban. Split 1.070/270 dan cache lama tidak
dapat dipakai sebagai split dataset gabungan. Kode lanjutan E41 yang memeriksa
hash sumber lama memang tidak menerima file baru ini tanpa adaptasi eksplisit.
Belum ada training/CV/refit/test pada dataset gabungan.

Rancangan berikutnya yang dipilih penulis: empat head trait dan satu head subtotal
yang ikut dilatih, dibandingkan pula dengan jumlah prediksi empat trait. Untuk
keluaran nilai siswa maksimum 100, sepuluh prediksi subtotal perlu diagregasi.

[Manifest dan checksum](Dataset_AES_4Sekolah.manifest.json) menjadi pemeriksaan
identitas workbook; `content_sha256` mencatat isi kanonis terpisah dari metadata
ZIP Excel. Reproduksi dari dua sumber asli yang disimpan privat:

```bash
python scripts/build_research_dataset.py \
  --wide /path/dataset-essai-scoring-2026-11-28.xlsx \
  --old /path/data_cleaned_3sekolah.xlsx \
  --output datasets/penelitian/Dataset_AES_4Sekolah.xlsx
```
