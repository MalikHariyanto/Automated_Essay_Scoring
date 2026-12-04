# Sumber, tanggal pemeriksaan dan batas akses

Diperiksa 3 Desember 2026. Tidak ada klaim telah membaca semua postingan atau menonton seluruh video.

## Dua akun yang diminta

| Sumber | URL yang dicoba | Hasil |
|---|---|---|
| Instagram Darmalaksana | https://www.instagram.com/darmalaksana/?__pwa=1 | Akses lingkungan ditolak: Tunnel connection failed:403Forbidden |
| YouTube BuIraMiraOfficial | https://www.youtube.com/@buiramiraofficial/videos | Akses lingkungan ditolak:403Forbidden |
| Halaman channel YouTube | https://www.youtube.com/@buiramiraofficial | Akses lingkungan ditolak:403Forbidden |

Karena itu tidak ada kutipan, judul postingan/video rekaan atau atribusi teknik penulisan kepada dua akun tersebut. Kerangka latar belakang dan jawaban sidang dalam materi adalah penjelasan umum yang diadaptasi pada penelitian AES. Jika penulis menambahkan teks/cuplikan/transkrip tertentu kemudian, isinya dapat ditelaah dan dipetakan ke materi secara spesifik, dengan tautan dan tanggal sumber. Paket ini tidak bergantung pada langkah itu untuk mulai belajar.

## Sumber resmi tambahan yang berhasil dibaca

1. Dokumentasi scikit-learn, Cross-validation: evaluating estimator performance, sumber resmi repositori: https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/doc/modules/cross_validation.rst . Dipakai untuk perbedaan training/validation/test dan evaluasi pemilihan model; protokol grup proyek tetap ditentukan kode lokal.
2. Dokumentasi scikit-learn, Common pitfalls and recommended practices: https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/doc/common_pitfalls.rst . Dipakai untuk data leakage dan transformasi yang dipelajari hanya dari training.
3. Tutorial resmi PyTorch, Automatic differentiation: https://raw.githubusercontent.com/pytorch/tutorials/main/beginner_source/basics/autogradqs_tutorial.py . Dipakai untuk forward/backward, requires_grad dan no_grad.

Halaman web developers.google.com, docs.pytorch.org dan scikit-learn.org juga dicoba tetapi ditolak403. Tiga tautan GitHub di atas adalah sumber resmi yang berbeda yang berhasil dibaca; tidak digunakan untuk mengakses ulang Instagram/YouTube yang ditolak. URL dengan branchmain dapat berubah setelah tanggal pemeriksaan.

## Sumber proyek yang dibaca

- datasets/penelitian/README.md dan manifest dataset: jumlah siswa/jawaban, sekolah, versi ringkas, nilai nol, dan batas provenance.
- docs/skripsi/Skripsi-Malik-Revisi.pdf: judul, rumusan, tujuan, manfaat dan data lama. Ditemukan ketidaksesuaian dengan dataset baru; paket belajar tidak menyelesaikan keputusan finalisasi naskah secara sepihak.
- docs/skripsi/bukti/PREPLAN_FUSION_AES.md: rencana, bukan teknologi yang sudah diimplementasikan.


Materi akademik dan contoh jawaban tidak menggantikan panduan resmi kampus, arahan pembimbing, atau keputusan penguji. Tidak ada jaminan kelulusan. Novelty, integritas penilaian, generalisasi dan manfaat praktis harus dibuktikan dengan lingkup penelitian yang benar.

## Pemeriksaan akun dan ilustrasi · 4 Desember 2026

Akses langsung https://www.youtube.com/@buiramiraofficial dan
https://www.instagram.com/darmalaksana/ dicoba kembali; keduanya ditolak
CONNECT403 oleh jaringan lingkungan. Belum ada postingan/video tertentu yang
berhasil dibaca pada pembaruan ini. Materi tidak diatribusikan sebagai ajaran
atau kutipan kedua akun. Tautan disediakan agar penulis dapat mengunjunginya.
Roadmap abstrak sampai referensi/lampiran disusun dari gambar pertanyaan sidang
yang dikirim penulis; bukan klaim asal akun atau aturan resmi kampus.

## Acuan penelitian yang dipakai di materi

[Konfigurasi dan hasil E48](https://github.com/MalikHariyanto/Automated_Essay_Scoring/blob/codex/e48-s3-bayesian/eksperimen/03_tiga_input_multi_trait/output/checkpoints/E48.json)

[Notebook E48](https://github.com/MalikHariyanto/Automated_Essay_Scoring/blob/codex/e48-s3-bayesian/notebooks/multitrait_reset/AES_Reset_E48_S3_Bayesian_MultiTrait_Total_GPU.ipynb)

[Asal data empat sekolah](https://github.com/MalikHariyanto/Automated_Essay_Scoring/blob/codex/e48-s3-bayesian/datasets/penelitian/README.md)

Pengumpulan Google Form dan pemberian skor guru mengikuti naskah serta keterangan penulis. Identitas sekolah dan jumlah data memakai manifest gabungan empat sekolah. Rincian tanggal pengumpulan, jumlah penilai dan reliabilitas lintas sekolah perlu dicocokkan dengan bukti lapangan. Naskah historis 1.340 jawaban perlu diselaraskan untuk pembahasan data E48 sebanyak 2.690 sumber dan 2.688 jawaban valid.

## Dasar penjelasan masalah dan research gap

Koreksi penulis pada 4 Desember 2026 menetapkan masalah awal penelitian
sebagai penilaian esai yang masih manual dan berpotensi subjektif.
S1/S2/S3 ditempatkan sebagai rancangan solusi. Pertanyaan pengujian
diturunkan setelah kajian gap dan penentuan solusi.

Naskah pada bagian latar belakang membahas pengujian gabungan RoBERTa
Indonesia dan BGE-M3 untuk empat skor analitik dengan konteks soal dan
referensi. Modul menjelaskan ini sebagai gap yang diajukan dalam naskah.
Kekuatan klaim gap mengikuti sintesis dan cakupan sumber yang benar-benar
ditinjau. E48 menjadi acuan implementasi dan hasil S3 di bahan belajar.

Evaluasi skor prediksi terhadap skor guru menjawab kinerja model pada
acuan tersebut. Pengukuran pengurangan subjektivitas, waktu pemeriksaan
dan manfaat penggunaan memerlukan indikator serta pengujian penggunaan.
