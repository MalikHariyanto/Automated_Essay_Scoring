# Lanjutan E41 tanpa mengulang CV

Permintaan pengguna, 1 Desember 2026: empat input rubrik, dataset asli, ekspor
kode Colab `.py` atau notebook, serta ZIP CV. Satu refit memakai seluruh1070
development, kemudian evaluasi270 test dan prediksi jawaban baru. Lima fit CV
tidak dijalankan ulang. Bobot CV lama memakai penyimpanan sementara sehingga
ZIP hasilnya tidak dapat langsung dimuat sebagai bobot model final.

Kode dasar dan arsitektur E41 tidak diubah. Definisi model dari ekspor input
dibandingkan AST-nya dengan versi dasar sebelum diambil; sel tingkat atas tidak
dijalankan. Checksum workbook/ZIP, identitas kode, konfigurasi, dataset, rubrik,
ID/label/kelompok OOF dan hash split diverifikasi. Rubrik yang namanya berubah
diterima jika deskriptor tetap menghasilkan identitas rubrik CV yang sama.

Aturan epoch final adalah ceil(median epoch lima fold), default checkpoint B.
ZIP aktual memiliki B=[8,8,3,7,4], sehingga7epoch. A juga menghasilkan7epoch.
Seed44, EMA, MSE berbobot, dropout, LR, batas token dan kelompok optimizer
mengikuti E41. Nilai tersebut berasal dari run/keputusan lokal, bukan optimum
paper baru. EMA, ScalarMix dan attention tetap memiliki sumber konsep yang
tercatat pada register. Tidak ada teknologi model tambahan pada tahap final.

Model final EMA disimpan sebelum test; test tidak dipakai untuk memilih epoch.
Bobot dan hasil test lengkap diperiksa checksum/identitas sebelum dipakai ulang.
Bobot `.pt` disimpan terpisah di Drive; ZIP04/05 berisi metrik/prediksi test,
hasil CV lama, riwayat satu refit dan metadata. Data siswa dan artefak privat
tidak dipublikasikan. Inferensi baru memerlukan Pertanyaan/Kunci_Jawaban/Jawaban
tanpa skor guru.

## Pemeriksaan yang dijalankan

`scripts/check_e41_final_continuation.py --cv-zip /path/PRIVATE_CV.zip`
memeriksa ZIP aktual yang diunggah dan fixture teknis. CWD adalah root repo;
eksekusi verifikasi pada lingkungan Python `outputs/notebook_env/bin/python`
dengan Transformers4.48.3 dari `outputs/e45-repair-tf448`. Exit code0.

- Workbook sumber dan metadata cocok; median A/B7; rubrik dan hash split asli
  berhasil dipulihkan dari OOF tanpa splitter atau CV fit baru.
- Kode tingkat atas pada ekspor tidak dieksekusi; konstanta yang berubah ditolak.
- Fixture sintetis menjalankan optimizer/EMA, tepat satu refit, pengecualian
  holdout dari training, reuse model dan test, penolakan cache yang diubah,
  ekspor ZIP04/05, dan inferensi tanpa label.
- Scorer E41 asli dengan encoder RoBERTa acak empat lapisan berhasil forward,
  menghasilkan logit4/2/2/2, serta reload state-dict dengan prediksi identik.
- Sel notebook dikompilasi; dua salinan notebook identik. Notebook CV asli tetap.

Fixture encoder acak/kecil bukan training pretrained atau hasil penelitian.
Belum ada hasil refit/test GPU nyata dari notebook lanjutan ini. Naskah tidak
diisi dengan angka test yang belum tersedia.
