# Diagnostik OOF E54 per soal · 4 Desember 2026

Pengguna menyatakan kode yang sebelumnya dibahas masih berjalan dan meminta
kode langkah berikutnya. E56 dibiarkan berjalan; alat ini membedah OOF E54
per soal. Ini diagnostik hasil yang sudah ada, tidak menambah eksperimen
training, refit, tuning ambang atau pengujian holdout.

[Buka Colab satu cell](https://colab.research.google.com/github/MalikHariyanto/Automated_Essay_Scoring/blob/codex/e54-oof-per-question/notebooks/diagnostics/Diagnostik_E54_OOF_Per_Soal.ipynb) ·
[Source Python](https://github.com/MalikHariyanto/Automated_Essay_Scoring/blob/codex/e54-oof-per-question/scripts/diagnose_e54_oof_per_question.py) ·
[Hasil Excel agregat](https://github.com/MalikHariyanto/Automated_Essay_Scoring/blob/codex/e54-oof-per-question/eksperimen/03_tiga_input_multi_trait/hasil/Diagnostik_OOF_E54_Per_Soal_Publik.xlsx).

## Cara menjalankan

Buka notebook Colab terpisah dan jalankan satu cell. Tidak ada pengaturan
atau inisialisasi GPU/CPU. Cell mencari ZIP `Hasil_AES_Reset_E54_04_05*.zip`
pada `MyDrive/AES/E54/runs/`. Arsip yang identik dengan unggahan audit
E54 diprioritaskan. Jika beberapa run berbeda tidak dapat dipastikan atau
ZIP tidak ada, pemilih upload meminta satu ZIP hasil E54 privat.

Dataset versi E54 diunduh otomatis dari GitHub commit
`8f1fd236b9b53dd08e0547914dc39bb1ab312e79` dan SHA-256
`9889f3e4046a87af89a2477648016fbf1ccb41051054cde45e55b152d4b341ad`
diperiksa. Dataset hanya dibaca untuk memetakan konteks soal/referensi;
kolom jawaban siswa tidak perlu dimuat. Tidak memerlukan rubrik terpisah,
model, checkpoint encoder, atau unduhan bobot pretrained.

Hasil ZIP otomatis diunduh dari `/content/e54_oof_diagnostic/`. Bila browser
menahan unduhan, gunakan panel Files Colab lalu Download pada ZIP tersebut.
ZIP sumber, cache E54 dan run E56 tidak ditulis ulang. Variabel diagnostik
dalam notebook terbungkus fungsi agar tidak mengganti variabel training.

## Isi laporan

- Ringkasan OOF kontrol dan kandidat CE; nilainya tetap 0,528981 / 0,526158.
- 80 baris metrik per nomor soal: empat trait, sepuluh soal, dua kandidat.
- 40 baris fokus Organisasi/Kebahasaan, dengan recall label1 dan AUROC label1.
- Distribusi skor guru/prediksi, jumlah benar, majority baseline dan bias.
- 560 baris confusion count, disertai persentase per baris skor guru.
- CE minus kontrol, dengan arah delta QWK/recall dan NRMSE dijelaskan.
- Pola pasangan: keduanya benar, hanya CE, hanya kontrol, keduanya salah.
- 88 baris metrik per versi konteks soal, tanpa menampilkan teks atau ID siswa.

NRMSE/NMAE memakai rentang tetap: Isi /3, tiga trait lain /1. Perhitungan
QWK global memakai seluruh OOF, bukan rata-rata QWK per soal. QWK/AUROC/
recall yang tidak terdefinisi ditandai dan tidak diganti nol. Support label1
kurang dari 20 ditandai sebagai kehati-hatian deskriptif, bukan batas resmi
kelayakan penelitian. Subkelompok satu kategori guru juga diberi catatan.

## Mengapa versi konteks ikut diperiksa

Pada dataset acuan, nomor yang sama mempunyai dua redaksi mentah: perbedaan
soal 1–9 hanya prefix nomor setelah normalisasi whitespace/huruf. Soal 10
juga mempunyai perbedaan instruksi penggunaan Bahasa Indonesia yang baik
dan benar. Pengelompokan diagnostik mengabaikan prefix `Soal N.` serta
perbedaan huruf/whitespace, tetapi mempertahankan instruksi bermakna.
Ini tidak mengubah teks yang pernah masuk model.

Di OOF, soal10 mempunyai 207 dan 7 jawaban pada dua versi konteks. Jangan
menganggap statistik subkelompok tujuh jawaban cukup untuk klaim populasi
atau membuat treatment baru. Kolom `n_versi_soal` pada tabel utama mengingatkan
bahwa statistik nomor soal dapat menggabungkan lebih dari satu instruksi.

## Verifikasi

`python scripts/check_e54_oof_diagnostic.py E54.zip --dataset DATASET.xlsx`
lulus pada ZIP asli. Pemeriksaan meliputi kecocokan dua summary OOF dengan
audit independen, konservasi jumlah jawaban/count/confusion, NRMSE versi
ke nomor soal, delta pasangan, kasus kelas tunggal/ROC ties, kesamaan QWK
serta AUROC dengan scikit-learn, isi ZIP/Excel, tidak ada kolom individual,
notebook satu cell dan hash source. Input ZIP terbukti tidak berubah.

CLI lokal:

```sh
python scripts/diagnose_e54_oof_per_question.py E54.zip --out /tmp/diagnostik
```

Dataset diunduh otomatis, atau gunakan `--dataset` ke file acuan yang
checksum-nya cocok. Builder `scripts/build_e54_oof_diagnostic_notebook.py`
menghasilkan notebook mandiri dan mirror di kelompok multi-trait.

Hasil workbook publik di folder `hasil/` hanya agregat dan sudah diperiksa.
ZIP E54 asli, dataset hasil unduh, ID, teks serta prediksi individual tidak
dipublikasikan. Hasil diagnostik belum menetapkan hipotesis baru. Audit
seluruh riwayat mekanisme tetap diperlukan sebelum memilih treatment baru.
