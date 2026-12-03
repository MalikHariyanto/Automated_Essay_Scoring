# Audit hasil E50 — 3 Desember 2026

**E50 selesai sampai test. Rasio bobot 1,5 terpilih dari OOF, tetapi belum meningkatkan hasil test keseluruhan dibanding E48.** Tidak ada perubahan skor guru, kode training, ambang kategori, atau pemilihan ulang kandidat setelah melihat test.

## Identitas dan kelengkapan

ZIP `Hasil_AES_Reset_E50_04_05.zip`, SHA-256 `91b7e7722f87e5b1637c0af927a72c1935aa39c5eae113769a95776d485ed500`. Kedua workbook lolos checksum manifest. Identitas kode `198d0155f7ba17cafc7b971286060e4002b263ad05577bb903f26dfe69b04a5e` cocok dengan notebook yang diperiksa sebelum publikasi. Hash data, rubrik dan split sesuai E48. Hanya `candidate` dan `class_loss_ratios` berbeda antarkonfigurasi di workbook 05.

Run menggunakan Tesla T4, Python 3.13.16, Torch 2.14.1+cu130, Transformers 4.48.3, PEFT 0.14.0, NumPy 2.4.6, pandas 2.2.3. Tiga konfigurasi × lima fold menghasilkan 15 fit CV dan 172 epoch. Semua fold berhenti lima epoch setelah checkpoint terbaik, tanpa fallback QWK undefined. Pemenang direfit enam epoch lalu dievaluasi pada 540 jawaban test. S1/S2 tidak dilatih ulang.

Data sumber 2.690 jawaban; eksklusi dua jawaban nol menghasilkan 2.688 jawaban. Development: 2.148 jawaban, 215 siswa, 211 kelompok terhubung. Test: 540 jawaban, 54 siswa, 53 kelompok terhubung. Tidak ada siswa/kelompok terhubung yang melintasi development dan test. Seluruh kandidat memiliki 2.148 ID OOF unik yang sama. Test hanya tersedia untuk kandidat terpilih. ID validasi per fold tidak diekspor dalam ZIP, sehingga keanggotaan masing-masing inner fold tidak diklaim telah diperiksa independen hanya dari ZIP.

## Seleksi dari OOF

| Kandidat | Rasio kelas 1:2 Org/Lang/Mech | Macro QWK4 | NRMSE4 | Benar/8592 | Akurasi trait | Epoch refit |
|---|---|---:|---:|---:|---:|---:|
| Kontrol | 1,2 / 1 / 1 | 0,531715 | 0,246202 | 7191 | 83,6941% | 5 |
| Rasio 1,5 | 1,5 / 1,5 / 1,5 | **0,541953** | 0,246873 | 7178 | 83,5428% | 6 |
| Rasio 2 | 2 / 2 / 2 | 0,535592 | 0,249572 | 7155 | 83,2751% | 6 |

Pemilihan rasio 1,5 sesuai kriteria awal: QWK4 maksimum, lalu NRMSE4 minimum jika seri. Akurasi dan NRMSE bukan kriteria utama. QWK pooled OOF berbeda dari rata-rata QWK lima fold. Rasio 1,5 memiliki QWK checkpoint lebih tinggi dari kontrol di empat dari lima fold; checkpoint masing-masing dipilih dari validasi tersebut.

Epoch terbaik rasio 1,5: 12/9/3/3/6; median enam. Kontrol: 12/5/4/10/3; median lima. Rasio 2: 7/6/4/9/4; median enam. Tabel chat sebelumnya dengan QWK 0,531715 dan 7191 skor benar kini teridentifikasi sebagai **E50_00_control**, bukan pemenang.

## Hasil test utama

Workbook 04 → `Metrik Utama per Trait`, stage `TEST`, kandidat `E50_01_ratio_150`. RMSE/MAE/Pearson menggunakan prediksi kontinu; QWK/AC2 menggunakan kategori terdekat, seri ke bawah. Rubrik Isi 1–4; tiga trait lainnya 1–2. QWK merupakan koefisien, bukan persentase benar.

| Trait | RMSE | MAE | Pearson | QWK | AC2 | Kategori benar |
|---|---:|---:|---:|---:|---:|---:|
| Isi | 0,529131 | 0,447814 | 0,562672 | 0,511682 | 0,908916 | 364/540 = 67,4074% |
| Organisasi | 0,245774 | 0,109914 | 0,356268 | 0,272863 | 0,901138 | 493/540 = 91,2963% |
| Kebahasaan | 0,285508 | 0,137891 | 0,426148 | 0,371963 | 0,875802 | 484/540 = 89,6296% |
| Mekanik | 0,296235 | 0,151098 | 0,537796 | 0,518139 | 0,861784 | 482/540 = 89,2593% |

**Macro QWK4 = 0,4186616472**, rata-rata empat QWK di atas. **1823/2160 = 84,3981%** skor trait benar. Target penulis 80% rata-rata akurasi empat trait tercapai. Empat trait benar sekaligus hanya 313/540 = 57,9630%; ini ukuran lain. Balanced accuracy rata-rata empat trait 0,638288. Tidak ada QWK undefined.

NRMSE4 = 0,2553350256: akar rerata kuadrat error setelah tiap trait dibagi rentang 3/1/1/1. Ini bukan pembulatan RMSE. RMSE Isi dibagi tiga menjadi 0,176377; tiga trait biner tetap 0,245774/0,285508/0,296235. Target RMSE 0,1 serta QWK/Pearson/AC2 masing-masing 0,9 belum tercapai menyeluruh.

Baseline kategori mayoritas tiap trait memperoleh 1757/2160 = 81,3426%. Model menambah 66 skor benar, atau 3,0556 poin persen. Khusus Organisasi, selalu menebak 2 menghasilkan 509/540 = 94,2593%, melebihi model 91,2963%, tetapi recall skor 1 baseline nol. Kebahasaan: baseline 487/540 = 90,1852%, model 89,6296%. Akurasi tinggi tetap perlu dibaca bersama recall kelas minoritas dan QWK.

## Deteksi skor 1 dan 2

Pada OOF, rasio 1,5 dibanding kontrol E50 meningkatkan skor 1 benar: Organisasi 86→96, Kebahasaan 126→136, Mekanik 205→215: **+30**. Kesalahan skor 2 menjadi 1 naik 55→70, 66→76, 73→91: **+43**. Isi tetap 1290 benar. Keseluruhan kehilangan 13 skor benar. Kenaikan QWK tidak mensyaratkan accuracy naik; koefisien juga memperhitungkan distribusi pasangan kategori.

Test dibanding E48, pada ID dan skor guru yang sama:

| Trait | Skor 1 benar E48→E50 | Total guru 1 | Recall 1 E50 | Skor 2 salah jadi 1 E48→E50 | Recall 2 E50 |
|---|---:|---:|---:|---:|---:|
| Organisasi | 12→11 | 31 | 35,4839% | 25→27 | 94,6955% |
| Kebahasaan | 21→21 | 53 | 39,6226% | 23→24 | 95,0719% |
| Mekanik | 39→40 | 69 | 57,9710% | 25→29 | 93,8429% |

Jumlah skor 1 benar tetap **72**, sedangkan skor 2 salah menjadi 1 naik **73→80**. Isi benar 358→364 (+6), sehingga keseluruhan 1824→1823 (−1). Peningkatan deteksi skor 1 pada test secara total belum terlihat.

AUROC skor kontinu untuk kelas 2: Organisasi 0,794157→0,827682; Kebahasaan 0,843439→0,849793; Mekanik 0,833072→0,825256. Ini diagnostik ranking, bukan dasar mengoptimalkan ambang pada test.

Isi kategori 1 sangat langka: 19/2148 pada development, 1/540 pada test. Recall Isi 1 nol pada seluruh kandidat OOF dan pemenang test; kategori prediksi test hanya 2/3/4. Satu contoh test tidak cukup untuk menyimpulkan kemampuan kelas ini secara stabil. Jangan mengubah label atau menghapus kelas untuk menaikkan metrik.

## Perbandingan dengan hasil sebelumnya

NRMSE dihitung ulang dari empat trait yang sama; objective E48 lima keluaran tidak dicampur dengan NRMSE4.

| Hasil S3 | Macro QWK4 test | NRMSE4 test | Benar/2160 | Akurasi trait |
|---|---:|---:|---:|---:|
| E47 lambda 0,50 | 0,404122 | 0,253411 | 1823 | 84,3981% |
| E48 kontrol terpilih | **0,434555** | **0,249730** | **1824** | **84,4444%** |
| E49 kalibrasi | 0,421495 | 0,249730 | 1790 | 82,8704% |
| E50 rasio 1,5 | 0,418662 | 0,255335 | 1823 | 84,3981% |

E50 memiliki QWK sedikit lebih tinggi dari E47, lebih rendah dari E48; accuracy sama E47 dan satu skor di bawah E48. Perbandingan E50/E48 juga mengubah aturan checkpoint dan refit enam versus empat epoch. Penurunan tidak dapat diatribusikan hanya pada bobot 1,5. Kontrol E50 tidak direfit/test, sehingga tidak tersedia perbandingan test yang mengisolasi rasio dalam protokol E50.

Bootstrap berpasangan 3.000 kali pada 53 kelompok terhubung, seed 50, selisih E50−E48:

| Ukuran | Selisih | Interval persentil 95% |
|---|---:|---|
| Macro QWK4 | −0,015893 | [−0,042923; +0,015531] |
| Akurasi trait | −0,000463 | [−0,008962; +0,007547] |
| NRMSE4 | +0,005605 | [+0,001562; +0,009540] |

Interval QWK/accuracy melintasi nol. Error ternormalisasi lebih tinggi pada resampling holdout ini. Interval bersyarat pada dua model yang telah dilatih, bukan ketidakpastian lintas seed atau koreksi pemakaian test berulang.

## Hasil tambahan dan keputusan

Head subtotal test: RMSE 0,982607/QWK 0,582555. Penjumlahan trait: RMSE 0,947322/QWK 0,607080. Penjumlahan kembali lebih baik pada dua ukuran ini. Keduanya evaluasi tambahan, tidak menggantikan empat trait utama.

Simpan E50 sebagai hasil eksperimen pembobotan, **belum menggantikan E48 secara keseluruhan**. Tidak menaikkan rasio otomatis atau memilih ulang ambang/hybrid dari test. Eksperimen berikut mengikuti pilihan penulis: satu perubahan/satu konfigurasi per langkah, split dan kriteria ditetapkan sebelum run. Preplan fusion tetap rencana; belum menjalankan fusion/CE/normalisasi baru. Keberhasilan dinilai dari empat metrik per trait dan recall kedua kelas.

OOF dipakai memilih checkpoint/kandidat. Test adalah holdout E47/E48/E49 yang telah ditinjau dalam pengembangan. Hasil tetap eksploratif, bukan bukti generalisasi independen pada siswa/sekolah baru. Belum ada konfirmasi lintas seed.

## Verifikasi

Audit CPU: Python 3.12.14, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, openpyxl 3.1.5. Perintah `/tmp/aes-e48-env/bin/python /workspace/revision-research/e50_analysis/audit.py`, cwd root repo, exit 0. Script/input/output privat disimpan di workspace penelitian. Agregat aman: `eksperimen/03_tiga_input_multi_trait/output/checkpoints/E50.json`.

Dihitung ulang dari 6.984 baris prediksi (2148×3 OOF + 540 test): seluruh 16 baris metrik, ringkasan, kategori/toleransi, confusion, recall dan baseline cocok hingga toleransi 1e−10. QWK dihitung dari matriks pasangan dan marginal; AC2 dari bobot kuadratik. Rasio/rerata bobot training satu diperiksa; bobot refit dicocokkan dengan label development. Seleksi OOF, median epoch, 15 trajectory early stopping, sumber ID/split/hash diperiksa. Urutan penguncian seleksi berasal dari kode/metadata; file seal dan bobot model tidak ada di ZIP, sehingga byte keduanya tidak diklaim diverifikasi dari ZIP.

Builder register awal gagal karena membaca `variant` pada Confusion Biner E50 yang memakai `candidate`. Pembaca register diperbaiki untuk kedua skema. Ini bug pelaporan register, bukan metrik hasil GPU. Register dibangun ulang dan dibaca balik: 16 baris metrik E50, 4 ringkasan E50, masing-masing 12 baris confusion E49/E50, serta status hasil terarsip cocok. Konfigurasi dan tabel agregat diperiksa tidak memuat ID/teks siswa. Tidak mengulang training atau mengubah prediksi.
