# Analisis diagnostik OOF E54 per soal · 4 Desember 2026

**Kelemahan tidak merata antarsoal.** Organisasi sangat lemah pada soal2/3,
sementara soal7/10 jauh lebih baik. CE memberi perbaikan lokal, tetapi belum
meningkatkan objective empat trait. Pada Kebahasaan, tambahan error baru
mengimbangi bahkan melampaui error yang diperbaiki. Diagnosis ini menunjuk
lokasi masalah untuk pemeriksaan berikutnya, bukan menetapkan treatment
baru atau membuktikan sumber penyebabnya.

## Sumber dan kesesuaian

ZIP pengguna `Diagnostik_OOF_E54_Per_Soal.zip`, **88.292 byte**,
SHA-256 `d82802a3ccf4f978f3cd312f2517d49655820a7db18e6610f896902bacbbdf06`. ZIP CRC valid, berisi satu
workbook dan panduan teks. Seluruh nilai sembilan sheet cocok dengan hasil
perhitungan ulang diagnostik dari ZIP E54 asli. Workbook merujuk tepat ke
source E54 SHA-256 `0fe6e114b209dc38a1d997043897192a374c263facea756639aae3d79896f331`,
kode training `398674e2…`, dataset acuan checksum `9889f3e4…341ad`.

Terdapat80baris metrik nomor soal,88baris versi konteks,40baris fokus
Org/Lang,200baris distribusi skor,560baris confusion,40delta CE-kontrol
dan40pola pasangan. Scope hanya **OOF**, 2.148 jawaban untuk masing-masing
kontrol dan kandidat CE. Tidak ada training/refit, pencarian ambang atau
evaluasi test baru. Nilai global tetap kontrol **0,528981** dan CE
**0,526158**, dengan NRMSE4 **0,244998** dan **0,247540**.

## 1. Soal yang perlu diprioritaskan

Angka berikut milik kontrol, dengan AUROC label1 dihitung dari negatif
prediksi kontinu. Recall adalah kategori skor1 benar dibagi seluruh label1.

| Trait | Soal | QWK | Skor1 benar/support | AUROC skor1 |
|---|---:|---:|---:|---:|
| Organisasi | 2 | 0,225800 | 3/16 | 0,755025 |
| Organisasi | 3 | 0,204836 | 2/10 | 0,938049 |
| Kebahasaan | 2 | 0,421760 | 10/25 | 0,729053 |
| Kebahasaan | 10 | 0,398356 | 11/32 | 0,832418 |

Organisasi soal2 recall1 **18,75%**, soal3 **20%**. Sebagai pembanding,
Organisasi soal7 QWK **0,724430** dan recall1 **15/21=71,43%**;
soal10 QWK **0,730139**, recall1 **12/18=66,67%**. Jadi keluhan bahwa
“Organisasi selalu buruk pada semua soal” tidak didukung tabel ini.

Soal3 Organisasi mempunyai AUROC **0,938049** tetapi kategori skor1 hanya
**2/10** yang tepat. Ada informasi pemisahan dalam urutan skor kontinu yang
belum menghasilkan deteksi kategori tinggi pada titik operasi yang dipakai.
Hal ini konsisten dengan kemungkinan isu kalibrasi/titik operasi, tetapi
**bukan bukti bahwa mengganti ambang pasti menyelesaikan masalah**.
Support hanya sepuluh label1; ukuran sampel dan distribusi perlu ikut dibaca.
Soal2 AUROC **0,755025** menunjukkan pola yang berbeda dari soal3; satu
penjelasan atau satu treatment global belum tentu cocok bagi keduanya.

## 2. Manfaat dan kerugian CE tidak seragam

Organisasi QWK naik pada **7/10 soal**, sama pada1, turun pada2. Perbaikan
terbesar soal7 **+0,086856**; penurunan soal5 **−0,065671** dan soal8
**−0,059139**. Pada soal3, QWK serta deteksi label1 tetap, meskipun NRMSE
membaik. Artinya penurunan error kontinu tidak selalu mengubah kategori.

Kebahasaan QWK naik pada5soal, sama1, turun4. Rinciannya:

| Soal | QWK kontrol | QWK CE | Δ CE−kontrol | Δ kategori tepat |
|---|---:|---:|---:|---:|
| 1 | 0,459969 | 0,409436 | -0,050533 | -1 |
| 2 | 0,421760 | 0,316626 | -0,105134 | -4 |
| 5 | 0,708935 | 0,660424 | -0,048511 | -2 |
| 9 | 0,473115 | 0,411129 | -0,061986 | -2 |
| 10 | 0,398356 | 0,478473 | 0,080116 | 2 |

Soal2 mengalami penurunan QWK terbesar. Soal10 mendapat manfaat CE, tetapi
perbaikan lokal itu tidak membuat Kebahasaan secara keseluruhan lebih baik.
NRMSE Kebahasaan memburuk pada **7/10 soal**; membaca QWK saja akan
melewatkan perubahan error kontinu tersebut.

## 3. Error yang diperbaiki versus error baru

Pasangan membandingkan jawaban OOF yang sama. “Hanya CE benar” adalah error
kontrol yang diperbaiki CE; “hanya kontrol benar” adalah error baru CE.

| Trait | Diperbaiki CE | Error baru CE | Net kategori tepat | Keduanya salah |
|---|---:|---:|---:|---:|
| Isi | 153 | 137 | 16 | 734 |
| Kebahasaan | 17 | 19 | -2 | 170 |
| Mekanik | 19 | 26 | -7 | 187 |
| Organisasi | 16 | 13 | 3 | 135 |

Untuk Organisasi, CE memperbaiki16 tetapi membuat13error baru: net+3.
Untuk Kebahasaan, diperbaiki17 tetapi errorbaru19: net−2. **170 jawaban
Kebahasaan salah pada keduanya**, sehingga pergantian fungsi loss ini belum
memperbaiki sebagian besar error yang sama-sama dialami kedua model.

Deteksi label1 Organisasi berubah **87/180 → 89/180**: kenaikan dua.
Kebahasaan tetap **125/248**. Pada Kebahasaan ada enam label1 yang
terselamatkan CE dan enam label1 yang justru menjadi salah, sehingga netnol.
Mekanik turun **205/338 → 199/338**, meskipun loss Mekanik tidak diganti
langsung. Ini konsisten dengan parameter bersama yang bisa membawa efek
lintas trait; mekanisme penyebab khusus belum dibuktikan oleh tabel agregat.

## 4. Mengapa kategori tepat naik, tetapi macro QWK turun

Isi bertambah16kategori tepat, tetapi rinciannya adalah:

- Label1: tetap **0/19**.
- Label2: **79 → 78** dari194.
- Label3: **336 → 335** dari853.
- Label4: **846 → 864** dari1.082.

Tambahan tepat terutama datang dari label4 yang paling banyak, sedangkan
kelas Isi lebih rendah tidak membaik. QWK Isi turun pada **8/10 soal** dan
NRMSE memburuk pada **9/10 soal**. Total seluruh trait tetap bertambah10
kategori tepat (7.161→7.171), tetapi QWK macro turun0,002823 dan NRMSE4
memburuk. Ini tradeoff metrik, bukan inkonsistensi perhitungan.

Perubahan QWK global empat trait: Organisasi+0,011335; Kebahasaan−0,003213;
Isi−0,003542; Mekanik−0,015875. Macro dihitung pada empat koefisien global,
bukan rata-rata40QWK per soal. Jumlah soal yang naik juga bukan objective
pemilihan model.

## 5. Versi soal10: 207 versus 7 jawaban

Dataset memang mempunyai dua redaksi bermakna soal10, salah satunya memuat
instruksi penggunaan Bahasa Indonesia yang baik dan benar. Setelah prefix
nomor dan variasi whitespace/huruf diabaikan untuk pengelompokan, soal1–9
masing-masing punya satu konteks dan soal10 dua konteks. Input training
asli tidak diubah oleh pengelompokan diagnostik.

Pada versi besar (207jawaban), Kebahasaan QWK kontrol **0,360242**,
CE **0,451814**. Versi kecil hanya7jawaban, dengan3label1 Kebahasaan dan
2label1 pada Organisasi/Mekanik. QWK1,0 pada beberapa baris versi kecil
**tidak cukup untuk menyatakan masalah terselesaikan atau treatment sukses**.
Variasi instruksi juga dapat berbaur dengan perbedaan siswa/cohort dan label;
perbandingan ini tidak mengisolasi efek kausal kalimat instruksi.

## 6. Implikasi untuk langkah berikutnya

1. E56 tetap mengikuti run yang sudah diotorisasi. Hasil finalnya belum
   diterima dalam chat ini; jangan membuat klaim hasil sebelum ZIP datang.
   Pembanding OOF branch dropout adalah **CE E54 0,526158**. Untuk disebut
   kandidat yang lebih kuat secara objective, periksa juga kontrol0,528981.
2. Prioritas pemeriksaan development adalah Organisasi soal2/3 serta
   Kebahasaan soal2/10, dengan jumlah label1, ranking, kategori dan rubrik
   dibaca bersama. Temuan “ranking baik tetapi recall kecil” adalah diagnosis
   yang harus diuji lebih lanjut, bukan izin otomatis tuning ambang.
3. **Kalibrasi ambang sudah pernah E49**; weightedMSE E50, CE E54 dan variasi
   pembobotan CE E55 juga telah masuk register. Prompt-aware processing pun
   bukan gagasan baru: source `build_multitrait_reset_e13_notebook.py`
   mendokumentasikan ablasi prompt attention Organisasi dari E10, dan E29
   mewarisi bypass itu. Mengembalikan attention atau menamai ulang
   kalibrasi/bobot tidak otomatis hipotesis baru. Ini pemeriksaan sebagian
   lineage yang relevan, bukan klaim audit seluruh E1–E56 sudah selesai.
4. Sebelum treatment berikutnya, lanjutkan audit mekanisme seluruh seri dan
   cek kesesuaian label/rubrik pada development bila diperlukan. Label guru
   tidak diubah otomatis oleh model. Tidak ada notebook E57 atau treatment
   baru dibuat dari upload ini.
5. Jangan memilih threshold/head per soal dari holdout. OOF ini sudah dipakai
   untuk seleksi E54; analisis per-soal bersifat eksploratif untuk rancangan
   berikutnya dan belum membuktikan QWK0,60 pada evaluasi independen.

Acuan pembelajaran tetap E48_00_control. Data/hasil training dan HTML belajar
tidak diubah. [Ringkasan terstruktur](DIAGNOSTIK_OOF_E54_RINGKASAN.json).
[Workbook agregat yang sama isinya](../../../../eksperimen/03_tiga_input_multi_trait/hasil/Diagnostik_OOF_E54_Per_Soal_Publik.xlsx).
