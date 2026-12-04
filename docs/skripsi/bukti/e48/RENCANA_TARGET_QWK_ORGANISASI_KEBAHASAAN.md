# Rencana target QWK ≥ 0,50 untuk Organisasi dan Kebahasaan

4 Desember 2026. Permintaan pengguna: Organisasi dan Kebahasaan masing-masing mencapai 0,5. Berdasarkan konteks, 0,5 ditafsirkan sebagai QWK, bukan RMSE atau rata-rata gabungan dua trait. E56 tetap dilewati. Pengguna belum meminta kode atau menyetujui implementasi treatment tertentu pada giliran ini.

## Posisi E48 yang dihitung ulang

| Trait | QWK OOF (2.148 jawaban) | QWK TEST (540 jawaban) | Sasaran hasil TEST |
|---|---:|---:|---:|
| Organisasi | 0,486437 | 0,309824 | ≥ 0,50 |
| Kebahasaan | 0,520858 | 0,377567 | ≥ 0,50 |

Kebahasaan sudah melewati 0,50 pada OOF. Karena kedua trait turun pada TEST, menaikkan skor OOF saja belum membuktikan pencapaian sasaran. Selisih ini dapat melibatkan variasi kelompok/populasi dan ketidakpastian sampel; bukan bukti kausal overfitting tunggal.

Kategori skor 1 E48: Organisasi OOF 85/180 benar (47,22%), TEST 12/31 (38,71%); Kebahasaan OOF 123/248 (49,60%), TEST 21/53 (39,62%). Confusion TEST dengan baris guru [1,2] dan kolom prediksi [1,2]: Organisasi [[12,19],[25,484]], Kebahasaan [[21,32],[23,464]]. Akurasi besar tidak cukup: recall skor 1, precision, false positive dan QWK perlu dibaca bersama.

Angka berasal dari ZIP E48 asli, SHA-256 `66703921bc87ea0dbc80575198795d49179c7a09abea59decf8b8d5ab2ebdc41`, bukan E54. Prediksi individual tidak dipublikasikan.

## Kandidat yang dipertajam: GroupDRO per soal untuk dua trait sasaran

Usulan GroupDRO global sebelumnya dipertajam menjadi agregasi risiko antarsoal **secara terpisah pada Organisasi dan Kebahasaan**. Ini masih satu mekanisme treatment, belum notebook/run E57. Model tetap satu S3 multi-trait E48; Isi, Mekanik dan subtotal tetap dilatih.

**Hipotesis yang diuji:** rata-rata loss setiap trait dapat menutupi kelompok soal yang sulit; menekankan risiko kelompok soal pada Organisasi dan Kebahasaan dapat meningkatkan QWK kedua trait serta kestabilannya antarsoal/kelompok siswa. Ini berbeda dari hipotesis bobot kategori skor minoritas E5/E17B/E50/E55. Bukti variasi OOF hanya alasan menguji hipotesis, bukan bukti bahwa loss rata-rata penyebabnya.

Pada OOF E48, Organisasi soal 9/3/2 mempunyai QWK 0,182510/0,243200/0,265655, sedangkan soal 7/10 0,724430/0,730139. Kebahasaan soal 9/3/2/10 = 0,330009/0,384122/0,407430/0,444637. Support kelas rendah dan prevalensi berbeda antarsoal. Semua sepuluh soal digunakan; tidak menetapkan bobot khusus soal 9/3/2 dari angka OOF.

## Rancangan eksperimen

1. Fondasi tepat E48_00_control: concat, encoder/proyeksi/head/rubrik/ScalarMix/EMA, loss ternormalisasi, rasio loss trait, lambda subtotal 0,50, LR, dropout, optimizer dan effective batch tetap.
2. Setiap trait sasaran memiliki distribusi bobot sendiri atas sepuluh kelompok soal. Awalnya seragam; pembaruan hanya menggunakan loss TRAIN fold, dengan massa bobot per trait tetap satu. Isi/Mekanik/subtotal tetap memakai agregasi E48. Adaptasi dua distribusi ini harus disebut implementasi GroupDRO untuk setting multi-trait, bukan disamakan persis dengan eksperimen paper fondasi.
3. Integrasi microbatch/effective batch harus menangani kelompok absen sebagai tidak teramati; tidak memberi loss nol palsu. Estimator, jadwal pembaruan dan step size wajib dibekukan serta diverifikasi sebelum kode siap. Tidak memakai validation/OOF/TEST untuk memperbarui bobot kelompok.
4. Satu resep S3+treatment, **5CV+1 refit/test**, tanpa kontrol S3 kedua atau sweep otomatis. Input GitHub dan perangkat otomatis. Split/fold/seed dan aturan checkpoint minimum pooled NRMSE5/refit E48 dipertahankan untuk mengisolasi treatment; tidak sekaligus mengganti seleksi ke max-min QWK dua trait. E48 historis menjadi pembanding dengan batas runtime/nondeterminisme yang dicatat.
5. Laporkan QWK Organisasi dan Kebahasaan terpisah, bukan hanya rata-ratanya. Sasaran akhir masing-masing ≥ 0,50. Bukti awal pada development: peningkatan dari baseline OOF masing-masing 0,486437 dan 0,520858, dengan ukuran ketidakpastian dan konsistensi fold/soal. OOF ≥ 0,50 saja bukan bukti target TEST telah tercapai.
6. Periksa recall/precision skor 1 dan error baru; pantau dampak ke Isi/Mekanik, macro QWK4, NRMSE dan jumlah kategori benar. Bobot bersama membuat efek lintas trait tetap mungkin. Kenaikan satu trait disertai kemerosotan besar trait lain tidak otomatis dianggap sukses.
7. Gunakan paired bootstrap connected groups untuk ketidakpastian; jangan menganggap tiap jawaban independen. Holdout yang telah sering diperiksa tetap eksploratif. Klaim generalisasi independen memerlukan evaluasi yang belum dipakai untuk memilih desain. Jangan menyesuaikan threshold atau bobot dari TEST.

Jika Isi dan Mekanik tetap pada TEST E48 (0,522346 dan 0,528482), menaikkan Organisasi/Kebahasaan tepat ke 0,50 menghasilkan macro empat trait sekitar **0,512707**, belum 0,60. Dua target harus dibedakan.

## Kebaruan dan literatur yang masih perlu diverifikasi

Pencarian pada 75 sumber dan register belum menemukan GroupDRO/worst-question; hasilnya terbatas sumber yang diperiksa, bukan kebaruan global. Pembobotan kelas sebelumnya bukan optimisasi risiko antarsoal, tetapi gagasan pembobotan secara umum tentu lama. Fondasi [GroupDRO, Sagawa dkk., ICLR 2020](https://github.com/kohpangwei/group_DRO) berada di luar lima tahun. Paper AES multi-trait terkini dengan indeks sesuai standar pengguna belum diverifikasi; kandidat belum dinyatakan lolos seluruh standar atau siap training. Tidak mengarang bukti metode pasti mencapai 0,50/0,60.
