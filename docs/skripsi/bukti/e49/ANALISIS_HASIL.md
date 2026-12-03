# Audit hasil E49 — 3 Desember 2026

E49 merupakan kalibrasi kategori dari prediksi model terpilih E48, bukan
pelatihan model baru. ZIP unggahan penulis:
`Hasil_AES_Reset_E49_04_05.zip`, SHA-256
`86245d2a57484f85e8329cede2e804961ea60cd36aedc00a46e74121a1fd57b0`.

## Hasil test per dimensi

540 jawaban dari 54 siswa. Angka berikut berasal dari `Metrik Per Trait`,
stage `TEST_EXPLORATORY`. QWK merupakan koefisien kesepakatan, bukan persentase
prediksi benar. Macro QWK adalah rata-rata empat koefisien per trait.

| Trait | QWK E48 / ambang 1,50 | QWK E49 | RMSE mentah | Pearson mentah | AC2 E49 |
|---|---:|---:|---:|---:|---:|
| Isi | 0,522346 | 0,522346 | 0,532147 | 0,555208 | 0,910158 |
| Organisasi | 0,309824 | 0,255040 | 0,247414 | 0,337006 | 0,864481 |
| Kebahasaan | 0,377567 | 0,435125 | 0,276681 | 0,439398 | 0,878489 |
| Mekanik | 0,528482 | 0,473470 | 0,283248 | 0,556234 | 0,821651 |

Macro QWK test turun **0,434555 → 0,421495**. Jumlah kategori benar turun
**1.824 → 1.790 dari 2.160 skor trait**, sehingga rata-rata akurasi empat
trait turun **84,4444% → 82,8704%**. Empat trait benar bersamaan pada satu
jawaban turun **315 → 307 dari 540**; ini bukan target utama akurasi penulis.
Balanced accuracy rata-rata empat trait meningkat **0,641016 → 0,658154**.
Ini tradeoff, bukan peningkatan seluruh metrik.

## Deteksi skor 1 dan konsekuensinya

Ambang diperoleh dari maksimum QWK OOF, bukan dari test. Nilai mentah <= ambang
menjadi kategori 1. Menaikkan ambang membuat model lebih sering memutuskan 1.
Bobot encoder dan semua skor mentah tetap sama.

| Trait | Ambang | Skor 1 benar sebelum → sesudah | Dukungan guru 1 | Skor 2 salah jadi 1 sebelum → sesudah |
|---|---:|---:|---:|---:|
| Organisasi | 1,77 | 12 → 14 | 31 | 25 → 45 |
| Kebahasaan | 1,64 | 21 → 26 | 53 | 23 → 27 |
| Mekanik | 1,80 | 39 → 44 | 69 | 25 → 47 |

Recall skor 1 meningkat pada tiga trait: Organisasi **38,71% → 45,16%**,
Kebahasaan **39,62% → 49,06%**, Mekanik **56,52% → 63,77%**.
Namun, tambahan **12** skor 1 yang benar disertai tambahan **46** kesalahan
pada skor 2, sehingga total kehilangan **34** prediksi benar. Pada Kebahasaan
pertukarannya lebih baik (+5 benar skor 1, +4 salah skor 2); pada Organisasi
dan Mekanik tambahan kesalahan jauh lebih besar.

Recall Isi skor 1 adalah 0/19 pada OOF dan 0/1 pada test. Ini masalah yang
tidak disentuh E49. Satu contoh test tidak cukup untuk menyimpulkan kemampuan
kelas tersebut secara stabil. Kategori Isi 2 dan 3 juga belum konsisten.

## OOF, test, dan nilai total

Macro QWK pada data fitting kalibrator meningkat **0,521772 → 0,545125**,
tetapi tidak bertahan pada test. OOF dipakai untuk memilih ambang, sehingga
angka OOF sesudah kalibrasi bukan evaluasi independen kalibrator. Perbedaan
OOF dan model refit serta sampel kelas 1 yang sedikit merupakan hal yang
perlu diperiksa; hasil ini sendiri tidak membuktikan satu penyebab tunggal.

Sebagai diagnosis tambahan dari skor mentah E48 yang tetap sama, AUROC untuk
membedakan guru 1 dan 2 adalah Organisasi **0,878565 OOF / 0,794157 test**,
Kebahasaan **0,852559 / 0,843439**, dan Mekanik **0,877598 / 0,833072**.
Angka ini dihitung dengan kategori 1 sebagai kelas positif dan negatif skor
mentah sebagai nilai ranking. AUROC bukan akurasi kategori atau QWK: model
memiliki informasi pembeda, tetapi aturan ambang dan pemisahan kategori belum
cukup konsisten. E49 tidak mengubah ranking/AUROC karena skor mentah tetap.

RMSE/Pearson setiap trait identik dengan E48 karena skor kontinu tidak diubah.
Subtotal langsung, penjumlahan trait mentah, dan total100 juga tidak berubah.
Total100 test dari 54 siswa mempunyai QWK **0,739868** untuk head subtotal,
dan **0,789962** untuk jumlah trait. RMSE masing-masing **5,794581** dan
**4,971356**. Nilai total tersebut diwarisi E48, bukan peningkatan oleh E49.
QWK total tidak boleh menggantikan pelaporan QWK per dimensi.

Rata-rata akurasi baseline kategori mayoritas pada empat trait test adalah
**1.757/2.160 = 81,3426%**. E49 tetap melampaui target numerik 80% penulis,
tetapi kedekatan dengan baseline menunjukkan bahwa angka itu sendiri tidak
cukup untuk menyatakan kemampuan penilaian multi-trait sudah kuat.

## Keputusan dan batas

- E49 tidak menjadi pengganti menyeluruh ambang E48 berdasarkan hasil ini.
  E48 tetap kontrol yang sudah ditetapkan; E49 dicatat sebagai eksperimen
  tradeoff deteksi kelas minoritas dan kesalahan kategori mayoritas.
- Jangan memilih campuran ambang per trait dari hasil test untuk kemudian
  mengklaimnya sebagai hasil test independen. Rancangan berikutnya perlu
  memilih aturan di development dan menguji pada data yang belum dipakai.
- Untuk perbaikan berikutnya, bedakan pembelajaran representasi/loss dan
  kalibrasi keputusan. Sekadar menggeser ambang belum memperbaiki pemisahan
  fitur oleh encoder. Penambahan loss/teknologi tetap memerlukan dasar paper
  sesuai filter penulis dan uji terkontrol; belum ada implementasi baru di sini.
- Holdout yang sama telah dibaca pada E47/E48. Hasil E49 ini eksploratif,
  bukan bukti generalisasi independen pada siswa baru.

## Verifikasi hasil

Audit privat dijalankan dari `/workspace/Automated_Essay_Scoring`:
`/tmp/aes-e48-env/bin/python /workspace/private-e49-analysis/audit_e49.py`, exit 0.
Numpy 2.3.5 / pandas 2.2.3. Identitas kode notebook
`f856a178751e99b5b13fd03b317f8a966e8bf2feef9968dcf2ebea521e657a8a`.

Checksum/ukuran kedua workbook cocok manifest; kode, sumber ZIP E48 dan split
sesuai. Semua kolom asli prediksi E48 dibandingkan persis dengan E49.
QWK/AC2 dihitung ulang melalui matriks frekuensi dan marginal; RMSE/Pearson,
akurasi, recall, confusion, dan ringkasan dihitung ulang dari pasangan guru/
prediksi. Semua 297 nilai QWK grid dan aturan pemilihan ambang OOF direproduksi.
Tidak ada pengulangan training atau perubahan ambang dari hasil test.
ZIP, workbook dan prediksi individual tetap privat; hanya agregat dipublikasikan.
