# E48: evaluasi ulang dan rencana setelah melewati E56

4 Desember 2026. Pengguna meminta melewati E56, mengirim ulang seluruh metrik dan jumlah prediksi benar E48, serta memilih rencana dan hipotesis berikutnya. Melewati E56 adalah keputusan prioritas; hasil E56 belum diterima dan tidak dinyatakan gagal.

## Sumber dan verifikasi

Acuan adalah **E48_00_control**, bukan kandidat TPE lain atau E48 single-trait. ZIP unggahan asli SHA-256 `66703921bc87ea0dbc80575198795d49179c7a09abea59decf8b8d5ab2ebdc41` cocok dengan checkpoint agregat. Tabel skor dan indikator benar dihitung silang dengan sheet Prediksi. Baris individual siswa tidak dipublikasikan.

## Empat trait dan subtotal — TEST 540 jawaban

| Output | QWK | RMSE asli | NRMSE | MAE asli | NMAE | Pearson | AC2 | Kategori benar |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| isi | 0.522346 | 0.532147 | 17.74% | 0.458194 | 15.27% | 0.555208 | 0.910158 | 358/540 |
| organisasi | 0.309824 | 0.247414 | 24.74% | 0.112085 | 11.21% | 0.337006 | 0.907618 | 496/540 |
| kebahasaan | 0.377567 | 0.276681 | 27.67% | 0.131793 | 13.18% | 0.439398 | 0.878241 | 485/540 |
| mekanik | 0.528482 | 0.283248 | 28.32% | 0.143876 | 14.39% | 0.556234 | 0.870093 | 485/540 |
| subtotal | 0.581675 | 0.991679 | 16.53% | 0.712585 | 11.88% | 0.597604 | 0.930589 | 281/540 |
| subtotal_jumlah_trait | 0.620604 | 0.923108 | 15.39% | 0.678968 | 11.32% | 0.638501 | 0.938621 | 298/540 |

Normalisasi menggunakan rentang teoretis max−min: Isi 3 (1–4), Organisasi/Kebahasaan/Mekanik 1 (1–2), subtotal 6 (4–10). Nilai persentase adalah proporsi rentang skor, bukan tingkat salah klasifikasi. Semua hitungan kategori memakai pembulatan/clip yang sama dengan E48.

| Ringkasan empat trait | OOF | TEST |
|---|---:|---:|
| Jumlah jawaban | 2.148 | 540 |
| Macro QWK | 0,521772 | 0,434555 |
| Pooled NRMSE4 | 24,2608% | 24,9730% |
| Macro NMAE4 | 13,0983% | 13,5121% |
| Kategori trait benar | 7.159/8.592 (83,32%) | 1.824/2.160 (84,44%) |
| Keempat trait benar sekaligus | 1.094/2.148 (50,93%) | 315/540 (58,33%) |

Pooled NRMSE4 adalah akar rata-rata kuadrat error ternormalisasi atas seluruh pasangan jawaban×trait. Ini berbeda dari rata-rata empat NRMSE dan berbeda dari objective NRMSE5 E48 yang memasukkan head subtotal. Macro Pearson TEST empat trait 0,471962 dan macro AC2 0,891527. Subtotal tidak masuk macro QWK4 atau denominator 2.160.

## Total100 — 54 siswa TEST dengan sepuluh jawaban lengkap

| Output | QWK | RMSE asli | NRMSE | MAE asli | Pearson | AC2 | Total bulat benar |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| total100_head | 0.739868 | 5.794581 | 9.66% | 3.997129 | 0.748525 | 0.962038 | 8/54 |
| total100_jumlah_trait | 0.789962 | 4.971356 | 8.29% | 3.561255 | 0.799721 | 0.971887 | 8/54 |

Total100 mempunyai rentang teoretis 40–100, sehingga NRMSE dibagi 60. Satu baris berasal dari head subtotal; satu lagi dari penjumlahan skor kontinu empat trait. Keduanya menghasilkan 8/54 total bulat benar (14,81%). Total100 adalah evaluasi tambahan; QWK 0,789962 tidak menggantikan target macro QWK empat trait.

## Kandidat berikutnya: E48 + optimisasi GroupDRO per soal

**Hipotesis spesifik:** optimisasi rata-rata loss masih dapat menutupi kelompok soal yang sulit. Mengoptimalkan risiko kelompok soal melalui GroupDRO, dengan arsitektur dan loss dasar E48 tetap, diharapkan meningkatkan kinerja soal yang lemah serta macro QWK empat trait dibanding E48_00_control. Ini hipotesis yang akan diuji, bukan penyebab yang sudah terbukti atau jaminan mencapai 0,60.

Dasar eksploratif memakai OOF E48, bukan menetapkan bobot dari TEST: macro QWK per soal 9 = 0,307912; soal 2 = 0,374883; soal 3 = 0,397451; soal 7 = 0,675791. Masing-masing memiliki 215 jawaban. Perbedaan prevalensi kategori dapat memengaruhi QWK, jadi angka tersebut sendiri belum membuktikan penyebabnya.

GroupDRO menggunakan semua sepuluh nomor soal sebagai kelompok. Bobot kelompok awal seragam; kelompok dengan loss TRAIN tinggi memperoleh penekanan lebih besar melalui pembaruan eksponensial. Tidak menetapkan soal 9/2/3 sebagai target tetap berdasarkan tabel OOF. Satu treatment mengubah cara mengagregasi loss antarsoal, bukan mengganti fusion/head, menambah CE, melakukan threshold tuning, atau memberi bobot kelas minoritas baru.

### Rancangan satu resep

- Fondasi tepat E48_00_control: concat, proyeksi, head, ScalarMix/rubrik/EMA, loss ternormalisasi, rasio Organisasi dan lambda subtotal 0,50 tetap. LR, dropout, optimizer, effective batch 8 dan split/fold/seed juga tetap.
- Kelompok = nomor soal, bukan ID siswa/sekolah atau kelas skor. Skor loss kelompok berasal hanya dari TRAIN fold. Bobot tidak diperbarui menggunakan validation/OOF/TEST; validation tetap dipakai untuk checkpoint sebagaimana E48.
- Integrasi microbatch harus mengagregasi loss kelompok pada effective batch; kelompok yang absen tidak dianggap memiliki observasi loss nol. Aturan pembaruan dan estimator kelompok perlu ditetapkan serta diperiksa sebelum kode dinyatakan siap.
- Step size adversarial 0,01 adalah titik awal kandidat, mengikuti default kode fondasi, bukan nilai optimal AES. Tidak melakukan sweep otomatis. Detail numerik final belum dibekukan dalam notebook.
- **Satu S3 + GroupDRO saja: 5CV + 1 refit/test**, tanpa melatih S3 kontrol kedua. Pembanding adalah hasil E48 historis pada split sama; perbedaan runtime/nondeterminisme tetap dicatat.
- Pertahankan kriteria checkpoint minimum pooled NRMSE5 dan aturan refit E48 agar perubahan checkpoint tidak menjadi treatment kedua. Laporkan macro QWK4 sebagai sasaran hasil penelitian.
- Evaluasi peningkatan global OOF > 0,521772 serta kinerja soal terlemah; tampilkan semua soal, recall kelas minoritas, kategori benar dan ketidakpastian melalui bootstrap connected groups. Membaiknya worst-question saja tidak berarti target macro tercapai.
- Hasil TEST tambahan pada holdout yang sudah sering diperiksa bersifat eksploratif. Jangan menggunakannya untuk memilih bobot atau iterasi treatment. QWK 0,60 tetap target, belum estimasi hasil.
- Input dataset/rubrik otomatis GitHub dan perangkat otomatis. Belum membuat atau menjalankan notebook E57; nama E57 masih kandidat rencana.

### Perbedaan dari riwayat dan status literatur

Pencarian pada 75 gabungan kode notebook tidak menemukan `group.?dro`, CVaR, worst-group/worst-question, distributionally robust, question/soal weight, loss per soal/question atau group loss; register juga belum mencatat objektif worst-question. Ini mendukung perbedaan implementasi dalam sumber yang diperiksa, bukan bukti kebaruan seluruh dunia atau seluruh chat yang tidak tersedia. E5/E17B/E50/E55 menangani kelas skor minoritas; kandidat ini menguji kompromi **antarsoal** dengan risiko kelompok dinamis. Gagasan umum pembobotan tentu bukan baru.

Fondasi metode: Sagawa dkk., *Distributionally Robust Neural Networks for Group Shifts: On the Importance of Regularization for Worst-Case Generalization*; kode resmi [GroupDRO](https://github.com/kohpangwei/group_DRO), [implementasi loss](https://github.com/kohpangwei/group_DRO/blob/master/loss.py), [paper](https://arxiv.org/abs/1911.08731), ICLR 2020. Default step_size=0.01 diverifikasi dari kode. Paper fondasi ini di luar lima tahun dan bukan bukti paper AES multi-trait Scopus Q1–Q3/SINTA 1–2. Verifikasi literatur terkini yang memenuhi standar pengguna masih diperlukan sebelum menyebut kandidat ini lolos seluruh standar penelitian. Regularisasi/early stopping berpengaruh pada generalisasi GroupDRO; menambah kekuatannya sekaligus belum diusulkan karena akan menambah treatment.
