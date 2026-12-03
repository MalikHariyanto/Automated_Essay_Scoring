# E49 — kalibrasi ambang kategori S3 dari E48

Diotorisasi penulis 3 Desember2026 setelah auditliteratur. Ini tindaklanjut
yang menggantikan usulanawal CE/inverse-square-root dan consistencyloss yang
**belum diimplementasikan**. Tidak menambah training model atau mengubah loss.

## Input dan proses

Dataset/rubrik otomatis dari GitHub pada commit8f1fd236; SHA dataset9889f3e4
serta rubrik5e36066d dikunci. File Drive yang cocok dipakaiulang. Sumberlengkap
E48 tetap dipakai, bukan menggantinya dengan salinan ringkas yang berbeda skema.
ZIP E48 privat dicari di inputs E49 dan E48/runs/*/Hasil_AES_Reset_E48_04_05.zip;
upload sekali bila belum ada atau versi ambigu. Kode tidak perlu GPU/Torch.

Manifest/ukuran/SHA kedua workbook diperiksa. Model dipilih dari Seleksi E48,
bukan dari metricstest. Semua ID/label/siswa/group,hashsplit danhashdeskriptor
rubrik dicocokkan dengan sumber. Tahap pertama hanya menyimpan OOF modelterpilih;
baris TEST tidak masuk objek fittingambang. Minimal kedua kelas wajib hadir.

Satu ambang untuk Organisasi/Kebahasaan/Mekanik, grid1,01–1,99 langkah0,01,
99pilihan/trait atau297barisgrid keseluruhan. Kontrol1,50 disertakan. Maksimum
QWKdevelopment pertrait;tie palingdekat1,50,laluambanglebihkecil. Skor mentah
<=ambang menjadi1, sisanya2. Grid,criterion dantiebreak keputusanlokal, bukan
angkaoptimalpaper. Tidak memakai ID/sekolah/labeltest untukmembuatambang.

Ambang/sourceZIP/model/data/rubrik/grid/OOF/kode terikat JSON
thresholds_locked.json sebelum TEST dibaca. Isi berbeda tidak ditimpa diam-diam;
perubahanZIP/artefak ditolak. Folderrun diDrive terikatkontrak input dankode.
Hasilfit sementara disimpan sebelum test. Tidak ada fit encoder,foldbaru,refit,
HPOulang,lossCE atau backpropagation.

## Pelaporan

- Excel04 Metrik Per Trait/Ringkasan/Recall per Skor/Confusion Biner:
  DEFAULT_1_50 vs KALIBRASI untuk OOF_CALIBRATOR_FIT dan TEST_EXPLORATORY.
- Empat metrik:RMSE_raw/Pearson_raw tetap, QWK/AC2 memakai kategori. Tambahan
  akurasi pertrait/gabungan,balancedaccuracy,recall1/2 danjumlahbenarserentak.
- Prediksi OOF Fit dan Prediksi Test mempertahankan semua kolom sumber;
  kategori danbenar hasilkalibrasi ditambah sebagai kolombaru.
- Excel05_Kalibrasi_Ambang.xlsx:ambangterpilih,seluruhgrid,konfigurasimodelsumber,
  split. JSONartefak tersendiri diDrive. Info menandai tanpa training/scorechange.
- Isi,headsubtotal,sumempatprediksimentah,total100 dan skor guru tidak diubah.
  Tidak menjumlahkan kategori baru lalu mengklaim sebagai skor mentah baru.
- Inferensiopsional menerima ExcelprediksimentahE48 tanpa gurulabel, bukan
  langsungteks. Teksbaru tetap memerlukan modelE48 sebelumambang diterapkan.

OOF dipakai FITTINGkalibrator, bukan cross-validation independenE49. Model E48
juga dipilihmelaluiOOF. Testlama sudahditinjau;hasil holdout ini eksploratif.
Tidak menyebut kenaikankategorisebagai modelbelajar lebihbaik atau peningkatan
RMSE/Pearson. Konfirmasi siswa baru/nestedcalibration belumdijalankan.

## Landasan dan provenance

Ide mapping/skala/rounding darivalidation:PaSTO-GNN2026,
DOI10.3389/frai.2026.1842542, berdasarkancatatanPDFkoleksi. E49 hanya adaptasi
ambang pertraitbinary, bukan replikaCORAL/GNN atau buktiempattrait yangsama.
VenueQ1SJR2025 bukan verifikasiindeksartikel/kuartil2026;studi bersifatholistik.
Lihat AUDIT_LITERATUR_SKOR_BINER.md untuk bataslandasan. Tidakmenambahkanangka
CE0,05/inversesqrt atau mengklaimsemuakomponen memenuhi filterpaperinti.

## Verifikasi

Perintah: `/tmp/aes-e48-env/bin/python scripts/check_reset_e49.py --e48-zip /path/private/Hasil_AES_Reset_E48_04_05.zip`.
Schema/fingerprint/mirror notebook dan eksekusi seluruhcell definisi native
CPU diperiksa. InputZIP/data/rubrik/split actual2688/2148OOF/540test digunakan
untuk integrasi; tes kasus batas/tying memakai fixture berlabel teknis.
Pemeriksaan menemukan maksimumQWK setiapgrid,konvensitietolower,kontroltak
bergeserjikasemuaambangsetara,serta penolakan inputTEST untukfitting.

Seluruhnilai mentah/Isi/subtotal dan RMSE/Pearson identik sebelum/sesudah;
JSON dipertahankan,mutasiambang/label/ID/ZIP ditolak. Inferensitanpaguru dan
ZIPExcel04/05/manifest diverifikasibacaulang. SetupColab/Driveinteraktif tidak
dijalankan padaCPU ini. Ini verifikasi post-processing hasil E48 yangsudahada,
bukan trainingGPUbaru atau bukti generalisasiindependen.

Verifikasi final exit0 pada CPU, fingerprint notebook `f856a178751e99b5b13fd03b317f8a966e8bf2feef9968dcf2ebea521e657a8a`.
Versi: {"numpy": "2.3.5", "pandas": "2.2.3", "scikit-learn": "1.8.0", "openpyxl": "3.1.5", "nbformat": "5.11.1"}.
Tidak ada output notebook/prediksi individual yang dipublikasikan bersama kode.
