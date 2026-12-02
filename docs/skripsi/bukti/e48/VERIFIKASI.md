# Verifikasi teknis E48 — 2 Desember 2026

Identitas training/cache versi awal: `b5a26666ba7cdb11c190ee832f556e74be3ec06ccb7fe8043b48c6c9c5f66be0`.

Perintah dari root repository:

```sh
HF_HOME=/tmp/e48-huggingface /tmp/aes-e48-env/bin/python scripts/check_reset_e48.py --e47-zip /path/private/Hasil_AES_Reset_E47_04_05.zip
```

Exit0. Lingkungan CPU: {"torch": "2.6.0+cpu", "transformers": "4.48.3", "peft": "0.14.0", "optuna": "4.5.0", "numpy": "2.3.5", "pandas": "2.2.3", "nbformat": "5.11.1", "openpyxl": "3.1.5"}.

Pemeriksaan yang lulus:

- Schema notebook, fingerprint kode, dua mirror byte-identik, seluruh cell Python
  terkompilasi dan tidak memiliki output/execution_count. Cell definisi native
  dieksekusi langsung; interaksi Colab upload/Drive tidak dijalankan di CPU ini.
- ZIP E47 aktual diperiksa hash workbook/manifest; dataset2688,540test dan lima
  fold/minimum validasi/median6epoch kontrol cocok. Rubrik dan label cocok.
  Baris TEST tidak masuk objek data pencarian. Mutasi rubrik, label atau OOF ditolak.
- Arsitektur S3 aktual dengan RoBERTa empat layer berbobot acak dan fitur sintetis:
  forward/backward lima keluaran, gradien encoder dan headsubtotal. Ini bukan
  pretrained model atau bukti kualitas penelitian.
- Pembaruan AdamW E47/E48 identik ketika LR awal sama. Parameter subtotal masuk
  kelompok terpisah tepat sekali; LR tersendiri tidak mengubah kelompok lain.
- Fixture orchestration TPE menyelesaikan seluruh trial/fold, merekonstruksi study
  selesai tanpa trial tambahan, serta melanjutkan trial RUNNING yang baru memilih
  satu parameter dengan sisa parameter identik. Runtime berbeda memicu kontrol fresh.
- Selection seal menolak perubahan; workbook04/05 dan manifest berhasil dibaca,
  OOF-only terpisah dari laporan final dengan TEST/perbandingan historis.
- Training CPU aktual memakai model S3/encoder acak, AdamW, EMA dan fitur/token
  sintetis melalui engine fixture; dilanjutkan refit, reload dan prediksi test.
  Fit/test lengkap direuse; perubahan byte cache ditolak.

Tidak menjalankan setup/upload/Drive Colab atau training pretrained GPU E48.
Tidak ada metrik fixture yang dijadikan hasil penelitian. Konfirmasi seed dan
pengujian pada siswa baru belum dilakukan. E47 agregat sumber adalah hasil
penelitian lama yang sudah diaudit, bukan keluaran E48.

## Pemeriksaan revisi input otomatis

`scripts/check_e48_inputs.py --e47-zip /path/private/Hasil_AES_Reset_E47_04_05.zip`
memeriksa download GitHub nyata untuk dataset/rubrik dan kecocokan SHA dengan
repo, reuse file Drive/cached/bernama lain tanpa jaringan atau upload, pencarian
ZIP pada hasil E47 Drive, upload sekali walau nama unggahan berbeda, dan
pemilihan eksplisit saat beberapa arsip berbeda. Checksum/file unggahan rusak
ditolak sebelum disimpan sebagai input sah. AST model, loss, optimizer,
training, pencarian, seleksi dan test dibandingkan dengan db3f804 dan identik.
Identitas training/cache tetap; fingerprint notebook dan laporan dicatat terpisah.

Fingerprint notebook sesudah revisi input otomatis: `e50dae604f9ba1226f0f8acbfaf7aa87ed8d405c8f4b73258e86a8bfc06b7e26`.
Kedua perintah pemeriksaan selesai exit0; identitas training tetap seperti di atas.
