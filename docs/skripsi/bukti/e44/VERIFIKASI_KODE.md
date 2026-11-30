# Verifikasi kode E44 · 30 November 2026

Permintaan: kode ablasi tambahan BiGRU organisasi E43. Tiga jalur lain dan
resep/split/seed/checkpoint tetap. Tidak ada hasil penelitian GPU E44.

- Notebook: `notebooks/multitrait_reset/AES_Reset_E44_S3_Tanpa_Jalur_Organisasi_GPU.ipynb`.
- Code fingerprint: `7dad4c0b571c374c40021c92cd5bf2c77df1e8bb29b7e23520f189e6d4b39410`.
- File SHA256: `3ccf0b8bbe84f9c7131c30e0d972e5c122f7d985c3b2013d0e9d8f7513b580dc`.
- Baseline: `notebooks/multitrait_reset/AES_Reset_E43_S3_Empat_Jalur_Trait_T4.ipynb`.
- Branch publikasi: `codex/e44-ablasi-organisasi`.

## Pengujian

CWD `/workspace/Automated_Essay_Scoring`; `.venv` CPU Torch2.6,
Transformers4.44.2. Fixture Transformer acak empat layer dan BPE lokal, bukan
training pretrained/benchmark GPU Colab. Data sintetis20baris,5fold,2epoch.

1. `HF_HOME=/tmp/e44-hf .venv/bin/python -m pytest -q tests/test_reset_e44_organization_ablation.py tests/test_reset_e43_trait_paths.py tests/test_reset_e41_no_ce.py`
   saat empat tes E44 awal tersedia: **15 passed**,120.05detik;3FutureWarning tokenizer default.
   Meliputi dua run E44 real Engine (tokenizer fixture dan slowRoBERTa lokal),
   EMA, scaler fit hanya training, cache fold, reproduksi checkpoint B,
   offset ID parity,20baris diagnostik,ZIP04/05/manifest tanpa test.
2. Dua cek tambahan `test_capture_is_observational_and_handles_zero_denominator`
   dan `test_protocol_fingerprint_and_mirrors`: **2 passed**,4.32detik setelah
   tabel arsitektur notebook diperjelas; footprint model tetap.
3. `test_original_organization_head_trainable_and_capture_preserves_predictions`:
   **1 passed**,3.13detik. Head organisasi asli menerima gradien, frozenGRU
   tidak; optimizer hanya53888parameter tambahan; capture tidak mengubah prediksi/RNG.

Semua codecell dapat dikompilasi, output/count dikosongkan; mirror identik.
Di E44 GRU tambahan tetap terdaftar untuk menjaga inisialisasi, tetapi frozen
serta tidak dieksekusi. Dropout tensor nol FP32 mempertahankan jumlah/bentuk
undian RNG jalur E43. Norma residual relatif hidden hanya diagnostik checkpoint B;
penyebut nol dilaporkan None dan dihitung, tidak dijadikan skor evaluasi baru.

## Batas bukti

E43 paket belum mengungguli E41; belum terbukti BiGRU sendiri penyebabnya.
E44 menguji hipotesis itu, tidak menjamin RMSE/QWK meningkat. Literatur/keterbatasan
verifikasi E43 diwarisi; ablation/flag/diagnostik adalah keputusan lokal, bukan
rekomendasi angka paper. GPU CUDA T4/L4 didukung dan runtime dicatat; untuk
perbandingan E43 gunakan T4 bila tersedia. Belum tes bobot pretrained atau GPU di sini.
