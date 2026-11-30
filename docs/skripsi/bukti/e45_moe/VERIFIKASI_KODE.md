# Verifikasi kode E45 supervised MoE

Branch `codex/e45-trait-moe`. Source acuan E41 SHA-256
`56260b3522d9feda8e85c75d513d924db7d7bc861e039d02517458e05836aa7b`.
Notebook code fingerprint `c7c2c62946482c3db059cc1725731524a28f0774a80d4f340a40809a8fb937d5`.
Notebook SHA-256 `4d20f2da91b429f197d36f1d75d8d01000068635bff384b7d6d83559a3ea5514`.

Dari root repositori, Python3.12.14, Torch2.6.0CPU, Transformers4.48.3,
tokenizers0.21.4, OMP/MKL threads2.

```bash
PYTHONPATH=$PWD/outputs/e45-repair-tf448 HF_HOME=$PWD/outputs/cache/huggingface OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 outputs/notebook_env/bin/python -m pytest tests/test_reset_e45_trait_moe.py tests/test_reset_e41_no_ce.py tests/test_reset_e46_control.py -q
```

**21 passed**,0failed/0skipped,60,34detik,exit0.
Tambahan regresi teacher historis dan mixed-precision MoE menghasilkan
14passed,0failed/0skipped,23,38detik,exit0. Uji tambahan tersebut menjaga
kompatibilitas helper pengujian untuk arsip notebook yang masih ada.

- Prediksi awal dan bobot komponen bersama identik E41; RNG inisialisasi terjaga.
- Tambahan42.124parameter diverifikasi, semuanya masuk grupoptimizer MoE1e-4
  tepat sekali. Head/proyeksi/rubrik/encoder tetap pada LR acuan.
- Gradien awal melatih proyeksi residual; expert/router mulai mendapat gradien
  setelah residual belajar. Empat langkah fixture menghasilkan gradien aktif
  pada shared/private/router/proyeksi.
- Softmax tiga pilihan valid; capture bertahap merekam rerata/simpangan bobot,
  entropy dan norma/rasio residual. Capture tidak mengubah keluaran.
- State-dict save/reload menghasilkan prediksi identik. CPU BF16 forward dan
  backward finite. Factory model asli memakai konfigurasi MoE yang dideklarasikan.
- RealEngine dengan RoBERTa acak4layer768 dan20jawaban sintetis berjalan
  lima fold,dua epoch,EMA/checkpointA-B,cache/reuse,eksporExcel04/05+manifest
  dan cell rekap akhir hingga ZIPfinal tersimpan.
- SheetMoEValidasiB memuat60baris untuk5fold,4trait,3expert; jumlah sampel
  diagnostik sesuai validasi tiapfold. TabelE41/E44 dan enamgrupLR tersedia.
- Perubahan cfgMoE menolak cachefold yang berbeda. Fingerprint notebook,
  root/group mirrors dan seluruh compilecell diperiksa. Output/count kosong.
- Model/code E41 dan E46 diperiksa identik dengan versi sebelum pekerjaan ini.
  Register memetakan E45 ke notebookMoE/branchbaru dan keputusanMOE45.

Tes menggunakan data teknis dan encoder acak. Bobot pretrained RoBERTa/BGE
dan dataset asli pada GPU T4/L4/A100 belum dijalankan dalam tugas ini.
Tidak ada hasil penelitian E45 atau jaminan perbaikan metrik.
