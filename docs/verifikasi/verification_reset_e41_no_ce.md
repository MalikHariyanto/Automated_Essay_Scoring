# E41 — verifikasi ablasi CE, 30 November 2026

E41 hanya mengubah koefisien CE E40 dari0,02 menjadi0,0. Model distribusi,
Engine, loss implementation, optimizer, split, kategori/metrik dan rubrik tetap.
CE dihitung untuk diagnostik; kontribusi objective/gradien nol. Bukan hasil GPU.

Notebook SHA256 `56260b3522d9feda8e85c75d513d924db7d7bc861e039d02517458e05836aa7b`.
Fingerprint `a7824f7f44eda83ac971a5b32de7dd9c1de8a878df23cb2bb0a75ee27308f7ab`.

Perintah dari /workspace/Automated_Essay_Scoring:
`HF_HOME=/tmp/e41-hf .venv/bin/python -m pytest tests/test_reset_e41_no_ce.py -q -x --tb=short`.
Hasil **3passed,0failed,0skipped,0xfailed**,18,90detik. Log lokal
/tmp/e41-verification.log. Torch2.6.0+cpu/Transformers4.44.2.

- Pemeriksaan sumber membuktikan arsitektur/Engine/fit/optimizer/split/metrik
  dan rubrik identik E40 setelah normalisasi nama; konstanta CE0. Fingerprint,
  syntax, output kosong dan notebook mirror identik.
- Gradien MSE+0×CE identik persis MSE, tetap nonzero di semua output kategori.
  Bobot awal kelas head bersama deterministik dan sama E40.
- Fixture20baris/Transformer RoBERTa acak4layer/Engine asli/CPU2epoch tiap fold
  menuntaskan5fold,EMA,checkpointA/B,reusecache,OOF,Excel04/05+manifest ZIP.
  CEdiagnostik positif, kontribusi nol,total loss samaMSE,prediksi dalam rubrik,
  tabel pembanding E37/E39 tersedia dan metadata tidak mengevaluasi test.

Bukan eksekusi seluruh cell unggah/Drive pada Colab atau encoding pretrained.
Tidak membuktikan perbaikan AES atau menjamin kompatibilitas semua runtime.
Tidak menambah sumber paper; filter sumber langsung distribusi belum diverifikasi.
Publikasi hanya source/notebook kosong/tes sintetis/dokumen agregat/register.
