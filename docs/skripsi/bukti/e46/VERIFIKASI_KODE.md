# Verifikasi E46 · 30 November 2026

Codefingerprint `399fadceac74e4c3f26319692423abe3ce719480ee7b1637289ce5a4c32b288b`.
NotebookSHA256 `89f80319aef7e69c326d5fcc4340b7d6355178e14dcce1aab7826dab168ee47a`.
Branch `codex/e46-no-pairwise-control`.

Command dari `/workspace/Automated_Essay_Scoring`:
`HF_HOME=/tmp/e46-hf PYTHONPATH=/tmp/e45-tf448 .venv/bin/python -m pytest -q tests/test_reset_e46_control.py tests/test_reset_e45_pairwise.py`

**13 passed in56,78seconds**,CPU Torch2.6,Transformers4.48.3,tokenizers0.21.4.

- Guard menerima namaA100/L4/T4;CUDAabsent ditolakjelas (mockGPU, bukanGPUfisik).
- Arsitektur/Engine/optimizer/metrik/split/rubrik samaE41danstudentE45.
- Setelahhanyaguarddanlognol dihapus,sourcefit samaE41;tidakadaimportQwen,
  pairwisehelper/forward/backward/teacherdata yangdiperlukan.
- Dua trainingfixture E41danE46:masingmasing20barissintetis,5fold,2epoch,
  randomRoBERTa4layer768,realEngine,inisialisasifixturesama. Prediksi A/Bdan
  epochterpilihE46 sama persis E41 pada kelimafold.
- EMA/checkpoint/cache/reuse/ZIP diuji;5StatusKontrolrowsdan10LossPairwise
  rowsnol. Cellrekapakhir dieksekusi sampaiZIPterbentuk,pembandingE41/E44ada.
- DelapantesE45 ikutlulus;notebook/helperE45tidakdiubah.
- Semua codecellcompile,outputs/countkosong,mirrorbyteidentik.

Tidakada trainingpretrainedGPUnyata,timingGPU,hasilpenelitian atau
jaminanbebaserrorsemuakondisiColab. E45A100adalahinformasipengguna;
E46mencatatGPUaktualdanperbedaandtype/runtime untukanalisisnanti.
