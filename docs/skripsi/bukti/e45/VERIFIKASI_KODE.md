# Verifikasi kode E45 · 30 November 2026

## Perbaikan pembacaan v2 · 30 November 2026

Branch `codex/e45-teacher-repair`. Code fingerprint `581cbf4b5a60f6481ea82902dbfc55bf2f1e9bce103dc28f6edcc11823c82a14`.
Notebook SHA-256 `acbaa84a04ee4978ae85940c111c8361a50abcedf0d365ebd06b56af0084eae6`.
Source baseline E41 tetap SHA-256 `56260b3522d9feda8e85c75d513d924db7d7bc861e039d02517458e05836aa7b`.

Dari root repositori, pengujian terakhir memakai Python3.12.14/Torch2.6CPU.

- `PYTHONPATH=$PWD/outputs/e45-repair-tf448 HF_HOME=$PWD/outputs/cache/huggingface OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 outputs/notebook_env/bin/python -m pytest tests/test_reset_e45_pairwise.py tests/test_reset_e41_no_ce.py tests/test_reset_e44_organization_ablation.py tests/test_reset_e46_control.py -q` menghasilkan **27 passed**, 0 failed, 0 skipped, 105,95 detik. Transformers4.48.3/tokenizers0.21.4.
- Tes E45 pada Transformers4.44.2 menghasilkan **13 passed**, 0 failed, 0 skipped, 23,65 detik.
- Regresi baru mencakup token keputusan dengan spasi, probabilitas awal yang berbeda dari keputusan akhir, keputusan tidak sah, preflight 6/8 pasangan, penghentian awal dengan audit, dan melanjutkan kandidat sesudah preflight tanpa mengulang pasangan yang selesai.
- Real Engine dengan Transformer acak menjalani lima fold, EMA, cache/reuse, ekspor Excel04/05 dan ZIP, termasuk cell rekap terakhir.
- Model kecil Qwen acak memeriksa jalur decoding/cache aktual. Fixture tokenizer/logit terkontrol memeriksa pengambilan keputusan akhir.
- Semua cell dikompilasi, fingerprint diverifikasi, notebook dan source mirrors identik, serta notebook publik tanpa output.
- Register dibangun ulang. Seluruh sheet hasil, empat metrik, deteksi skor rendah, dan bukti HPO identik dengan versi sebelum perbaikan.

Unduhan checkpoint Hugging Face ditolak proxy (HTTP403). Qwen1.5B pretrained dan kualitas pasangan pada data pengguna/A100 belum diuji. Prompt dan pembacaan v2 adalah adaptasi lokal. Tidak ada hasil CV/test E45 baru. Riwayat pemeriksaan versi lama di bawah dipertahankan.


- Fingerprint code: `f01e61a16a3c8c0912e7a4f1df766caf4b424d79c9a47897a8e7545d0c1da0b4`.
- Notebook SHA256: `acc8640ad96289c2c1c884e9e8b8b3fe0ca73ca7fef117e95e9204d8b258f6cd`.
- Source baseline E41 SHA256: `56260b3522d9feda8e85c75d513d924db7d7bc861e039d02517458e05836aa7b`.
- Branch: `codex/e45-local-pairwise`.
- Workspace: `/workspace/Automated_Essay_Scoring`.

## Hasil pemeriksaan

1. `HF_HOME=/tmp/e45-hf .venv/bin/python -m pytest -q tests/test_reset_e45_pairwise.py tests/test_reset_e41_no_ce.py tests/test_reset_e44_organization_ablation.py`
   **17 passed**,90,70detik;1FutureWarningdefaultclean_up_tokenization_spaces.
   Lingkungan CPU Torch2.6+Transformers4.44.2;tidakadabobotpretraineddiunduh.
2. `PYTHONPATH=/tmp/e45-tf448 HF_HOME=/tmp/e45-hf .venv/bin/python -m pytest -q tests/test_reset_e45_pairwise.py`
   **8 passed**,22,53detik. Transformers4.48.3+tokenizers0.21.4 dipasang
   terpisahdi/tmp,tidakmengubah.venv. MasihTorch2.6CPU,bukanTorch2.14GPUColab.
3. Semua codecell dikompilasi;root/groupnotebook danbuilder/helper mirrors
   identik. Output/count kosong. Register danworkbookaudit dibaca kembali.

## Cakupan

- Kandidat/contract/prompt tidak berubah saat validationlabels/textdirusak;
  pairharustrainingonly/soalreferensisama/traitvalid/tanpaduplikasi.
- Prompt berisi rubrik/soal/kunci/jawaban,tanpalabelindividualguru.
- Confidence/swapfilter diuji acceptedduaorientasi,lowconfidence,orderbias,
  nonfiniteprobability,toolong. Cachecorrectreuse/staleconfigreject diuji.
- Zeroaccepted gagal sebelumCVdanmenyimpanaudit;tidakbaselinefallback.
- Rumusgradientdua-pass dibandingfullpairautograddanmengubahbobot;mode/RNG
  tidakberubah. Tidakmenahanduagraphstudentbersamaan.
- Teacher inferencewrapper diuji padaQwen2CausalLMacaknyata(vocab32,hidden32,
  satu layer),AutoTokenizer/AutoModeldownload dimock. Lasttokenbackbone+
  lmhead menghasilkanprobabilitasA/Bfinite;maxpromptoversizeddilewati.
- Cellteacherexecute dijalankan denganfixtureteacher,yangmembentukcache5fold.
- RealEngine+randomRoBERTa4layer768,20jawabansintetis,5fold,2epoch;
  EMA/optimizer/checkpointA-B/cachereuse/teacheridentity/exportExcelZIP diuji.
- Cellrekapakhir dijalankan hinggaZIPtersedia,tabelpembandingE41/E44ada,
  20aggregateauditteacherrows,5runtimeteacherrows,10losspairrows.

## Yang belum diuji

Belum menjalankan bobot Qwen1.5B/RoBERTa/BGE pretrained padaGPU T4/L4,
belum mengukur kualitaspreferensiLLM/retentionrate data asli,waktuGPU atau
hasilmetrikE45. CPUfixturebukanbuktikenaikanRMSE/QWK. Tidakmenjaminsemua
kondisiColab/dowloadOOMbebaserror. Jika teacher tidakmenghasilkanpasangan
lolos,notebookberhentijelasdenganaudit;ketidakcukupansinyalbukanhasilpositif.
Tidakadasumberklaimbahwaangka/modelbaruadalahoptimumBayesian/paper.
