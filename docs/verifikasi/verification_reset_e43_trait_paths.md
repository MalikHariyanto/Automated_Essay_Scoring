# E43 — fix offset tokenizer Python, 30 November 2026

NotebookSHA256 `de81b49030efc5f8bb77d90d3dacf468b289bc686e5cdd253c54acb1009b1950`.
Codefingerprint `56e5ab656f01571e754aebc9cae765576010c3f89e9fdbd8d2f1aec3f72cd54b`.
Cwd /workspace/Automated_Essay_Scoring.

## Penyebab dan perubahan

Runpengguna CV1 gagal karena tokenizer() defaultfastFalse sedangkan kode
sentence membutuhkanreturn_offsets_mapping. Fixture awal mendukungoffset,
sehingga8test awal tidak menangkap kasusPython asli. Ini bugimplementasi.

Inputencoder tetap tokenizerSLOW/checkpoint/revision/ID lama. Companionoffset
Rust dibuatlokal dengan convert_slow_tokenizer dan addedtokens yang sama;
setiap pembacaan memeriksa ID sama persis dengan slow.encode. Tidak memakai
fasttokenizer untuk mengganti inputencoder atau menebak lokasi kata.
Preflight1070development diColab ditempatkan sebelum tokenpreview/BGE/CV.
Audit disimpan JSON dan sheet Audit TokenizerOffset per fold. Model/loss/LR/
seed/split/hyperparameter tidak berubah. Cache run memakai fingerprintbaru.

## Verifikasi akhir

Perintah `HF_HOME=/tmp/e43-hf .venv/bin/python -m pytest tests/test_reset_e43_trait_paths.py tests/test_reset_e41_no_ce.py -q -x --tb=short`.
Hasil **10passed,0failed,0skipped,0xfailed**,66,44detik.2FutureWarnings dari
Transformersfixture tentang clean_up_tokenization_spaces, bukan exception.
Torch2.6.0+cpu/Transformers4.44.2. Loglokal /tmp/e43-offset-fix.log.

- Reproduksi NotImplementedError pada RobertaTokenizerPython asli dengan
  ByteLevelBPEvocab lokal. Konversi menjagaparityID pada Unicode,spasi awal/akhir,
  newline,tokenkhusus dan teks panjang. Cachebackend dipakai ulang;
  mismatchbackend ditolak alih-alih mengubah inputencoder.
- Preflight memeriksa kumpulan development dan ordering source sebelumBGE/CV.
- Dua fixtureEngine5fold:tokenizerteknis dan PythonRoberta asli,menggunakan
  Transformeracak4layer,20baris,2epoch/fold,CPU. Kedua jalur menuntaskantraining,
  EMA,checkpointA/B,reusecache,OOF dan ZIP duaExcel+manifest. BPEfixture memakai
  contextbudget48/max96 agar prefixreferensi tersedia;settingpublik192/512tetap.
- ExportAudit5fold Python dibacaulang:RobertaTokenizer,converted_slow_local,
  parityTrue. Scalertrainingonly,126016parameter,6groupLR dan diagnostik4jalur
  tetap diverifikasi. TesE41 memastikan helperfixture tidak merusak kontrol.
- Pemeriksaan parser18fitur,kalimat/Unicode,singkatan/URL,poolingoverlap,
  paddingkiri/kanan,urutanGRU,packbatch,jalurGRUFP32,gradien,optimizer,
  evalawal E41,setscaler/save-load,mirror/fingerprint/compile tetaplulus.

## Batas

TokenizercheckpointIndonesia asli tidak diunduh di sini karena HuggingFace
terblokir policy. Uji memakai kelasRobertaTokenizer sungguhan dan vocab lokal,
bukan klaim tokenizercheckpoint atau pretrainedGPU telah diuji. Preflight pada
runtimepengguna memvalidasi IDjawaban sebenarnya sebelumtraining. Tidak
mengeksekusi seluruhcell upload/DriveColab,tidak menjamin semuaenvironment atau
hasilAES. Literaturadaptasilokal tetapberlaku. Tidak mempublikasikan dataset,
ID/teks/skorper siswa,checkpoint atau output penelitian privat.


## Guard CUDA aktual: T4/L4

Fingerprint versi guardbaru `467a1218382dca622f52c3cddbbe7d0b73cdff14b0a03f88e28641de125a42c0`,notebookSHA256 `b2fe68995d2d0399cf383e79be70159cb61376920195cc32ee16b16e58182c11`.
Pengaman sebelumprepare kini menerima CUDA dan mencatat perangkat aktual,
menolak CPU;L4 tidak ditulis sebagai kontrolT4. Model/fit/offset tidak diubah.
Perintah `HF_HOME=/tmp/e43-hf .venv/bin/python -m pytest tests/test_reset_e43_trait_paths.py -q -k 'cuda_guard or standalone_identity' --tb=short` memeriksa guard
dengan mocked CUDA T4/L4/absentGPU serta fingerprint/syntax/mirror/protokol.
2passed,6deselected; bukan eksekusi GPUfisik.10test offset di atas dilakukan
pada revisi sebelum perubahan guard;tidak menjumlahkan sebagai12test penuh
versi baru. Log /tmp/e43-gpu-guard.log.


## Hasil penelitian pengguna diterima 30 November 2026

ZIP E43 pengguna telah diterima terpisah dari tesCPU di atas. Metadatahashkode
467a1218382dca622f52c3cddbbe7d0b73cdff14b0a03f88e28641de125a42c0 cocokversi
CUDAfix030b7f2,actualTeslaT4/BF16,52epoch/0skip,1070OOF A/B unik. Checksum
keduaExcel dan dataset/split sama;ID/fold/kelompok/no_soal/label cocokE41.
RMSE/Pearson/QWK dihitung ulang sesuai export;tokenizerparityTrue,90scalerrow,
20residualnormnonzero. Ini bukti hasilrun pengguna, bukan klaim agen menjalankan
GPU sendiri. MeanB RMSE0,418381/QWK0,515863;belumtest. Hasil dan batas
ketidakpastian ada di checkpointE43 serta register terbaru.
