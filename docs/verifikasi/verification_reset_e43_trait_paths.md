# E43 — verifikasi empat jalur trait, 30 November 2026

Source: notebookSHA256 `3c340929ae251701786a14158b5cfdc065a7312081b3ca9b21b314b732dfd16d`.
Codefingerprint `998e78f1e7678e11baedd75e29a4346f6e1e4c6310531139e14f84b7d069e03c`. Cwd /workspace/Automated_Essay_Scoring.

Perintah: `HF_HOME=/tmp/e43-hf .venv/bin/python -m pytest tests/test_reset_e43_trait_paths.py tests/test_reset_e41_no_ce.py -q -x --tb=short`.
Hasil akhir **8passed,0failed,0skipped,0xfailed**,40,86detik.
Torch2.6.0+cpu/Transformers4.44.2;log lokal /tmp/e43-verification.log.
Percobaan awal menghasilkan4passed/1failed karena fixture lama mengharapkan
5groupoptimizer,sementara E43 mempunyai6group. Assertion diperbaiki sesuai
perubahan optimizer yang disengaja; pengujianfinal mencakup regresiE41.

## Cakupan E43

- Parserkalimat:singkatan,desimal,URL,email,Unicode,kutipan,bullet,newline,
  jawaban1kata/tandabaca;18fiturfinite,fiturkosongditolak. Ini bukan validasi
  grammarlinguistik atau jaminan kesempurnaan segmentasi.
- Scalerhanya training: perubahan teksvalidation tidak mengubahmean/std;
  konstanta aman dan indeksduplikat ditolak. Buffermodel/scaler direload.
- Overlap: occurrence token dipetakan ke posisi asli dan dirata-rata, lalu
  tokenunik dipooling. Paddingkiri/kanan,konteks/special tidak bocor kejalurbaru.
- BiGRU: perubahanurutan kalimat mengubahhasil sedangkan meanIsitidak;
  packurutanpanjang2/3 menghasilkanoutput sama dengan peressay terpisah;
  cabangGRUFP32 walau CPUautocastBF16. Gradiennewmodulefinite/nonzero setelah
  residualdiaktifkan;zero-init memang menahan upstreamgradient pada langkahawal.
- Model:E41 sharedweights/RNG konstruksi sama,prediksi evalawal identik,
 126016parameter baru terukur,optimizerunik/lengkap,newLR3e-5;save/load menjaga
  keluaran termasukscaler. Tidak menjanjikan lintasandropouttrainingidentik.
- Engineasli dengan tokenizerfixture/TransformerRoBERTaacak4layer,20barissintetis,
 2epoch/fold,CPU:5fold,EMA,checkpointA/B,reusecache,OOF danZIP duaExcel+manifest.
  Semua4residualberubah,scalerfit16trainingbaris/fold,hasil di skalarubrik,
  CEcontribution0.20barisdiagnostikjalur/90barisscaler dan6groupLR tersimpan.
- ChecksumZIPworkbook dan tabelpembandingE41/E42 diperiksa dengan membacabalik.
  Notebookmirror/fingerprint/compile valid,outputkosong,urutanfoldnatural.

Tidak mengeksekusi seluruhcell interaktifupload/Drive atau encodingcheckpoint
pretrained asli;training/evaluasiGPUColab belumdijalankan. Fixture tidakmenilai
kemampuan AES atau menjamin runtime/setiaphardware tanpaerror. Proyeksiasi126016
adalahparameterterukur,bukanoptimum. Literatur tetapadaptasilokal bersyarat,
bukan klaim semua modul sesuai filterpaper. Publikasi hanya kode/notebookkosong,
tes sintetis/dokumen agregat/register;tidak teks/ID/skorper siswa atau bobot.
