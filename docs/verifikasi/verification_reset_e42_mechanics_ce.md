# E42: CE khusus Mekanik, 30 November 2026

Perintah dari /workspace/Automated_Essay_Scoring:
`HF_HOME=/tmp/e42-hf .venv/bin/python -m pytest tests/test_reset_e42_mechanics_ce.py -q -x --tb=short`.
Hasil **3passed,0failed,0skipped,0xfailed**,18,30detik.
Torch2.6.0+cpu/Transformers4.44.2. Log lokal /tmp/e42-verification.log.
SHA256 notebook `177dd7025f111eb2ce07cf5c2096342531bd06086fdc38d438590a72b620a84c`.
Fingerprint `535015a11e28f5015a2b0ba0044b0db0c24c1339accb79d8f586cd4c50df1928`.

1. Model,Engine,optimizer,split,metrik dan rubrik sama E41, fingerprint/compile
   valid, output kosong dan dua notebook mirror identik. NominalCE0,02,mask0001.
2. Gradien CE langsung nol pada tiga logits non-Mekanik, nonzero pada Mekanik;
   persis sama komponen Mekanik objective E40. Denominator tetap4 menghasilkan
   kontribusi0,005×CE_Mech/log2. Total objective MSE+CE memberi gradien finite
   nonzero ke semua logits. Efek tidak langsung sharedencoder tetap mungkin.
3. Fixture20baris/TransformerRoBERTa acak4layer/Engineasli/CPU2epoch tiapfold:
   lima fold training,EMA,checkpointA/B,reusecache,OOF dan ZIP duaExcel+manifest.
   LossDistribusi sesuai0,02×ce_selected dan totalMSE+CE, ce_selected=ce_mech/4;
   semua prediksi di rentang rubrik. Tabel E40/E41 diverifikasi dari Excel.

Tidak menguji seluruhcell upload/Drive Colab atau encoding pretrained asli.
Belum training/evaluasi penelitian GPU, hasil atau bukti perbaikan AES.
Koefisien lokal, filter sumber langsung distribusi belum terverifikasi;
tidak menambah klaim paper baru. Publikasi hanya kode,fixture,dokumen agregat.
