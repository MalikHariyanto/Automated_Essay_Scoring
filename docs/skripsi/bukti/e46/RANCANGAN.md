# E46 · Kontrol paralel E45 · 30 November 2026

## Status aktual, 1 Desember 2026

E46 selesai lima fold/1070 OOF, tanpa teacher/pairwise/refit/test.
StatusKontrol dan loss menunjukkan teacher False serta kontribusi pairwise0.
Metadata runtime mencatat Tesla T4/AMP BF16, sama dengan E45 MoE baru.
Mean fold A RMSE0,415098/macroQWK0,510545; B0,416931/0,516637.
Joint accuracy B558/1070; Isi1 tetap0/17. E45 MoE hanya lebih baik nominal
sangat kecil pada mean RMSE/QWK dan manfaatnya bercampur antartrait.
E41 tetap acuan keseluruhan. Arsip agregat [E46.json](../../../../eksperimen/03_tiga_input_multi_trait/output/checkpoints/E46.json).

Uraian berikut mencatat rancangan kontrol sebelum teacher dihentikan.
Perbandingan aktif kini dengan E45 supervised MoE, bukan E45 Qwen.

Pengguna memiliki dua GPU dan melaporkan E45 memakai A100. GPU lama tidak
semuanya diingat. Jangan melengkapi GPU yang tidak diketahui dengan tebakan.
E46 menerima CUDA A100/L4/T4; bila tersedia gunakan A100 juga. GPU/dtype/library
aktual tercatat otomatis. TipeGPU sama pun belum memastikan kernel/runtime sama;
bila berbeda jangan mengatribusikan semua selisih ke pairwiseLLM.

E46 menggunakan student dan update MSE E41 identik; ini sama dengan studentE45
tanpa teacher/pairwise. Tidak memuatQwen,tidakbutuhcacheteacher,tidakmenjalankan
forward/backwardaux. Pairwiseweight0 tercatat eksplisit dan tidak boleh diaktifkan
lewatparameter E46. Tidakada RNGtambahan untukpair. Split/seed44+fold,LR/EMA/
checkpointA/B/25epoch/patience5/micro1effective8 semuanya tetap. Model mulai
pretrained baru; tidakmenyalinprediksi/bobottrainingE41/E45. Nocosine/refit/test/HPO.

Kode diturunkan dariE41 agar jalurkontrol betul-betul tidakmemiliki dependensiLLM.
Arsitektur/optimizer/Engine/metrik/split/rubrik sama studentE45. Fit E46 hanya
menambahkan guardlambda0 dan logdiagnostik0,tidakmengubah update training E41.
Ini kontrol prosedural lokal,bukan teknologi baru yang diklaim dari paper.
HPO2023 rujukanprosedural umum,Choi2026 acuanideperlakuanE45; keduanya tidak
merekomendasikanangka baruE46. BelumhasilGPU atau buktiS3menang.

ZIP Hasil_AES_Reset_E46_Validasi_04_05.zip berisiExcel04/05+manifest;
StatusKontrol5rows,LossPairwiseper-epoch0,RuntimeAMP,konfigurasidanpembanding
E41/E44. E45belumadaagregathasil sehingga tidakmengarangtabelhasilE45.
Sesudah keduarunselesai,bandingkanA-A/B-B dengan dataset/splitsetara,semuatrait
/foldtermasuk2/4/5,recallkelasrendah,baseline,jointaccuracy,teachercoverageE45.
GPUberbedadinyatakan sebagaibatasperbandingan. KodeE45tidakdiubah.
