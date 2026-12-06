# AES dual rubrik — S1, S2, S3

[Buka Colab](https://colab.research.google.com/github/MalikHariyanto/Automated_Essay_Scoring/blob/codex/aes-learning/skripsi_final/notebook/AES_Dual_Rubrik_S1S2S3.ipynb) · [Download](https://github.com/MalikHariyanto/Automated_Essay_Scoring/raw/refs/heads/codex/aes-learning/skripsi_final/notebook/AES_Dual_Rubrik_S1S2S3.ipynb)

Semua skenario **dilatih baru**, bukan mengambil hasil historis. Jalankan notebook berurutan di runtime GPU baru. Setiap skenario memiliki satu section yang langsung menjalankan CV → refit → TEST → laporan. Total15fitCV+3refit, lalu3evaluasiTEST, sehingga waktunya lebih lama daripada S3saja.

Notebook sekarang berisi **14 cell kode berdasarkan proses**: setup/import/konfigurasi;
data/validasi; split; tokenisasi/window; BGE/rubrik; arsitektur; loss/optimizer/EMA/training;
fungsi laporan; konfigurasi skenario; run S1; run S2; run S3; perbandingan/download; prediksi baru.
Semua fungsi yang satu proses berada dalam satu cell, bukan dipisah satu fungsi/import satu cell.
Fungsi pendukung tetap terlihat penuh. Heading menjelaskan apakah cell mendefinisikan mekanisme
atau benar-benar menjalankan proses. Pengelompokan diatur `scripts/process_notebook_layout.py`.
Arsitektur, hyperparameter, split, loss, metrik dan urutan pemanggilan training tidak diubah.

| Skenario | Model | Alur |
|---|---|---|
| S1 | RoBERTa Indonesia fine-tuned | CLS768/meanwindow → LayerNorm → MLP256 →5skor |
| S2 | BGE-M3 frozen | fitur1024 → LayerNorm → MLP256 →5skor |
| S3 | RoBERTa+BGE-M3 | jalurRoBERTa768 dan jalurBGE1024→256 → **concat1024** →headtrait/subtotal |

S1/S2 mempertahankan baselineE47/transferTrial60 (encoderLR1.640743321580258e−5,headLR3.345252006826264e−5,dropout.3,wd.03,warmup.1,subtotalλ.25). S2 tidak melatih encoder. LossS1/S2 tidak memakai pembobotan khususOrganisasi; logbobotnya1. S3 memakai E48 (encoder5e−6/head1e−4/rubrik3e−5/dropout.2/wd.01/warmup.1/Org1.2/subtotalλ.5) dengan perlakuan dualrubrikconcat. TidakHPOulang; ini perbandingan konfigurasi sistem, bukan isolasi efekfusion saja.

## Dua jalur rubrik pada S3

Rubrik guru yang sama di-encodeBGE1024(frozen) dan RoBERTa768(trainable). **Keduanya tetap terpisah sampai concat1792**, kemudian Linear1792→64 menjadi queryattention bagi tiaptrait. Tidak lagi menjumlahkanquery seperti varian dualrubrik sebelumnya. Tambahan196.608parameter terhadapE48final, masukLRrubrik. BlokBGE/bias lama disalin; blokRoBERTa mula-mula0. Isi rubrik dan skorguru tidak diubah. Tokenrubrikdisimpansekali; embeddingRoBERTadihitungulangsetiapforward sehingga gradien dapatmengalir.

Dualrubrik diterapkan diS3. S1/S2 tetap baselineaslinya, tidak ditambah jalur rubrik baru yang akan mengubah arti baseline. S3 juga tetap menggunakan concat untuk fitur esai; vektorBGE tidak dimasukkan ke encoderRoBERTa atau sebaliknya. Klaim hasil/gain perlu menunggu trainingpretrainedGPU.

## Input dan output

- Dua inputGitHubotomatis dari folder `skripsi_final/input`: datasetasli2690jawaban termasuk2nol danrubrikasli. File tidakdihapus/diubah; kodevalidasilabelmemisahkan2pending,2688dianalisis. Split siswa/duplikat2148development/540TEST sama ketigaskenario.
- Masing-masing5CV→ceilmedianbestepoch→refit→TEST. SchedulerrefitdurasiaktualE48, bukanhorizon25E61. TRAINonline dan TRAINmodelEMAfinal dipisah; TEST hanya sekali permodel dan tersimpanberhash.
- Empatmetrik:RMSEskalarubrik0–1(spans3/1/1/1),Pearson,QWK,GwetAC2asli. NA jika tidakterdefinisi. Tidakrecall/precision/MAE. Subtotal/total siswa hanya tambahan, bukanmacro4.
- Tiapmodel mempunyai Excel04/05, grafik, konfigurasi, prediksi, bobot dan folderterpisah. `Perbandingan_S1_S2_S3.xlsx`merangkum hasilbaruOOF/TEST/TRAINketiganya. Laporanperbandinganmenolak modelbelumlengkap.
- ZIP `S1_Report_...`, `S2_Report_...`, `S3_Report_...`mandiri≤30MB. Bobotoptionalterpisah `S1_Weights_...`dansebagainya; simpan/rekonstruksi tiapmodel dalamfoldertersendiri. Satu laporanauto-download; sisanya lewatdropdown,tombolsatu-file ataupanelFiles. Janganmenganggapsemuafile otomatis terunduh.
- Runtimefolder `/content/AES_Dual_Rubrik_S1S2S3`; hasilprivat tidakdiunggahGitHub. KodefinalE48 danvardualS3lama tetaputuh.

Notebookberisihelperbersamayangditampilkanpenuh, lalu pemanggilanCV/refit/TEST/report nyata di sectionS1,S2,S3. UjiCPUdenganencodersintetis mencakup seluruhcell dan18fitfixture; bukanhasilpenelitianGPU. Holdoutpenelitian sudahdipakaihistoris; tidakmengklaimujikonfirmatoriindependen.
