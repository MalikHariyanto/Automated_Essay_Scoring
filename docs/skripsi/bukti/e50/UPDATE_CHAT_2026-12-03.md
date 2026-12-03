# Pembaruan penelitian dan keputusan chat — 3 Desember 2026

**Pembaruan sesudah rekap ini:** ZIP final E50 telah diterima dan seluruh metrik utamanya diaudit. Tabelchat0,531715/7191benar adalah kontrolE50; rasio1,5 terpilihOOF0,541953 dantest0,418662/1823dari2160benar. Lihat [analisis hasil](ANALISIS_HASIL.md). Isi di bawah menyimpan status diskusi sebelum ZIP final, bukan status terbaru.

Dokumen ini menyatukan perkembangan diskusi setelah E49 sampai keluaran OOF E50 yang ditempel penulis. Angka dari ZIP terverifikasi, tabel chat, dan rencana dibedakan. Tidak ada perubahan kode training atau skor guru pada pembaruan dokumentasi ini.

## Status terbaru

- Dataset acuan tetap workbook penuh empat sekolah:2690jawaban/269siswa. Preprocessing mengecualikan dua jawaban berskor0 sesuai izin penulis, menghasilkan2688jawaban; development2148/test540 dengan kelompok siswa/duplikat terpisah. Salinan ringkas untuk penyajian tidak mengganti checksum/skema training.
- S1/S2 tetap pembanding historis. E50 hanya melatih S3, dengan tiga konfigurasi loss, bukan tiga skenario S1/S2/S3.
- E49 selesai dan diaudit dari ZIP. MacroQWKtest0,434555→0,421495 dan accuracy84,44%→82,87%; tambahan12skor1 benar disertai46tambahan kesalahan skor2. Tidak menjadi pengganti menyeluruh E48.
- E50 sudah menghasilkan log GPU dan tabel OOF2148jawaban yang ditempel penulis. Identitas kandidat pada tabel terakhir tidak tercantum; jangan menebaknya sebagai kontrol atau pemenang. Belum menerima ZIP hasil E50 lengkap atau bukti test/refit E50 akhir.
- Preplan fusion sudah tersedia, belum implementasi eksperimen sesudah E50. E50 yang sedang berjalan tidak diubah.

## Evaluasi utama: empat dimensi pada setiap jawaban

Rumus QWK tidak salah atau diganti. Koreksi diskusi adalah unit evaluasi dan interpretasi: gunakan pasangan skor guru/prediksi model per dimensi pada setiap jawaban untuk klaim utama multi-trait. QWK total siswa tidak menggantikan empat QWK tersebut.

RMSE/MAE/Pearson memakai prediksi kontinu. QWK/AC2/accuracy kategori memakai kategori rubrik terdekat: Isi1–4, traitlain1–2; tie ke bawah, misalnya1,5→1. Subtotal perjawaban4–10 dan total10jawaban siswa40–100 adalah evaluasi tambahan. Total merupakan penjumlahan prediksi, bukan skor holistik guru yang dinilai terpisah.

Pada E47 S3 terpilih (lambda subtotal0,50), QWK TEST Isi0,526462/Organisasi0,278452/Kebahasaan0,325204/Mekanik0,486372; macro4≈0,4041. QWK total100 dari penjumlahan trait0,782646 adalah ukuran lain. Angka0,846147 adalah total100 OOF, bukan test.

Gambar kontrol E47 yang dibahas adalah S3_kontrol_E41_total OOF2148: QWK Isi0,476591/Org0,493265/Lang0,503624/Mech0,614797; subtotaljumlahtrait0,662365; total100213siswa lengkap0,837079. Jangan campur dengan kandidat terpilih atau stageTEST.

Hitung ulang kontrol OOF Organisasi: confusion guru1→pred1=84, guru1→pred2=96, guru2→pred1=53, guru2→pred2=1915. D_observed=149/2148=0,06936685; D_expected=(180×2011+1968×137)/2148²=0,13688971; QWK=1−D_observed/D_expected=0,49326468.

Untuk total100 kontrol OOF, jumlah selisih kuadrat kategori total adalah5637 dari213siswa: D_observed=5637/213=26,46478873; D_expected=162,43961736; QWK0,83707922. Angka5637 bukan jumlah prediksi salah. Kesalahan pertrait/antarjawaban bisa saling mengimbangi setelah dijumlahkan. Hanya30/213total tepat setelah pembulatan meskipun QWK0,837079; QWK bukan persentase tepat.

Recall mengukur kategori guru tertentu yang berhasil ditemukan; support menyatakan jumlah kategorinya. Balancedaccuracy merata-ratakan recall kelas yang hadir, sedangkan majoritybaseline adalah selalu menebak kategori terbanyak. Tingginya accuracy/AC2 tidak otomatis menjamin recall1 atau QWK tinggi. Target80% penulis adalah rata-rata akurasi4trait, bukan4trait benar serentak. TargetRMSE0,1/QWK-Pearson-AC2 0,9 adalah aspirasi, bukan standar universal paper.

## E50: rancangan yang benar-benar diimplementasikan

| Kandidat | Rasio penalti kelas1:2 Organisasi/Kebahasaan/Mekanik |
|---|---|
| E50_00_control | 1,2 / 1 / 1 |
| E50_01_ratio_150 | 1,5 / 1,5 / 1,5 |
| E50_02_ratio_200 | 2 / 2 / 2 |

Bobot dihitung dari TRAINfold dan dinormalisasi meantraining1, tidak per microbatch. Isi tanpa bobot kelas baru. WeightedMSE4trait dan MSEsubtotalλ0,50 tetap objective optimizer. Arsitektur/EMA/LR/WD/warmup/batch mengikuti kontrol E48.

QWK4 adalah rerata empat koefisien validasi dan menjadi kriteria utama checkpoint/earlystop. Tie memakai pooled normalizedRMSE4. Ini berbeda dari loss dan dari objective E48 limaoutput. Maka kontrol E50 juga dilatih ulang:15fitCVbaru+1refitwinner/test. Maksimum25epoch, patience5. Tidak ada Bayesiansearch baru. FoldE50 lengkap dapat direuse; cache E48/E49 bukan fit E50.

Metrik yang sekadar ditampilkan tidak mengubah gradien. Metrik pemilih checkpoint dapat mengubah epoch terpilih. Menambahkan metrik sebagai loss adalah perubahan training terpisah; QWK/AC2 setelah pembulatan tidak langsung dapat didiferensiasi. MAE belum ditambahkan ke loss; jika diuji, pisahkan eksperimennya.

## Tabel OOF E50 yang ditempel penulis

Sumber: tabel chat, bukan ZIP lengkap yang telah diaudit. n2148=developmentOOF, bukan test540. Kandidat tidak dinyatakan dalam potongan tabel.

| Trait | RMSE mentah | MAE mentah | Pearson | QWK | AC2 | Kategori benar |
|---|---:|---:|---:|---:|---:|---:|
| Isi |0,566315|0,483738|0,571570|0,492845|0,893680|1290|
| Organisasi |0,236189|0,097320|0,540055|0,498939|0,919502|1999|
| Kebahasaan |0,267313|0,117114|0,561618|0,524850|0,892759|1960|
| Mekanik |0,282110|0,129174|0,641602|0,610225|0,872865|1942|

Ringkasan chat: macroQWK4=0,531715; normalizedRMSE4=0,246202; correct7191/8592=0,836941; empatbenarserentak1120/2148; macrobalancedaccuracy0,6615. Ini belum bukti semua kandidat selesai, belum pemenang, dan belum hasiltest. Label kandidat dan checksum perlu ZIP aktual sebelum dijadikan checkpoint run terverifikasi.

## RMSE, normalisasi dan pembulatan

RMSE asli memiliki satuan poin. NRMSEpertrait=RMSE/(maksimum−minimum). Pembaginya rentang rubrik, bukan skor guru tiapjawaban dan bukan sekadar maksimumskor. Pembulatan kategori merupakan proses yang berbeda dan tidak mengubah RMSEmentah.

| Trait | Rentang pembagi | NRMSE dari tabel chat |
|---|---:|---:|
| Isi |4−1=3|0,188772|
| Organisasi |2−1=1|0,236189|
| Kebahasaan |2−1=1|0,267313|
| Mekanik |2−1=1|0,282110|

NRMSE4=sqrt(mean((errorIsi/3)²,errorOrg²,errorLang²,errorMech²)) pada seluruh jawaban. Karena jumlah pasangan pertrait sama, ini sama dengan sqrt(mean(NRMSEtrait²)), bukan rata-rata aritmetika biasa. Hasilnya≈0,246202. Isi palingbesar menurut RMSEpoin tetapi palingkecil menurut errorrelatif; bukan berarti unggul menurut seluruh metrik atau QWK. NRMSE0,208 tidak berarti error0,208poin atau accuracy79,2%.

## Interupsi Colab dan estimasi waktu

Log unggahan menunjukkan kontrol fold1 selesai bestepoch12/QWK0,506274; fold2 bestepoch5/0,525849; fold3 bestepoch4/0,506917. Fold4 terinterupsi setelahepoch1 dengan KeyboardInterrupt. Ini interupsi eksekusi, tidak menunjukkan error aritmetika model. Earlystopping sebelumnya normal.

E50 menyimpan prediksi/complete.json setelah fold selesai. Saat melanjutkan, mountDrive, gunakan notebook/pengaturan dan folderresume yang sama. Fold1–3 seharusnya direuse; fold4 diulang dari epoch1. Jangan lanjut seleksi sebelum tiga kandidat lengkap. Restart session dapat membersihkan memoriGPU. GPU/versipustaka berbeda dapat mengubah identitasrun dan membuat folderbaru; cocokkan Folderresume. Tidak ada resume per epoch dan tidak ada jaminan proses berlanjut dari detik terakhir.

Log interupsi merupakan status saat log dikirim; tabel OOF berikutnya menunjukkan perkembangan lebih lanjut. Jangan menganggap fold4 masih terhenti saat ini atau menganggap tabel itu hasilfinal.

Enamjam bukan janji.15fit×20menit=5jam;×30menit=7,5jam;×40menit=10jam, sebelum overheadfitur/refit/test/ekspor. Durasi tergantungGPU dan earlystop; perkirakan dari fold yang sudah selesai.

## Projection dan preplan fusion

Projection BGE1024→256 mengubah dimensi fitur, bukan jumlah token. Layer trainable mengadaptasi BGEfrozen pada scoring, mengendalikan kapasitas dan ukuran layer berikutnya; dapat juga membuang informasi. Concat saat ini RoBERTa768+BGE256=1024. Tanpa kompresi BGE, concat menjadi1792 dan layer penerima perlu disesuaikan. Identity1024 berbeda dari Linear1024→1024.

[Preplan lengkap](../PREPLAN_FUSION_AES.md) memetakan sum/mean/max, Hadamard, weighted/gated/GMU, bilinear/lowrank/TFN/LMF, FiLM/conditionalnormalization, cross/co/self/channelattention, latefusion/stacking, graph, MoE, contrastivealignment dan bottlenecktokens.

Prioritas awal: kontrolconcatasli dan alignedconcat, sum, weighted sum, gate, laluHadamard. d256 pilotlokal; samakan inputoperator dan keluaranhead, laporkanadapter/parameter. Attention satuquery-satukey softmax1 tidak memberi pemilihan; BGEtoken/window memerlukan cache dan kontrolinformasi setara. Duaencoderteks bukanvisionmultimodal. Early/intermediate/late adalah tahapfusion, bukan semuaoperatorbaru. Screening2fold tetap lalu5foldfinalis; belum implementasi E51+.

## Ringkasan literatur yang dikirim ulang

| Sumber / model | QWK | Error tersedia dan batas |
|---|---:|---|
| ProTACT2023, ASAP8traitcrossprompt |0,575|Baseline dikutip Tabel1 TRATES; RMSE/MAE belum tercatat terverifikasi|
| TRATESStarling2025, ASAP8trait |0,595|RMSE/MAE belum tercatat terverifikasi|
| TRATESStarling2025, ELLIPSE6trait |0,530|RMSE/MAE belum tercatat terverifikasi|
| Atkinson–Palma2025, hybridASAPholistik |0,830|RMSE/MAE belum tercatat terverifikasi|
| PaSTO-GNN2026, rawvalidation |0,8144|RMSE0,6190; CalQWK0,8329 pada validation yang dipakai tuning|
| RACES2026, LLaMA2+Mistralreward |0,827|RMSE/MAE belum tercatat terverifikasi; pipelineLLM bukan usulanpenilaipenelitian|
| Faseeh2024, LwXGBoosthybrid |0,941|RMSEterbit0,100 tetapiMSE0,071 tidakkonsisten denganakarMSE≈0,2665; janganjadikantargettanparekonsiliasi|
| Pradani–Suadaa2023, IndoBERT |—|RMSE0,2001/MAE0,1285 pada0–1|
| Chamidah2023, SBERT+MaLSTM |—|RMSE10,65 pada0–100; Pearson0,92 bukanQWK|

QWKtinggi danRMSE0,619 dapatbersamaan: QWK kesepakatankategori relatifterhadap distribusi, RMSE besarkesalahanpoin. QWKbukanpersentaseprediksibenar;1−QWK bukanRMSEatauerrorrate. Contoh sintetis guru[1,2,3,4,5,6],model[2,2,3,4,5,5] memberiRMSE0,57735 danQWK0,92593, bukan dataPaSTO.

Sumber tabel: Brainstorming_Referensi_AES_MultiTrait.xlsx dan docs/snapshots/paper_library_data.json yang telah ditelaah. Angka tidak digabung menjadi rerata lintasdataset. Perbedaan bahasa/rubrik/trait/crossprompt/kalibrasi membuat hasil tidak langsungsebanding. KuartilProTACT/TRATES belumterverifikasi. Filterpaperinti tetap5tahun/Q1–Q3atauSINTA1–2 danrelevansiTransformer/AES; sumberfondasilama tidakotomatislolos. TidakmenambahkanangkaRMSE/MAEyangbelumdiverifikasi.

## Langkah berikut dan batas publikasi

1. Selesaikan E50 pada folderrun yang sesuai; kirimZIP04/05 untuk mencocokkan kandidat,checksum,OOF,seleksi,refit/test.
2. Audit hasilpertrait dantradeoffkelasskor1/2 sebelum memilih eksperimenfusion.
3. Bekukan resep kontrol danrujukanmetode sebelumimplementasi Eberikutnya. Janganmemilihhybrid darihasiltest yangsudahdilihat.
4. Publikasi hanyaagregat,kode,dokumentasi; workbook/prediksi/identitasindividual danbobot tetapprivat. Dokumenini tidakmenjadikan tabelchat sebagaiarsiphasilGPUlengkap.
