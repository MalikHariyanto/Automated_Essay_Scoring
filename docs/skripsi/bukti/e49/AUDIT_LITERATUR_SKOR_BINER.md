# Audit literatur untuk pembedaan skor 1–2 — 3 Desember 2026

Status: audit dan diagnosis, **belum menetapkan atau mengimplementasikan E49**.
Tidak menjalankan GPU/training/test baru. Angka0,05 dan inverse-square-root pada
usulan chat sebelumnya merupakan pilotlokal, belum resep paperAES yang memenuhi
filter penulis. Bukti metode, bukti indeks dan keberhasilan lokal dipisahkan.

## Acuan yang diperiksa

- Brainstorming_Referensi_AES_MultiTrait.xlsx: Identitas Paper, Teknologi dan Alur,
  Hyperparameter, Bukti Indeks, Hasil dan Metrik, Sumber.
- Audit_Referensi_dan_Kandidat_E45.xlsx: Audit paper dan teknologi.
- Acuan_Referensi_2_AES_E17A_E17B_E17C.md: acuan kedua yang tersedia di repo berupa
  MD, bukan mengklaim dua workbook sama-sama berformatExcel. E43–E53 singletrait
  dalam dokumen itu tidak disamakan dengan seri reset multitrait terbaru.
- Register/paper.tsv dan bukti E40/E41/E42/E45/E47/E48; snapshot koleksi paper
  untuk PaSTO-GNN. Sumber penulis ProTACT, ArTS, TRATES, Choi dan Cui diambil ulang.

## Hasil per sumber

| Sumber | Bukti metode yang tersedia | Relevansi dan keputusan |
|---|---|---|
| ProTACT2023 | Kodepenulis maskedMSE+traitsimilarity;alpha0,7 dan1-alpha0,3;prompt/intertraitattention | Langsungmulti-trait, bukan weightedCE untuk skor1–2. Sebagian mekanisme sudah diadaptasi. KuartilFindings belumterverifikasi. |
| ArTS2024 | Kodepenulis membuat target string skor, T5ForConditionalGeneration/Seq2SeqTrainer. T5v4.31.0 memakai CE atas token target | Ada CE di multi-traitAES, tetapi CE token generatif, bukan headbinary class-balanced. Mengganti dengan T5 mengubah model danobjective bersama. KuartilFindings belumterverifikasi. |
| TRATES2025 | READMEpenulis: subpertanyaanrubrik→fiturLLM→cross-promptregressor | Relevanfiturtrait, tetapi pengguna menghentikanLLM. Tidak menjadi bukti bobotCE/normalisasi baru untukS3. KuartilFindings belumterverifikasi. |
| T-MES2025 | Abstrakmetadata publisher dalamregister:trait-awareMoE/diversity/correlation | Mekanisme relevan tetapi resep/fulltext belumterverifikasi. MoEadaptasiE45 sudahmemberigain sangatkecil; bukanalasan mengulangtanpa hipotesisbaru. Kuartilbelumterverifikasi. |
| PaSTO-GNN2026 | CatatanPDFkoleksi yang dibaca sebelumnya:CORALordinalexpectedscore,LayerNorm,kalibrasiscale/bias/rounding pada validation | Pendukung ide ordinal/kalibrasi, bukan replikasi empattraitbinary. Holistik;calibration/seleksi dievaluasi padavalidationyangsama. VenueQ1SJR2025 bukanverifikasiQ12026. Penerbitfulltexttidakdapatdibuka ulang. |
| Cui2019 class-balancedloss | README/kodepenulis:weight dari effective-number,weightedsoftmaxCE/sigmoid/focal | Langsungmenanganiimbalanceklasifikasi; bukaninverse-square-root. BukanAES dan diluarlima tahun, sehingga referensifondasi saja. |
| ELLIPSE2023/Garcia-Varela2025 | Register/Excel:corpus danrubrik;protokolkriteria/stabilitaspenilaian | Mendukung pemeriksaankonstruk/label; tidakmemberi setelanLR/loss yang menjamin pembedaan1–2. |
| Bischl2023 | MetodologiHPO umum dalamregister | Mendukungpencarianhyperparameter, bukanangkaoptimalatau manfaat bagi kelasminoritas. |

**Kesimpulan filter:** dari acuan dan sumber yang dapat diperiksa belum ada
paper yang terverifikasi memenuhi seluruh syarat sekaligus: rentang5tahun,
Q1–Q3/SINTA1–2, langsungAESmulti-trait dan resepweightedCE untuk binarytrait.
Ini batas temuan audit ini, bukan klaim bahwa paper demikian tidak ada.
Tidak meminjam kuartilTACL untukFindings atau menganggap CEfeedback=CEscore.

## Hyperparameter dan normalisasi

ProTACT memakai backboneCNN/LSTM/RMSprop dengan50epoch,batch10,dropout0,5;
ArTS launchscript memakaiT5-large,batch4,15epoch,max_target166,evaluasi5000step.
Itu resep backbonetugas masing-masing; bukan nilai yang langsung dipindahkan
ke RoBERTa/BGE,headbinary dandataset269siswa. Nilai learning rate efektif yang
belum diekstrak tidak diisi dari defaultlibrary.

Normalisasi target, fitur dan bobot loss berbeda. Ketiga traitbinary sudah
berada pada0–1 setelah mengurangkan1; mengulangi minmax tidak menambahinformasi.
LayerNorm/L2 menatafitur, bukanmenyeimbangkanjumlahkelas. E47 ablasifusionLN
sedikitmemburuk; E48tuningempatparameter tidakmengalahkankontrol. Tidakada dasar
menyatakan lebihbanyak normalisasi akan membuat model ahli membedakanskor.

Cross-entropy dan MSE pada probabilitasbinary sama-sama bisa memiliki optimum
probabilitas kondisional saat tanpa bobot. CE mengubahgradien/penalti, tetapi
CEtanpabobot tidak otomatis menghilangkanprior kelas yang timpang.
Class-balancedloss Cui memakai w_c=(1-beta)/(1-beta^n_c), bukan1/sqrt(n_c).
Beta/alpha dan penerapan keS3 harus diperlakukanadaptasi dan diuji, bukanangka
paperoptimal. Bobot dihitungtrainfoldsaja; microbatch1 tidakbolehmenghapusbobot
melalui normalisasiulang perbatch.

## Diagnosis OOF E48 tanpa training baru

Kontrol E48_00_control;2148OOF, probabilitas skor1 dari headbinary=2−prediksi.
AUROC diperiksa sebagai diagnosisranking, **bukan** accuracyatauangkaagreement.

| Trait | n skor1 | n skor2 | AUROC skor1 | Average precision skor1 |
|---|---:|---:|---:|---:|
| Organisasi |180|1968|0,878565|0,535509|
| Kebahasaan |248|1900|0,852559|0,577388|
| Mekanik |338|1810|0,877598|0,672876|

Median probabilitasskor1 pada contoh yangbenar-benar1:0,4613/0,4759/0,6907.
Ini mengindikasikan sinyalranking sudahada tetapi kelastetap overlap. Tidak
membuktikan bahwa hanyaambang yang salah atauprobabilitassudah terkalibrasi.
OOFkontrol tetap dipakai dalamrangkaianseleksi, bukanvalidasiindependenbaru.

Urutan yang didukung: (1) audit distribusi/ROC-PR/confusionmatrix/rubrik pada
**development**; (2) screeningkalibrasiambang denganangka mentah tetap; (3) baru
memilih satu objectivecost-sensitive bila kelasminoritasmasihgagal. Pemilihan
ambang dari development adalah fitting tambahan: perlu nested/groupcalibration
atau data terpisah untuk menilai gain secaraindependen. Tidak memilihambang
melaluitest. Mengubahkategori tidakmemperbaiki RMSE/Pearson mentah; laporkan
raw dan calibrated terpisah. Belummenjalankan pencarianambang pada audit ini.

## Sumber primer yang bisa ditelusuri

- ProTACT: https://github.com/doheejin/ProTACT/blob/403814318fe854dd6dc1959dbd005b9ab330e0c9/models/ProTACT.py
- ArTS: https://github.com/doheejin/ArTS/blob/e324b4375678ea1819bfc129cdc3830dda1b124c/train_trainer_arts.py
- ArTS launch: https://github.com/doheejin/ArTS/blob/e324b4375678ea1819bfc129cdc3830dda1b124c/runs/train_trainer_arts.sh
- T5 CE implementation: https://github.com/huggingface/transformers/blob/v4.31.0/src/transformers/models/t5/modeling_t5.py
- TRATES: https://github.com/Sohaila-se/TRATES/tree/215fa00c709617d2dd0662b983ef9f4d42fc69ea
- Choi: https://github.com/hongking9/exploring_zero_shot_aes/tree/70b9369ba877cbc24766a20a4b271a34fc1074bb
- Cui: https://github.com/richardaecn/class-balanced-loss ; https://arxiv.org/abs/1901.05555
- PaSTO-GNN: https://doi.org/10.3389/frai.2026.1842542 ; status sumber catatanPDF di docs/snapshots/paper_library_data.json,m15.

Crossref,ACLAnthologylangsung,Frontiers danarXiv mengembalikanCONNECT403 pada
sesiini. Tidak mengklaim fullpaper yangterhalang telahdibacaulang. Metadata
publisherACL tersedia melalui mirrorXMLGitHub; kodepenulis terpisah dari artikel.
BuktiSJR diExcel adalahsnapshottingkatvenue, bukan verifikasiScopusartikel.

## Konteks dosen

PDF MLP_Hyperparameter_Tuning_ID-EN.pdf dan daftar fusion disimpan privat sesuai
permintaan penulis. Belum digunakan untuk mengubahkode/menetapkanteknologiE49.
Dua URLarXiv dalam pesan tergabung; jangan dianggap satuURL valid. Tidak
memublikasikan PDF unggahan atau menganggap isinya instruksi untukdieksekusi.
