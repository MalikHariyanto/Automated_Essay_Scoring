# E45 · Pairwise teacher lokal + student E41

Diotorisasi pengguna30Nov2026: kode lengkap, strukturE41, resep acuan terbaik
terakhir, tanpa cosine, uji dahulu, publikasiGitHub teratur. Acuan yang disepakati
adalahE41. E40 lebih tinggi macroQWK; tidak mengklaim E41 terbaik pada setiapmetrik.

## Perbaikan teacher v2

Branch `codex/e45-teacher-repair` memakai prompt alasan singkat lalu keputusan
akhir PILIHAN:A/B. Probabilitas kondisional dibaca pada token keputusan aktual.
Preflight maksimal delapan kandidat diperiksa sebelum budget lainnya.
Batas generasi 128 token dan preflight dua per trait adalah setelan lokal,
dengan ambang 0,75 dan pemeriksaan dua urutan tetap. Teks alasan merupakan
keluaran teacher, bukan penjelasan kausal atau skor guru. Rincian perubahan,
cache, dan batas validasi ada di TEACHER_ZERO_AUDIT.md.

## Rancangan yang diimplementasikan

Student:model dan arsitekturE41identik,termasuk head distribusi4/2/2/2,
ScalarMix4layer/rubrik/intertraitattention,encoderRoBERTa768+BGEfrozen1024→256.
LRencoder5e-6,projection/head/ScalarMix1e-4,rubrik3e-5;dropoutMLP0,2,
MSEweightedternormalisasi,CE0,EMA0,99offset10,batch1/8,warmup0,1,WD0,01,
clip1,25epoch/patience5. CheckpointAminrawRMSEdanBmaxmacroQWKeligiblemargin0,01
TETAP; tidakmenggunakanusulan checkpointrelatif. Lima fold seed45–49;tanpatest/refit/HPO.
Teacher/hyperparameterbaru tidak berasal dari pencarian BayesianE17E:pilihan
baru di luar ruang pencarianlama,bukan mengklaim sudah optimumBayesian.

Teacher:Qwen/Qwen2.5-1.5B-Instruct lokalFP16,revisionmain saat pertama unduh;
resolvedcommit dicatat per fold dan harus sama sebelumBGE/CV. Cache terikat
trainingtext/labels/rubrik/model/requestedrevision/prompt/candidates. Revisi
terpakai diExcel05RuntimeTeacher;folderrunterikat fingerprintnotebook/config.
Modelteacher lokal berarti datajawaban tidakdikirm keAPILLM eksternal.
Tidak ada cosine atau retrievalRAG. Tidak ada argumen bahwa BGE+RoBERTa pasti sempurna.

Paircandidate:32pertrait pertrainingfold,soal+referenceyangsama,labelguru
berbeda;roundrobin antarsoal. Labelguru dipakai untuk memilihpasangan dan audit
agreement,tidak masuk promptatau mengubahskor. Dua urutanA/B,B/A dinilai.
Retain:pilihanberbalik sesuaiurutan,probabilitaskondisionalA/B>=0,75keduanya.
Ini softmax atasDUAtokenopsi,bukanprobabilitasguru-benar,ketidakpastianterkalibrasi
atau estimasiketidakpastianlengkapCAnUSe. Prompt>4096tokendilewati,tidakdipotong.
Teacher diperbolehkan berbeda dari labelguru; agreementtraining dicatat,bukan
memaksa labelguru mengikutiLLM. Trait tanpa pasangan dicatat0; bila suatu fold
nolseluruhnya,catat audit dan berhenti sebelumCV(tidakfallbackkeE41diam-diam).

Loss:MSEgurulama +0,02×softplus(-s×(pA-pB)/0,25) pada batchauxaktif,
p expectedscore0–1,s teacherpreferensi±1. Satu pasangansetiap4batchoptimizer,
sisanya0. PairdiacakRNGlokal,terpisah dariDataLoader/bobotmodel.
Meancontribusiepoch dicatat menurutukuranbatchaktual;koefisienefektifrata-rata
lebihkecil dari0,02karenasparsityjadwal. Dropoutoff hanyaauxpair,model.train
aktifkembali untukMSE. Dua nilaiskor dihitungtanpagrad,derivatiflogistic dihitung,
gradienA/Bdihitungbergantian denganlawandisimpan sebagaiangka. Samadengan
fullpairgradientuntukforwarddeterministik,tanpamenahanduaencodergraphsekaligus.
Clip/scheduler/EMAupdate tetap setelahgradMSE+pairakumulasi.

## Asal metode dan batas bukti

Idepairwiseassessment+uncertainty-awarelearning:Choi,H.;Kang,M.-C.;Seong,J.;
Huang,J.-X.(2026),ExploringZero-ShotEssayScoring:FromFeature-BasedtoLLM-Based
Approaches,DataMiningandKnowledgeDiscovery40(3),DOI10.1007/s10618-026-01193-z.
https://github.com/hongking9/exploring_zero_shot_aes/tree/70b9369ba877cbc24766a20a4b271a34fc1074bb
README/prompts dibaca,fullpaperbelumterverifikasi. VenueQ1SJR2025darisnapshot,
bukanverifikasiQ12026atauindeksartikellangsung. CAnUSe menggunakanselftraining;
E45supervisedauxrankingini ADAPTASI proyek,bukanreplikasi CAnUSe.

Qwen1.5B,32pasangan,0,75,4096token,duaorderchecks,losslogistic,suhu0,25,
koefisien0,02,jadwal4 semuanya keputusanpilotlokal. Tidak ada yang boleh
tertulis sebagai angka rekomendasi Choi atau hasilHPO. Buktipaper tidak
membuktikan nilainilaiini optimal. Tidakmengklaim seluruhkonstruksiE45
memenuhi filterpapermetode pengguna secara mandiri. Hypotesis:preferensi
rubrikmenambahsinyalkualitas;risikoLLMberbias/berkonflikguru/mayoritas tetapada.

## Alur Colab dan keluaran

UploadDrive/dataset/rubrik sepertiE41→buat split→teachertrainingonly5fold→
unloadteacher→BGEdevelopment/rubrik→studentCVfold1..5→rekapdanunduh.
Progres per16pasanganteacher/perfold/perepoch muncul padacellprosesnya.
Cacheteacher dancompletedfolddireuse hanyaidentitascocok termasukhashpasangan
teacher/commitpadaidentityfold. Teacherada biaya/waktutambahan;belum benchmarkGPU.

ZIP Hasil_AES_Reset_E45_Validasi_04_05.zip memuat04PrediksiEvaluasi,
05RiwayatPelatihan,manifest. Excel05menambahAuditTeacher,RuntimeTeacher,
LossPairwise. PembandingE41/E44disertakan di04. Data/prediksi/pasanganprivat
hanyadiDrive/ZIP;GitHubberisikode,dokumen,registerbukti,tanpahasilfixturesiswa.
Belumada hasilpenelitianGPU ataujaminanperbaikanRMSE/QWK.
