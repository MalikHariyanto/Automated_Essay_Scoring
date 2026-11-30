# Rancangan E43: paket representasi khusus empat trait

Status 30 November 2026: **hasil E43 pengguna tersedia: lima fold Tesla T4 selesai. Paket belum menggantikan E41/E40. Batas verifikasi literatur tetap berlaku.**
Pengguna mengotorisasi observasi, penelusuran paper sesuai indeks dan rancangan.
Tidak mengubah dashboard. Kontrol E41; E40 tetap pembanding QWK. Seluruh nilai
arsitektur baru merupakan pilot lokal, bukan angka optimum yang dikutip paper.

## Observasi yang benar-benar dilakukan

Data ekspor1340baris mempunyai source_sha256 sama dengan E42
`dfbd97128b09a4eb488dd890ccc3efd9b9fe232e74fcc00ee5504a03acc58226`.
Analisis hanya1070ID development dari OOF E42; empat label cocok, split lama
pada workbook ekspor diabaikan. Tidak menganalisis270baris test pada observasi ini.
Hanya ringkasan agregat dipublikasikan, bukan teks/ID/skor per siswa.

- Median panjang66kata, kuartil40–88kata, maksimum692kata.
- Median5segmen kalimat;72,43% memiliki≥3segmen,18,22% satu segmen.
-19,91% mempunyai newline; paragraf berbatas blankline median1.
-14,30% tidak diakhiri .!?,6,36% tidak punya huruf kapital.
- Jawaban asli dan bersih identik pada1070baris yang diperiksa; clean() sudah
  mempertahankan kapitalisasi/tanda baca. Jangan mengklaim informasi mekanik
  hilang akibat preprocessing E41.

Kalimat dihitung heuristik `(?<=[.!?])\s+|\n+`, bukan anotasi guru. Angka tersebut
bukan persentase kesalahan ejaan/grammar. Aturan batas kalimat perlu diuji pada
singkatan, desimal, daftar, newline, kutipan, dan jawaban tanpa tanda baca.

E42 membantu Mekanik vsE41 tetapi menurunkan Isi dan beberapa ukuran trait lain.
E41 sudah mempunyai ScalarMix pertrait, attention soal pada3trait, attention
rubrik pada4trait dan attention antartrait. Menambah attention kebahasaan serupa
berisiko redundan. E27 sudah mencoba paket tokenBiGRU+coattention+mean; jangan
menyebut paket tersebut sebagai teknologi yang belum pernah dicoba.

## Saringan literatur dan batas bukti

Jendela pencarian:30November2021–30November2026. Kuartil adalah level jurnal,
per tahun/kategori; tidak menganggap prosiding ACL/COLING mempunyai Q1 hanya
karena dikenal kuat. Tidak mengganti syarat pengguna dengan ranking konferensi.
SJR diambil dari mirror `ikashnitsky/sjrdata` commit
`f7ed8273edd350cfd36db0a4832a5ce1542cf77f`; ekstrak aman ada di bukti/e43/.
Portal indeks/penerbit utama terblokir pada kebijakan jaringan sesi ini. Github
penulis/penerbit dan mirror yang diizinkan dapat dibaca. Ini pencarian terarah,
bukan systematic review atau pengecekan Scopus artikel secara langsung.

| Paper | Bukti yang tersedia | Status dan kegunaan |
|---|---|---|
| Crossley dkk.(2023), *Measuring second language proficiency using the English Language Learner Insight, Proficiency and Skills Evaluation (ELLIPSE) Corpus*, IJLCR9(2),248–269, DOI10.1075/ijlcr.22026.cro | Metadata/rubrik dari repositori korpus; SJR2023 Q1 Linguistics and Language/Q2 Education | Lolos bukti venue/tahun, langsung multi-trait. Mendukung pemisahan cohesion/syntax/vocabulary/phraseology/grammar/conventions; bukan resep BiGRU atau proyeksi64. |
| Choi, Kang, Seong & Huang(2026), *Exploring Zero-Shot Essay Scoring: From Feature-Based to LLM-Based Approaches*, Data Mining and Knowledge Discovery40(3), DOI10.1007/s10618-026-01193-z | README dan eval_prompt.py penulis, termasuk trait organization/grammar/conventions dan ELLIPSE/ASAP++; SJRterbaru tersedia2025 Q1 | Kandidat inti paling dekat untuk fitur linguistik+trait. Tahun/DOI/venue menurut penulis, fulltext penerbit belum diperiksa. Q1 adalah2025, BUKAN klaim kuartil2026. Besaran efek/tabel HPO belum diverifikasi. README EASY menyebut panjang, keragaman kosakata, kualitas grammar; tidak menyediakan bukti bahwa8/10fitur E43 adalah resepnya. |
| Crossley, Baffour, Tian, Franklin, Benner & Boser(2024), *A large-scale corpus for assessing written argumentation: PERSUADE2.0*, Assessing Writing61 | README penulis, link publisherPII S1075293524000588; SJR2024 Q1 Education/Linguistics | Lolos bukti venue/tahun; mendukung konstruk urutan argumentasi/discourse dan skor efektivitas elemen. Dataset memuat holistik+anotasi elemen, bukan empat trait yang identik dengan data lokal. Bukan eksperimen BiGRU; DOI dan efek metode belum diverifikasi. |
| Wang & Liu(2025), *T-MES: Trait-Aware Mix-of-Experts Representation Learning for Multi-trait Essay Scoring*, COLING1224–1236 | Metadata+abstrak primer ACL XML2025.coling-main.81 | Langsung multi-trait, tetapi kuartil sesuai syarat belum terbukti: hanya pendukung teknis, tidak dihitung paper inti lolos. |
| Doi, Sudoh & Nakamura(2024), *Automated Essay Scoring Using Grammatical Variety and Errors with Multi-Task Learning and Item Response Theory*, BEA316–329 | Metadata+abstrak primer ACL XML2024.bea-1.26 | Relevan tugas grammar+holistik dan fitur grammar; kuartil belum terbukti. Tidak menjadi alasan memakai grammar checker Inggris di Indonesia. |

**Kesimpulan literatur:** ada dukungan jurnal relevan untuk konstruk pertrait dan
pertimbangan fitur linguistik, tetapi belum ada bukti yang berhasil diverifikasi
bahwa empat modul spesifik berikut merupakan resep rekomendasi paper yang
seluruhnya memenuhi filter. Maskedmean dan sentenceBiGRU masih adaptasi lokal
bersyarat, bukan metode yang sudah disahkan oleh sumber Q1–Q3 terbaru. Jangan
menghapus batas ini saat menyusun skripsi atau merilis kode berikutnya.

## Paket E43 yang direkomendasikan untuk diuji

Koreksi dari usulan percakapan sebelumnya: tidak menggandakan attention
kebahasaan. Pertahankan jalur E41, tambahkan empat jalur residual khusus trait.
CLS tetap di jalur kontrol; maskedmean menjadi sumber informasi tambahan untuk
Isi. Ini sengaja berbeda dari mengganti CLS langsung supaya fungsi awal model
sama E41 pada mode evaluasi. Paket ini belum boleh disebut hasil improvement.

| Trait | Kontrol E41 | Usulan jalur tambahan | Fungsi/hipotesis | Status dukungan |
|---|---|---|---|---|
| Isi | CLS768 dari ScalarMixIsi + BGE256 → head64 | Maskedmean token jawaban dari ScalarMixIsi → dropout0,1 → Linear768→64 tanpa bias, awal nol; tambah ke hiddenIsi sebelum GELU | Merangkum cakupan tulisan untuk membedakan skor2/3/4, tanpa membuang konteks karena token sudah dikontekstualisasi encoder | Adaptasi lokal; belum sumber langsung meanpool multi-trait baru yang lolos filter |
| Organisasi | CLS+fusion, tanpa jalur attention soal langsung; attentionrubrik/antartrait tetap | Mean token per kalimat dari ScalarMixOrg → Linear768→64+GELU → BiGRU1layer hidden32/arah → concat terminalstates64 → dropout0,1 → Linear64→64 biasFalse awal nol → residual hiddenOrg | Menguji informasi urutan kalimat, bukan hanya rata-rata isi;72,43% development punya≥3segmen | Dukungan data lokal dan konstruk argumentasi PERSUADE; BiGRU spesifik belum terdukung langsung paper lolos |
| Kebahasaan | Fusion+attentionsoal+attentionrubrik+antartrait |8fitur linguistik permukaan asli → scaler trainfold → Linear8→32+GELU+dropout0,1 → Linear32→64 biasFalse awal nol → residual hiddenLang | Menambah ringkasan variasi leksikal/panjang/repetisi yang terukur, tanpa attention duplikat | Motivasi fitur dari Choi2026 dan konstruk ELLIPSE; fitur spesifik adaptasi, bukan detektor grammar |
| Mekanik | Fusion+attentionsoal+attentionrubrik+antartrait |10indikator ortografis dari teksasli → scaler trainfold → Linear10→32+GELU+dropout0,1 → Linear32→64 biasFalse awal nol → residual hiddenMech | Membuat pola kapitalisasi/tanda baca/spasi eksplisit, membantu head belajar dari labelguru | Konstruk conventions ELLIPSE dan prompt Choi2026; bukan aturan penskoran atau bukti koreksi ejaan |

Empat jalur hanya membaca teks dan posisi; nilai guru hanya targetloss. Semua
representasi baru tetap memakai RoBERTa/BGE yang sama, bukan model bahasa baru.
Organisasi menggunakan token kalimat, BERBEDA dari tokenBiGRU+coattention E27.
Tidak menerapkan lembar aturan seolah-olah nilai guru. Tanpa POS tagger Inggris,
LLMjudge, externalAPI, KBBI tidak berlisensi, atau koreksi teks siswa otomatis.

### Delapan fitur Kebahasaan, kandidat lokal

1.log(1+jumlahkata);2.rata-rata panjangkata;3.std panjangkata;
4.type-token ratio casefold;5.hapax ratio;6.mean katapersegmen kalimat;
7.std katapersegmen;8.rasio pengulangan kata berurutan.
Jumlah fiturdimensi8 ditetapkan sebelum run, bukan dipilih berdasarkan validasi.
Fitur permukaan tidak mengukur seluruh sintaks atau grammar. Panjang dapat
menjadi shortcut; audit tetap diperlukan, tidak otomatis makinpanjang makintinggi.

### Sepuluh indikator Mekanik, kandidat lokal

1.proporsi segmen yang diawali hurufkecil;2.rasio hurufkapital;
3.rasio kata seluruhhurufkapital;4.proporsi segmen berakhiran.!?;
5.tandabaca per100kata;6.rangkaian tandabaca berulang per100kata;
7.spasi sebelum tandabaca per100kata;8.tandabaca diikuti huruf tanpa spasi;
9.rangkaian spasi ganda per100kata;10.ketidakseimbangan pasangan kurung/kutip
per100kata. Kutipapostrof,angka desimal,URL,singkatan,bullet,Unicode perlu
kasus uji agar penghitung tidak salah. Ini indikator, bukan labelkesalahan.

## Hyperparameter dan pengaman

- Kontrol E41, CE seluruhtrait0, weightedMSE ternormalisasi pertrait; organisasi
  skor1 rasio1,2 tetap. Jangan sekaligus menambahCE, sampling atau loss baru.
- LR RoBERTa5e-6; BGE frozen/proyeksi1e-4; modul lama/head/ScalarMix1e-4;
  rubrik3e-5; **semua modul baru3e-5** sebagai pilot lokal konservatif.
- Hiddenbaru64; BiGRU32/arah,1layer; fiturMLP32; dropoutbaru0,1 eksplisit
  di luarGRU (dropout internalGRU satu layer tidak bekerja).
- Final Linear residual seluruhjalur awalnol; inisialisasi modul dalam forkRNG
  menjaga bobot/RNG komponen lama pada konstruksi. Kesamaan diuji eval; draw
  dropout saat training bisa berbeda, jangan mengklaim lintasantraining identik.
- Tambahanparameter126.016 terukur pada implementasi: Isi49.152;Org72.128;Lang2.336;Mech2.400.
  Jumlah ini diperiksa pada model CPU; bukan ukuran optimum dari paper.
- Scaler dan clippingfitur hanya dari trainpartisi fold; std0 diganti1. Simpan
  statistik perfit. Tidak fit scaler, batasfitur atau kamus dari validation/test.
- Tokenoverlap window harus dideduplikasi menurut posisi jawaban asli sebelum
  poolingkalimat; cakupan tokenjawaban lengkap. Jangan diam-diam memotong
  kalimat/teks atau memaksa angka newline sebagai batas paragraf yang benar.
- Kalimat tunggal tetap valid untukGRU; fitur kosong/katatunggal tidakNaN.
  Parser hanya membuat fitur, tidak mengubah jawaban yang masuk encoder.
- T4,seed44→fit45–49,split2026 tetap;micro1/batchefektif8,AdamW/decay0,01,
  warmup10%,linear scheduler,clip1,max25epoch/patience5,EMA0,99/offset10.
- Satu paket5fit dari awal, bukan kombinasi outputE40/E41/E42, tanpa refit/test.
  A/Bselection lama tetap; laporkan keduanya, terutama besarnya biaya RMSE padaB.
- Estimasi runtime belum diuji. E39 sekitar94menit bukan jaminan durasiE43;
  branchkalimat dan preprocessing menambah biaya, tanpa forwardencoder kedua.

## Cara menilai paket tanpa bias

Bandingkan paketE43 dengan E41 pada seluruh5fold. Laporan mencakupRMSEaktual,
RMSE/lebar rentang (diagnostik tambahan),Pearson,QWK,AC2,akurasi,balancedaccuracy,
recall perkelas,jointaccuracy dan waktu. Perhatikan Isi2/3/4,semua trait dan
fold2/4/5; tidak memilih seed/split atau hiperparameter berbeda untukfold tertentu.

Satu run dapat membuktikan manfaat paket pada run itu, BUKAN kontribusi kausal
masing-masing modul. Bila paket membaik, konfirmasi seed baru yang dipilih sebelum
run; bila trade-off besar, lakukan ablasiterbatas modul yang paling meragukan.
Norma bobot/attention bukan bukti kausal. Jangan mencampur prediksipertrait dari
berbagai eksperimen lalu mengklaim sebagai hasil satu model baru.

Karena modultambahan khususS3, hasil akhirS1/S2/S3 nanti membandingkan pipeline.
Klaim keuntungan encoderfusion murni butuh kontrol modul/scoring yang sesuai,
misalnya ablasitanpaBGE dengan jalurRoBERTa sama. PaketS3 menang tidak otomatis
membuktikan seluruh kenaikan disebabkan fusionRoBERTa–BGE.

## Gate sebelum notebook dirilis

1.Status sumber primer dan indeks tetap terlihat. BiGRU/maskedmean tidak boleh
  disebut metode dari paperQ1 terbaru tanpa bukti tambahan; jika syarat seluruh
  teknologi wajib langsung bersumber paperlolos dipertahankan, dua modul ini
  tetap pending dan rancangan belum dinyatakan memenuhi syarat secara penuh.
2.Parserkalimat/fitur, trainonlyscaler,mask+overlap,gradien,setiapoptimizerparameter,
  kesetaraaninitialeval E41,EMA/checkpoint/cache baru dan ekspor harus diuji.
3.Notebook native,progres per fold,formatZIP Excel04/05+manifest,diagnostik modul
  dan sumberfeature jelas. Tidak ada source siswa/rubrikbaru/bobot diGitHub.

Rancangan mengutamakan fungsi yang berbeda pertrait, bukan jumlah teknologi.


## Catatan implementasi: offset tokenizer Python

Run awal pengguna gagal padaCV1 karena slowtokenizer tidakmenyediakanoffset.
Versifix mempertahankan inputencoder slow,memakai konverterlokal hanyauntuk
offset dan memeriksa IDyangidentik. Preflight seluruhdevelopment kini sebelum
BGE/CV;hasil dicatat pada Audit TokenizerOffset. Bukan perubahan teknologi,
label atau hyperparameter. Gunakan notebookperbaikan danRestartsession/Runall.


## Hasil pengguna diterima

Mean B RMSE0,418381/QWK0,515863;E41 0,416036/0,521385. Run TeslaT4,52epoch,
93,58menit,1070OOF. Empatjalurberubahbobot,tetapi manfaatpaket belumterbukti.
Akurasi rata-rata79,70%,joint51,12%;Isi1 tetap0/17. Lihat register/checkpointE43
untuk hasil lengkap. Rancangan tidak boleh dianggap resep optimum.
