# Status terbaru E54 dan serah terima · 4 Desember 2026

E54 sudah selesai, kandidat CE kalah OOF (0,526158 vs kontrol0,528981).
Test kontrol QWK4 0,407270/NRMSE4 0,253557; E48 tetap acuan.
Test kandidat CE tidak tersedia. Bagian lama tentang E54 belum ada hasil
adalah riwayat sebelum unggahan final. Baca SERAH_TERIMA_AI.md default dan
[analisis E54](bukti/e54/ANALISIS_HASIL.md) serta
[rekap seluruh chat](bukti/e54/REKAP_SELURUH_CHAT_2026-12-04.md).
E55/E56 belum ada hasil pada chat ini. Aturan improvement berikutnya satu
resep S3; acuan materi belajar tetap E48_00_control.

# Update terbaru: E53 dan hasil E51/E52

Branch `codex/e53-trait-gated-concat`. E51 weighted test QWK4 0,412399 /
NRMSE4 0,253349; E52 concat + consistency QWK4 0,399734 / NRMSE4 0,253397.
Belum mengalahkan E48. Gated belum ada hasil, meskipun judul E51 memuat
weighted/gated; hanya satu mode dijalankan per run. Notebook eksekusi E52
pengguna diperiksa dan memang tidak memasang gated concat.

Pengguna mengotorisasi dua perubahan sekaligus dalam satu konfigurasi E53:
gated concat dan empat router khusus trait. 5CV+1refit, otomatis dataset/rubrik
GitHub, output ZIP Excel04/05+manifest; tanpa consistency E52, cosine, atau
HPO baru. Hipotesis dan uji di `bukti/e53/RANCANGAN_DAN_VERIFIKASI.md`.
WAN Wang & Yu2025 dari kedua Excel adalah dasar konsep routing per trait;
kuartil belum terverifikasi, metadata/abstrak saja, penerbit403. Adaptasi lokal,
bukan replikasi terverifikasi. CPU diuji, belum hasil penelitian GPU E53.
Bagian historis berikut yang menyebut E51/E52 belum ada hasil sudah digantikan.

# Pintu masuk lintas chat · 4 Desember 2026

Baca [SERAH_TERIMA_AI.md](../../SERAH_TERIMA_AI.md) untuk ringkasan status dan
peta branch. Salinan pintu masuk juga dipublikasikan pada branch default
`codex/aes-learning`, sehingga halaman awal repo mengarahkan ke konteks terbaru.
Ini pembaruan dokumentasi, bukan hasil GPU baru. Fakta penelitian terakhir tetap
E50; E51/E52 baru kode; modul belajar terakhir versi visual14bab.

# Update modul belajar · 4 Desember 2026

Pengguna menolak MateriInti yangberupa narasipanjang,memintaUIvisualnyaman
serta penjelasanlengkap,runtutfundamental→teorispesifik. Semua14bab kini
memuatpeta3konsep,alur4langkah,contoh/peringatan,kuisfeedbackdanaccordion
teorilengkap. TambahanERD,AI/ML/DL/NLP,encoder,fivefoldsimulator,labRMSE,
roadmapsidang. Sumber `templates/aes_study/visual-lessons.json` danlessons.js;
paketHTMLoffline danMDsudahdibangunulang. Test112interaksi+70viewportbaru,
50checkslama lulus. MateriMDinti lengkapdipertahankan. Gambar sidangpengguna
menjadiacuanstruktur. IG/YTdicobalagi403;tidakmengklaimsudahmembacapostingan.
StatuspenelitianE51/E52 di bawah tetap;tidakadahasilGPUbaru dari pembaruanUI.
Branchpublikasi `codex/study-visual-lessons`.

# Status terbaru · E51/E52 · 3 Desember 2026

Pengguna mengotorisasi dua kode danHTML. E51weightedconcat(default)/gatedconcat
pilihsatumodeperrun,inputdataset/rubrikotomatisGithub. E52tetapheadsubtotalλ0,50
+tambahconsistencyλ0,10normalizedsumtrait;usulanmematikanλsubtotalditolak.
Kode sudahdipush,HTMLoffline diperbarui danlulus50pemeriksaanbrowser. PaketMDunggahanidentikbaseGithubsebelumperubahan;MD/HTMLZIPdibangunulang.
Keduakode memakaiarsitekturE48/resepKONTROLE50,seleksi4traitQWKtieNRMSE4,
5CV+1refit/test,satukonfigurasibaru perrun. BelumhasilGPU,pilotlokal/metodebaru
belumverifikasifilterpaper. Branchcodex/fusion-next-candidates. Jangan default
screening2fold atau multi-kandidatloop. HasilterakhirE50final:belummenggantikanE48.
Dokumenriwayatdibawahtetapdenganstatuswaktunyamasingmasing.

# Konteks penelitian AES multi-trait — pegangan pindah chat

**Hasil ZIP E50 sudah diaudit (3 Desember 2026):** rasio1,5 terpilih OOF macroQWK4 0,541953; refit6epoch, test540jawaban. Test macroQWK4 **0,418662**, NRMSE4 **0,255335**, benar **1823/2160=84,3981%**. Dibanding E48, skor1 binary benar tetap72 dan skor2 salahjadi1 naik73→80; belum peningkatan menyeluruh. [Analisis lengkap](bukti/e50/ANALISIS_HASIL.md). Tabelchat0,531715/7191benar kini teridentifikasi sebagai kontrolE50, bukan pemenang. OOF post-selection dan testlama eksploratif. Tidakmengubah training/ambang/skor guru.

**Riwayat sebelum ZIP E50 diterima:** [Rekap keputusan, hasil OOF E50 yang ditempel, evaluasi dan resume](bukti/e50/UPDATE_CHAT_2026-12-03.md). E50 sudah menghasilkan log GPU dan tabel OOF2148; kandidat tabel belum diketahui, ZIP lengkap dan hasil test E50 belum diterima. Evaluasi utama empat trait per jawaban; total siswa tambahan.

## E49 diotorisasi: kalibrasi kategori CPU

3 Desember2026: penulis meminta kodekalibrasiambang;dataset/rubrik tetapGitHub.
Sumberprediksi adalahmodelterpilihE48, bukantraining baru. Tigaambangbinary
1,01–1,99step0,01 dipilihQWKOOFpertrait;tieclosest1,50laluambanglebihkecil.
JSONterkunci sebelumbacaTEST. Skormentah/Isi/subtotal/total100/RMSE/Pearson
tetap. OOF=fitkalibrator,testlamaeksploratif;belumvalidasiindependen.
[Notebook](../../notebooks/multitrait_reset/AES_Reset_E49_S3_Kalibrasi_Ambang_CPU.ipynb).

## Keputusan terbaru: E48, 2 Desember 2026

Hasil E47 aktual sudah diaudit:30CV+3refit pada L4,2688jawaban,
2148development/540test. S3 lambda0,50 OOF0,227205485 dipilih; test normalized5
RMSE≈0,238846. Sumtrait lebih baik daripada head subtotal; global gain kecil.
Status belumhasilGPU E47 di bagian historis di bawah sudah digantikan hasil ini.

E48 disetujui: TPE8konfigurasi S3 termasuk kontrol E47lambda0,50. Cari LR
RoBERTa/headtrait/headsubtotal/dropout; komponen model/WD/warmup/EMA tetap.
Dataset/rubrik GitHub otomatis; ZIPE47 dariDrive/uploadsekali.35fitCV baru, atau40jika kontrol perlu fresh
karena runtimebeda. S1/S2 tidak diulang. Satu refit/test setelahseleksi,
hasil fit lengkap direuse. TestE47 telahditinjau, sehingga perbandinganlanjut
eksploratif; OOF HPO postselection. E48 sudah selesai: kontrolOOF0,228224754 terpilih;7trialbaru belum menang,
testaccuracy84,44%(1824/2160),macroQWK0,434555. Refit4epoch/T4 berbeda dari
E47refit6/L4;gain testtidakdiatribusikan keHPO. BelumE49consistencyloss.
Lihat [rancangan E48](bukti/e48/RANCANGAN_DAN_VERIFIKASI.md).

## Eksperimen berikutnya: E47

Pengguna meminta notebookS1/S2/S3 bernomor berurutan setelahE46. Soal dan kunci
menjadi satu konteks, lalu jawaban siswa. Nilai guru adalah TARGET loss, bukan
fitur atau tokeninput. RoBERTa tetap bidirectional, bukan tiga tahap belajar.
Empat head trait + satu head subtotal, plus subtotaljumlahtrait sebagai pembanding.
S1/S2 transfer hyperparameter HPO S3Trial60; tidak mengklaim HPO terpisahS1/S2.
S3 memakai kontrolE41+headtotal, kandidatlambda0,5, ablasifusionLayerNorm, dan
LoRApilot r8/alpha16/dropout0/LR1e-4 lokal. TetapAdamW/WD/warmup/EMA, tanpaLLM.

Pengguna memilih membuang jawaban berskor0 pada preprocessing, bukan mengubah
skor atau membuang seluruhsiswa. Sumber2690 tetaputuh; modelmenerima2688jawaban,
269siswa. Dua siswa tidaklengkap; total100hanya siswa lengkap. Splitbaru dengan
group siswa+duplikat:2148development/540test,5fold yangsama untuksemuaskenario.
Default30CVfits+3refit. Pilihdaridevelopment, kunci sebelumtest. Cacheberhash
mereusefit/test lengkap; fit terputus diulang, tidakcheckpoint tiapepoch.

Kode `AES_Reset_E47_S1S2S3_MultiTrait_Total_GPU.ipynb`, builder dan runtime
native percell; lihat [buktiE47](bukti/e47/RANCANGAN_DAN_VERIFIKASI.md).
UjiCPUactualarchitecture+encoderacak/fitursintetis lulus; belumhasilGPU E47.
Tidakmenyalin hasilE41lama ke datasetbaru dan tidakmengubahDOCX denganangkafixture.

## Keputusan terbaru: dataset empat sekolah

Pada 1 Desember 2026 penulis menetapkan
`datasets/penelitian/Dataset_AES_4Sekolah.xlsx` sebagai acuan penelitian berikutnya
dan mengizinkan publikasi GitHub. Sumber baru259siswa digabung dengan hanya10siswa
SMKN55Jakarta dari workbook lama: total269siswa,2690jawaban,10soal/siswa.
Sekolah: SMAN1Porong21, SMAN3Pamekasan103, SMKKrian1Sidoarjo135, SMKN55Jakarta10.
Lihat [README dataset](../../datasets/penelitian/README.md) dan manifest untuk
provenance, checksum, data anonim, serta dua jawaban berskor0 yang masih menunggu
konfirmasi guru. Seluruh teks dan skor sumber dipertahankan; ID diganti kode.

Penulis memilih empat head trait plus satu head subtotal yang ikut dilatih;
bandingkan subtotal prediksi langsung dengan jumlah prediksi trait. Total100
adalah jumlah sepuluh subtotal, bukan label holistik independen. Implementasi
baru belum dibuat. Tidak ada training atau hasil baru pada2690jawaban.
Seluruh hasil E41/E45/E46 serta split1070/270 di bawah adalah HISTORIS untuk
dataset1340jawaban; jangan menggunakannya sebagai hasil dataset gabungan.
Status skor0 belum mengizinkan perubahan otomatis kontrak minimum rubrik.

## Riwayat sebelum penggabungan dataset

Diperbarui **1 Desember 2026, Asia/Bangkok**. E45 baru memakai supervised
trait MoE di atas E41; E46 tetap kontrol. Hasil E45 dan E46 sudah diterima dan diaudit.
Ringkasan keputusan teacher di bawah dipertahankan sebagai riwayat. Metadata
run menentukan kode/data/split dan hasil aktual.

## Finalisasi naskah dan lanjutan evaluasi — 1 Desember 2026

Pengguna menetapkan S3 dari metode E41 sebagai implementasi final untuk skripsi;
S1/S2 tetap pembanding. Label E14/E41 dan cerita pemilihan paket dihapus dari
naskah, sedangkan identitas teknis repositori tetap dipertahankan. Tiga diagram
memakai struktur/komposisi/tema awal (hijau, jingga, kuning dan dua jalur);
teks blok menyesuaikan metode final. Isi halaman pengesahan, orisinalitas,
dan kata pengantar yang dikosongkan pada unggahan terakhir tidak dipulihkan.

Pengguna mengonfirmasi **test S3 belum dijalankan**. Ia meminta empat input
rubrik, dataset, ekspor kode Colab `.py`, dan ZIP hasil CV E41. Notebook lanjutan
mengambil hanya definisi yang cocok dari ekspor kode melalui validasi AST;
sel tingkat atas dan CV tidak dijalankan ulang. Pembagian dipulihkan dari
identitas OOF dan harus menghasilkan hash split yang sama, tanpa splitter baru.
Bobot fold pada kode CV lama hanya sementara, sehingga tahap final melakukan
**satu refit** pada seluruh 1070 development. Median epoch pilihan B
[8,8,3,7,4] adalah7; A juga7. Seed final44, EMA/MSE berbobot/arsitektur/LR
mengikuti E41. Setelah selesai, model disimpan dan dievaluasi pada270 test.
Cache model/test lengkap diverifikasi agar tidak dilatih/dievaluasi ulang.
Prediksi jawaban baru memerlukan tiga teks tanpa skor guru.

Workbook asli E41 memuat134siswa ×10jawaban=1340: SMAN3Pamekasan103,
SMAN1Porong21 dan SMKN55Jakarta10. Keterangan SMA Negeri1Bangkalan dari
konfirmasi naratif sebelumnya tidak cocok dengan workbook; gunakan asal data
yang tercatat di sumber dan manifest. Pengumpulan GoogleForm serta penilaian
guru BahasaIndonesia mengikuti keterangan penulis. Minimum skor run E41 adalah1;
tidak ada pilot rubrik atau penilaian ulang10%. Judul lama dipertahankan.
Naskah masih menandai test S3 dan syarat panjang yang belum terpenuhi; angka
validasi tidak dipindahkan ke tabel test. Tabel test lama berjudul Hasil Test S1
dan S2. Hasil refit/test notebook lanjutan baru belum tersedia; uji CPU teknis
tidak disebut hasil penelitian. Notebook dan bukti di folder `bukti/e41_final`.

## Riwayat pengembangan: E45 supervised MoE

Pengguna menghentikan penggunaan teacher LLM. E45 baru disetujui memakai
MoE di atas E41:dua expert bersama64 dan satu expert privat64 per trait,
routersoftmax3 dan proyeksiresidualnol sebelumattentionantartrait.
Tambahan42.124parameter,LRbaru1e-4. Skor guru tetap target loss MSE.
E46 tetap kontrol supervised yang sudah dibuat, dengan kode tidak diubah.

Branch `codex/e45-trait-moe`, notebook
`AES_Reset_E45_S3_Trait_MoE_GPU.ipynb`. E45 teacher lama menjadi riwayat.
Resep E41,seed/split/EMA/checkpointA-B/25epoch/patience5 tetap.
T-MES2025 merupakan acuan ide; susunan expert dan angka adalah adaptasi lokal.
Fullpaper/resep serta kuartilQ1–Q3 belum terverifikasi.
Lihat [rancangan dan hasil aktif](bukti/e45_moe/RANCANGAN.md).

## Hasil aktual E45 MoE dan E46 — 1 Desember 2026

Kedua ZIP lengkap: lima fold, 1070 jawaban OOF dari 107 kelompok development,
masing-masing dengan checkpoint A dan B. Hash dataset, rubrik dan split sama,
ID/label/fold sama, konfigurasi bersama sama. Fingerprint kode sesuai notebook.
Keempat metrik dan pemilihan epoch dihitung ulang dari workbook dan cocok.
Runtime yang tercatat pada keduanya adalah Tesla T4, AMP torch.bfloat16,
BF16-supported True, scaler False, tanpa skipped step. Ini metadata AMP,
bukan bukti dukungan BF16 native pada perangkat. Versi pustaka kedua run sama.
Laporan A100 sebelumnya berlaku pada teacher lama, bukan run MoE ini.
E46 teacher_executed False, pairwise False dan kontribusi pairwise nol.
Tidak ada refit atau evaluasi test pada kedua ZIP.

| Run | A mean fold RMSE | A mean macro QWK | B mean fold RMSE | B mean macro QWK |
| --- | ---: | ---: | ---: | ---: |
| E41 historis | 0,415025 | 0,512949 | 0,416036 | 0,521385 |
| E46 kontrol baru | 0,415098 | 0,510545 | 0,416931 | 0,516637 |
| E45 MoE | 0,414736 | 0,512307 | 0,416905 | 0,518664 |

A memilih minimum RMSE; B memilih macro QWK tertinggi dalam margin RMSE0,01.
Bandingkan A–A dan B–B. E45 dibanding E46: delta A RMSE−0,000362/QWK+0,001761;
delta B RMSE−0,000026/QWK+0,002027. Ini kenaikan nominal sangat kecil.
Paired cluster bootstrap 2000 kali, seed2026, resampling 107 kelompok di dalam
fold asal, menghasilkan CI95% delta B RMSE[−0,001857;0,001900] dan
QWK[−0,008160;0,010764]. CI A juga mencakup nol. Bootstrap memakai prediksi
checkpoint terpilih yang tetap, tidak melatih ulang atau mengulang seleksi epoch.
Ini ketidakpastian bersyarat pada run tersebut, bukan uji multi-seed atau test baru.

Pooled OOF B E45 versus E46 membaik pada seluruh empat metrik untuk Isi dan
Kebahasaan, tetapi menurun pada Organisasi dan Mekanik. E45 B versus E41 B
masih lebih buruk pada mean RMSE dan mean macro QWK. E45 A sedikit lebih
baik RMSE-nya dari E41 A, tetapi QWK-nya lebih rendah. Belum menggantikan E41
sebagai acuan keseluruhan. E40 tetap memiliki macro QWK historis lebih tinggi.

Isi1 tetap 0/17 benar pada kedua run. Recall label rendah B E45/E46:
Organisasi80/158 versus81/158; Kebahasaan119/226 versus116/226;
Mekanik140/235 versus145/235. Akurasi semua empat trait sekaligus B:
E45 557/1070 (52,06%), E46 558/1070 (52,15%), E41 560/1070 (52,34%).
E45 B akurasi pertrait Isi62,62%, Organisasi87,29%, Kebahasaan83,74%,
Mekanik85,70%; balanced accuracy43,61%/72,14%/72,36%/76,31%.
Akurasi agregat tinggi belum menunjukkan kemampuan merata pada skor rendah.

MoE aktif: rerata bobot expert privat Isi49,79%, Organisasi36,83%,
Kebahasaan36,23%, Mekanik48,75%. Rerata rasio norma residual/hidden per fold
sekitar6,49%/3,76%/3,25%/4,59%. Aktivasi ini menunjukkan jalur terpakai,
belum membuktikan expert beragam atau perbaikan skor disebabkan routing tertentu.
Hipotesis MoE memperbaiki semua trait dengan trade-off lebih kecil belum didukung.
RMSE E45 A membaik pada fold1–3 dan memburuk pada4–5. B mengubah epoch pilihan
fold1/4, sehingga tidak boleh mengatribusikan semua selisih B ke expert semata.
Total waktu training tercatat119,10 menit E45 versus106,53 menit E46 (55epoch
masing-masing); selisih waktu satu run juga dipengaruhi kondisi runtime.

Arsip agregat aman: `eksperimen/03_tiga_input_multi_trait/output/checkpoints/E45.json`
dan `E46.json`. Register bukti diperbarui; ZIP, workbook dan prediksi individual
tetap privat. Dashboard serta kode model/training tidak diubah.

Bagian teacher dan status menunggu hasil di bawah adalah riwayat sebelum run ini.

## Perbaikan E45 setelah audit pengguna

Branch terbaru untuk perbaikan teacher adalah `codex/e45-teacher-repair`.
Log tambahan mencatat 87 pasangan order_inconsistent, 41 low_confidence,
dan 0 too_long. Versi v2 meminta alasan singkat dan keputusan akhir PILIHAN:A/B,
lalu membaca peluang pada token keputusan aktual, termasuk varian spasi.
Preflight maksimal delapan kandidat berjalan sebelum kandidat lainnya;
audit tersimpan dan ditampilkan jika belum ada pasangan lolos.

Ini perubahan prompt dan pembacaan lokal, belum bukti teacher pretrained
membaik. Ambang 0,75, swap check, model, student E41, loss dan split tetap.
Cache lama terpisah oleh fingerprint. Restart Colab dan Run all memakai
notebook perbaikan. Hasil E45/E46 tetap belum tersedia. E46 tetap kontrol
tanpa teacher. Lihat [audit perbaikan](bukti/e45/TEACHER_ZERO_AUDIT.md).

## Pembaruan E45 · teacher nol pasangan

Pengguna melaporkan Qwen berhasil dimuat pada A100, tetapi trainingfold1
menolak128/128kandidat dan berhenti sebelum S3. Belum diketahui apakah
low_confidence/order_inconsistent/too_long; baca `teacher_fold_1.json` pada
folderrun yang sama. Jangan menebak penyebab, menurunkanambang, atau memaksa
fallback keE41. Kode diperbaiki agar summary tampil sebelumexception dan
saatmembacacachekosong, tanpa inferenceulang. Filter/model/loss tidakdiubah.
Scriptcellagregat `scripts/audit_e45_teacher_colab.py` tersedia. Kirim hanya
tabelagregat untukdiagnosis, janganpublishteks/ID/cacheprivat. Branchfix
`codex/e45-teacher-audit`;E46tetapkontrolterpisahdanbolehdilanjutkan.

## Pembaruan terakhir · kontrol E46 dan GPU E45

Pengguna menyatakan **E45 memakai A100** dan memiliki dua GPU; ia tidak ingat
GPU eksperimen lama. Ini laporan pengguna, belum verifikasi ZIP E45. Jangan
menebak GPU lama; baca metadata run jika tersedia. Pengguna mengotorisasi
**E46** untuk GPU kedua. Branch `codex/e46-no-pairwise-control`, notebook
`AES_Reset_E46_S3_Kontrol_Tanpa_Pairwise_GPU.ipynb`.

E46 adalah fresh kontrol student E41/E45, **teacher tidak dijalankan dan loss
pairwise=0**; split, seed45–49, LR, EMA, MSEguru, CE0, checkpointA/B,25epoch/
patience5 tetap. Tanpa cosine/HPO/refit/test. A100/L4/T4 diterima dan GPU/dtype
aktual dicatat. Sebisa mungkin gunakan A100 juga; GPU berbeda membuat
perbandingan eksploratif dan tidak memisahkan efek LLM secara murni.
Ini menggantikan saran seed tambahan yang sebelumnya belum diimplementasikan.

ZIP `Hasil_AES_Reset_E46_Validasi_04_05.zip` berisi Excel04/05+manifest;
StatusKontrol danLossPairwise0 tersedia. Tidak perlu file/cache teacher E45.
Kode E45 yang sedang berjalan tidak diubah. Belum ada hasil E45/E46 yang
diterima. Langkah berikutnya analisis keduaZIP serta samakan data/split/runtime
sebelum klaim hasil; jangan mengartikan kontrol sebagai teknologi paper baru.

## Status rangkaian teacher sebelum penghentian — historis

| Bagian | Status aktual |
| --- | --- |
| Tujuan | AES Bahasa Indonesia, tiga input (soal, referensi, jawaban), empat trait (Isi, Organisasi, Kebahasaan, Mekanik); membandingkan S1 RoBERTa, S2 BGE-M3, S3 gabungan, dengan fokus pengembangan S3 |
| Acuan implementasi E45 | Struktur, arsitektur, hyperparameter utama, loss guru, EMA, split, seed dan checkpoint A/B **E41**; bukan fitur tambahan E43/E44 |
| Hasil terakhir | E44 selesai lima fold; membaik tipis dari E43, belum menggantikan E41 secara keseluruhan |
| Kode terbaru | **E46** kontrol tanpa teacher/pairwise untuk dijalankan paralel dengan E45; belum hasil penelitian GPU keduanya |
| Teknologi yang dilarang | **Tanpa cosine similarity** pada rancangan E45 |
| Langkah selanjutnya | E45 memakai A100 menurut pengguna; jalankan E46 pada GPU kedua dan analisis kedua ZIP/runtime sebelum menetapkan eksperimen berikutnya |
| Dashboard | Jangan diperbarui kecuali diminta |

**Status “terbaru”, “belum ada kode”, atau “menunggu hasil” pada bagian riwayat
berlaku pada waktu catatan tersebut dibuat. Ringkasan terkini ini menggantikannya.**
E45 bukan jaminan S3 menang atau semua metrik meningkat. E41 menjadi acuan yang
disepakati; E40 memiliki macro QWK lebih tinggi, sehingga jangan menyebut E41
terbaik pada seluruh metrik atau trait.

## Rekap permintaan dan koreksi pengguna

1. **Butuh progres yang berdampak.** Pengguna tidak puas dengan kenaikan kecil
   berulang; pengembangan harus berdasarkan analisis hasil dan acuan penelitian,
   bukan menambah banyak modul demi jumlah teknologi atau mengganti seed untuk
   mencari hasil bagus. Fold 2, 4, 5 perlu dibaca lebih teliti; jangan mengganti
   split atau memberi perlakuan khusus pada fold tertentu demi memperbaiki angka.
2. **Baca referensi yang sudah tersedia dahulu.** Periksa Excel brainstorming,
   register bukti, serta acuan kedua di repo sebelum mengusulkan metode. Cari
   sumber eksternal bila belum cukup. Jangan mengulang “tidak ada referensi”
   hanya karena verifikasi indeks atau full paper belum lengkap.
3. **Standar referensi tetap ketat:** relevan langsung dengan AES multi-trait,
   lima tahun terakhir, Scopus Q1–Q3 atau SINTA S1–S2. Bedakan venue/tahun kuartil,
   verifikasi artikel, metadata, README, kode penulis, dan full paper yang benar-benar
   dibaca. Reputasi konferensi tidak otomatis memenuhi filter kuartil pengguna.
4. **Simpan provenance setiap inisiasi di Excel:** teknologi/angka dari paper,
   adaptasi lokal, hipotesis, alasan, batas bukti, versi kode, hasil aktual.
   Angka lokal tidak boleh diklaim sebagai angka optimum paper atau hasil HPO lama.
5. Pengguna menerima arah **bantuan LLM** setelah dijelaskan bahwa LLM termasuk
   NLP; rancangan ini bukan RAG. Label guru tetap target utama. Hindari kebocoran
   validation/test dan jelaskan perubahan metode terhadap tujuan perbandingan S1/S2/S3.
6. Pengguna menegaskan **jangan memakai cosine**, meminta daftar teknologi baru,
   kemudian mengotorisasi kode E45. Gunakan struktur notebook E41 yang sudah stabil,
   dengan resep acuan yang disepakati, bukan merombak seluruh notebook.
7. **Colab, bukan workflow lokal.** Upload dataset/rubrik harus jelas; jangan
   otomatis memakai file lama saat pengguna hendak upload ulang. Progres harus
   tampil di cell proses yang sedang berjalan, dengan struktur natural dan mudah
   dipelajari; jangan menyembunyikan seluruh training dalam cell rekap paling bawah.
8. **Uji sebelum publikasi**, termasuk tahap terakhir dan ZIP. Jangan menjanjikan
   bebas error tanpa batas; jelaskan pengujian CPU, versi library, dan GPU nyata
   yang belum diuji. T4 dianjurkan untuk komparabilitas; L4 tidak boleh ditolak
   hanya karena namanya bukan T4, dan runtime aktual harus dicatat.
9. **Selalu push kode yang diminta dan kirim link GitHub/Colab**, dengan folder
   rapi. Pertahankan ZIP berisi Excel04/05 + manifest seperti seri validasi terbaru.
   Detail format E13 lengkap merupakan konteks historis; jangan mengklaim ZIP
   validasi 04/05 berisi semua workbook token/vektor E13.
10. Skripsi yang belum selesai hanya konteks penelitian; resep eksperimen mengikuti
    kode Colab seri yang benar-benar dijalankan. Data siswa, ZIP asli, cache pasangan,
    label/prediksi individual, dan bobot model tetap privat. Publikasi checkpoint
    hanya konfigurasi dan agregat yang sudah diperiksa.
11. Permintaan terakhir: **perbarui MD ini dengan rekap prompting dan progres lalu
    push**, supaya chat baru dapat melanjutkan tanpa mengulang kebingungan sebelumnya.

## Target dan batas interpretasi metrik

- Sasaran RMSE relatif = RMSE / lebar rentang **≤0,10** per trait: Isi 1–4
  berarti RMSE mentah ≤0,30; tiga trait 1–2 berarti ≤0,10. Target ambisius 0,01
  berarti mentah Isi ≤0,03 dan lainnya ≤0,01; ini sasaran, bukan janji.
- Pengguna menginginkan prediksi kategori setidaknya 70–80% benar, bersama
  RMSE rendah dan QWK/Pearson/AC2 tinggi. Bedakan akurasi tiap trait, rata-rata
  akurasi, balanced accuracy, dan keempat trait benar sekaligus.
- AC2 tinggi tidak menutupi QWK rendah atau membuktikan model bagus. Bandingkan
  dengan baseline mayoritas, recall kelas rendah, confusion matrix dan RMSE.
- Seed dasar 44 + nomor fold menghasilkan 45–49. Lima fold adalah satu putaran
  CV, bukan lima pengulangan multi-seed pada split yang sama.
- **E45 tidak membuka test**, tetapi test pernah diperiksa pada eksperimen
  historis (antara lain E21). Jangan menyebut keseluruhan penelitian memiliki
  test yang belum pernah disentuh.

## Hasil E44 yang menjadi dasar keputusan

Lima fold, 1.070 jawaban OOF, Tesla T4, 51 epoch, sekitar 111,04 menit training.
Dataset dan split sesuai seri; tambahan BiGRU organisasi E43 dinonaktifkan.

| Eksperimen | Mean fold B RMSE ↓ | Mean fold B macro QWK ↑ |
| --- | ---: | ---: |
| E41 | 0,416036 | 0,521385 |
| E43 | 0,418381 | 0,515863 |
| E44 | 0,417353 | 0,519633 |

| Trait, pooled OOF E44 B | RMSE | Pearson | QWK | AC2 | Akurasi kategori |
| --- | ---: | ---: | ---: | ---: | ---: |
| Isi | 0,598699 | 0,635953 | 0,601348 | 0,884172 | 62,71% |
| Organisasi | 0,314964 | 0,487616 | 0,460445 | 0,827292 | 86,92% |
| Kebahasaan | 0,354695 | 0,506257 | 0,493653 | 0,768666 | 84,11% |
| Mekanik | 0,342343 | 0,573051 | 0,560687 | 0,788158 | 85,70% |

Keempat kategori benar sekaligus 552/1.070 = 51,59%, dibanding E43 547 dan
E41 560. Recall Isi skor 1 masih 0/17. Baseline mayoritas organisasi 85,23%,
jadi akurasi 86,92% bukan bukti masalah kelas minoritas selesai. Semua RMSE
relatif masih di atas 0,10. Fold 2 membaik dari E43 pada RMSE/QWK; fold 4
RMSE memburuk dan QWK naik tipis; fold 5 RMSE membaik dan QWK turun tipis.

Rerata rasio norma residual/hidden sebelum penambahan: Isi 12,19%, Kebahasaan
0,216%, Mekanik 0,232%, Organisasi 0% sesuai ablasi. Ini **bukan persentase
kontribusi skor atau bukti kausal**. Perbaikan E44 masih nominal dan kecil;
jangan menyimpulkan BiGRU selalu merugikan atau perbedaan sudah signifikan.
Lihat [hasil E44](bukti/e44/HASIL_RUN.md) dan
[checkpoint agregat](../../eksperimen/03_tiga_input_multi_trait/output/checkpoints/E44.json).

## Perubahan arah sebelum E45 — sudah diselesaikan dalam percakapan

Asisten sempat mengusulkan LayerNorm + gain fitur, lalu pemilihan checkpoint
berdasarkan MSE relatif. Pengguna meminta paper spesifik dan menolak usulan
yang belum bersumber. **Keduanya tidak masuk E45.** Jangan memperkenalkan
keduanya lagi seolah sudah disepakati atau didukung langsung oleh paper.

Audit menemukan TRATES 2025 sangat relevan secara metode (fitur dari pertanyaan
sub-trait berbasis rubrik), tetapi kuartil Findings ACL belum terbukti sesuai
filter. ProTACT, routing, dan T-MES juga kandidat teknis dengan batas indeks.
Choi dkk. 2026, *Exploring Zero-Shot Essay Scoring: From Feature-Based to
LLM-Based Approaches*, DMKD, DOI **10.1007/s10618-026-01193-z**, menjadi acuan
ide E45. README penulis menerangkan CAnUSe: pairwise assessment dan uncertainty-aware
self-training. Venue Q1 pada snapshot SJR **2025**, bukan bukti Q1 2026 atau
verifikasi artikel langsung. **Full paper dan seluruh resep belum terverifikasi.**

Bahan acuan:

- [Excel brainstorming](Brainstorming_Referensi_AES_MultiTrait.xlsx).
- [Register bukti yang diperbarui](Register_Bukti_AES_MultiTrait.xlsx).
- [Dokumen acuan kedua yang tersedia di branch ini](Acuan_Referensi_2_AES_E17A_E17B_E17C.md).
- [Audit kandidat dan sheet implementasi E45](Audit_Referensi_dan_Kandidat_E45.xlsx).
- [Jejak pemeriksaan sumber](bukti/e45/AUDIT_REFERENSI.md).

Akses penerbit/pengindeks saat audit dibatasi kebijakan jaringan lingkungan;
repositori penulis di GitHub dapat dibaca. Jangan menyatakan full paper sudah
dibaca hanya berdasarkan README. Jangan mengklaim dua file Excel tertentu
sudah dibaca jika yang tersedia sebenarnya satu workbook dan dokumen MD.

## E45 yang benar-benar sudah dibuat dan dipush

**Branch:** `codex/e45-local-pairwise`. **Commit kode:** `7438122`.
[Notebook GitHub](https://github.com/MalikHariyanto/Automated_Essay_Scoring/blob/codex/e45-local-pairwise/eksperimen/03_tiga_input_multi_trait/notebooks/AES_Reset_E45_S3_LLM_Pairwise_Lokal_GPU.ipynb)
· [Buka di Colab](https://colab.research.google.com/github/MalikHariyanto/Automated_Essay_Scoring/blob/codex/e45-local-pairwise/eksperimen/03_tiga_input_multi_trait/notebooks/AES_Reset_E45_S3_LLM_Pairwise_Lokal_GPU.ipynb).

| Komponen | Implementasi |
| --- | --- |
| Student | Arsitektur dan resep E41: RoBERTa+BGE, ScalarMix, rubric/intertrait attention, empat head distribusi, MSE guru, CE0, EMA |
| Teacher lokal | `Qwen/Qwen2.5-1.5B-Instruct`, FP16; revision `main` saat pertama diunduh, resolved commit dicatat dan harus sama antar fold |
| Pairwise assessment | Dua jawaban **training fold yang sama**, soal dan referensi sama, dibandingkan berdasarkan rubrik satu trait; label guru tidak masuk prompt |
| Budget dan filtering | Maksimal 32 kandidat/trait/fold; dua urutan A/B dan B/A konsisten, probabilitas kondisional dua opsi ≥0,75 pada keduanya; prompt >4.096 token dilewati tanpa memotong jawaban |
| Auxiliary pairwise learning | Logistic ranking atas expected score 0–1; lambda0,02, temperature0,25, satu pasangan setiap empat batch; label guru tetap target MSE utama |
| Memori | Teacher dilepas sebelum BGE/student; auxiliary gradient dihitung satu jawaban bergantian, dropout off hanya untuk auxiliary pair |
| Training | Lima fold, maksimal25epoch/patience5, seed45–49; LR encoder5e-6, modul lama1e-4, rubrik3e-5; checkpoint A/B E41 tetap |
| Larangan | Tidak ada cosine, RAG, API LLM eksternal untuk jawaban siswa, penggantian label guru, atau evaluasi test/refit |
| Cache dan audit | Terikat data training/rubrik/config/prompt; identity completed fold memasukkan commit teacher dan hash pasangan; agreement terhadap label training serta coverage tiap trait dicatat |
| Jika tidak ada pasangan lolos | Audit disimpan dan berhenti sebelum CV; tidak diam-diam menjalankan baseline |

**Semua model/angka teacher, filter, dan loss tambahan adalah adaptasi pilot
lokal, bukan angka optimum dari paper atau pencarian Bayesian lama.** E45
merupakan supervised auxiliary-ranking adaptation dari ide CAnUSe, **bukan
replikasi self-training CAnUSe**. Softmax A/B bukan ketidakpastian terkalibrasi.
Tetap ada risiko teacher bias atau bertentangan dengan label guru. Bila hanya
S3 memperoleh bantuan LLM, keuntungan tidak boleh diatribusikan seluruhnya ke
fusion RoBERTa–BGE; bandingkan juga E41 tanpa bantuan dan jelaskan kondisi
perbandingan S1/S2/S3 dalam pelaporan skripsi.

Alur cell: upload dataset/rubrik dan split → teacher lima training fold →
encoding BGE development/rubrik → training student fold1–5 → rekap → unduh.
Output **`Hasil_AES_Reset_E45_Validasi_04_05.zip`**, berisi Excel04/05+manifest;
Excel05 menambah Audit Teacher, Runtime Teacher, Loss Pairwise, sedangkan
Excel04 memuat pembanding E41/E44. Waktu teacher merupakan tambahan terhadap
training E41, **belum ada estimasi GPU yang terukur**.

Pengujian yang sudah selesai:

- 17 tes regresi CPU lulus, mencakup E45/E41/E44.
- Delapan tes E45 lulus pada Transformers4.48.3 + tokenizers0.21.4.
- Mencakup teacher wrapper dengan Qwen acak kecil, pencegahan leakage,
  filter/cache, gradient pairwise, real Engine dengan RoBERTa acak, lima fold
  sintetis, EMA, ekspor ZIP dan eksekusi cell rekap terakhir.
- **Belum diuji dengan bobot pretrained Qwen1.5B/RoBERTa/BGE pada GPU nyata;
  belum ada hasil metrik, retention rate, atau waktu GPU E45.**

[Rancangan dan asal setiap komponen](bukti/e45/RANCANGAN_DAN_PROVENANCE.md)
· [Bukti pengujian dan batasnya](bukti/e45/VERIFIKASI_KODE.md).

## Langkah ketika melanjutkan chat

1. Jika pengguna mengirim ZIP E45, periksa manifest/checksum, fingerprint kode,
   data/split/runtime, kelengkapan lima fold dan audit teacher. Bedakan teacher
   yang benar-benar memberi sinyal dari baseline tanpa pasangan aktif.
2. Baca coverage/filter/order consistency serta agreement teacher dengan label
   training per trait; jangan hanya melihat loss atau jumlah pasangan.
3. Bandingkan A-A dan B-B terhadap E41/E44: mean fold dan pooled OOF, raw/relative
   RMSE, QWK/Pearson/AC2, minority recall, majority baseline, joint accuracy,
   khususnya fold2/4/5. Jangan menyebut angka training sebagai hasil test.
4. Laporkan trade-off secara jujur sebelum menetapkan eksperimen berikutnya.
   Arsipkan hanya agregat aman, perbarui register bukti dan konteks, push serta
   kirim link. Jangan membuat dashboard atau E46 tanpa dasar hasil/instruksi.

### Prompt singkat untuk chat baru

> Lanjutkan penelitian AES multi-trait saya dari branch `codex/e45-local-pairwise`.
> Baca AGENTS.md dan `docs/skripsi/KONTEKS_PENELITIAN_AES_MULTI_TRAIT.md` bagian
> status terkini dahulu. Hasil terakhir E44; kode E45 sudah dipush, belum ada
> hasil E45 sampai saya mengirimkannya. Pertahankan tujuan S1/S2/S3, struktur
> E41, larangan cosine, standar paper, dan format ZIP. Baca Excel acuan sebelum
> mengusulkan teknologi; pisahkan fakta paper, adaptasi lokal dan bukti hasil.
> Jangan memperbarui dashboard tanpa diminta. Kode yang diminta harus diuji,
> dipush rapi, lalu kirim link GitHub dan Colab.

## Riwayat keputusan dan eksperimen sebelum snapshot terkini

Bagian berikut dipertahankan untuk jejak penelitian. Pernyataan status di dalamnya
bukan status saat ini; gunakan snapshot E44/E45 di atas untuk melanjutkan.

## 1. Konteks dan riwayat awal — status historis

**Status paling baru:** E38 sudah selesai dan belum menggantikan E37. Pengguna
meminta perbaikan lebih substantif/cepat. E39 sudah dibuat: E37 ditambah query
rubrik input-conditioned. Hasil E39 belum diterima; lihat bagian terakhir.

**Kode terbaru:** E38 sudah dibuat atas permintaan pengguna. E37 dengan LR
query/residual rubrik kebahasaan1e-4; shared key dan rubrik lain tetap3e-5.
Hasil terakhir tetap E37; hasil E38 belum diterima.

**Hasil terbaru:** E37 sudah selesai lima fold T4. Mean B RMSE0,416826 dan
macro QWK0,512882 membaik dari E35; Organisasi/Mekanik naik pada empat metrik,
Kebahasaan turun pada empat metrik. E37 kandidat pengembangan RMSE pada T4,
E36 kontrol tanpa rubrik; belum test atau optimum final. Lihat hasil E37 di akhir.

**Hasil terbaru:** E36 sudah selesai lima fold di T4 dan diarsipkan. E36
adalah kontrol T4 untuk E35; E31 tetap referensi resep/hasil historis L4. E35
lebih baik pada mean RMSE, lebih rendah macro QWK dibanding E36. Lihat hasil
terbaru di akhir dokumen sebelum menyimpulkan E35 gagal berdasarkan E31 L4.

- Peneliti: Malik Hariyanto. Repo: `MalikHariyanto/Automated_Essay_Scoring`.
- Topik aktif: **AES Bahasa Indonesia tiga input, empat trait**, membandingkan
  S1 RoBERTa, S2 BGE-M3, dan S3 gabungan. Fokus sekarang mengembangkan S3.
- **E31 adalah kontrol development untuk penekanan RMSE** pada rangkaian terbaru.
  E29 memiliki mean macro QWK lebih tinggi. Tidak ada satu resep yang sudah
  terbukti paling baik pada seluruh metrik dan trait sekaligus.
- **E21-B adalah acuan test historis S3**, dengan catatan test pernah dilihat.
  Jangan menyebutnya test yang masih sepenuhnya belum tersentuh.
- **Hasil validasi E35 sudah diterima dan diarsipkan.** Lima fold selesai;
  kode/data/split/hash rubrik sesuai. Mean B RMSE0,418734, QWK0,506673: belum
  menggantikan E31. Belum ada refit/test E35.
- E32 ordinal, E33 gerbang antartrait, dan E34 penghapusan attention antartrait
  belum menggantikan E31 secara menyeluruh.
- Masalah utama: isi skor rendah hampir tidak dikenali, dan fold **2, 4, 5**
  perlu diperhatikan, terutama fold 4. Ini tidak membuktikan bahwa seed adalah
  penyebab ataupun bahwa dataset itu sendiri “overfitting”.
- Permintaan paling akhir sebelum rekap: notebook lengkap harus **meminta upload
  ulang rubrik walaupun cache lama tersedia**. Default sekarang
  `FORCE_RUBRIC_UPLOAD = True`, `RUBRIC_PATH = ''`.
- Jangan memperbarui dashboard kecuali diminta. Dokumen ini tidak mengubahnya.

## 2. Tujuan, skenario, dan batas hipotesis

Pengguna ingin komposisi hyperparameter dan teknologi S3 yang menekan RMSE dan
meningkatkan Pearson, QWK, Gwet AC2 pada **masing-masing** isi, organisasi,
kebahasaan, mekanik. Target praktis tambahan: minimal sekitar 70–80% prediksi
kategori benar per trait, sambil mempertahankan trait yang sudah melampauinya.
Empat trait benar sekaligus adalah ukuran lain yang lebih berat.

| Skenario | Pengertian |
| --- | --- |
| S1 | RoBERTa Indonesia di-fine-tune dengan head regresi. |
| S2 | BGE-M3 frozen, head/proyeksi scorer dilatih. |
| S3 | RoBERTa fine-tuned + BGE-M3 frozen, proyeksi/fusion dan head dilatih. |

Pengguna mengajukan hipotesis bahwa kombinasi kedua encoder memberi keuntungan.
Keuntungan tersebut perlu dibuktikan lewat pembanding sepadan. Jangan menyatakan
kombinasi pasti sempurna, menjanjikan metrik tertentu, atau mencari hasil yang
memaksakan S3 menang. Kedua encoder sama-sama kontekstual; penjelasan “BGE hanya
semantik, RoBERTa hanya kontekstual” merupakan penyederhanaan yang tidak cukup
untuk membuktikan keunggulan.

Sempat dibahas kembali ke satu skor. Satu trait spesifik ataupun skor holistik
bisa memiliki tolok ukur jika target, rubrik, dan aturan penggabungannya jelas.
Empat label tidak otomatis memvalidasi skor holistik. Arah aktif **tetap multi-trait**;
tidak ada instruksi final untuk beralih ke satu output.

## 3. Acuan penelitian dan sumber kebenaran

1. Ikuti instruksi pengguna terbaru dan `AGENTS.md`.
2. Untuk resep training aktual, pakai notebook seri reset dan metadata run.
3. [Proposal pengguna](PROPOSAL-MALIK-HARIYANTO-TANPA-NRMSE.docx) adalah konteks
   tujuan/konsep. Identitas dataset dan beberapa bagian metode belum selesai.
   **Jangan menjadikannya alasan menimpa resep eksperimen yang lebih baru.**
4. [Register bukti Excel](Register_Bukti_AES_MultiTrait.xlsx),
   [keputusan komponen](bukti/keputusan.tsv), [keputusan checkpoint](bukti/checkpoint.tsv),
   [paper](bukti/paper.tsv) menyimpan provenance dan status.
5. [Katalog eksperimen](../../eksperimen/03_tiga_input_multi_trait/README.md) dan
   [arsip checkpoint](../../eksperimen/03_tiga_input_multi_trait/output/checkpoints/README.md)
   menautkan hasil yang benar-benar tersedia.

Ada penomoran E yang dipakai ulang pada kelompok berbeda. **E35 multi-trait reset
bukan E35 historis single-trait.** Selalu sebut folder dan nama notebook lengkap.
Pernyataan lama di AGENTS/README dapat bersifat historis; cocokkan dengan snapshot
ini dan artefak run, terutama perbedaan proposal, E14, E21 dan E31.

## 4. Dataset, input, rubrik, dan split

| Item | Rangkaian semi-final yang sedang dibandingkan |
| --- | --- |
| Input teks | Pertanyaan, kunci/referensi jawaban, jawaban siswa. |
| Data aktual | 1.340 jawaban, 134 connected groups. |
| Development | 1.070 jawaban. |
| Test historis | 270 jawaban, 27 kelompok pada audit test sepadan. |
| Split | Group holdout sekitar 80/20; lima GroupKFold pada development. |
| Split seed | 2026. |
| Hash split | `f7fba02006ae61f96fa586fb6b87de678038b38679ac0629af101cb66e69c16c` |
| Dataset yang dikunci | `data_cleaned_3sekolah.xlsx`, versi semi-final. |
| SHA-256 dataset | `dfbd97128b09a4eb488dd890ccc3efd9b9fe232e74fcc00ee5504a03acc58226` |
| Target eksperimen lama | Isi 1–4; organisasi, kebahasaan, mekanik 1–2. |

Kolom label yang dipakai kode: `Skor_Isi`, `Skor_Organisasi`, `Skor_Tata_Bahasa`,
`Skor_Mekanik`. Kelompok menangani siswa dan penggabungan duplikat; jangan
memindahkan jawaban/kelompok antarsplit untuk memperbaiki angka fold.

**Temuan rubrik penting:** workbook pengguna bernama
`jawaban_sma3pamekasan_rubrikkosong (1).xlsx` ternyata memiliki sheet `Rubrik`
yang terisi. Di sana ada kategori **0–4 untuk isi dan 0–2 untuk tiga trait lain**.
File rubrik yang dibersihkan mempertahankan semua level asli. Target,
normalisasi dan kategori evaluasi E31/E35 tetap mengikuti seri lama 1–4/1–2.
Ini perbedaan antara deskriptor dokumen dan kategori target eksperimen yang perlu
penjelasan metodologis; **jangan diam-diam mengubah rentang skor pada seri berjalan**.
Menggunakan teks rubrik tidak mengubah label guru, tidak memberi label ulang,
dan tidak otomatis memperluas kategori output.

Pengguna menyatakan penilaian ulang oleh guru tidak tersedia. Jangan menjadikan
relabel guru sebagai prasyarat rencana berikutnya atau mengganti label guru
dengan skor AI. Data siswa asli dan workbook hasil individual tetap privat.

## 5. Metrik dan cara membacanya

- RMSE dan Pearson dihitung dari prediksi kontinu pada skala rubrik asli.
- QWK dan Gwet AC2 kuadratik memakai kategori rubrik. Pada skala 1/2, midpoint
  1,50 menentukan kategori; menurut aturan kode, nilai tepat batas memilih
  kategori lebih rendah. Untuk aturan lengkap baca `ordinal_prediction`.
- QWK tinggi tidak menjamin RMSE rendah. Skala isi lebih lebar daripada trait
  biner, sehingga RMSE isi yang lebih besar tidak otomatis berkontradiksi
  dengan QWK isi yang lebih tinggi.
- QWK sekitar 0,3 dan AC2 sekitar 0,8 bukan bukti AC2 “menutup” kelemahan model.
  Keduanya memakai koreksi peluang berbeda dan dipengaruhi distribusi kategori.
  Periksa confusion matrix, recall skor rendah, baseline mayoritas, serta error.
- “Mean RMSE fold” dalam tabel seri ini adalah rata-rata RMSE gabungan empat
  skor per fold. Itu berbeda dari rata-rata empat RMSE trait dan dari pooled OOF.
- Macro QWK mean fold juga berbeda dari rerata QWK trait pada pooled OOF.
  Jangan mencampur keduanya pada pembanding.
- Clipping prediksi ke rentang rubrik hanya diagnosis dalam chat, bukan resep
  baru yang sudah dibuktikan lewat training. Jangan menampilkan angka clipping
  sebagai metrik utama tanpa label perubahan protokol.

### Checkpoint A/B

- **A:** epoch minimum RMSE validasi pada skor asli.
- **B:** epoch macro QWK tertinggi di dalam batas RMSE minimum + **0,01**;
  tie-break RMSE lebih kecil, kemudian epoch lebih awal. Fallback A bila QWK
  kandidat tidak lengkap.
- Early stopping tetap berdasarkan RMSE, maksimum 25 epoch, patience 5.
- Fold validasi ikut memilih checkpoint, sehingga angka development sesudah
  seleksi bukan estimasi test independen.

### Seed dan fold

Rangkaian terbaru memakai seed dasar **44**, lalu seed fit `44 + nomor fold`:
fold1=45, fold2=46, fold3=47, fold4=48, fold5=49. Ini **satu rangkaian 5-fold CV**,
bukan lima pengulangan seluruh CV dengan seed yang berbeda.

Jika lima fold semuanya memakai seed45, seed tersebut memang dipakai lima kali,
tetapi data latih/validasi berbeda. Uji sensitivitas seed memerlukan pengulangan
seluruh fold dengan pembagian data tetap dan seed dasar lain. Tiga seed dasar
× lima fold berarti 15 fit. Fold4 bukan “seed4”, dan buruknya fold4 belum dapat
diatribusikan ke seed48 karena komposisi data juga berbeda.

## 6. Riwayat awal: S1/S2/S3 dan E1–E16 reset

Pengguna sejak awal meminta struktur notebook dan keluaran mengikuti E13 yang
sudah dipakai di Colab. Pernah ada perubahan patience menjadi2; pengguna
mengoreksi agar kembali25epoch/patience5 dan meminta proposal hanya menjadi
konteks. Empat head independen sudah ada sejak E2, bukan kebaruan E14.

Tabel berikut merangkum perubahan modul dari notebook; angka hasil yang tidak
ditarik ulang dari artefak tidak dibuat-buat.

| Seri | Perubahan/pertanyaan yang pernah diuji |
| --- | --- |
| E1 | Fusion sederhana, head bersama. |
| E2 | Empat head independen 1024→64→1. |
| E3 | Attention token jawaban per trait. |
| E4 | Attention antartrait pada hidden empat head. |
| E5 | Pembobotan loss untuk distribusi label tidak seimbang. |
| E6 | Gate dinamis RoBERTa/BGE per jawaban dan trait; 8.200 parameter tambahan. |
| E7 | Campuran statis per trait, delapan logit. |
| E8 | Dua jarak representasi BGE untuk isi, bukan probabilitas kualitas otomatis. |
| E9 | Adaptasi ProTACT: prompt attention, inter-trait attention, loss relasi. |
| E10 | E9 dengan koefisien loss relasi0. |
| E11 | Prompt attention saja, melepas inter-trait attention E10. |
| E12 | Inter-trait attention saja, melepas prompt attention E10. |
| E13 | Melepas prompt-attention langsung untuk organisasi; inter-trait tetap aktif. |
| E14 | Kontrol concat dan encoder tunggal; run S3 yang diarsipkan memakai shared MLP256. Ada revisi notebook berbeda. |
| E15 | Gate per trait pada fondasi E14, shared MLP256. |
| E16 | Gabungan fondasi E14, gate E6, dan attention E10; S3 empat head64. |

**E13 dan E14 bukan konfigurasi identik.** Arsip E13 memakai independent heads64,
arsip run E14 S3 memakai shared MLP256. Jangan menebak arsitektur dari nomor E
atau proposal; baca `config` JSON dan fingerprint run. Katalog notebook E14
pernah berubah setelah run yang diarsipkan. E14-S1S2 adalah notebook tambahan
untuk melengkapi hasil S1/S2, bukan pengganti hasil HPO E17E.

## 7. E17–E26: HPO, checkpoint, pilot, dan pembanding

| Seri | Ringkasan dan keputusan |
| --- | --- |
| E17-A | Partial fine-tuning: embedding dan delapan layer bawah frozen, empat atas trainable. |
| E17-B | Tempered LDS untuk loss isi pada fondasi partial fine-tuning. |
| E17C/D | Kontrol/revisi training dan scheduler historis; jangan disamakan dengan E31. |
| E17E | Optuna/TPE, konfirmasi, penguncian konfigurasi, refit dan test. Pengguna mengeluhkan pencarian12jam+ dan konfirmasi mendekati20jam. |
| E18A | Jalur BGE relevance/cosine dinonaktifkan sebagai jalur aktif. |
| E18B | Paket Trial60 pada arsitektur E13: mean RMSE sekitar0,4193, QWK empat trait turun. |
| E19 | Rasio bobot organisasi1,2×, dinormalisasi dari train fold; menjadi komponen resep berikutnya. |
| E20 + seed43 | Audit checkpoint A/B: dua seed memberi kenaikan macro QWK dengan margin RMSE0,01. |
| E21 | Evaluasi test S3 memakai ensemble lima fold untuk A/B; hasil test historis dicatat dan tidak dituning ulang. |
| E22 | Pilot fitur konteks soal10, belum memperbaiki deteksi isi1. |
| E23 + seed44 | Bobot isi1 sebesar2×: deteksi2/17, tetapi trade-off kebahasaan/mekanik. Dua seed mendeteksi dua jawaban yang sama. |
| E24 | Pilot NLI konteks sekolah/rumah terlalu sempit. |
| E24B | Empat unsur tugas: probe3/5, terlalu banyak label lain ikut ditandai; integrasi S3 ditahan. |
| E24C | QA ekstraktif: probe6/8, gagal kasus kritis lokasi dan ujung teks panjang; belum CV S3. |
| E25 | Kontrol bobot isi1× pada seed44. Dipakai sebagai fondasi empat trait. |
| E26 | Ensemble prediksi isi75% S3 +25% S1. Test RMSE0,4451/QWK0,4174, eksploratif tanpa training ulang. Pengguna meminta perbaikan model yang benar-benar dilatih. |

### HPO yang sudah memakan waktu lama

- Ekspor E17E berisi **61 baris trial0–60**, berbeda dari penyebutan sekitar60
  percobaan dalam percakapan. Jangan menyatakan semua trial selesai tanpa
  memeriksa kolom status/pruning.
- Trial52 unggul pada tahap pencarian; konfirmasi lima fold memberi sekitar
  0,422817, sedangkan Trial60 sekitar0,420322. Trial52 tidak otomatis pemenang akhir.
- Alur konfirmasi yang dijelaskan di chat: lima kandidat + baseline pada lima
  fold=30fit; kandidat pemenang/baseline dengan dua seed tambahan maksimal20fit;
  satu refit final. Perkiraan maksimal51fit baru bergantung cache dan study.
- Melanjutkan study memerlukan snapshot Optuna/SQLite asli di Drive. Excel ranking
  saja tidak memuat seluruh state untuk melanjutkan optimasi.
- Paket Trial60 terkonfirmasi: LR encoder `1.640743321580258e-5`, LR auxiliary
  `3.345252006826264e-5`, dropout head0,30, weight decay0,03, warmup0,10.
- Hasil HPO tidak sia-sia, tetapi optimum bersyarat pada arsitektur dan protokol
  yang dicari. Transfer ulang pada E30 **sudah pernah dilakukan** dan menurunkan
  QWK semua trait. Jangan menjanjikan paket itu pasti optimal untuk E35.

### Audit test S1/S2/S3

Audit mencocokkan270jawaban dari27kelompok, label, nomor soal dan baris sumber.
Kecocokan test tidak berarti seluruh manifest training identik.

| Paket test | RMSE gabungan ↓ | Macro QWK ↑ |
| --- | ---: | ---: |
| E14 S1 | 0,4639 | 0,3348 |
| E14 S2 | 0,4866 | 0,0236 |
| E14 S3 | 0,4684 | 0,3161 |
| E21-B S3 | 0,4466 | 0,4152 |

E21-B unggul sebagai **paket**, bukan isolasi manfaat fusion saja: E14 memakai
refit tunggal, E21 ensemble lima fold dan resep attention/loss berbeda. Isi S1
masih unggul pada empat metrik dibanding E21-B. Lihat
[audit](../../eksperimen/03_tiga_input_multi_trait/output/checkpoints/S1S2S3/README.md).

## 8. E27–E35: rangkaian aktif terbaru

Pengguna pernah menyebut performa single-trait RMSE sekitar0,05 dan AC2 sekitar
0,97 serta meminta teknologi di sana dipertimbangkan. Itu bukan angka pembanding
langsung: data, target, skala/normalisasi dan protokol harus cocok. Arsip keputusan
E43 mencatat RMSE test5,1265 pada skala0–100. Komponen single-trait memang bisa
diadaptasi, tetapi paket penuh sudah diuji pada E27 dan belum berhasil menyeluruh.

| Seri | Teknologi/perubahan | Hasil keputusan |
| --- | --- | --- |
| E27 | Transfer paket E43: ScalarMix4, BiGRU64 per arah, co-attention, empat head. | Isi RMSE membaik, QWK semua trait turun; paket penuh ditahan. |
| E28 | ScalarMix4+gamma bersama pada E25. | Mean RMSE/QWK membaik, bobot campuran dekat merata. |
| E29 | ScalarMix4+gamma terpisah per trait,20 skalar. | Perbaikan kecil dibanding E28, mean QWK baik. |
| E30 | E29 + paket HPO Trial60. | QWK semua trait turun; transfer bukan resep utama. |
| E31 | E29 + EMA untuk validasi, seleksi dan prediksi. | RMSE OOF empat trait membaik; kontrol development terbaru untuk RMSE. |
| E32 | E31 +0,10 auxiliary ordinal BCE, suhu0,10. | Trade-off; tidak mengganti E31. Kontribusi ordinal setara36,6–45,7% MSE. |
| E33 | E31 + gate residual antartrait per jawaban/trait,260 parameter. | Gate belajar, mean0,961–1,014; belum mengungguli E31. |
| E34 | E31 tanpa residual attention antartrait,−4.096 parameter. | RMSE A/B memburuk; belum mendukung penghapusan jalur. |
| E35 | E31 + token attention berbasis rubrik guru untuk empat trait. | Lima fold selesai; RMSE fold2/4 turun, QWK semua fold turun. E31 tetap kontrol. |

### Mean lima fold, checkpoint B

Nilai tabel ini ditarik dari `Pilihan Checkpoint` JSON, bukan pooled metrik trait.

| Run | Mean RMSE ↓ | Mean macro QWK ↑ |
| --- | ---: | ---: |
| [E25](../../eksperimen/03_tiga_input_multi_trait/output/checkpoints/E25.json) | 0.428445 | 0.511724 |
| [E27](../../eksperimen/03_tiga_input_multi_trait/output/checkpoints/E27.json) | 0.434829 | 0.408957 |
| [E28](../../eksperimen/03_tiga_input_multi_trait/output/checkpoints/E28.json) | 0.423389 | 0.520839 |
| [E29](../../eksperimen/03_tiga_input_multi_trait/output/checkpoints/E29.json) | 0.423077 | 0.522544 |
| [E30](../../eksperimen/03_tiga_input_multi_trait/output/checkpoints/E30.json) | 0.423275 | 0.481681 |
| [E31](../../eksperimen/03_tiga_input_multi_trait/output/checkpoints/E31.json) | 0.418254 | 0.517276 |
| [E32](../../eksperimen/03_tiga_input_multi_trait/output/checkpoints/E32.json) | 0.421200 | 0.519170 |
| [E33](../../eksperimen/03_tiga_input_multi_trait/output/checkpoints/E33.json) | 0.419781 | 0.516385 |
| [E34](../../eksperimen/03_tiga_input_multi_trait/output/checkpoints/E34.json) | 0.421088 | 0.516941 |
| [E35](../../eksperimen/03_tiga_input_multi_trait/output/checkpoints/E35.json) | 0.418734 | 0.506673 |

### Pooled OOF per trait, B: E31 dibanding E34

| Trait | RMSE E31 → E34 | Pearson E31 → E34 | QWK E31 → E34 | AC2 E31 → E34 |
| --- | ---: | ---: | ---: | ---: |
| isi | 0.5966 → 0.6001 | 0.6460 → 0.6419 | 0.6148 → 0.6062 | 0.8862 → 0.8835 |
| organisasi | 0.3136 → 0.3203 | 0.4986 → 0.4772 | 0.4391 → 0.4623 | 0.8294 → 0.8304 |
| kebahasaan | 0.3640 → 0.3633 | 0.4887 → 0.4851 | 0.4775 → 0.4727 | 0.7721 → 0.7652 |
| mekanik | 0.3394 → 0.3430 | 0.5944 → 0.5840 | 0.5601 → 0.5513 | 0.7945 → 0.7883 |

E34 meningkatkan QWK/AC2 organisasi tetapi menurunkan RMSE/Pearson-nya; isi dan
mekanik turun pada empat metrik. Deteksi isi1 pada B tetap1/17. Ini belum cukup
untuk mengganti E31 dan belum membuktikan sebab kausal semua masalah model.

### Fold yang diprioritaskan pengguna

| Fold | RMSE E31 → E34 | Macro QWK E31 → E34 |
| --- | ---: | ---: |
| 2 | 0.4285 → 0.4294 | 0.5068 → 0.5022 |
| 4 | 0.4604 → 0.4713 | 0.4717 → 0.4434 |
| 5 | 0.4229 → 0.4261 | 0.5727 → 0.5941 |

Pada fold4, RMSE organisasi naik0,3429→0,3661 dan mekanik0,4090→0,4231.
Audit privat per soal menemukan soal3 dan10 sebagai RMSE gabungan tertinggi
pada fold4 di E31 dan E34. Itu sasaran diagnosis, bukan alasan membuat setting
khusus fold, memindahkan data, atau menyalahkan seed tanpa bukti.

### Target “70–80% benar”

Ketepatan kategori yang dihitung pada prediksi OOF B (bukan toleransi RMSE):

| Ukuran | E31 | E34 |
| --- | ---: | ---: |
| Isi tepat | 63,55% | 62,62% |
| Organisasi tepat | 86,92% | 87,10% |
| Kebahasaan tepat | 84,11% | 83,74% |
| Mekanik tepat | 85,98% | 85,61% |
| Rata-rata empat trait | 80,14% | 79,77% |
| Empat trait tepat sekaligus | 50,65% | 50,00% |

Baseline mayoritas label development: isi51,78%, organisasi85,23%, kebahasaan
78,88%, mekanik78,04%. Ini diagnosis distribusi; baseline evaluasi baru pada
E35 memilih kategori mayoritas **dari train masing-masing fold**. Akurasi
organisasi tinggi belum berarti kemampuan membedakan skor1 sudah baik.

## 9. Resep kontrol E31 yang harus dipertahankan saat membandingkan E35

| Komponen | Nilai/perilaku |
| --- | --- |
| RoBERTa | `flax-community/indonesian-roberta-base`,768d, full fine-tuning. |
| Revision RoBERTa | `cc5ecee7de8532880ad08d802292a6f42865bc83` |
| BGE | `BAAI/bge-m3`,1024d, frozen. |
| Revision BGE | `5617a9f61b028005a4858fdac845db406aefb181` |
| Fusion | BGE1024→256+LayerNorm, RoBERTa768+LayerNorm, concat1024. |
| ScalarMix | Empat layer terakhir, logits/gamma terpisah tiap trait, gamma awal1. |
| Head | Empat head1024→64→1, GELU dan dropout0,2. |
| Prompt attention | Isi/kebahasaan/mekanik; langsung untuk organisasi dinonaktifkan. |
| Inter-trait attention | Tetap aktif; residual64→64 zero-init. |
| Loss | MSE target ternormalisasi per trait; organisasi skor1 rasio1,2×, mean bobot dinormalisasi train fold. Isi1 rasio1×. Relation loss0. |
| LR encoder | `5e-6` |
| LR head/proyeksi/modul lain | `1e-4` |
| AdamW weight decay | `0.01` |
| Warmup ratio | `0.10` |
| Batch | micro1, effective8. |
| Batas RoBERTa | 512token, overlap128. |
| Batas BGE jawaban | 1024token, overlap128, batch encoding4. |
| Konteks | context_max_tokens192, question_max_tokens64. |
| Epoch/patience | 25/5. |
| Seed | split2026, dasar44, fit45–49. |
| Checkpoint | A/B seperti §5, margin RMSE0,01. |

EMA membuat salinan model tanpa gradien. Setelah optimizer berhasil dengan LR
aktif, update pertama copy online; selanjutnya
`decay = min(0.99, (1+t)/(10+t))`. Ini bukan decay konstan0,99. Buffer disalin,
bobot online menerima gradien. Validasi, early stopping, checkpoint dan inferensi
memakai EMA. Riwayat mencatat RMSE online/EMA dan jumlah update. Tambahan
salinan model serta validasi online mempunyai biaya memori/waktu.

## 10. E35: rancangan yang sudah disetujui dan implementasinya

**Hipotesis:** deskriptor rubrik dapat mengarahkan pengambilan fitur ke kriteria
tiap trait, sehingga prediksi lebih baik. Hasil E35 belum menunjukkan manfaat
menyeluruh dan belum mendukung penggantian E31.

Alur baru: deskriptor guru per trait → BGE frozen → query → attention pada token
jawaban RoBERTa → proyeksi residual → hidden64 trait. Empat trait tetap satu
model dengan encoder bersama. Tidak memakai label/skor individu sebagai input.

| Komponen tambahan | Implementasi |
| --- | --- |
| Query | Empat Linear1024→64 dengan bias, dari embedding rubrik masing-masing. |
| Key token | Linear768→64 bersama, tanpa bias. |
| Attention | Satu head per trait, scaled dot product dibagi√64, mask token jawaban. |
| Dropout baru | 0,1 pada konteks rubrik. |
| Residual | Empat Linear768→64 tanpa bias, bobot awal nol. |
| Parameter baru | 508.160 trainable. |
| Inisialisasi | Bobot bersama dan RNG awal dipertahankan; keluaran awal eval sama dengan E31. |
| LR/EMA/loss | Mengikuti E31; tidak membawa ordinal loss E32. |

Karena residual awal nol, query/key dapat baru menerima sinyal gradien yang
bermakna setelah residual mulai belajar. Kesetaraan fungsi awal diuji pada mode
eval; tambahan dropout membuat rangkaian pengacakan training tidak dijanjikan
identik sepanjang fit.

### File dan link E35

- [Notebook lengkap](../../eksperimen/03_tiga_input_multi_trait/notebooks/AES_Reset_E35_S3_PerTrait_EMA_RubricAttention.ipynb).
- [Buka Colab E35](https://colab.research.google.com/github/MalikHariyanto/Automated_Essay_Scoring/blob/codex%2Fe35-rubric-attention/eksperimen/03_tiga_input_multi_trait/notebooks/AES_Reset_E35_S3_PerTrait_EMA_RubricAttention.ipynb).
- [Excel rubrik saja](../../eksperimen/03_tiga_input_multi_trait/rubrik/Rubrik_AES_Guru_E35.xlsx).
- [Penjelasan rubrik dan uji](../../eksperimen/03_tiga_input_multi_trait/rubrik/README.md).
- [Builder](../../scripts/build_multitrait_reset_e35_notebook.py) dan
  [komponen yang disisipkan ke notebook](../../scripts/reset_e35_rubric_components.py).
- Mirror pengembangan notebook ada di `notebooks/multitrait_reset/`;
  mirror builder/komponen ada di `eksperimen/03_tiga_input_multi_trait/src/`.
- Branch kode: `codex/e35-rubric-attention`. Branch bukti/konteks:
  `codex/aes-referensi-checkpoint`. Branch historis HPO: `codex/e17e-optuna-gpu`.
- Fingerprint kode E35 pada snapshot ini:
  `01fe76ec01013f3320c036ae340b39ae10add6e9629871302c619045f956cb3b`.

### Cara menjalankan versi terakhir

1. Buka notebook **dari link GitHub/Colab terbaru**, karena salinan Colab yang
   sudah terbuka tidak otomatis mengambil revisi repository.
2. Pilih T4, Run all; hubungkan Drive dan dataset semi-final sesuai hash.
3. Ketika diminta rubrik, unggah `Rubrik_AES_Guru_E35.xlsx` yang telah dipisahkan.
4. Default `FORCE_RUBRIC_UPLOAD=True` dan `RUBRIC_PATH=''` memastikan pemilih file
   muncul walaupun rubrik lama ada. Untuk reuse pada run berikutnya, ubah keFalse.
5. Pembaca hanya membaca sheet `Rubrik`, kolom `Aspek`, `Skor`, `Deskriptor`.
   Heading merge pada workbook asli juga didukung. Excel ini tidak perlu form
   JavaScript, input nama dokumen, atau perintah `SELESAI`.
6. Nama/hash sumber berasal dari file. File/pemetaan disimpan privat di
   `MyDrive/AES/rubrics/`. Versi berdasarkan hash disimpan, dan cache lama
   diproses ulang memakai file asli jika tersedia.
7. Cell BGE jawaban **identik E31**. Embedding rubrik ada di cell berikutnya,
   lalu definisi/model/training fold1–5, rekap dan unduhan.

Pemilih file rubrik tidak mengganti file dataset training. Jangan mengunggah
Excel rubrik untuk menggantikan workbook semi-final pada tahap dataset.

Upload ulang hanya memaksa pemilihan file. Jika hash rubrik dan identitas run
tetap sama, fold selesai yang valid masih boleh dipakai ulang. Jika rubrik
berubah, identitas konfigurasi berubah; jangan mencampur hasil fold dari
konfigurasi lama dengan yang baru.

### Output E35

Nama final **`Hasil_AES_Reset_E35_Validasi_04_05.zip`**, berisi Excel
`04_Prediksi_dan_Evaluasi.xlsx`, `05_Riwayat_Pelatihan.xlsx`, manifest. Ada ZIP
progres setiap fold. Tahap ini **validasi development**, belum refit/test atau
inspeksi vektor lengkap01–03.

Tambahan tabel: E35 vs E31 per trait/fold, `Ketepatan Kategori`,
`Akurasi Empat Trait`, `Diagnostik Rubrik B`. Akurasi disimpan sebagai proporsi
0–1. Ada balanced accuracy dan baseline mayoritas yang dipilih dari train fold.
Diagnostik residual/query bukan penjelasan kausal kualitas model.

### Masalah E35 yang terjadi dan perbaikannya

1. Setelan awal rubrik kosong memicu ValueError `RUBRIC_SOURCE`. Asisten sempat
   mengganti dengan prompt teks; pengguna menegaskan ingin **upload file Colab**.
2. Upload PDF/DOCX/TXT/XLSX/JSON dan form pemetaan ditambahkan. Untuk Excel asli
   pengguna, pembaca lama meratakan semua sheet, sehingga jawaban/nilai berisiko
   ikut menjadi teks rubrik. Ini bug yang benar-benar ditemukan dari kode.
3. Sheet Rubrik asli diinspeksi, Excel khusus satu sheet/14deskriptor dibuat dan
   dipublikasikan atas instruksi eksplisit pengguna. Tidak mengubah deskriptor.
4. Pembaca XLSX sekarang khusus sheet Rubrik dengan parser policy
   `rubrik_sheet_only_v2`; hasil parsing file asli dan khusus identik. Cache
   parser lama diproses ulang. Jangan mengembalikan pembacaan seluruh workbook.
5. Pengguna masih melihat file lama otomatis dipakai. Default upload ulang
   kemudian dijadikanTrue pada notebook lengkap commit77f2523.
6. Pengguna menempel jawaban asisten Colab yang menyatakan BGE berhasil, bukan
   traceback. **Akar kegagalan runtime T4 yang disebut pengguna belum dapat
   dipastikan/direproduksi dari potongan tersebut.** Jangan mengklaim semua
   kejadian runtime sudah terdiagnosis.

Uji teknis:19pemeriksaan lulus, termasuk Engine notebook sebenarnya dengan
Transformer kecil acak empat layer, tokenisasi/window/mask, lima fold, EMA,
cache, ZIP, dan isolasi sheet. Migrasi cache lama diuji. Dua uji terarah tambahan
memastikan defaultTrue melewati cache lama dan fingerprint notebook utuh valid.
Ini **uji CPU/data sintetis**, bukan training pretrained T4 atau bukti peningkatan
akurasi. Tidak ada janji bahwa notebook tidak mungkin error lagi.

### Hasil penelitian E35 yang sudah diterima

Sumber: [E35.json](../../eksperimen/03_tiga_input_multi_trait/output/checkpoints/E35.json).
Lima fold dan1.070 OOF lengkap; ID, kelompok, fold, nomor soal dan empat label
cocok dengan E31. Fingerprint kode sesuai notebook, hash rubrik
`77a8ab790d3279a82ac083bae4fa3577eb3a6d97a51fd1b2e96e35d6014e4e40`
cocok dengan parsing Excel khusus yang dipublikasikan. Test belum dievaluasi.

**Perancu runtime:** Info/final_config/runtime workbook asli menunjukkan E31
memakai NVIDIA L4 dan E35 Tesla T4. Keduanya Torch2.14.1+cu130, Transformers4.48.3,
scikit-learn1.6.1. Kode memilih dtype AMP berdasarkan dukungan GPU; dtype aktual
belum diekspor secara eksplisit. Jangan menyatakan seluruh selisih disebabkan
modul rubrik atau sebaliknya menyatakan GPU pasti penyebabnya. Prioritas kontrol
berikutnya: jalankan resep E31 pada T4/runtime yang sama, catat dtype AMP aktual,
pakai split/seed yang sama, lalu bandingkan E35.

| Ukuran | E31 | E35 |
| --- | ---: | ---: |
| Mean RMSE A | 0,414712 | 0,416662 |
| Mean macro QWK A | 0,507068 | 0,499291 |
| Mean RMSE B | 0,418254 | 0,418734 |
| Mean macro QWK B | 0,517276 | 0,506673 |
| Akurasi kategori rata-rata B | 80,14% | 79,67% |
| Empat trait benar sekaligus B | 50,65% | 49,44% |

| Trait | RMSE E31 → E35 | Pearson E31 → E35 | QWK E31 → E35 | AC2 E31 → E35 |
| --- | ---: | ---: | ---: | ---: |
| isi | 0.5966 → 0.6010 | 0.6460 → 0.6395 | 0.6148 → 0.6087 | 0.8862 → 0.8838 |
| organisasi | 0.3136 → 0.3129 | 0.4986 → 0.4962 | 0.4391 → 0.4302 | 0.8294 → 0.8350 |
| kebahasaan | 0.3640 → 0.3576 | 0.4887 → 0.5016 | 0.4775 → 0.4592 | 0.7721 → 0.7660 |
| mekanik | 0.3394 → 0.3415 | 0.5944 → 0.5837 | 0.5601 → 0.5513 | 0.7945 → 0.7925 |

Organisasi/kebahasaan membaik pada RMSE, tetapi QWK turun. Pearson kebahasaan
naik; AC2 organisasi naik. Isi dan mekanik turun pada keempat metrik OOF.

| Fold | RMSE E31 → E35 | Macro QWK E31 → E35 |
| --- | ---: | ---: |
| 2 | 0.4285 → 0.4266 | 0.5068 → 0.5036 |
| 4 | 0.4604 → 0.4583 | 0.4717 → 0.4574 |
| 5 | 0.4229 → 0.4303 | 0.5727 → 0.5615 |

QWK mean empat trait turun di kelima fold. Pada fold4, mekanik justru membaik
pada empat metrik (RMSE0,4090→0,3950; Pearson0,4628→0,5103;
QWK0,4602→0,4846; AC2 0,7058→0,7097). Kebahasaan fold4 membaik pada
RMSE/Pearson tetapi QWK0,4471→0,3883. Jadi peningkatan RMSE fold4 belum berarti
agreement seluruh trait membaik.

Akurasi kategori B: Isi62,06%, Organisasi87,20%, Kebahasaan83,64%, Mekanik85,79%.
Isi skor1 tetap1/17. Organisasi skor1 benar turun74→69, sementara skor2 salah
jadi1 turun56→48; kenaikan akurasinya sebagian mencerminkan keuntungan pada
kelas mayoritas. Residual jalur rubrik norm0,266–0,811 membuktikan bobot berubah,
bukan bukti kausal bahwa attention telah memahami rubrik secara tepat.

**Keputusan:** E31 tetap kontrol, E35 belum lanjut refit/test atau HPO empat
konfigurasi. Usulan prioritas ialah kontrol E31 pada T4 dengan presisi AMP
dicatat/dipadankan. Sesudah pembanding runtime sepadan, pertimbangkan ablasi
jalur rubrik per trait, terutama kebahasaan. Pengguna kemudian menyetujui kontrol runtime E36; lihat pembaruan terakhir. Jangan memilih setting khusus fold.

## 11. Literatur, indeks, dan provenance angka

Syarat pengguna: relevan langsung dengan **AES multi-trait**, terbit lima tahun
terakhir; Scopus Q1/Q2, Q3 boleh, atau SINTA minimalS2 (S1–S2). Pada tanggal
snapshot, jendela bergerak sekitar29Nov2021–29Nov2026. Bedakan tahun/kategori
kuartil venue, indeks artikel, umur paper, dan relevansi metode.

| Sumber | Kegunaan | Status/batas |
| --- | --- | --- |
| Crossley dkk.2023, ELLIPSE, IJLCR | Corpus/rubrik analitik. | Register mencatat Q1 Linguistics/Q2 Education, cocok untuk corpus; bukan resep arsitektur E35. |
| García-Varela dkk.2025, Education Sciences | Kriteria rubrik eksplisit dan stabilitas penilai LLM. | Register mencatat Q1 Education/Q2 CS Applications; bukan eksperimen RoBERTa+BGE. |
| ProTACT2023 | Relasi prompt/trait, arsitektur dasar adaptasi E9 dst. | AES multi-trait langsung; kuartil Findings belum terverifikasi. |
| TRATES2025 | Fitur berbasis rubrik per trait, inspirasi E35. | AES multi-trait langsung; kuartil Findings belum terverifikasi. Bukan reproduksi E35. |
| Wang & Yu2025 | Routing/fitur trait; inspirasi gate. | Kuartil belum terverifikasi; bentuk gate lokal bukan resep paper yang disalin. |
| EMA2024 TMLR | Metode penghalusan bobot. | Metodologi umum, bukan langsung AES multi-trait; bukti kuartil belum terverifikasi. |
| Bischl dkk.2023 | Praktik HPO. | Register mencatat venue Q1; metodologi umum, bukan angka LR AES. |
| D’Amour dkk.2022 JMLR | Sensitivitas pilihan training/seed. | Register mencatat venue Q1; bukan bukti bahwa seed44 paling baik. |
| ELMo2018, co-attention2018, CORAL2020, DIR2021-07 | Sumber gagasan layer-mix/co-attention/ordinal/imbalance. | Di luar jendela lima tahun; jangan diklaim lolos filter. |

Sumber/identitas/DOI lengkap ada di [paper.tsv](bukti/paper.tsv) dan register.
Bukti beberapa venue diperoleh dari snapshot SJR berbasis Scopus yang dicatat
register, bukan verifikasi langsung semua artikel di portal Scopus. Penelusuran
web baru sebelumnya terhalangHTTP403; tidak boleh mengarang verifikasi pengganti.
**Dukungan paper arsitektur E35 belum memenuhi seluruh filter pengguna.**

[Brainstorming pertama](Brainstorming_Referensi_AES_MultiTrait.xlsx) dan
[acuan kedua](Acuan_Referensi_2_AES_E17A_E17B_E17C.md) pernah diminta sebagai Excel
berisi identitas, indeks, latar belakang, konsep multi-trait, teknologi,
hyperparameter, metrik, hasil dan alur kode. Register bukti terbaru menghubungkan
komponen yang benar-benar dipakai dengan dasar sumber serta hasil lokal.

Dimensi64, LR lokal, dropout, koefisien loss, decay EMA, skala gate, jumlah trial,
seed42/43/44 dan aturan+nomor fold **tidak boleh diklaim rekomendasi angka paper**
ketika asalnya adalah eksperimen proyek. Tambahkan komponen baru sebagai
adaptasi/pilot sampai bukti mendukungnya.

## 12. Preferensi pengguna yang perlu dipatuhi

- Bahasa Indonesia sederhana, langsung ke hasil; pengguna tidak ingin jargon
  berlebihan atau pertanyaan konfirmasi berulang untuk pekerjaan yang sudah
  diizinkan. Ungkapan “gas/kasi code” berarti lanjut mengerjakan.
- Kode Colab native, runtut dan mudah dipelajari. Progres tampil di cell tempat
  kerja berlangsung; jangan menumpuk semua training di definisi/akhir tanpa
  keluaran yang jelas. Pertahankan struktur lama jika fungsi tidak berubah.
- Minta upload lewat `google.colab.files.upload`, bukan prompt terminal untuk
  nama dokumen atau mengetik deskriptor. Khusus Excel rubrik kini baca otomatis.
- Sebelum meluncurkan kode, breakdown alur dan uji integrasi; bedakan uji fixture
  dari GPU pretrained. Jangan menyatakan “pasti bebas error” berdasarkan mock.
- Setelah membuat kode, biasakan push ke branch khusus dan kirim **GitHub + Colab**.
  Sediakan notebook lengkap yang dapat diunduh, bukan hanya patch kecil.
- Susun file rapi dalam tiga kelompok: `01_satu_variabel`,
  `02_tiga_input_single_trait`, `03_tiga_input_multi_trait`.
- Pertahankan format keluaran yang dijanjikan. Historis E13/E14 memakai workbook
  01Data/Tokenisasi,02VektorJawaban (dapat terpecah),03VektorKata/Kalimat,
  04Prediksi/Evaluasi,05Riwayat,manifest. Seri validasi terbaru secara eksplisit
  memakai ZIP04–05. HPO pernah memberi07Ranking. Jangan meminta ZIP yang tidak
  pernah dibuat oleh kode yang baru dijalankan.
- Jangan memperbarui dashboard tanpa permintaan. Kalau diminta flowchart,
  pengguna ingin visual rapi dan berguna, bukan sekadar daftar teks.
- Pengguna ingin training teknologi baru yang bermakna, bukan sekadar mencampur
  prediksi run lama dan menyebutnya pengembangan model. E26 tetap eksploratif.
- Pengguna pernah menyebut anggaran waktu dua hari. Itu konteks keluhan efisiensi
  pada saat tersebut, bukan tenggat baru yang otomatis dimulai tiap chat. Hindari
  pencarian mahal tanpa alasan dan jelaskan jumlahfit/biaya kandidat.
- Jika menyajikan tabel rencana, kolom yang diminta adalah **Komponen | Rancangan
  eksperimen terbaik terakhir | Rancangan eksperimen usulan | Fungsi komponen**.
- Jaga prediksi/label/skor per siswa, teks, identitas dan workbook asli tetap
  privat. Pengguna secara eksplisit mengizinkan publikasi **Excel rubrik saja**.
  Izin itu tidak berarti workbook asli yang memuat siswa boleh dipublikasikan.

## 13. Cara melanjutkan dari chat berikutnya

1. Baca dokumen ini, `AGENTS.md`, register dan perubahan terakhir di branch bukti.
   Jangan memulai lagi dari E13 atau mengulang eksperimen yang sudah gagal.
2. Jika pengguna mengirim hasil E35, periksa ZIP04/05/manifest; konfirmasi versi
   kode, hash dataset/split/rubrik, lima fold selesai, dan cache policyv2.
3. Bandingkan terhadap E31 pada seluruh trait/fold, khususnya2/4/5. Pisahkan
   mean-fold dari pooled OOF, A dariB, dan development dari test.
4. Periksa ketepatan kategori tiap trait, balanced accuracy, baseline mayoritas
   train fold, empat trait benar sekaligus, recall isi1 dan salah turun kelas2+.
5. Sebelum mengatribusikan selisih E31/E35 pada arsitektur, perhatikan perbedaan
   GPU L4/T4. Prioritaskan pembanding E31 pada runtime T4/presisi yang dicatat.
   Belum ada izin untuk diam-diam mengubah rentang0–4/0–2, dataset/split, atau
   mengganti label. Jika perbedaan rentang rubrik menjadi pusat masalah, bahas
   konsekuensi metodologi sebelum mengubahnya.
6. Bila E35 memberi sinyal menjanjikan, rencana yang dibahas ialah pencarian
   kecil maksimal empat konfigurasi, lalu konfirmasi seed dasar lain. Nilai
   tambahan itu belum dioptimasi dan belum ada instruksi menjalankan empatnya.
7. Jangan otomatis membuka/menyetel pada test untuk tiap usulan. Hasil test
   historis sudah dilihat; laporkan batasnya dan tetapkan seleksi di development.
8. Perbarui bukti setiap resep/hasil baru, jaga indeks literatur dan asal angka,
   commit notebook/builder/mirror, kirim link. Tidak perlu mengubah dashboard.

Perintah bukti yang dipakai:

```bash
python scripts/build_aes_evidence_register.py --archive E35 /path/privat/hasil.zip
python scripts/build_aes_evidence_register.py
python scripts/build_experiment_catalog.py
```

Perintah pertama hanya dipakai setelah ZIP hasil E35 sungguhan diterima.
Jangan membuat `E35.json` penelitian dari hasil sintetis. Ekspor agregat yang
diizinkan saja. Periksa diff katalog karena builder bisa memasukkan ulang entri
historis di luar lingkup perubahan. Uji teknis utama E35 ada pada
`tests/test_reset_e35_rubric.py`, dengan helper dari
`tests/test_reset_e33_trait_gate.py`; kontrol E34 juga diuji.

## 14. Teks pembuka yang bisa ditempel saat pindah chat

> Lanjutkan penelitian AES multi-trait Malik Hariyanto di repo
> MalikHariyanto/Automated_Essay_Scoring. Baca KONTEKS_PENELITIAN_AES_MULTI_TRAIT.md
> pada branch codex/aes-referensi-checkpoint, lalu AGENTS.md dan register bukti.
> Posisi terakhir: E31 kontrol development, E21-B acuan test historis, E35
> rubric-conditioned attention sudah selesai validasi lima fold. Mean B
> RMSE0,418734 dan macro QWK0,506673 belum menggantikan E31. Hasil E35 sudah
> diarsipkan; belum lanjut refit/test atau HPO baru.
> Gunakan notebook E35 terbaru yang default FORCE_RUBRIC_UPLOAD=True serta Excel
> rubrik terpisah. Pertahankan split/target/resep pembanding, fokus seluruh trait
> dan fold2/4/5. Jangan update dashboard tanpa diminta. Verifikasi status paper dan
> jangan menganggap uji teknis CPU sebagai hasil training pretrained.

## Pembaruan E36 — kontrol runtime disetujui pengguna

Pengguna menyetujui pembuatan kode kontrol E31 pada T4. Notebook E36 telah
dibuat pada branch `codex/e36-e31-t4-control`, nama
`AES_Reset_E36_S3_PerTrait_EMA_T4_Control.ipynb`. Model, loss, LR, seed dan split
E31 tetap, tanpa modul/upload rubrik. GPU T4 diperiksa; dtype AMP, BF16 support,
GradScaler dan skip dicatat di Excel05 sheet Runtime AMP. Kebijakan pemilihan
dtype mengikuti E31/E35, tidak memaksa presisi baru. Runtime pustaka dibanding
acuan E35 secara informasi. ZIP Hasil_AES_Reset_E36_Validasi_04_05.zip.
Hasil GPU E36 sudah diterima, identitas run dan1070 OOF sepadan dengan E35.
Lihat analisis berikut; tidak perlu meminta ulang ZIP E36.

## Hasil E36 — kontrol T4 selesai

[Arsip E36](../../eksperimen/03_tiga_input_multi_trait/output/checkpoints/E36.json).
Fingerprint kode cocok; dataset/split/seed dan1070 ID OOF, kelompok, nomor soal,
label serta fold sepadan E35. Runtime E35/E36 sama-sama Tesla T4 dengan
Torch2.14.1+cu130, Transformers4.48.3, sklearn1.6.1. Log Runtime AMP E36 memuat
52epoch: `torch.bfloat16`, bf16_supported=True, GradScaler=False, skipped_steps=0.
Ini laporan API/runtime, bukan bukti akselerasi BF16 native pada hardware T4.
Dtype E35 belum diekspor eksplisit; kebijakan kodenya sama. Tidak ada evaluasi test.

| Mean lima fold | E31 L4 | E36 kontrol T4 | E35 rubrik T4 |
| --- | ---: | ---: | ---: |
| RMSE A | 0,414712 | 0,417694 | 0,416662 |
| Macro QWK A | 0,507068 | 0,501714 | 0,499291 |
| RMSE B | 0,418254 | 0,420693 | 0,418734 |
| Macro QWK B | 0,517276 | 0,514650 | 0,506673 |

E36 mengulang resep E31 pada T4; perbedaan hasil terhadap L4 tidak membuktikan
GPU sebagai penyebab tunggal. Satu run tiap kondisi belum mengukur seluruh
variasi latihan. Untuk menilai modul rubrik pada T4, pembanding lebih sepadan
sekarang adalah **E36**, bukan hanya E31 L4.

### Pooled OOF B: kontrol T4 dibanding rubrik T4

| Trait | RMSE E36→E35 | Pearson E36→E35 | QWK E36→E35 | AC2 E36→E35 |
| --- | ---: | ---: | ---: | ---: |
| isi | 0.5996→0.6010 | 0.6419→0.6395 | 0.6031→0.6087 | 0.8839→0.8838 |
| organisasi | 0.3167→0.3129 | 0.4894→0.4962 | 0.4593→0.4302 | 0.8307→0.8350 |
| kebahasaan | 0.3648→0.3576 | 0.4820→0.5016 | 0.4668→0.4592 | 0.7644→0.7660 |
| mekanik | 0.3437→0.3415 | 0.5827→0.5837 | 0.5520→0.5513 | 0.7902→0.7925 |

Organisasi, kebahasaan, mekanik membaik pada RMSE/Pearson/AC2 dengan rubrik,
tetapi QWK ketiganya sedikit/lebih rendah. Isi QWK naik, RMSE/Pearson turun
kualitas, AC2 hampir sama. Jadi E35 mempunyai sinyal manfaat yang sebelumnya
tertutup oleh pembandingan langsung terhadap kontrol L4; belum unggul menyeluruh.

| Fold | RMSE E36→E35 | Macro QWK E36→E35 |
| --- | ---: | ---: |
| 2 | 0.4298→0.4266 | 0.4903→0.5036 |
| 4 | 0.4709→0.4583 | 0.4373→0.4574 |
| 5 | 0.4257→0.4303 | 0.5908→0.5615 |

E35 membantu fold2/4 pada keduanya, tetapi fold5 memburuk. Mekanik fold4
RMSE0,4266→0,3950 dan QWK0,4071→0,4846. Fold5 mekanik RMSE0,3178→0,3408,
organisasi QWK0,6360→0,5348. Pengaruh jalur rubrik belum stabil antar-fold.

Akurasi kategori E36 B dihitung ulang dari workbook privat: Isi62,90%,
Organisasi87,10%, Kebahasaan83,64%, Mekanik85,70%. Mean79,84%, joint49,81%.
E35 mean79,67%, joint49,44%. Isi1 kedua kondisi tetap1/17; target70–80% isi
belum tercapai. Pada saat analisis E36, belum ada perubahan dataset/target/rubrik/seed.
Pengguna kemudian menyetujui E37; lihat pembaruan E37 di akhir dokumen.
HPO tambahan belum dijalankan.

Arah berikutnya ialah tuning/ablasi terarah jalur rubrik untuk menstabilkan fold5
sambil menjaga manfaat fold2/4, dengan E36 sebagai kontrol T4. Detail konfigurasi
baru belum ditetapkan. Jangan menyimpulkan rubrik sepenuhnya tidak berguna,
menyalahkan GPU saja, atau otomatis membuka test.

## Pembaruan E37 — pilot learning rate jalur rubrik

Pengguna menyetujui lanjut sesuai tujuan awal. Notebook
`AES_Reset_E37_S3_Rubric_LR3e5_T4.ipynb` pada branch `codex/e37-rubric-lr`.
Satu perubahan resep dari E35: LR508160parameter query/key/residual rubrik
1e-4→3e-5. LR encoder5e-6 dan modul lama1e-4, struktur model, dropout, loss,
EMA, split dan seed tetap. T4 diperiksa, dtypeAMP/GradScaler dicatat seperti
E36. Upload ulang Rubrik_AES_Guru_E35.xlsx tetap aktif. Angka3e-5 adalah pilot
lokal, bukan optimum paper; ketimpangan label/overfitting belum terbukti sebagai
penyebab tunggal. Hipotesis pembaruan modul lebih pelan menstabilkan efek rubrik
antar-fold kini sudah diuji pada satu run T4; hasilnya dijelaskan di bagian terakhir. Evaluasi seluruh empat trait, empat metrik,
ketepatan kategori, joint accuracy dan skor rendah. Fokus fold2/4/5 tidak
mengubah konfigurasi menurut fold. E37 sudah validasi; belum refit/test.

Uji teknis CPU memastikan parameter rubrik tepat508160 mendapat3e-5, setiap
parameter trainable tercakup tepat sekali, model/data recipe samaE35. Engine
notebook dan Transformer kecil acak empat layer melewati lima fold, EMA,
cache, ekspor ZIP04/05, tabel E35/E36 dan Runtime AMP. Uji bukan hasil pretrained.
Output `Hasil_AES_Reset_E37_Validasi_04_05.zip` sudah diterima dan diarsipkan.
Jangan meminta ulang ZIP E37 atau mencampur arsip penelitian dengan fixture.

## Hasil E37 — LR rubrik lebih kecil

[Arsip E37](../../eksperimen/03_tiga_input_multi_trait/output/checkpoints/E37.json).
Fingerprint notebook sesuai. Perubahan konfigurasi terhadap E35 hanya rubric_lr3e-5;
dataset/split/hash rubrik/seed dan1070 OOF, label, nomor soal, kelompok dan fold
sepadan. E35/E37 sama-sama T4 dan versi Torch/Transformers/sklearn sama. E37
mencatat60epoch pada torch.bfloat16. Test belum dievaluasi.

| Mean lima fold | E36 kontrol T4 | E35 rubrik1e-4 | E37 rubrik3e-5 |
| --- | ---: | ---: | ---: |
| RMSE A | 0,417694 | 0,416662 | 0,416375 |
| Macro QWK A | 0,501714 | 0,499291 | 0,505033 |
| RMSE B | 0,420693 | 0,418734 | 0,416826 |
| Macro QWK B | 0,514650 | 0,506673 | 0,512882 |

E37 memperbaiki mean RMSE B sekitar0,46% dan macro QWK+0,00621 dibandingE35.
Macro QWK masih sedikit di bawah kontrolE36. E31 L4 merupakan referensi historis,
bukan alasan mengabaikan pembanding T4. Satu run per kondisi belum membuktikan
signifikansi, kestabilan lintas seed ataupun optimum global.

| Trait | RMSE E35→E37 | Pearson E35→E37 | QWK E35→E37 | AC2 E35→E37 |
| --- | ---: | ---: | ---: | ---: |
| isi | 0.6010→0.5977 | 0.6395→0.6441 | 0.6087→0.6119 | 0.8838→0.8836 |
| organisasi | 0.3129→0.3101 | 0.4962→0.5026 | 0.4302→0.4469 | 0.8350→0.8398 |
| kebahasaan | 0.3576→0.3613 | 0.5016→0.4893 | 0.4592→0.4511 | 0.7660→0.7637 |
| mekanik | 0.3415→0.3367 | 0.5837→0.5980 | 0.5513→0.5630 | 0.7925→0.7938 |

Organisasi dan mekanik membaik pada empat metrik; isi membaik pada RMSE/Pearson/QWK,
AC2 turun sangat kecil. Kebahasaan memburuk pada empat metrik. Ini mendukung
uji kebutuhan LR modul yang berbeda menurut trait, bukan klaim semua trait
harus memakai LR kecil atau hipotesis overfitting sudah terbukti.

| Fold | RMSE E35→E37 | Macro QWK E35→E37 |
| --- | ---: | ---: |
| 2 | 0.4266→0.4279 | 0.5036→0.5121 |
| 4 | 0.4583→0.4568 | 0.4574→0.4542 |
| 5 | 0.4303→0.4275 | 0.5615→0.5821 |

Fold5 membaik vsE35 pada keduanya, tetapi belum melampaui E36. Fold2 RMSE sedikit
lebih buruk daripadaE35 dan QWK membaik; fold4 RMSE membaik/QWK sedikit turun.
Dibanding kontrolE36, fold2/4 E37 lebih baik pada kedua ukuran.

Accuracy B E37: Isi62,06%, Organisasi87,57%, Kebahasaan83,46%, Mekanik85,98%.
Mean79,77% vsE35 79,67%. Empat trait tepat sekaligus524/1070=48,97%, turun
dari529/1070=49,44%. Isi skor1 tetap1/17. Kenaikan metrik regresi/agreement
belum memenuhi target70–80% isi ataupun meningkatkan joint exact-match.

Keputusan: E37 menjadi kandidat pengembangan RMSE pada T4, E36 tetap kontrol.
Arah usulan berikutnya ialah uji LR rubrik khusus kebahasaan sambil mempertahankan
setting E37 pada trait lain; ini harus melatih S3 baru, bukan mencampur prediksi
E35/E37. Karena key rubrik dipakai bersama, parameter bersama harus mendapat
satu LR saja dan efek lintas trait tetap perlu diperiksa. Nilai/rancangan E38
belum ditetapkan atau dikodekan. Belum ada instruksi membuka test atau HPO besar.

## Pembaruan E38 — pilot LR rubrik khusus kebahasaan

Pengguna menyetujui tabel rencana dan meminta kode. Notebook
`AES_Reset_E38_S3_Rubric_LR_PerTrait_T4.ipynb`, branch `codex/e38-language-rubric-lr`.
Kontrol E37: query/residual rubrik kebahasaan114752parameter menjadi1e-4,
393408parameter rubric lain termasuk key bersama tetap3e-5. Model, loss,
EMA/dropout, LR encoder5e-6/modul lama1e-4, split/seed44, 25epoch/patience5
serta checkpoint A/B tetap. Ini training S3 baru. Karena key dan encoder
berbagi parameter, hasil kebahasaan E35 tidak otomatis direplikasi.

T4, Run all, hubungkan Drive/dataset dan unggah Excel Rubrik_AES_Guru_E35.xlsx
yang sama. Upload ulang aktif, hanya sheet Rubrik dibaca. ZIP
`Hasil_AES_Reset_E38_Validasi_04_05.zip` berisi Excel04/05, manifest, akurasi,
Runtime AMP, Pembagian LR, perbandingan E37/E35/E36 per trait/fold. Tidak test.
Uji CPU memastikan alokasi LR tepat sekali, serta Engine nyata dengan
Transformer kecil acak melewati lima fold, EMA, cache dan ZIP. Belum hasil GPU.
Angka LR lokal; filter kuartil sumber teknologi masih belum lengkap. Hasil
berikutnya yang ditunggu adalah ZIP E38. Tidak ada kode/hasil untuk key pertrait
terpisah; teknologi tersebut baru kandidat lanjutan, bukan bagian E38.

## Hasil E38 dan diagnosis sebelum E39

E38 validasi lima fold selesai, kode/data/split/hash rubrik dan1070 OOF sesuai
E37. T4, AMP BF16; tidak test. Mean B RMSE0,417531 vsE37 0,416826, macro
QWK0,510285 vs0,512882. Kebahasaan RMSE0,360906/Pearson0,488428/QWK0,457473/
AC2 0,768332: perbaikan kecil pada RMSE/QWK/AC2 vsE37, tetapi Pearson turun.
Organisasi memburuk pada keempat metrik. Fold2 RMSE naik kualitas tipis, QWK
turun; fold4 RMSE memburuk/QWK naik; fold5 keduanya memburuk. Mean accuracy79,79%,
joint49,35%, Isi62,15% dan skor1 tetap1/17. Kritik pengguna atas kecilnya
perbaikan praktis sesuai hasil. Tidak dilakukan uji signifikansi statistik.

Diagnosis privat dari prediksi OOF B, angka agregat:

| Label Isi | Jumlah | Rerata prediksi | RMSE kelas | Bagian squared error Isi |
| --- | ---: | ---: | ---: | ---: |
| 1 | 17 | 2,1668 | 1,2425 | 6,84% |
| 2 | 148 | 2,6001 | 0,8309 | 26,62% |
| 3 | 351 | 3,2246 | 0,5893 | 31,77% |
| 4 | 554 | 3,6074 | 0,4907 | 34,77% |

Error skor3/4 menyumbang66,5%, jadi fokus skor1 saja tidak cukup menekan RMSE.
139/351 label3 diprediksi4, 116/554 label4 diprediksi3. Prediksi cenderung
terkompresi ke tengah. Organisasi label1:90/158 salah ke2; kebahasaan label1:
118/226 salah ke2. Keduanya memberi sekitar64,7%/68,1% squared error trait.
Clipping ke rentang sah hanya mengubah RMSE Isi0,598861→0,598574,
Organisasi0,311200→0,309548, Bahasa0,360906→0,358642, Mekanik0,337724→0,334257.
Ini diagnosis development, bukan pengganti angka utama atau training baru.
Tidak ada bukti dari angka ini bahwa label guru salah atau dataset overfitting.

Audit kode: query rubrik_i=Linear_i(embedding_rubrik_i) sama untuk seluruh
jawaban pada satu trait, karena embedding rubric tetap. Attention weights lama
masih bergantung token; jangan menyebut seluruh model/attention statis. Cabang
lama RoBERTa/BGE dan prompt attention tetap membaca tiga input. Keterbatasan
query baru adalah dasar hipotesis, bukan penyebab tunggal yang terbukti.

## E39 — perbaikan representasi yang konkret

Kembali ke E37, bukan menumpuk perubahan LR E38. Tambahkan empat proyeksi
fusion1024→query64 tanpa bias, zero-init: query_i=static_rubric_query_i+
context_query_i(fusion_jawaban). Fusion mencakup CLS RoBERTa dan proyeksi BGE
hasil tiga input; query menjadi spesifik terhadap jawaban/soal/referensi yang
sedang dinilai. Tambahan262144parameter, total rubrik770304 padaLR3e-5.
Key bersama, dropout, MSE/EMA, encoderLR5e-6/modul lama1e-4, seed/split dan
25epoch/patience5 tetap E37. Target dan threshold tidak diubah. Inisialisasi
fungsi dan RNG samaE37. Ini satu perubahan arsitektur, tidak menjamin hasil.

Notebook `AES_Reset_E39_S3_Rubric_Context_Query_T4.ipynb`, branch
`codex/e39-context-rubric-query`. T4 Run all, upload rubrik Excel yang sama,
lima fold. Output `Hasil_AES_Reset_E39_Validasi_04_05.zip`, termasuk tabel
Performa per Kategori dan norm proyeksi konteks serta pembanding E37/E38.
Satu konfigurasi lima fit; E38 memerlukan101,7menit training sebagai acuan biaya,
E39 belum diukur waktunya. Tidak HPO besar atau refit/test. Belum hasil E39.

Uji CPU lulus: fungsi/RNG awal sama kontrol, query berubah menurut input,
mask dan gradien, optimizer mencakup tepat semua parameter, serta Engine dan
Transformer kecil empat layer menjalani lima fold EMA/cache/ZIP. Fixture
jawaban harus beberapa token: softmax satu token tidak memberi gradien query.
ProTACT2023/TRATES2025 mendasari ide prompt/rubric-aware, namun kuartil belum
terverifikasi; arsitektur/dimensi/LR adalah adaptasi lokal, bukan resep optimum
paper. Jangan mengklaim syarat literatur seluruhnya terpenuhi.


## 30 November 2026 — hasil E39 dan inisiasi E40

ZIP E39 dari pengguna telah diaudit: hash kedua workbook dan hash kode cocok,
1070 OOF unik untuk A maupun B; RMSE/Pearson/QWK dihitung ulang dan cocok.
Split f7fba02006ae61f96fa586fb6b87de678038b38679ac0629af101cb66e69c16c,
T4/bfloat16 aktual,56epoch,0 skipped; training94,29menit. Tidak refit/test.
Mean A RMSE0,416773 (QWK0,510217); mean B RMSE0,417279 (QWK0,512319).
E37 B0,416826/0,512882; E38 B0,417531/0,510285. Jangan salah baca
Ringkasan CV (A) sebagai hasil B atau klaim signifikan dari selisih kecil.
B pooled pertrait: Isi RMSE0,598507/Pearson0,642635/QWK0,604003/AC2 0,882423;
Organisasi0,312410/0,494809/0,450086/0,839538;
Kebahasaan0,357387/0,500805/0,455162/0,764876;
Mekanik0,339741/0,589572/0,562306/0,796061.
Akurasi Isi61,96%,Organisasi87,57%,Kebahasaan83,55%,Mekanik86,07%;
joint49,25%. Baseline mayoritas masing-masing51,78/85,23/78,88/78,04%.
Recall kategori rendah B: Isi1=0/17,Org1=72/158,Lang1=109/226,Mech1=137/235.
Isi3+4 menyumbang67,23% SSE, bukan hanya persoalan17label1. Org/Lang/Mech
kategori1 menyumbang63,52/67,75/64,75% SSE. Fold4/5 RMSE B memburuk vsE37.
Diagnostik clip saja menghasilkan RMSE0,598328/0,311418/0,355896/0,335868;
bukan training baru, bukan hasil E40, tidak diadopsi sebagai perbaikan teknologi.

Inisiasi E40 (rancangan, BELUM kode/run): kembali ke E37; ubah output linear
menjadi distribusi kategori: softmax4 untuk Isi, dua kategori untuk trait lain;
skor kontinu adalah expected score dari peluang. Objective MSE ternormalisasi
E37 + lambda0,02 * mean CE/log(K) tiap trait. Bobot MSE organisasi1,2 tetap;
CE awal tanpa pembobotan kelas baru. Nilai lambda adaptasi lokal, bukan optimum
paper. Ini perubahan parameterisasi output DAN objective, bukan ablasi tunggal
atau CORAL; berbeda E32 yang menerapkan auxiliary BCE atas scalar yang sama.
Head64→K menambah390parameter dibanding empat64→1 (total keluaran650).
EMA/dropout/encoderLR5e-6/modul lama1e-4/rubrikLR3e-5/seed/split/25epoch/
patience5/A-B/threshold tetap. Tanpa query konteks E39, oversampling, label baru,
test atau seed/fold khusus. Kandidat ini bertujuan memperbaiki pemisahan kategori
serta mempertahankan prediksi kontinu, bukan jaminan target relatif0,1.
Perlu uji normalisasi peluang, expected score, gradien, ekspor, CPU end-to-end
sebelum notebook diberikan. Sumber langsung multi-trait 2022–2026 dengan indeks
Q1–Q3/SINTA1–2 untuk mekanisme baru BELUM diverifikasi: jangan klaim telah
memenuhi filter pengguna. Akses Crossref gagal tunnel403 pada sesi ini; E40 masih
hipotesis lokal, belum resep berbasis paper yang disahkan. Jangan otomatis
menjalankan pencarian besar. Tidak mengubah dashboard.


## E40 — kode Colab siap diuji pengguna

Notebook AES_Reset_E40_S3_Distribusi_Kategori_T4.ipynb menerapkan rancangan
E40 di atas; branch codex/e40-distribusi-kategori. Probabilitas dihitung float32,
CE memakai label rubrik asli dan mean CE/log(K), tanpa class weight tambahan.
Empat outputclassifier diinisialisasi normalstd0,02/bias0 dalam fork RNG;
bobot representasi bersama dan RNG sama E37, prediksi awal berbeda karena head.
Engine.forward mempunyai pilihan return_distribution untuk training satu forward;
inferensi/OOF tetap expected score→skala rubrik→pembulatan kategori lama.
Tidak menyimpan graph logits pada atribut atau memakai argmax sebagai kategori.
Format ZIP dua Excel04/05+manifest sama E39, tambahan sheet Loss Distribusi
berisi CE, kontribusi0,02×CE dan MSE; perbandingan E37/E38/E39 tersimpan.
Lima fold tampil berurutan, reuse hanya fold selesai dengan hash/config yang cocok.
Notebook kosong tanpa output; technicalfixture memakai Transformer acak kecil,
bukan hasil penelitian atau jaminan kompatibilitas setiap runtime Colab.
Tidak menambah dashboard, tidak mengganti label, data, split, seed atau test.


## Hasil E40, 30 November 2026

Lima fold pengguna selesai,1070OOF. Distribusi output tanpa prediksi keluar skala.
B pooled Isi RMSE0,599573/QWK0,602903;Organisasi0,313683/0,485689;
Kebahasaan0,357376/0,473972;Mekanik0,336455/0,572172.
JointB51,31% vsE39 49,25%;Isi1 recall0/17. Fold3/5 membaik pada RMSE dan
QWK vsE37,fold2 memburuk keduanya,fold4 RMSE memburuk/QWK membaik.
MeanB RMSE0,416816867 vsE37 0,416825583 (praktis setara);macroQWK0,526120713
vs0,512882056. MeanA RMSE0,414916821/QWK0,513914797.
Model kandidat QWK, bukan penurunan RMSE yang bermakna. Kandidat berikutnya E41:head distribusi
E40 tetap,CEweight0 sebagai ablasi kontribusi objective;bukan teknologi baru
atau optimum. Belum kode/runE41. Jangan menyebut hasil A sebagai hasil B.


## E41 — kode ablasi CE, 30 November 2026

Pengguna menyetujui E41. Notebook AES_Reset_E41_S3_Distribusi_MSE_T4.ipynb,
branch codex/e41-distribusi-mse. Builder membaca E40; kode model/Engine/fit/
optimizer/split/metrik/rubrik sama kecuali identitas E41. Hanya bobot CE0,02→0.
CE tetap dihitung sebagai diagnostik, gradien dan objective kontribusi nol;
total loss sama weighted MSE (relationweight0). Tidak ada perubahan head atau
pemilihan kategori. Bobot awal dan RNG sama E40. Fold selesai direuse sesuai
hash/split/seed E41; tidak menerima checkpoint E40 sebagai resume.
Output Hasil_AES_Reset_E41_Validasi_04_05.zip berisi Excel04/05+manifest,
Loss Distribusi dengan kontribusiCE0, tabel E41vsE40 dan E37/E39.
T4,Runall,Drive,dataset sama dan unggah ulang rubrik Excel sheetRubrik.
Tidak refit/test, dashboard, HPO, relabel, perubahan seed atau parameter per fold.
Belum hasil GPU atau bukti mencapai target relatif0,1. Ini ablasi lokal,
bukan klaim baru bahwa filter paper seluruh komponen sudah terpenuhi.


## Hasil E41, 30 November 2026

ZIP pengguna E41 lengkap1070OOF, CEcontribution0 dan total loss samaMSE
pada seluruh epoch. Checksum workbook valid. MeanB RMSE0,416036437/QWK0,521384552;
E40B0,416816867/0,526120713. A0,415024873/QWK0,512949083 vsE40A
0,414916821/0,513914797: jangan mengklaim CEoff selalu memperbaikiRMSE.
B pooled Isi RMSE0,598509/Pearson0,637158/QWK0,601519/AC20,883119;
Org0,312084/0,491736/0,490983/0,838824;Lang0,352013/0,510991/0,476614/0,766344;
Mech0,341818/0,571412/0,547745/0,782976. Org/Lang empatmetrik membaikvsE40,
Mech empatmetrik memburuk. Isi1 recall0/17;Isi3 recall30,48%,Isi4 86,82%.
JointB560/1070=52,34%. Fold2/4 tetapmemburuk vsE37;fold3/5 membaik.
Kandidat lanjutan E42 BELUM kode/run: CE khususMekanik0,02, tiga traitlain0,
trainulang satu model bersama dari awal, bukan gabungprediksi/checkpointE40/E41.
Hipotesis eksploratif efekCE berbeda antartrait, bukan buktipenyebab tunggal;
sharedencoder berarti efek lintastrait mungkin. SemuaLR/split/seed/modeltetap.
Nilaiadaptasilokal, bukan optimum paper atau filterliteratur baruyang diverifikasi.
Tidak test/refit/dashboard. E41 kandidatRMSE,B-QWK E40lebih tinggi,belum pemenangmutlak.


## E42 — kode CE khusus Mekanik, 30 November 2026

Pengguna meminta kode. Notebook AES_Reset_E42_S3_CE_Khusus_Mekanik_T4.ipynb,
branch codex/e42-ce-khusus-mekanik. Arsitektur/Engine/LR/EMA/dropout/seed/split
E41 dipertahankan. Model tunggal dilatih ulang dari pretrained awal, bukan
menggabungkan prediksi atau bobot E40/E41. CE nominal0,02 khusus Mekanik:
loss=MSEweighted+(0×CEIsi+0×CEOrg+0×CELang+0,02×CEMech)/4, setiapCE/log(K).
Denominator tetap4 menjaga kekuatan komponen Mekanik samaE40, bukan4×.
CE pertrait disimpan terpisah sebagai diagnostik; ce_normalized terpilih adalah
CEMech/log2/4. CE langsung tidak mengirim gradien ke logits tiga traitlain,
namun sharedencoder berarti efek tidak langsung tetap ada. MSE melatih semua.
FORCE_RUBRIC_UPLOADTrue, Excel sheetRubrik, Drive/dataset sama, T4,Runall.
Lima fold seed45–49,25epoch/patience5, tanpa refit/test/HPO/parameter per fold.
ZIP Hasil_AES_Reset_E42_Validasi_04_05.zip berisi Excel04/05+manifest dan
Loss Distribusi CE tiaptrait/kontribusiaktif/MSE, serta pembanding E40/E41/E37.
Cache E42/hash terpisah. Belum hasil GPU atau sumber baru memenuhi filter;
ini inisiasi lokal dari hasil E40/E41, bukan janji hasil atau rekomendasi paper.
Tidak dashboard baru.


## Hasil E42, 30 November 2026

Checksum workbook dan fingerprint535015a11e28f5015a2b0ba0044b0db0c24c1339accb79d8f586cd4c50df1928
cocok,split tetap,1070OOF A/B unik;RMSE/Pearson/QWK dihitungulang cocok.
Loss contribution=0,005×CE_Mekanik/log2,total=MSE+contribution;testFalse.
MeanA RMSE0,415096736/QWK0,505312330;B0,417638402/0,524041430.
E41B0,416036437/0,521384552;E40B0,416816867/0,526120713.
B pooled Isi0,602142/0,631787/0,599186/0,883079;
Org0,312249/0,491580/0,485346/0,839395;
Lang0,356740/0,497901/0,480547/0,767501;
Mech0,338876/0,583144/0,560687/0,788158 (RMSE/Pearson/QWK/AC2).
Mech membaik4metrik vsE41,masih kalahE40 empatmetrik;Isi turun4metrik.
AccuracyB Isi672/1070,Org939/1070,Lang898/1070,Mech917/1070;
mean80,05%,joint559/1070=52,24% vsE41 560/1070. Isi1 tetap0/17.
Fold2/4/5 B RMSE memburukvsE41. Fold4 B memilihepoch12 vsE41epoch7.
Diagnostik E42 pada epochB E41 tetap[8,8,3,7,4] meanRMSE0,416687960;
ini analisis bukan resep/modelbaru,menunjukkan checkpointselection berpengaruh.
RMSEoverall dihitungsqrt(mean empatRMSEtraitkuadrat),bukan mean aritmetiktrait.
E42 belum defaultbaru:E41 kandidatRMSE,E40 kandidatQWK.
Kandidat berikutnya belumkode: audit poolingCLS Isi versus maskedmean hanya
answer tokens dari ScalarMix Isi, tanpa BiGRU/coattentionpaketE27. Satu perubahan
representasi dari E41,tidak menambah objective atau parameter. Hipotesis lokal
mengurangi hilangnyainformasi jawaban untuk membedakanIsi2/3/4,belum terbukti.
Tidak mengklaim sumberbaru sesuai filter atau hasilpasti. Belum konfirmasi seed/test.


## 30 November 2026 — observasi dan riset paket E43

Pengguna meminta beberapa teknologi khusustrait diuji sekaligus, lalu secara
spesifik meminta observasi/paper sesuai indeks/rancangan, BELUM kodeE43.
Detail: RANCANGAN_E43_TRAIT_SPECIFIC.md dan Excel
Rancangan_E43_Trait_Specific_dan_Bukti.xlsx. Tidak mengubah dashboard.
Observasi hanya1070development E42 yang ID/empatlabel cocok eksporData01,
sourcehash sama;median66kata/5segmen;72,43%≥3segmen;raw dan clean identik.
Tanda baca/kapitalisasi tidak dihapus preprocessing; indikator bukan labelerror.
E41 sudah attention soal/rubrik:proposal attentionbaruLang ditarik karena redundan.
Kandidatpaket residual: Isi meanpoolanswer→64;Org sentencepool+BiGRU32/arah→64;
Lang8fiturpermukaan→32→64;Mech10indikator→32→64. Lastlinearzero,CLS lama tetap,
fungsi evalawal E41 dipertahankan. LRbaru3e-5,CEoff,semuaresep E41 lain tetap.
Estimasi126016parameter tambahan,belum implementasi atau pengukuran model.

Paperbaru CHOI26(DMKD2026;SJRterbaru2025Q1) dibaca dariREADME/eval_prompt
penulis,fulltextpenerbit belum tersedia; relevan ASAP++/ELLIPSE dan fitur sederhana.
PERS24(AssessingWriting2024Q1) mendukung konstrukdiscourse/argumentasi,bukan
empattraitidentik atau resepBiGRU. ELL2023 tetapdasarrubrik. TMES25/GRAM24
metadata+abstrak penerbitACL dibaca;kuartilQ1–Q3 belumterbukti,tidak dihitunginti.
Tidak mengklaim keempatmodul telah memenuhi filter atau angka dari paper.
Meanpool/BiGRU masihadaptasi lokal bersyarat sampai bukti langsung lolosfilter.
AksesliveCrossref/OpenAlex/ACL/SCImago ditolak proxy;GitHubpenulis/penerbit dan
mirrorSJR diizinkan. Evidencecommit/checksum/ekstrakSJR di bukti/e43/.
Jika user tetap mensyaratkan setiapmekanisme dari paperlolos, jangan merilis
paket sebagai metode yang telah disahkan;statuspendingbukti tetap terlihat.


## E43 — implementasi paket diotorisasi pengguna

Pengguna meminta kode setelah penjelasan rancangan bersyarat;implementasi bukan
perubahan klaim literatur. Notebook AES_Reset_E43_S3_Empat_Jalur_Trait_T4.ipynb,
branch codex/e43-empat-jalur-trait. Kontrol E41,CE0,representasi lama tetap,
126016parameter baru terukur (bukan lagiestimasi). Isi meananswer→64zero;
Org tokenmean perkalimat→64+GELU→BiGRU32/arah→terminal64→64zero;
Lang8→32→64zero,Mech10→32→64zero. LRbaru3e-5,dropoutbaru0,1. Bobot/RNG
inisialisasi komponenlama dipertahankan dalam forkRNG,prediksievalawal samaE41.
Token asli dipetakan ke kalimat dengan offsettokenizer;occurrence token overlap
window dirata-rata dulu sebelum pooling. Tidak truncationteks/kalimat atau
forwardencoderkedua. GRU saja FP32 di luarautocast untukT4;encoderAMP E41 tetap.
Parserheuristik menjaga teks;fiturkalimat/ortografis bukanlabelkesalahan.
Scaler18fitur hanya trainingfold,mean/std jadi buffermodel sebelum salinanEMA;
cachefeatures/offset hanyaRAM,tidak mempublikasikan sumber siswa.
T4/Drive/dataset/rubrik sama,uploadulangsheetRubrik,5fold45–49,25epoch/patience5,
MSE/EMA/LRlama/split/seed/thresholdA-Btetap. Tanpa HPO/refit/test/dashboard.
ZIP Hasil_AES_Reset_E43_Validasi_04_05.zip:Excel04/05+manifest,Diagnostik JalurB,
Scaler Fitur Fold,LR6group dan perbandinganE41/E42/E40. Kode native3cellbaru
memisahkan fitur,strukturtoken dan modulkelas agar mudahdibaca.
Belum hasilpretrainedGPU;ujiCPU tidak membuktikan improvementAES. Sumber
meanpool/BiGRU spesifik sesuaifilter masihpending,tidak mengklaim semuapaperlolos.


## E43 — perbaikan offset tokenizer Python, 30 November 2026

Runpengguna berhentiCV1 sebelum epoch karena token_sentence_ids meminta
return_offsets_mapping pada tokenizerPython (default tokenizer(cfg,roberta)
memangfastFalse). Ini bugimplementasi E43;tidak ada hasilpenelitian E43.
Perbaikan mempertahankan tokenizerSLOW untuksemua inputencoder. Companion
Rustoffset dibuatlokal dari tokenizer yang sama melalui convert_slow_tokenizer,
termasuk addedtokens;tidak mengganti kosakata/encoder/checkpoint atauparameter.
IDcompanion dibandingkan dengan slow.encode pada setiapjawaban. Preflight
seluruhdevelopment berjalan sebelumtokenpreview/BGE/CV,memverifikasi cakupan
kalimat/ID dan menyimpan tokenizer_offsets.json. Sheetbaru Audit TokenizerOffset
menyimpan tipe/mode/parity per fold. Tanpa label/test dalamproses offset.
Pengguna perlu membuka notebookperbaikan,Restartsession laluRunall dariatas
agar definisidan fingerprint baru dipakai. Folder/cache bersumberfingerprint
baru;tidak memakai bobot setengahtraining sebagai hasil. Rubrik/dataset tetap.
Tes awal8kasus memakai tokenizerfixture yang mendukungoffset sehingga tidak
menangkapbug. Perbaikan menambah kasus nyataRobertaTokenizerPython dengan
vocabBPElokal,Unicode/spasi/specialtokens,parity/mismatchguard,dan Engineasli
lima fold dengan tokenizerPython. Itu bukan tokenizercheckpointIndonesia asli
atau trainingGPUpretrained;HuggingFacelive terblokir di lingkunganpengujian.


## E43 — GPU pengguna L4, 30 November 2026

Pengguna memastikan CUDA=True dan GPU NVIDIA L4. Guard T4-only menghentikan
prepare;ini batas kode,bukan GPU rusak. Pengguna diarahkan melalui perbaikan
notebookCUDA: require_cuda_for_e43 menerima GPUCUDA,menolakCPU,menampilkan
nama/versi aktual dan menandai perbedaan dengan referensiT4. runtime_information,
metadata cfg dan RuntimeAMP sudah mencatatGPU/dtype aktual. Model/LR/seed/loss
E43 tetap. HasilL4 tidak disebut kontrolT4 sepadan;konfirmasi nanti perlu runtime
sama bila ingin atribusi murni arsitektur. Tidak mengklaim trainingL4 sudah diuji.


## Hasil E43, 30 November 2026

ZIPpengguna lengkap,checksumworkbookvalid,hashkode467a1218382dca622f52c3cddbbe7d0b73cdff14b0a03f88e28641de125a42c0
cocokversiCUDAfix030b7f2.1070OOF A/B unik;ID/fold/kelompok/no_soal/empatlabel
cocokE41;RMSE/Pearson/QWK dihitungulang cocok. Datasetsource/split tetap.
Metadata aktualTeslaT4,torch2.14.1+cu130/transformers4.48.3/sklearn1.6.1,
BF16tercatat52epoch,skip0,training93,58menit. Jangan memakaiGPU L4 dari pesan
sebelumnya untukmendeskripsikanZIPini.90scalerrows fit850/850/860/860/860
trainingfold,semuastd>0;20normresidualbaru nonzero;5auditoffsetconverted_slow_local
parityTrue. Itu bukti jalur berubah,bukan kontribusi kausal/kebermanfaatan.
Tidak refit/test;warningRNNcontiguous dari loglama bukan bukti prediksi salah.

MeanA RMSE0,415734242/QWK0,507505302;B0,418380770/0,515862570.
E41B0,416036437/0,521384552;E40B0,416816867/0,526120713.
B pooled(RMSE/Pearson/QWK/AC2):Isi0,599523/0,635114/0,600129/0,882989;
Org0,316419/0,480320/0,452127/0,826521;Lang0,355991/0,500376/0,489453/0,765555;
Mech0,343249/0,569318/0,563498/0,787464. Isi/Org4metrikmemburukvsE41;
LangQWKnaik,3lainmemburuk;MechQWK/AC2naik,RMSE/Pearsonmemburuk.
AccuracyB Isi667/1070=62,34%,Org929=86,82%,Lang898=83,93%,Mech917=85,70%;
mean79,70%,joint547/1070=51,12% vsE41 560/1070=52,34%. Isi1tetap0/17,
Isi3 recall30,77%. Fold5B membaikRMSE/QWKvsE41;fold2/4 memburukkeduanya.

Diagnostik bootstrap2000berpasangan107kelompok,resamplingdi dalam5fold,
delta meanfoldRMSE E43B−E41B0,002344333;95%interval[-0,001533492;0,006229300].
Intervalmelintasi0;tidak membuktikan perbedaanstabil. Kondisional model/checkpoint
terpilih,bukan multi-seed atau koreksi pemakaianvalidationadaptif berulang.
Ringkasanagregatdi bukti/e43/hasil_run_bootstrap.json;tidak adaIDprivat.
E43belummenggantikanE41 kandidatRMSE atauE40kandidatQWK.

KandidatE44 BELUMkode/run: ablasi jalurOrganisasi saja dariE43, tiga jalurbaru
lain tetap, resep/LR/seed/split/CE0/T4tetap. Organisasi turun4metrik dan seqbranch
palingkompleks, tetapi belum terbukti penyebab. Uji paketminusjalurOrg agar
kontribusinya lebihterisolasi daripada menambahteknologi/HPO baru. LaporkanA-A,
B-B dan efeksemuatrait. Tambahdiagnostik rasioaktivasiresidual terhadap hidden
kontrol jika kode dibuat;normbobot sendiri tidakcukup. Jangan mengklaim semua
empatmodul gagal atau mengubahfold khusus. Belum mengotorisasi trainingtest.

## Hasil E44 · 30 November 2026

E44 sudah selesai lima fold T4,51epoch,111,04menit. Mean B RMSE0,417353/
macroQWK0,519633 membaik tipis dari E43,belum mengalahkan E41. Organisasi
masih kalah E41 diempatmetrik. Jointaccuracy552/1070=51,59%;Isi1recall0/17.
Diagnostik normratio jalur tambahan: Isi12,19%,Kebahasaan0,216%,Mekanik0,232%,
Organisasi0%sesuaiablasi. Norma bukan kontribusi kausal. Hipotesis berikutnya
adalah memeriksa skala/gradien jalur fitur sebelum normalisasi/gain terkontrol;
belum ada kode/hasil E45. Semua RMSE relatif masih diatas0,10.
Lihat `bukti/e44/HASIL_RUN.md`;hasilagregat E44.json,testbelumdibuka.

## Koreksi arah E45 · 30 November 2026

Pengguna menolak usulan tanpa acuan ahli dan meminta membaca Excel referensi.
Audit7kandidat ada di `Audit_Referensi_dan_Kandidat_E45.xlsx` dan
`bukti/e45/AUDIT_REFERENSI.md`. TRATES2025 prioritasteknis(fitur bukti rubrik),
Choi2026 prioritasjurnal(CAnUSe/EASY,Q1venue2025darisnapshot). TRATESkuartil
belumterbukti;Choi fulltext/hyperparameter belumdiperiksa. E45belumditetapkan,
tidakada kode/runbaru. Usulan checkpointrelatif/LayerNormgain bukanrespepaper
terverifikasi. Jangan mengulang klaim tidak ada referensi atau mengaku
semuasyarat sudahlolos. Instruksi pengguna mengutamakan paperAESmulti-trait
5tahunterakhir/Q1–Q3atauSINTA1–2; statusmetode dan indeks harus dipisah.

## Kode E45 diotorisasi dan dibuat · 30 November 2026

Instruksi terbaru:buat kode/upGitHub,strukturE41,resepacuanE41,tanpacosine.
Notebook`AES_Reset_E45_S3_LLM_Pairwise_Lokal_GPU.ipynb`,branch
`codex/e45-local-pairwise`. TeacherQwen2.5-1.5BlokalFP16hanyatrainingfold;
32pasangan/trait,confidenceA/B0,75duaorderkonsisten,max4096tokens.
StudentE41,MSEguru+auxlogisticrankinglambda0,02temp0,25setiap4batch.
Semuaangka/model baru adaptasilokal,belumoptimumHPO/paper;acuanideChoi2026
CAnUSe,venueQ1SJR2025snapshot,fulltextbelum. E45bukanreplikasiCAnUSe.
TeacherunloadsebelumBGE/CV,5fold,25epoch/patience5,seed45–49;checkpointA/B
mentahtetap. Tanpatest/refit. ZIP04/05+manifest menambah auditTeacher/loss.
Cacheprivat dan teacherresolvedcommit dicatat;janganpushdataDrive.
BelumhasilGPU. Rincian `bukti/e45/RANCANGAN_DAN_PROVENANCE.md`.
