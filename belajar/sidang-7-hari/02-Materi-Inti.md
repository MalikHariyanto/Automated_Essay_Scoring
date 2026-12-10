# Materi inti — Ruang Belajar AES · LMF final

Materi ini memperbarui isi ruang belajar yang sama. Data dan hasil mengacu run Kode2; sidebar, timer, catatan dan mode baca tetap.


## Bab 1 — Dari masalah ke bukti

Penelitian berangkat dari masalah nyata, memakai tinjauan pustaka untuk merumuskan gap, lalu menguji solusi melalui metode yang jelas. Kesimpulan menjawab pertanyaan berdasarkan hasil pengujian.


### Masalah

Kondisi yang memerlukan perbaikan dan menjadi alasan penelitian dilakukan. Dari masalah dan gap, peneliti merumuskan pertanyaan yang bisa diuji.

Dalam penelitianmu: Fokus SI adalah kualitas informasi penilaian yang dihasilkan dari data jawaban dan skor acuan; subjektivitas guru belum diukur langsung.


### Metode

Cara memperoleh jawaban: data, rancangan pembanding, pelatihan, dan evaluasi.

Dalam penelitianmu: Pendekatan kuantitatif membandingkan S 1, S 2 dan S 3 pada split yang sama. CRISP-DM menata pemahaman masalah, data, persiapan, modeling, evaluasi dan penyajian.


### Kontribusi

Pengetahuan atau artefak yang dihasilkan penelitian dan dapat ditunjukkan buktinya. Manfaat yang diharapkan perlu dibedakan dari manfaat yang sudah diukur.

Dalam penelitianmu: Kontribusi lokal adalah evaluasi empat trait dengan error, hubungan dan agreement yang dapat ditelusuri. Keberhasilan UI tidak menggantikan validitas prediksi.


### Hubungkan ke sidang

**Mengapa penelitian ini termasuk Sistem Informasi?**

Saya meneliti pengolahan data jawaban dan skor acuan menjadi informasi penilaian empat aspek. Kualitas data, pemisahan data, keterlacakan proses dan kualitas informasi hasil menjadi fokusnya. Model mendukung proses penilaian pendidikan; Streamlit menyajikan keluaran agar dapat ditinjau pengguna.

Bukti: Bab I: tujuan dan manfaat; Bab III: data; Bab IV: evaluasi.

**Apa masalah utama penelitian Anda?**

Fokus saya adalah mengukur kesesuaian prediksi skor analitik dengan skor acuan guru pada data yang tersedia. Empat aspek dapat memiliki distribusi dan tingkat kesulitan berbeda, sehingga satu skor agregat belum menjelaskan kemampuan model per aspek. Saya tidak mengklaim inkonsistensi guru atau penghematan waktu telah terbukti tanpa pengukuran langsung.

Bukti: Rumusan masalah dan empat metrik per trait.

**Apa gap dan kontribusinya?**

Kontribusi lokalnya adalah evaluasi tiga skenario encoder pada data esai Bahasa Indonesia dengan empat target dan pembagian kelompok yang sama. Hasil memperlihatkan aspek yang lebih sulit, khususnya Organisasi, serta perlunya membaca agreement bersama error dan distribusi kategori. Klaim kebaruan universal memerlukan telaah literatur yang lebih luas.

Bukti: S1/S2/S3; tabel metrik per trait; distribusi skor.


## Bab 2 — Kenali satu baris sebelum satu model

Unit observasi proyek ini adalah satu jawaban siswa untuk satu soal. Targetnya empat skor rubrik, bukan identitas siswa.


### Input X

Pertanyaan, kunci jawaban, dan jawaban siswa; informasi yang tersedia saat model memprediksi.

Dalam penelitianmu: X adalah tiga teks: soal→kunci→jawaban siswa. ID dan sekolah dipakai untuk pengelolaan, bukan fitur encoder.


### Target y

Skor guru untuk Isi, Organisasi, Kebahasaan dan Mekanik; digunakan saat training dan evaluasi.

Dalam penelitianmu: Y terdiri atas Isi 0–4 dan Organisasi/Kebahasaan/Mekanik 0–2. Semua 2690 jawaban termasuk dua nol sah dipertahankan; nol bukan missing.


### Kelompok

Siswa serta hubungan duplikasi teks yang dipakai untuk menjaga pemisahan split, bukan fitur pemberi nilai.

Dalam penelitianmu: 269 siswa menyumbang 2690 jawaban.264 kelompok terhubung dari siswa+duplikat menjaga jawaban terkait di partisi yang sama. Development 2130, test 560.


### Hubungkan ke sidang

**Apa unit analisis dan jumlah datanya?**

Unit analisis model adalah satu jawaban esai dengan empat skor acuan. Sumber berisi 2.690 jawaban dari 269 siswa; pembagian mengelompokkan siswa dan teks duplikat agar keterkaitan jawaban tidak melintasi partisi. Banyak jawaban tidak sama dengan banyak siswa independen.

Bukti: Bundle; split manifest; 2.130 development dan 560 test.

**Mana fitur, label, parameter, dan hyperparameter?**

X mentah adalah soal, kunci, dan jawaban siswa; tokenizer lalu encoder membentuk fitur numerik. Y adalah empat skor guru untuk loss dan evaluasi. Bobot layer, ScalarMix dan alpha adalah parameter yang dipelajari; LR, dropout, rank dan seed adalah hyperparameter yang ditetapkan sebelum fit.

Bukti: pair_content_windows; Bundle.y; CommonAttentionModel; configure_scenario.

**Mengapa nilai nol dipertahankan?**

Kategori nol sah menurut rubrik yang dipakai, sehingga bukan otomatis data hilang atau kesalahan label. Semua 2.690 jawaban dipertahankan dan divalidasi terhadap domain rubrik. Dua jawaban seluruh trait nol berada pada test; dukungan nol di development tidak tersedia dan membatasi pembelajaran kategori itu.

Bukti: Rubrik 0–4 / 0–2 dan distribusi label per partisi.

**Apakah rubrik diberikan ke encoder?**

Deskriptor rubrik tidak dimasukkan ke encoder pada kode final. Rubrik menetapkan kategori, domain label, dan interpretasi skor. Guru memberi label empat trait yang dipakai sebagai target training.

Bukti: rubric_input=reference_only; raw_joint_targets.

**Bagaimana mencegah kebocoran data?**

Jawaban siswa yang sama dan teks duplikat yang terhubung ditempatkan dalam kelompok sebelum pembagian. Label guru hanya dipakai pada loss atau evaluasi, bukan input forward. Ini mengurangi kebocoran yang ditangani oleh aturan tersebut; tidak membuktikan seluruh bias atau kemiripan semantik telah dihilangkan.

Bukti: read_joint_data; split manifest; JointEngine.forward.

**Apakah skor guru pasti benar?**

Skor guru adalah acuan empiris penelitian ini. Validasi rentang dan checksum hanya memeriksa skema serta identitas versi, bukan membuktikan validitas seluruh penilaian. Reliabilitas antar-guru belum diukur, sehingga harus dicatat sebagai keterbatasan.

Bukti: Validasi label dan batas penelitian.


## Bab 3 — Peta relasi data

Database mengelola data dengan skema, integritas dan akses. Excel dan DataFrame adalah bentuk penyimpanan atau pengolahan, bukan otomatis DBMS.


### Primary key

Nilai unik dan tidak kosong yang mengidentifikasi satu baris.

Dalam penelitianmu: Satu baris adalah jawaban terhadap soal; ID siswa saja tidak cukup menjadi kunci jawaban. Skema database adalah ilustrasi untuk integritas, bukan DBMS yang diimplementasikan.


### Foreign key

Kolom yang merujuk kunci pada tabel lain untuk menjaga hubungan.

Dalam penelitianmu: Relasi jawaban–siswa–soal membantu penelusuran asal label dan teks. Kelompok split dapat menyambungkan siswa melalui duplikat; kelompok bukan fitur.


### Constraint

Aturan integritas, misalnya UNIQUE(siswa, soal). Validasi Python tidak otomatis menjadi constraint DBMS.

Dalam penelitianmu: Cek rentang/integer/finite label dan versi berkas. Constraint dan checksum tidak membuktikan semua skor guru benar atau reliabilitas antar-guru.


### Hubungkan ke sidang

**Apa unit analisis dan jumlah datanya?**

Unit analisis model adalah satu jawaban esai dengan empat skor acuan. Sumber berisi 2.690 jawaban dari 269 siswa; pembagian mengelompokkan siswa dan teks duplikat agar keterkaitan jawaban tidak melintasi partisi. Banyak jawaban tidak sama dengan banyak siswa independen.

Bukti: Bundle; split manifest; 2.130 development dan 560 test.

**Bagaimana mencegah kebocoran data?**

Jawaban siswa yang sama dan teks duplikat yang terhubung ditempatkan dalam kelompok sebelum pembagian. Label guru hanya dipakai pada loss atau evaluasi, bukan input forward. Ini mengurangi kebocoran yang ditangani oleh aturan tersebut; tidak membuktikan seluruh bias atau kemiripan semantik telah dihilangkan.

Bukti: read_joint_data; split manifest; JointEngine.forward.

**Apakah skor guru pasti benar?**

Skor guru adalah acuan empiris penelitian ini. Validasi rentang dan checksum hanya memeriksa skema serta identitas versi, bukan membuktikan validitas seluruh penilaian. Reliabilitas antar-guru belum diukur, sehingga harus dicatat sebagai keterbatasan.

Bukti: Validasi label dan batas penelitian.


## Bab 4 — Belajar pola, lalu uji generalisasi

Machine learning mempelajari parameter dari contoh. Generalisasi adalah kemampuan pada data yang tidak digunakan untuk menyesuaikan parameter atau memilih resep.


### Parameter

Bobot model yang diperbarui optimizer, misalnya matriks Linear.

Dalam penelitianmu: Bobot Linear, attention, ScalarMix/gamma dan alpha LMF merupakan parameter trainable. Backbone BGE frozen, RoBERTa S 1/S 3 fine-tuned.


### Hyperparameter

Pengaturan seperti learning rate, dropout dan batch; ditentukan atau dicari melalui development.

Dalam penelitianmu: Seed 42, rank 4, hidden 256, dropout 0,30, LRencoder 5 e−6/modul 1 e−4 dan aturan epoch adalah hyperparameter sebelum fit; ini bukan tensor bobot.


### Generalisasi

Kinerja pada kondisi yang belum dipakai mengoptimalkan model; harus dijelaskan sesuai protokol.

Dalam penelitianmu: Generalisasi dinilai pada data yang tidak dipakai melatih contoh terkait. Test historis pernah diamati, satu seed, dan belum ada validasi sekolah/prompt baru.


### Hubungkan ke sidang

**Mana fitur, label, parameter, dan hyperparameter?**

X mentah adalah soal, kunci, dan jawaban siswa; tokenizer lalu encoder membentuk fitur numerik. Y adalah empat skor guru untuk loss dan evaluasi. Bobot layer, ScalarMix dan alpha adalah parameter yang dipelajari; LR, dropout, rank dan seed adalah hyperparameter yang ditetapkan sebelum fit.

Bukti: pair_content_windows; Bundle.y; CommonAttentionModel; configure_scenario.

**Kalau penelitian diulang, apakah hasil sama?**

Source, split, seed, konfigurasi, revision encoder dan checksum membantu reproduksi. GPU, library dan operasi numerik tetap dapat menyebabkan variasi. Saya menyediakan identitas run dan checkpoint, tetapi belum mengukur variasi banyak seed.

Bukti: configuration.json; split; complete.json.


## Bab 5 — Dari tabel ke tensor

Tensor adalah array numerik dengan shape dan dtype. MLP mengubah fitur melalui lapisan Linear serta aktivasi untuk mempelajari hubungan dengan target.


### Shape

Ukuran setiap sumbu; [B,4] berarti B jawaban dengan empat keluaran.

Dalam penelitianmu: Target/prediksi berbentuk[N,4]. FiturS 1[N,4,768], S 2[N,4,1024], S 3[N,4,1024]; dimensi 4 adalah trait, bukan empat siswa.


### Linear

Transformasi y = xW + b; ukuran input dan output menentukan bentuk matriks bobot.

Dalam penelitianmu: Setiap trait mempunyai MLP: fitur→Linear 256→GELU→dropout 0,30→Linear 1. Bobot empat MLP berbeda; pola hidden/output sama, lebar input mengikuti fitur.


### Aktivasi

Fungsi nonlinier seperti GELU; memungkinkan model mempelajari hubungan di luar satu transformasi linear.

Dalam penelitianmu: GELU dipakai pada hidden; output regresi linear tanpa sigmoid. Loss memakai skor normalisasi, lalu inferensi dikembalikan ke skala rubrik.


### Hubungkan ke sidang

**Mana fitur, label, parameter, dan hyperparameter?**

X mentah adalah soal, kunci, dan jawaban siswa; tokenizer lalu encoder membentuk fitur numerik. Y adalah empat skor guru untuk loss dan evaluasi. Bobot layer, ScalarMix dan alpha adalah parameter yang dipelajari; LR, dropout, rank dan seed adalah hyperparameter yang ditetapkan sebelum fit.

Bukti: pair_content_windows; Bundle.y; CommonAttentionModel; configure_scenario.

**Mengapa empat MLP dan tanpa sigmoid?**

Setiap trait memiliki bobot MLP sendiri: fitur→256→GELU→dropout→Linear1. Output linear digunakan untuk regresi empat target; GELU adalah aktivasi hidden, bukan pengganti fungsi output. Skor kontinu di luar domain tetap dihitung pada RMSE/Pearson; salinannya dipotong untuk kategorisasi.

Bukti: CommonAttentionModel.forward; four_metrics.

**Bagaimana label memengaruhi pembelajaran?**

Empat skor guru dinormalisasi menurut rentang rubrik dan dibandingkan dengan empat prediksi melalui MSE. Backward menghitung gradien dan AdamW memperbarui parameter trainable. Nilai guru tidak disisipkan sebagai petunjuk pada input inferensi.

Bukti: raw_joint_targets; joint_loss; loss.backward.


## Bab 6 — Teks menjadi representasi

Tokenizer mengubah teks menjadi ID token. Transformer menggunakan attention untuk mempelajari hubungan token dan menghasilkan representasi kontekstual.


### Token

Unit tokenizer: bisa kata, bagian kata, tanda baca atau simbol; bukan selalu satu kata.

Dalam penelitianmu: S 1 tokenizer RoBERTa saja; S 2 BGE saja; S 3 kedua jalur masing-masing. Window 512/1024 termasuk specialtoken, overlap 128; tiga teks dibaca sebagai satu urutan.


### Attention mask

Penanda token yang boleh diperhatikan, termasuk pembedaan padding dan isi untuk operasi terkait.

Dalam penelitianmu: attention_mask membuang padding dari komputasi yang relevan; mask soal untuk query dan mask jawaban untuk key/value berbeda dari label guru.


### Encoder

Jaringan yang mengubah urutan token menjadi vektor. RoBERTa dan BGE sama-sama encoder teks kontekstual.

Dalam penelitianmu: RoBERTa menghasilkan 768 fitur/token; BGE 1024. BGEbackbone frozen, tetapi ScalarMix dan attention di atas hidden states BGE tetap dilatih; teks rubrik tidak dienkode.


### Hubungkan ke sidang

**Apa perbedaan tiga skenario?**

S1 menggunakan tokenizer dan encoder Indonesian RoBERTa; S2 menggunakan BGE-M3 frozen; S3 menjalankan kedua jalur kemudian residual LMF. Ketiganya memakai ScalarMix, prompt attention, pooling rata-rata dan empat MLP dengan output linear. Lebar input MLP mengikuti dimensi fitur tiap skenario.

Bukti: JointEngine; LayerTokenPooling; CommonAttentionModel.

**Bagaimana tokenisasi esai panjang?**

Tiga teks digabung berurutan soal→kunci→jawaban, lalu tiap jalur memakai tokenizer sendiri. Window RoBERTa maksimal 512 dan BGE 1.024 token, overlap 128, termasuk special token. Mean antarwindow menggabungkan fitur; ini tidak memberi attention global langsung ke seluruh esai.

Bukti: pair_content_windows; pooled_role.


## Bab 7 — Dua jalur bertemu, empat trait dinilai

S3 menggabungkan representasi RoBERTa dengan fitur BGE yang diproyeksikan. Jalur per trait mempelajari representasi untuk aspek rubrik yang berbeda.


### ScalarMix

Campuran beberapa hidden layer Transformer dengan bobot yang dipelajari; berbeda dari multi-head attention.

Dalam penelitianmu: ScalarMix per trait mempelajari empat bobot layer terakhir dan gamma:20 parameter per encoder,40 pada S 3. Promptattention query/key 64 aktif pada semua trait termasuk Organisasi.


### Fusion

Penggabungan fitur melalui concat internal ditambah residual low-rank LMF.

Dalam penelitianmu: S 3: concat(R 768,Bprojection 256)+alpha×LMF(rank 4). Interaksi 1024 dinormalisasiL 2×32. Alphaawal 0 trainable tanpa batas sigmoid; concat adalah operasi internal model final.


### Head trait

Empat MLP beroutput linear, masing-masing untuk satu trait.

Dalam penelitianmu: Mean CLS dan konteks antarwindow → empat hidden 256/GELU → residual prompt dan intertrait attention tiga trait lain → empat Linear 1. Tidak ada head/loss subtotal.


### Hubungkan ke sidang

**Apakah ada tiga encoder atau model penilai ketiga?**

Ada dua jenis encoder pada S3: RoBERTa dan BGE-M3. LMF bekerja setelah fitur terbentuk dan bukan tokenizer atau encoder ketiga. Empat head memetakan fitur menjadi empat skor.

Bukti: Fusion setelah proyeksi BGE 1024→256 dan RoBERTa 768.

**Bagaimana rumus residual LMF?**

Fitur dasar dibentuk concat(R768,B256). Faktor low-rank mempelajari interaksi kedua fitur dengan rank 4, menghasilkan 1.024 dimensi yang dinormalisasi L2 dan dikali 32. Hasil akhirnya concat ditambah alpha kali interaksi; alpha merupakan skalar trainable awal nol.

Bukti: ResidualLowRankFusion.forward.

**Mengapa concat masih ada?**

Concatenation merupakan operasi internal fitur dasar pada residual LMF final. Menjelaskan operasi tersebut diperlukan untuk membaca forward. Penelitian yang disajikan tetap tiga skenario S1/S2/S3, tanpa analisis varian pembanding keempat.

Bukti: ResidualLowRankFusion.forward; keputusan naskah 10 Desember.

**Apa fungsi alpha dan berapa hasilnya?**

Alpha mengalikan kontribusi residual LMF dan ikut dilatih, tanpa batas sigmoid. Nilai EMA refit S3 yang diaudit sekitar −0,0000988588; tanda negatif sah pada rumus residual. Besarnya alpha saja tidak menjadi ukuran kausal kepentingan encoder.

Bukti: Konfigurasi dan bobot agregat run; tidak mengubah alpha memakai test.

**Mengapa empat MLP dan tanpa sigmoid?**

Setiap trait memiliki bobot MLP sendiri: fitur→256→GELU→dropout→Linear1. Output linear digunakan untuk regresi empat target; GELU adalah aktivasi hidden, bukan pengganti fungsi output. Skor kontinu di luar domain tetap dihitung pada RMSE/Pearson; salinannya dipotong untuk kategorisasi.

Bukti: CommonAttentionModel.forward; four_metrics.

**Apa yang dilatih jika BGE frozen?**

Bobot backbone BGE tidak diperbarui. ScalarMix, attention, proyeksi, normalisasi dan MLP di atas representasinya tetap menerima pembaruan loss. Pada S3, RoBERTa juga di-fine-tune.

Bukti: Optimizer groups dan requires_grad.

**Apa ScalarMix, prompt attention dan intertrait attention?**

ScalarMix mempelajari bobot empat layer terakhir per trait. Prompt attention menggunakan representasi soal untuk membobot token jawaban. Intertrait attention menghubungkan hidden tiap trait dengan tiga trait lain sebelum output; ketiganya berbeda fungsi.

Bukti: LayerTokenPooling.forward dan CommonAttentionModel.forward.


## Bab 8 — Satu siklus training

Loss mengukur tujuan optimasi; backward menghitung gradien; optimizer memperbarui parameter. Validation memilih checkpoint tanpa memperbarui bobot dari label validasinya.


### Loss

Fungsi yang diminimalkan; berbeda dari semua metrik yang sekadar dilaporkan.

Dalam penelitianmu: Loss adalah mean squared error empat target normalisasi 0–1: Isi/4, trait lain/2. Skor guru dipakai sesudah forward; tidak masuk input encoder.


### Learning rate

Ukuran langkah pembaruan; warmup dan scheduler mengubahnya sepanjang training.

Dalam penelitianmu: AdamW: RoBERTa 5 e−6, modul 1 e−4, weightdecay 0,03 (alpha 0), batch 8/micro 1, warmup 0,10, clip 1; max 25/patience 5.


### EMA

Rata-rata bergerak bobot untuk evaluasi/inferensi; bukan menambah contoh atau mengubah label.

Dalam penelitianmu: Online diupdate optimizer; EMA max 0,99/offset 10 pada update berhasil untuk validasi/inferensi. Bestepoch minimum RMSE normalisasi pooled 4 trait. Refit ceil median: aktualS 1=5,S 2=10,S 3=4.


### Hubungkan ke sidang

**Apa beda CV, OOF, refit dan test?**

Lima CV melatih dan memvalidasi model pada development; setiap jawaban menjadi validasi sekali sehingga membentuk prediksi OOF. Best epoch lima fold menentukan jumlah epoch refit pada seluruh development. Model refit lalu menghasilkan prediksi test terpisah.

Bukti: train_joint; run_cross_validation; selection_score.

**Mengapa split bukan tepat 80:20?**

Pembagian dilakukan atas kelompok terkait, bukan tiap baris secara bebas. Karena ukuran kelompok berbeda, hasilnya 2.130 development dan 560 test. Tujuannya menjaga pemisahan kelompok, bukan memaksakan jumlah baris tepat 80:20.

Bukti: split manifest seed 42.

**Bagaimana label memengaruhi pembelajaran?**

Empat skor guru dinormalisasi menurut rentang rubrik dan dibandingkan dengan empat prediksi melalui MSE. Backward menghitung gradien dan AdamW memperbarui parameter trainable. Nilai guru tidak disisipkan sebagai petunjuk pada input inferensi.

Bukti: raw_joint_targets; joint_loss; loss.backward.

**Apa fungsi EMA dan best epoch?**

Online menerima pembaruan optimizer, sedangkan EMA merata-ratakan bobot pada update berhasil. Validasi EMA memilih best epoch berdasarkan RMSE normalisasi gabungan empat trait. Jumlah epoch refit adalah ceil median best epoch lima fold; aktual S1=5, S2=10 dan S3=4.

Bukti: train_joint; EMA; pemilihan epoch.


## Bab 9 — Error, hubungan, dan kesepakatan

RMSE mengukur besar kesalahan kontinu. Pearson mengukur hubungan linear. QWK dan AC2 mengukur kesepakatan kategori dengan koreksi peluang yang berbeda.


### RMSE / NRMSE

RMSE dalam poin rubrik; NRMSE = RMSE / (maks−min). Nilai kecil lebih baik.

Dalam penelitianmu: RMSE poin rubrik dan NRMSE=RMSE/rentang adalah ukuran error kontinu. RentangIsi 4 dan lainnya 2. RMSE gabungan normalisasi untuk pemilihan epoch berbeda dari mean empat RMSE.


### Pearson

Hubungan linear dua deret skor. Korelasi tinggi tidak menjamin prediksi tepat pada skala yang sama.

Dalam penelitianmu: Pearson memakai prediksi kontinu tanpa clip dan mengukur hubungan linear, bukan persentase benar. Korelasi tinggi dapat tetap disertai bias skala.


### QWK / AC2

Koefisien agreement, bukan persentase jawaban benar; dipengaruhi kategori dan distribusi dengan cara berbeda.

Dalam penelitianmu: QWK/AC 2 memakai kategori terdekat setelahclip salinan, tieskebawah. Macro adalah mean empat koefisien pertrait. AC 2 model–guru tidak membuktikan reliabilitas antar-guru.


### Hubungkan ke sidang

**Mengapa AC2 tinggi tetapi QWK lebih rendah?**

Keduanya mengoreksi peluang kesepakatan dengan cara berbeda sehingga sensitif terhadap distribusi kategori secara berbeda. Dominasi kategori mayoritas dapat menghasilkan banyak tebakan benar dengan diskriminasi kategori minoritas rendah. Saya melihat baseline, distribusi prediksi, confusion matrix dan error sebelum menyimpulkan.

Bukti: Baseline, distribusi, QWK dan AC2 per trait.

**Apa makna QWK nol?**

QWK nol berarti ketidaksepakatan berbobot setara dengan harapan berdasarkan marginalnya. Model yang selalu memilih satu kategori dapat memperoleh QWK nol walaupun kategori mayoritas sering benar. Periksa variasi kategori prediksi sebelum menyimpulkan penyebabnya.

Bukti: Definisi QWK dan confusion matrix.

**Apakah AC2 memerlukan dua guru?**

Perhitungan agreement memerlukan sedikitnya dua rangkaian penilaian pada objek yang sama. Pada evaluasi model, rangkaian skor guru dan kategori prediksi model dapat dibandingkan. Ini tidak mengukur reliabilitas antar-guru jika hanya satu rangkaian skor acuan manusia tersedia.

Bukti: Pasangan kategori guru–model pada Excel04.

**Berapa prediksi yang benar?**

S3 test: 324 dari 560 jawaban memiliki seluruh empat kategori benar sekaligus, sekitar 57,86%. Jika setiap trait dihitung sebagai satu keputusan, 1.914 dari 2.240 keputusan benar, sekitar 85,45%. Penyebut dan definisinya berbeda; keduanya bukan nilai QWK.

Bukti: Exact-category accuracy TEST saja.

**Mengapa metrik total tidak dipakai?**

Tujuannya penilaian multi-trait, sehingga tiap aspek dievaluasi pada domain rubrik masing-masing. Ringkasan QWK adalah rata-rata QWK empat trait, bukan QWK atas penjumlahan skor atau label yang diratakan. Jumlah skor hanya informasi tambahan dan tidak memiliki head/loss sendiri.

Bukti: four_metrics dan macro.


## Bab 10 — Baca angka dengan identitasnya

Satu angka baru bermakna jika dataset, kandidat, stage, unit evaluasi dan sumbernya jelas. OOF yang dipakai memilih kandidat berbeda dari test.


### OOF

Prediksi validation yang digabung dari fold; tiap jawaban diprediksi model yang tidak melatihnya pada fold tersebut.

Dalam penelitianmu: OOF 2130 adalah prediksi validasi gabungan dari lima model yang tidak melatih contoh terkait. TRAINfinal insample tidak setara dengan OOF/test 560.


### Post-selection

OOF yang dipakai memilih resep sudah terlibat seleksi; jangan menyebutnya validasi independen bebas optimasi.

Dalam penelitianmu: TestS 3: macroRMSE 0,319913/Pearson 0,524900/QWK 0,441157/AC 2 0,970685. S 1 QWK 0,440312,S 2 QWK 0,352356. Satu seed tidak membuktikan keunggulan signifikan.


### Trade-off

Peningkatan satu metrik atau kelas dapat disertai penurunan yang lain.

Dalam penelitianmu: S 3 semua 4 traitbenar 324/560=57,86%; keputusantraitbenar 1914/2240=85,45%. QWKOrg 0,260806,Isi 0,519753,Bahasa 0,334008,Mekanik 0,650061; dukungan kelas perlu diperiksa.


### Hubungkan ke sidang

**Apa hasil utama S3?**

Pada 560 jawaban test, macro QWK S3 sekitar 0,441157; RMSE 0,319913 poin rubrik; Pearson 0,524900; AC2 0,970685. Masing-masing macro adalah rata-rata empat metrik trait. Angka itu harus dibaca bersama dukungan kategori dan error, bukan disebut 97% akurasi.

Bukti: Ringkasan_Penelitian.xlsx dan Excel04 S3.

**Apakah S3 pasti paling bagus?**

S3 mempunyai QWK nominal 0,441157, sangat dekat dengan S1 0,440312; S2 0,352356. S1 memiliki RMSE sedikit lebih kecil. Satu seed tanpa uji inferensial tidak mendukung klaim keunggulan konsisten atau signifikan.

Bukti: Metrik test S1/S2/S3.

**Berapa prediksi yang benar?**

S3 test: 324 dari 560 jawaban memiliki seluruh empat kategori benar sekaligus, sekitar 57,86%. Jika setiap trait dihitung sebagai satu keputusan, 1.914 dari 2.240 keputusan benar, sekitar 85,45%. Penyebut dan definisinya berbeda; keduanya bukan nilai QWK.

Bukti: Exact-category accuracy TEST saja.

**Mengapa Organisasi paling sulit?**

QWK Organisasi S3 sekitar 0,260806, lebih rendah dari Isi 0,519753, Kebahasaan 0,334008 dan Mekanik 0,650061. Distribusi label dan pemisahan kategori perlu diperiksa untuk menjelaskan pola itu. Saya belum menyimpulkan penyebab kausal atau menyalahkan encoder tanpa eksperimen pendukung.

Bukti: Metrik per trait dan confusion matrix S3.

**Apa nilai signifikan dari penelitian?**

Secara substantif, penelitian menunjukkan kualitas prediksi berbeda menurut trait dan metrik, sehingga persentase kategori benar saja belum cukup. Saya tidak menyatakan signifikansi statistik karena belum melakukan uji yang mendukung klaim itu. Manfaatnya adalah evaluasi yang lebih dapat ditelusuri untuk penggunaan penilaian.

Bukti: Temuan dan batas klaim Bab IV–V.

**Apakah hasil bisa digeneralisasi ke sekolah atau prompt baru?**

Belum dapat disimpulkan. Evaluasi ini memakai pembagian kelompok pada dataset yang tersedia, bukan rancangan khusus leave-one-school-out atau cross-prompt. Pengujian eksternal diperlukan untuk klaim konteks baru.

Bukti: Desain split dan keterbatasan.


## Bab 11 — Jawab sidang dengan bukti

Jawaban sidang yang kuat menghubungkan pertanyaan, alasan, keputusan penelitian, dan bukti yang benar-benar tersedia.


### Klaim

Pernyataan spesifik yang menjawab pertanyaan penguji.

Dalam penelitianmu: Mulai jawaban dari klaim yang memang dapat dibuktikan: unit analisis, split, arsitektur atau temuan numerik. Hindari klaim otomatisasi menghilangkan subjektivitas.


### Alasan

Penjelasan mengapa keputusan metode sesuai tujuan dan batas data.

Dalam penelitianmu: Berikan alasan sesuai objek: data skor numerik memerlukan evaluasi kuantitatif; representasi teks dan LMF adalah pilihan model yang harus diuji.


### Bukti & batas

Artefak atau hasil pendukung, berikut hal yang belum dapat disimpulkan.

Dalam penelitianmu: Buka tabel metrik/manifest/fungsi yang relevan, lalu nyatakan batas. Bila bukti belum ada, sampaikan belum dievaluasi; jangan mengarang jawaban.


### Hubungkan ke sidang

**Mengapa teori yang dipakai tidak semuanya?**

Saya memilih teori sesuai fungsi: encoder untuk representasi teks, LMF untuk interaksi fitur, dan teori evaluasi untuk membaca kualitas prediksi. Literatur LLM atau lintas prompt memberi konteks, tetapi metode tersebut tidak otomatis menjadi operasi di kode saya. Setiap klaim harus merujuk teori yang memang mendukungnya.

Bukti: Bab II dan asal teknologi di lampiran.

**Mengapa metode ini, bukan metode lain?**

Pilihan dua representasi dan residual LMF adalah rancangan untuk mempelajari interaksi fitur pada tugas empat trait. Kelayakannya dinilai dari eksperimen, bukan hanya karena metode berbeda dari penelitian lain. Hasil yang ada belum membuktikan LMF unggul konsisten atas semua alternatif.

Bukti: Arsitektur final dan hasil S1/S2/S3.

**Apa nilai signifikan dari penelitian?**

Secara substantif, penelitian menunjukkan kualitas prediksi berbeda menurut trait dan metrik, sehingga persentase kategori benar saja belum cukup. Saya tidak menyatakan signifikansi statistik karena belum melakukan uji yang mendukung klaim itu. Manfaatnya adalah evaluasi yang lebih dapat ditelusuri untuk penggunaan penilaian.

Bukti: Temuan dan batas klaim Bab IV–V.

**Referensi mana yang paling relevan?**

Sumber multi-trait menjelaskan penilaian analitik dan relasi trait; LMF menjelaskan prinsip faktorisasi interaksi; sumber evaluasi menjelaskan agreement dan error. Saya harus membedakan adaptasi lokal dari metode asli paper. Status tahun dan indeks jurnal dicocokkan dengan audit sitasi yang masih memerlukan bukti kuartil.

Bukti: Daftar pustaka dan audit indeks; jangan menyebut semua telah terverifikasi.

**Bagian mana AI digunakan?**

Jelaskan penggunaan yang benar-benar dilakukan: bantuan kode, penyusunan materi belajar, perapian naskah atau pencarian awal referensi jika memang digunakan. Tunjukkan pemeriksaan source, hasil dan referensi yang sudah dilakukan. Jangan mengaku seluruh analisis ditulis sendiri atau seluruh sitasi diverifikasi bila bukti belum ada.

Bukti: Riwayat penggunaan alat dan verifikasi aktual penulis.

**Bagaimana menjawab saat tidak tahu?**

Minta pertanyaan diperjelas, lalu nyatakan bagian yang didukung data. Contoh: Untuk pengaruh kausal LMF terhadap Organisasi saya belum memiliki bukti terisolasi; yang dapat saya tunjukkan adalah metrik dan distribusi prediksi pada evaluasi ini. Catat saran penguji untuk revisi yang dapat dibuktikan.

Bukti: Tunjukkan tabel/fungsi, jangan mengarang.


## Bab 12 — Bangun cerita presentasi

Presentasi menghubungkan masalah nyata, research gap, solusi yang diusulkan, pertanyaan pengujian, metode, hasil dan simpulan. Setiap bagian mempunyai fungsi dalam argumen penelitian.


### Alur sistem

Bagaimana data diproses menjadi prediksi; bedakan training dan inferensi.

Dalam penelitianmu: Cerita presentasi: kebutuhan informasi penilaian→data/label→split→S 1/S 2/S 3→metrik→temuan/batas. Streamlit hanya penyajian pendukung.


### Slide hasil

Tabel/grafik dengan kandidat, stage, unit dan metrik yang dinyatakan jelas.

Dalam penelitianmu: Utamakan 560 test dan hasil empattrait. Perlihatkan confusion dan baseline agar accuracy 85,45% tidak dibaca terlepas dari ketimpangan kategori.


### Lampiran bukti

Rubrik, manifest, kode, contoh sintetis, dan hasil agregat untuk menjawab pertanyaan lanjutan.

Dalam penelitianmu: Siapkan rumus, checksum, riwayatCV/refit, kamusdata dan sumber referensi. Naskah terbaru direvisi pengguna sendiri; jangan merujuk nomorhalaman versiAI lama.


### Hubungkan ke sidang

**Apa masalah utama penelitian Anda?**

Fokus saya adalah mengukur kesesuaian prediksi skor analitik dengan skor acuan guru pada data yang tersedia. Empat aspek dapat memiliki distribusi dan tingkat kesulitan berbeda, sehingga satu skor agregat belum menjelaskan kemampuan model per aspek. Saya tidak mengklaim inkonsistensi guru atau penghematan waktu telah terbukti tanpa pengukuran langsung.

Bukti: Rumusan masalah dan empat metrik per trait.

**Apa gap dan kontribusinya?**

Kontribusi lokalnya adalah evaluasi tiga skenario encoder pada data esai Bahasa Indonesia dengan empat target dan pembagian kelompok yang sama. Hasil memperlihatkan aspek yang lebih sulit, khususnya Organisasi, serta perlunya membaca agreement bersama error dan distribusi kategori. Klaim kebaruan universal memerlukan telaah literatur yang lebih luas.

Bukti: S1/S2/S3; tabel metrik per trait; distribusi skor.

**Apa hasil utama S3?**

Pada 560 jawaban test, macro QWK S3 sekitar 0,441157; RMSE 0,319913 poin rubrik; Pearson 0,524900; AC2 0,970685. Masing-masing macro adalah rata-rata empat metrik trait. Angka itu harus dibaca bersama dukungan kategori dan error, bukan disebut 97% akurasi.

Bukti: Ringkasan_Penelitian.xlsx dan Excel04 S3.

**Apakah S3 pasti paling bagus?**

S3 mempunyai QWK nominal 0,441157, sangat dekat dengan S1 0,440312; S2 0,352356. S1 memiliki RMSE sedikit lebih kecil. Satu seed tanpa uji inferensial tidak mendukung klaim keunggulan konsisten atau signifikan.

Bukti: Metrik test S1/S2/S3.

**Apakah aplikasi sudah terintegrasi penuh?**

Source UI dan kontrak loader tersedia serta UI sudah diuji secara teknis. Pemuatan checkpoint privat, parity empat skor dengan notebook dan deployment aktif belum terverifikasi dalam catatan yang tersedia. Saya membatasi klaim aplikasi pada bukti yang sudah diuji.

Bukti: SERAH_TERIMA_AI.md 10 Desember 2026.


## Bab 13 — Dari literatur ke keputusan metode

Tinjauan pustaka menyintesis apa yang diketahui, bagaimana buktinya diperoleh, dan bagian yang masih perlu diuji pada konteks penelitian.


### Teori

Kerangka untuk menjelaskan konsep dan hubungan; tidak sama dengan daftar teknologi.

Dalam penelitianmu: Teori dipilih menurut fungsi: NLP/encoder untuk fitur; LMF untuk interaksi; evaluasi untuk error/agreement. Adaptasi dua encoder teks bukan bukti resep multimodal asli disalin utuh.


### Studi terdahulu

Penelitian beserta data, metode, protokol, hasil dan batasnya.

Dalam penelitianmu: ProTACT dan TRATES relevan pada multi-trait tetapi loss/protokol/rubrik mereka tidak otomatis dipakai. Tidak menyajikan varian S 3 Concat sebagai eksperimen tambahan.


### Provenance

Jejak asal angka, metode dan keputusan lokal sehingga pembaca dapat memeriksanya.

Dalam penelitianmu: Paperutama ditargetkan 2022–2026/SINTA 1–2 atau ScopusQ 1–Q 3; teori≤20 tahun, minimal 5 buku termasukSugiyono. Kuartil belum semua terverifikasi; modelcard/prosiding/preprint diberi jenis sebenarnya.


### Hubungkan ke sidang

**Mengapa teori yang dipakai tidak semuanya?**

Saya memilih teori sesuai fungsi: encoder untuk representasi teks, LMF untuk interaksi fitur, dan teori evaluasi untuk membaca kualitas prediksi. Literatur LLM atau lintas prompt memberi konteks, tetapi metode tersebut tidak otomatis menjadi operasi di kode saya. Setiap klaim harus merujuk teori yang memang mendukungnya.

Bukti: Bab II dan asal teknologi di lampiran.

**Mengapa metode ini, bukan metode lain?**

Pilihan dua representasi dan residual LMF adalah rancangan untuk mempelajari interaksi fitur pada tugas empat trait. Kelayakannya dinilai dari eksperimen, bukan hanya karena metode berbeda dari penelitian lain. Hasil yang ada belum membuktikan LMF unggul konsisten atas semua alternatif.

Bukti: Arsitektur final dan hasil S1/S2/S3.

**Referensi mana yang paling relevan?**

Sumber multi-trait menjelaskan penilaian analitik dan relasi trait; LMF menjelaskan prinsip faktorisasi interaksi; sumber evaluasi menjelaskan agreement dan error. Saya harus membedakan adaptasi lokal dari metode asli paper. Status tahun dan indeks jurnal dicocokkan dengan audit sitasi yang masih memerlukan bukti kuartil.

Bukti: Daftar pustaka dan audit indeks; jangan menyebut semua telah terverifikasi.


## Bab 14 — Telusuri satu jawaban dari awal ke akhir

Penguasaan terpadu berarti dapat menjelaskan data, perhitungan, kode dan hasil pada satu contoh tanpa mencampur target dengan input.


### Audit data

Periksa kunci siswa-soal, teks, rubrik dan kelompok sebelum memeriksa model.

Dalam penelitianmu: Audit dimulai dari identitasversi, pasanganfitur–label dan kategori nol yang sah. Teks/identitas siswa tetap privat.


### Audit kode

Telusuri fungsi yang benar-benar dijalankan; definisi diwarisi belum tentu aktif.

Dalam penelitianmu: Cocokkan tokenizer/revision/forward, sourceSHA dan checkpoint. Sourcefinalfa 7 f 6245… adalah Kode 2, bukan E 48 lama.


### Audit klaim

Cocokkan angka presentasi ke kandidat, split, stage dan artefak aslinya.

Dalam penelitianmu: Tautkan simpulan ke metrikpertrait, unit dan batas. Integrasi modelprivat/parity/deployment aplikasi belum terbukti dari QA UI; hindari klaimoperasional.


### Hubungkan ke sidang

**Bagian mana AI digunakan?**

Jelaskan penggunaan yang benar-benar dilakukan: bantuan kode, penyusunan materi belajar, perapian naskah atau pencarian awal referensi jika memang digunakan. Tunjukkan pemeriksaan source, hasil dan referensi yang sudah dilakukan. Jangan mengaku seluruh analisis ditulis sendiri atau seluruh sitasi diverifikasi bila bukti belum ada.

Bukti: Riwayat penggunaan alat dan verifikasi aktual penulis.

**Kalau penelitian diulang, apakah hasil sama?**

Source, split, seed, konfigurasi, revision encoder dan checksum membantu reproduksi. GPU, library dan operasi numerik tetap dapat menyebabkan variasi. Saya menyediakan identitas run dan checkpoint, tetapi belum mengukur variasi banyak seed.

Bukti: configuration.json; split; complete.json.

**Apa yang diperbaiki jika ada waktu satu bulan?**

Prioritasnya evaluasi eksternal yang belum sering diamati, pemeriksaan label bersama ahli, dan pengukuran variasi seed. Untuk aplikasi, perlu parity notebook, pengujian file nyata dan kinerja. Perubahan resep model harus dievaluasi pada development, bukan dipilih dari hasil test lama.

Bukti: Batas penelitian dan pekerjaan lanjutan.

**Apakah aplikasi sudah terintegrasi penuh?**

Source UI dan kontrak loader tersedia serta UI sudah diuji secara teknis. Pemuatan checkpoint privat, parity empat skor dengan notebook dan deployment aktif belum terverifikasi dalam catatan yang tersedia. Saya membatasi klaim aplikasi pada bukti yang sudah diuji.

Bukti: SERAH_TERIMA_AI.md 10 Desember 2026.
