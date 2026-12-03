# Materi inti skripsi AES dan persiapan sidang

Bahan belajar ini mengikuti artefak repo dan keputusan chat sampai 3 Des 2026. Ini bukan revisi otomatis naskah dan bukan kutipan Instagram/YouTube. Materi umum dibedakan dari fakta proyek. Istilah baru diperkenalkan dengan arti dan contoh, kemudian dihubungkan ke kode E50.

## Bab 1 — Penelitian, skripsi, masalah, kontribusi

Penelitian adalah proses menjawab pertanyaan secara sistematis dengan bukti dan metode yang dapat diperiksa. Skripsi adalah karya ilmiah akademik untuk memenuhi persyaratan program sarjana sesuai aturan kampus, biasanya disusun melalui penelitian atau bentuk tugas akhir yang diizinkan. Tidak semua kegiatan penelitian otomatis menjadi skripsi: perlu kesesuaian lingkup, pembimbingan, prosedur, etika, penulisan dan penilaian akademik. Sebaliknya, skripsi sarjana tidak selalu diwajibkan menciptakan algoritma yang belum pernah ada; ketentuan program studi menentukan tingkat kontribusinya.

Masalah praktis ialah kebutuhan dalam kegiatan nyata, misalnya meninjau jawaban esai secara konsisten. Masalah penelitian ialah pertanyaan yang perlu diuji, misalnya apakah kombinasi dua representasi teks menghasilkan kesesuaian per trait yang lebih baik daripada masing-masing sistem. Tujuan adalah pekerjaan untuk menjawabnya: membandingkan dan menganalisis pola kesalahan. Manfaat adalah kegunaan yang diharapkan. Jangan mengubah manfaat yang belum diukur menjadi hasil: penelitian ini belum mengukur penghematan waktu guru atau peningkatan kemampuan menulis siswa.

Identitas proyek: AES Bahasa Indonesia dengan masukan pertanyaan, jawaban referensi dan jawaban siswa; target skor guru untuk Isi, Organisasi, Kebahasaan, Mekanik. S1 RoBERTa fine-tuned, S2 BGE frozen dengan head terlatih, S3 gabungan. Eksperimen terbaru menambah head subtotal yang targetnya jumlah empat trait, bukan penilaian holistik guru yang independen. Pertanyaan ilmiah utamanya perbandingan sistem dan pola kesalahan per dimensi, bukan kewajiban S3 menang.

Gap bukan sekadar kalimat 'belum ada yang meneliti'. Susun bukti: apa yang sudah dilakukan paper, dalam bahasa/dataset/rubrik/protokol apa, apa yang belum dijawab dalam lingkup penelitian ini, dan mengapa pengujiannya bernilai. Contoh klaim kontribusi yang masih harus diselaraskan ke literatur: 'evaluasi empiris representasi gabungan untuk penskoran analitik jawaban Bahasa Indonesia dan analisis kesalahan kelas rendah pada data yang digunakan'. Jangan mengklaim pencipta BGE, RoBERTa, ScalarMix, attention atau gabungan dua encoder sebagai novelty global tanpa tinjauan pembanding.

Kerangka latar belakang umum, bukan atribusi ke akun yang belum dapat diakses:
1. Konteks: peran esai dan penilaian analitik. Nyatakan fakta bersumber.
2. Masalah: kebutuhan penilaian dan keterbatasan yang benar-benar didokumentasikan. Hindari angka waktu kerja atau ketidakadilan guru yang tidak diukur.
3. Penelitian terdahulu: jelaskan mekanisme dan hasil relevan, bukan daftar nama paper.
4. Batas bukti/gap: perbedaan bahasa, rubrik, data dan protokol yang memerlukan evaluasi lokal.
5. Alasan rancangan: representasi RoBERTa adaptif dan BGE frozen sebagai kandidat; jelaskan mengapa layak diuji, bukan menjamin unggul.
6. Pertanyaan, tujuan dan batas: nyatakan keluaran, pembanding dan cara mengukur keberhasilan.

Latihan: tulis satu kalimat untuk setiap langkah, lalu tandai mana yang membutuhkan sitasi dan mana yang berasal dari data proyek. Draft ini belum otomatis menjadi paragraf final skripsi.

## Bab 2 — Memahami dataset penelitian

Unit observasi adalah satu jawaban siswa untuk satu soal. Workbook acuan mempunyai 2690 baris jawaban,269 siswa, masing-masing 10 soal. Setelah mengecualikan dua jawaban yang semua traitnya 0, ada 2688 jawaban dari 269 siswa. Dua siswa memiliki 9 jawaban. Jangan menyebut 2690 siswa atau menganggap 2690 jawaban sepenuhnya independen.

Empat sekolah menurut manifest: SMAN 1 Porong 21 siswa/210 jawaban; SMAN 3 Pamekasan 103/1030; SMKKrian 1 Sidoarjo 135/1350; SMKN 55 Jakarta 10/100. Jumlah sekolah yang tidak seimbang membatasi generalisasi. Penggabungan mempertahankan 259 siswa file baru dan menambahkan hanya 10 siswaJakarta dari sumber lain, bukan seluruh isi kedua sumber. Pastikan asal, izin dan proses penilaian setiap sumber dapat ditunjukkan. Jumlah/identitas penilai lintas sekolah dan reliabilitas antarpenilai belum boleh diasumsikan.

Kolom teks Pertanyaan/Kunci_Jawaban/Jawaban merupakan masukan. Empat skor adalah target. ID_Siswa/No_Soal/sekolah adalah identitas atau pengelompokan; pada E50 bukan fitur pemberi nilai. Skor_Total adalah nilai turunan. Isi 1–4 dan tiga trait lain 1–2; subtotal 4–10 setelah eksklusi 0. Total 10 jawaban siswa 40–100. Rubrik diperlukan untuk menjelaskan arti tiap kategori, bukan hanya rentangnya.

Data cleaning menjaga keterlacakan. Sumber tetap 2690 baris; dua nilai 0 tidak diganti menjadi 1. Eksklusi adalah keputusan cakupan eksperimen yang diizinkan penulis, bukan bukti bahwa skor guru salah. Teks kosong/label noninteger/duplikat siswa-soal yang tidak sah ditolak kode. Teks identik dari siswa berbeda dapat tetap berada di sumber tetapi disatukan dalam kelompok split untuk mencegah kebocoran.

Distribusi adalah banyaknya setiap kategori. Bila skor 2 jauh lebih banyak, model selalu menebak 2 dapat memperoleh accuracy tinggi. Karena itu baca support, recall kelas 1/2, confusion, QWK dan baseline. Kemiripan jawaban bukan bukti kecurangan; jangan menyimpulkan plagiarisme dari duplikasi teks tanpa penelitian yang sesuai.

Latihan kamus data: untuk tiap kolom tulis arti, tipe, contoh sintetis, rentang, boleh kosong atau tidak, peranfitur/target/ID/turunan, sumber dan validasi. Hitung jumlah baris/siswa/soal dan kategori melalui workbook lokal. Jangan mengunggah identitas pribadi untuk latihan.

## Bab 3 — Database untuk penguji yang ahli data

Dataset adalah kumpulan data. DataFrame adalah struktur tabel dalam memori program. Excel adalah format workbook. Database terkelola biasanya menyediakan skema, query, integritas, transaksi dan pengelolaan akses. E50 tidak mengimpor atau menggunakan SQL/DBMS; penyimpanannya Excel, DataFrame, JSON, NPZ dan bobotPT. SQLite pernah terkait penyimpanan studyOptuna E48, bukan database relasional siswa E50.

Primary key mengidentifikasi satu baris secara unik dan tidak kosong. Dalam workbook ringkas, ID_Siswa berulang per soal, sehingga bukan primary key jawaban. Pasangan(ID_Siswa,No_Soal) unik dalam versi data ini. Dalam skema database usulan, ID_Jawaban juga dapat menjadi surrogatekey dan pasangan siswa-soal dapat diberi UNIQUE constraint. Foreign key menghubungkan baris ke tabel lain, misalnya jawaban ke siswa. Constraint adalah aturan integritas yang ditegakkan sistem; Excel/validasi Python tidak sama dengan deklarasi constraint pada DBMS.

Skema ilustratif, belum diimplementasikan:
- Sekolah(id_sekolah PK,nama).
- Siswa(id_siswa PK,id_sekolah FK).
- Pertanyaan(id_pertanyaan PK,versi,teks,kunci). No_Soal saja belum tentu unik global; redaksi sumber berbeda.
- Jawaban(id_jawaban PK,id_siswa FK,id_pertanyaan FK,teks_jawaban).
- Skor Trait(id_jawaban FK,id_trait FK,id_rubrik/versi,skor), dengan kunci gabungan yang sesuai kebutuhan dan identitas penilai jika tersedia.

Relasi satu sekolah-banyak siswa dan satu siswa-banyak jawaban. Jika seorang siswa bisa mengerjakan soal sama beberapa kali, kunci perlu nomorpercobaan; jangan menganggap skema 10 soal sekali cocok untuk semua aplikasi.

Normalisasi database mengurangi redundansi dan anomali berdasarkan ketergantungan data. 1 NF: nilai pada kolom sesuai satu atribut yang dirancang; 2 NF: atribut nonkey tidak bergantung hanya pada sebagian compositekey; 3 NF: hindari ketergantungan transitif nonkey yang tidak perlu. Contoh: nama sekolah yang disalin ke setiap jawaban dapat diletakkan di tabel Sekolah dan dirujuk. Jangan mendeklarasikan data 'sudah 3 NF' hanya karena kolomemail dihapus; perlu analisis functional dependency dan kebutuhan sistem.

Mengapa teks soal berulang di datasetML? Tabel datar praktis untuk pelatihan. Pengulangan pada eksporML tidak otomatis kesalahan desain database; database operasional dapat dinormalisasi lalu diekspor melalui join. Simpan provenance, versi rubrik, kunci unik dan prosedur validasi agar ekspor dapat direproduksi. Skor subtotal sebaiknya dianggap derivedvalue; jika disimpan, perlu aturan konsistensi terhadap jumlah trait.

Empat arti yang sering tertukar: normalisasi database menata relasi; normalisasi fitur menata representasi; normalisasi target menyamakan skala nilai untuk loss; normalisasi error menghasilkan ukuran relatif seperti NRMSE. Weightdecay adalah regularisasi, bukan normalisasi database atau fitur skor.

Latihan: gambar empat tabel ilustratif, jelaskan satu join dan satu aturan unik. Bila diminta SQL, jelaskan ini rancangan konseptual, bukan bagian yang telah dijalankan notebook.

## Bab 4 — Fondasi data science dan statistik yang dipakai

Data science mencakup merumuskan masalah, memperoleh/memahami data, membangun analisis/model, mengevaluasi dan mengomunikasikan batas bukti. Machinelearning mempelajari pemetaan dari data; deeplearning memakai jaringan neural bertingkat. Supervised learning memakai pasangan masukan-target; penelitian ini memakai skor guru. MLP adalah salah satu jaringan neural, bukan sinonim seluruhAI.

Pada regresi, keluaran berupa nilai kontinu. Pada klasifikasi, keluaran berupa kategori. Skor rubrik bersifat ordinal:1<2<3<4 mempunyai urutan. HeadS 3 menghasilkan distribusi kategori lalu expectedscore kontinu; evaluasi RMSE memakai kontinu dan QWK memakai kategori. Sistem ini tidak sekadar regresi linear atau sekadar klasifikasi tunggal. Kategori guru adalah acuan empiris yang tetap memiliki kemungkinan ketidakpastian penilai.

Mean adalah rata-rata; varians/sebaran menunjukkan variasi nilai. Korelasi menunjukkan hubungan perubahan, bukan sebab akibat. Sampel merupakan data yang tersedia; populasi target yang lebih luas harus disebut hati-hati. Data empat sekolah tidak otomatis representatif seluruh siswa Indonesia. Siswa dan soal menjadi struktur ketergantungan yang penting saat membagi data.

Underfitting: model belum menangkap pola yang diperlukan. Overfitting: membaik pada training tetapi memburuk pada data di luar training. Loss training turun bukan bukti generalisasi membaik. Bias dapat berarti galat sistematis/ketimpangan perilaku, bukan semata memakai LLM. Menghapus LLM tidak otomatis membuat model bebas bias.

Baseline adalah pembanding sederhana atau metode acuan, bukan nilai minimum kelulusan. Selalu menebak skor mayoritas adalah baseline kategori; skor mean/median training merupakan baseline regresi yang berbeda. Pilih pembanding sebelum melihat test. Tidak ada ambangQWK 0,9 atau RMSE 0,1 yang berlaku universal bagi semua dataset.

## Bab 5 — Membaca Python, tensor dan MLP

Variabel menyimpan referensi nilai; list menyimpan urutan; dict memetakan nama ke nilai. Fungsi menerima argumen lalu menjalankan langkah dan dapat mengembalikan hasil dengan return. Class mendefinisikan objek beserta atribut/metodenya. `model.forward` adalah metode komputasi; `model(...)` pada PyTorch memanggil mekanisme modul yang menjalankan forward. `cfg['epochs']` membaca isi dictionary; `self.roberta` atribut objek. `for` mengulang, `if` memilih kondisi, `with` mengelola konteks, `import` memuat modul. Tanda `=` adalah assignment; `==` membandingkan kesamaan.

Tensor adalah larik multidimensi untuk komputasi. BatchN dan fiturD ditulis[N,D]. Satu jawaban dapat memiliki banyak window sehingga jumlah window bukan jumlah siswa. Shape harus dijaga; concat menyambung dimensi, mean merata-ratakan dimensi tertentu. Tensor bukan teks asli dan tidak selalu memiliki semantik yang dapat dibaca manusia.

Neuron linear menghitung z=w·x+b. Contoh sintetis: x=[0,2;0,5],w=[1;−0,5],b=0,1 menghasilkan z=0,2−0,25+0,1=0,05. Aktivasi nonlinear seperti GELU memungkinkan jaringan merepresentasikan hubungan yang tidak cukup dijelaskan satu pemetaan linear. MLP memakai susunan linear–aktivasi–(dropout)–linear. Dropout menonaktifkan unit secara acak saat training untuk regularisasi, bukan menghapus data sumber; eval mode mematikannya.

Parameter adalah nilai yang dipelajari, misalnya bobot Linear/bias, bobot attention, gamma/beta LayerNorm, bobot ScalarMix dan bobot encoder trainable. Hyperparameter mengatur model/training, misalnya LR,epoch,batch,dropout,WD,warmup,hiddenwidth dan rasio loss. LayerNorm mempunyai parameter trainable, tetapi pemilihan memakai LayerNorm adalah keputusan arsitektur. Mean pooling tidak mempunyai bobot trainable. Seed mengatur pengacakan, bukan jaminan reproduksi lintas hardware.

Forward menghasilkan prediksi; loss mengukur kesalahan; `loss.backward()` menghitung gradien melalui autograd; optimizer step memperbarui parameter. Gradien mengukur perubahan lokal loss terhadap parameter, bukan skor guru. Pada pembaruan sederhana w_new=w_old−LR×gradien; AdamW menggunakan statistik adaptif dan weight decay sehingga lebih kompleks. `zero_grad()` membersihkan gradien lama agar akumulasi terjadi sesuai rancangan.

## Bab 6 — Input, Transformer dan dua encoder

Tiga teks: soal, jawaban referensi dan jawaban siswa. Soal+kunci disusun menjadi satu konteks lalu jawaban siswa. Skorguru tidak menjadi teks/fitur masukan. RoBERTa bidirectional: urutan penyusunan ini bukan training tiga tahap kronologis 'belajar soal dulu, baru jawaban, baru nilai'. Semua bagian teks yang tersedia diproses sesuai attention mask; target hanya masuk loss/evaluasi.

Tokenizer memecah teks menjadi token/subword, kemudian ID. Embedding memetakan ID ke vektor. Jumlah token berbeda dari dimensi fitur. Tokenizer RoBERTa danBGE berbeda sehingga posisi token bernomorsama tidak otomatis kata yang sama. Mask menunjukkan token valid dan wilayahkonteks/jawaban; padding tidak boleh dianggap informasi esai.

Attention menggunakan query,key,value. Dotproductquery-key yang diskalakan lalu softmax menghasilkan bobot untuk menggabungkan value. Attention bukan kesepakatan skor dan bukan penjelasan kausal otomatis. Transformer memakai attention, feedforward, residual dan normalisasi pada susunan layer. RoBERTa adalah backbone Transformer yang diadaptasi ke tugas melalui fine-tuning, bukan model yang dibuat dari nol di penelitian ini.

BGE-M3 adalah encoder embedding pretrained. DalamS 3 sekarang bobotBGE dibekukan: tidak diperbarui optimizer; vektor tetap bergantung masukan. Projection/head setelahnya tetap belajar. RoBERTa ikutfine-tuning sehingga membutuhkan biaya aktivasi/gradien. Dua encoder tersebut mengolah representasi teks, bukan dua penilai manusia atau duaLLM yang mengeluarkan skor guru tambahan.

Batas window 512 RoBERTa dan 1024 BGE pada resep ini adalah panjang token input konfigurasi, bukan dimensi vector. Overlap 128 adalah pengulangan token antar window untuk cakupan; kemampuan ini dibangun pipeline, bukan fitur otomatis yang pasti diterapkan RoBERTa saat diberi teks panjang. Konteks diulang per window jawaban. Pooling menggabungkan token/window ke vektor jawaban; CLS/window mean pada cabang tertentu berbeda dari mean seluruh token.

## Bab 7 — Arsitektur aktual S3

Satu encoderRoBERTa menghasilkan hidden states beberapa layer. Empat ScalarMix per trait mempelajari kombinasi layer dan faktor skala. ScalarMix adalah agregasi representasi trainable, bukan optimizer atau normalisasi database. Jumlah layer campuran 4 merupakan hyperparameter resep, bukan empat encoder.

Untuk tiap trait, vektor RoBERTa 768 dinormalisasi LayerNorm. BGE jawaban 1024 diproyeksikan Linear 1024→256 lalu LayerNorm 256. Concat[768;256] menghasilkan 1024 fitur. Projection mengadaptasi representasi frozen, mengendalikan ukuran/kapasitas layer berikutnya, tetapi bisa kehilangan informasi. Mempertahankan BGE 1024 memungkinkan concat 1792; perlu mengubah layer penerima. 'Tanpa projection' dan 'Linear 1024→1024' berbeda kapasitas.

Head per trait memiliki hidden 64. Jalur perhatian konteks soal dan rubrik memanfaatkan token jawaban dan representasi yang sesuai. Cabang prompt memiliki pengecualian Organisasi dalam kode saat ini; jangan mengklaim semua jalur identik. Attention antartrait menggabungkan hidden 4 trait, dengan self/diagonal dikecualikan. Tidak ada skor guru diquery/key/value pada inferensi. Output distribusi Isi 4 kategori, trait lain 2 kategori menghasilkan expectedscore.

Contoh probabilitas binary sintetis P(1)=0,3 danP(2)=0,7 memberi expectedscore 1,7. Kategori terdekat 2; MSE tetap melihat 1,7. Softmax memilih distribusi probabilitas, bukan membulatkan. UntukIsi kategori 1–4 mekanismenya serupa dengan empat probabilitas.

Head subtotal memakai rerata fitur fusion empat trait 1024→64→1 sigmoid, lalu dikembalikan ke skala 4–10. Ini keluaran terlatih tambahan. Subtotal jumlah trait menjumlahkan empat prediksi mentah tanpa head tambahan. Total 100 menjumlahkan 10 subtotal siswa lengkap; itu analisis agregat, bukan trait kelima yang dinilai guru secara independen.

Flow satu jawaban: teks → validasi → token/window/mask → RoBERTa/ScalarMix dan BGE frozen → projection/LayerNorm → concat → jalur trait/attention → distribusi/expectedscore 4 trait + head subtotal → skor mentah dan kategori. Saat training tambahkan target guru→loss→backward→optimizer/EMA. Saat prediksi tidak memakai label guru.

## Bab 8 — Training, normalisasi, optimisasi dan eksperimen

Target normalisasi Isi=(skor−1)/3, trait binary=skor−1, subtotal=(skor−4)/6. Ini transformasi rentang rubric yang sudah ditentukan, bukan belajar statistik test. Transformasi yang memerlukan statistik (misalnya mean/std fitur) harus dipelajari dari train fold, bukan seluruh data. LayerNorm menormalkan aktivasi per contoh/layer; L2 membuat panjang vektor tertentu terkontrol. Keduanya bukan penyeimbang jumlah kelas.

Loss E50=(weightedMSE 4 trait+0,50×MSE subtotal)/1,50. Contoh dasar MSE duaerror 0,2 dan−0,4 adalah(0,04+0,16)/2=0,10. Target subtotal berasal dari jumlah label sehingga bukan informasi penilai independen.

Rasio class loss E50: kontrol Org 1,2/Lang 1/Mech 1; kandidatA 1,5/1,5/1,5; kandidatB 2/2/2. Bobot mean training 1 dihitung per trait dari jumlah kelas train fold. Contoh sintetis n1=2,n2=8,rasio 2: average=(2×2+8)/10=1,2; w1=1,6667,w2=0,8333. Bobot rata-rata(2×1,6667+8×0,8333)/10≈1. Rasio 2 bukan berarti nilai skor 1 diubah menjadi 2; yang berubah penalti errornya. Jangan menormalkan ulang per batchmicro 1 karena dapat menghapus efekbobot.

LR menentukan skala pembaruan; optimizer groups memberiLR berbeda ke encoder/head/projection/rubrik/subtotal. Weightdecay mengatur regularisasi bobot; warmupratio mengatur bagian langkah awal untuk menaikkanLR sebelum jadwal berikutnya. Keduanya hyperparameter training, bukan parameter model yang dipelajari atau sekadar konfigurasi arsitektur. Epoch adalah satu putaran atastrainingset; batch adalah banyak contoh per langkah; microbatch adalah bagian batch untuk memori. Gradient accumulation dapat menyamai batch efektif untuklossaditif, tetapi tidak otomatis menyediakan pasangan contrastive dalam satu batch.

Gradientclipping membatasi normagradien untuk stabilitas; tidak menjamin training selalu bagus. AMP memakai presisikomputasi campuran demi biaya/memori; scaler membantu FP16, dan pembaruan yangskipped tidak dianggap update EMA berhasil. EMA adalah rata-rata bergerak bobot untuk evaluasi/inferensi sesuai resep, bukan optimizer baru dan bukan penambahlabel. Evaluasi memakai EMA yang sesuai, bukan campuran bobot online yang tidak ditandai.

EarlystoppingE 50 memilih macro QWK 4 tertinggi,tieNRMSE 4 terkecil. Patience 5 berarti lima epoch berturut tidak mengalahkan kriteria; maksimum 25 bukan selalu 25. Loss optimizer tetapMSE. Jika suatu QWK validasi undefined, fallbackNRMSE 4 ditandai; bukan diisi 0. Seleksi final meminta empat QWK OOF terdefinisi.

Lima-foldCV melatih pada empat bagian dan memvalidasi satu bagian, diulang supaya tiap jawaban development punya prediksi dari model yang tidak melatih jawaban itu. OOF adalah kumpulan prediksi tersebut. Split mengelompokkan siswa dan teks identik; acak baris dapat membocorkan kemiripan siswa/teks. Refit melatih konfigurasi terpilih pada seluruh development dengan epoch ceil median best epoch CV. Test dibaca setelah keputusan terkunci. OOF yang dipakai memilih model adalah post-selection; tidak bebas bias pencarian. Holdoutlama E47–E50 telahditinjau berulang, sehingga perbandingan lanjut eksploratif.

E50 default 3 konfigurasi×5 fold=15 fit CV baru+satu refitwinner/test. Eksperimen berikut sesuai keputusan penulis: satu perubahan per eksperimen, tidak menggabung beberapa kandidat baru secara default. Lima fold bukan lima skenario arsitektur. Perbandingan dengan kontrol harus memakai data/protokol yangsama; jika kriteria seleksi/hardware berubah, jelaskan perlunya kontrol setara.

Cache menyimpan fit lengkap dengan kontrak/hash dan checksum. KeyboardInterrupt berarti eksekusi terinterupsi, bukan bukti perhitungan rusak. Fold selesai direuse; foldditerhenti diulang, bukan resume epoch. Drive/versi kode/runtime/parameter/folderrun harus sesuai. Perubahan GPU/library dapat membuat identitas run baru. Jangan menjanjikan jumlah jam tanpa durasifolds aktual.

## Bab 9 — Metrik dan contoh hitungan

Gunakan pasangan prediksi dan skor guru padaunit yangsama. MAE=mean(|y−p|); MSE=mean((y−p)²); RMSE=sqrt(MSE). MAE bersatuan poin; RMSE juga poin dan lebih menekankan error besar melalui kuadrat. Dengan error 0,2 dan−0,4: MAE 0,3, MSE 0,10, RMSE≈0,3162. Ini angka sintetis.

NRMSEper trait=RMSE/(maks−min). Dari tabelchatE 50: Isi 0,566315/3=0,188772; Org 0,236189/1; Lang 0,267313/1; Mech 0,282110/1. NRMSE 4=sqrt(mean(empat NRMSE²))≈0,246202 karena jumlah pasangan per trait sama. Ini bukan rata-rataaritmetikaRMSE dan bukan error poin 0,2462 atau accuracy 75,38%. Pembaginya rentang, bukan skor guru setiap baris. RMSE mentah tetap dilaporkan.

Pearson mengukur hubungan linear. Nilai umumnya−1..1; undefined bila salah satu vektor konstan atau data tidak cukup. Prediksi yang selalu 2 poin lebih besar dapat berkorelasi 1 meskipun errorada. Korelasi tinggi bukan exactagreement atau bukti kausalitas.

QWK=1−D_observed/D_expected. D_observed adalah ketidaksepakatan kategori berbobot kuadrat yang diamati. D_expected diperoleh dari distribusi marginal guru danmodel dengan asumsi pasangan independen sebagai acuan. QWK 1 berarti kategori sepakatsempurna jika koefisien terdefinisi;0 setara acuan tersebut;nilai minus menunjukkan lebih buruk dari acuan. Bukan persentase benar atauakurasi. QWK 0 dapat terjadi ketika model selalu menebak kategori mayoritas, bukan otomatis karena pembulatan angka 0,01.

Contoh aktual kontrolE 47 OOF Organisasi: guru 1 pred 1=84,guru 1 pred 2=96,guru 2 pred 1=53,guru 2 pred 2=1915;n2148. Accuracy 1999/2148=0,930633. D_obs 149/2148=0,06936685. D_exp=(180×2011+1968×137)/2148²=0,13688971. QWK=0,493265. Contoh ini milik kontrolE 47 OOF, bukan testE 50.

AC2 adalah koefisien agreement dengan model peluang Gwet, dalam proyek memakai bobot kuadrat. Rumus peluangnya berbeda dari QWK, sehingga dapat tinggi ketika QWK lebih rendah pada distribusi timpang. AC2 tidak menjamin recall kelas minoritas. Jangan memilih metrik yang paling bagus untuk menyembunyikan lainnya.

Confusion matrix merangkum pasangan kategori guru/model. Recall kelas 1=yang benar 1 dikenali 1/seluruh guru 1; precision kelas 1=yang benar 1 dikenali 1/seluruh model menebak 1. Accuracy menghitung kategori tepat/semua pasangan. Balanced accuracy merata-ratakan recall kelas yang hadir. Support adalah jumlah contoh aktual kelas itu. Majority baseline selalu menebak kelas terbanyak; bukan model cerdas yang membaca teks.

Macro QWK 4=mean(QWKIsi,QWKOrg,QWKLang,QWKMech). Accuracy mean traits adalah benar/(4×jumlah jawaban); joint accuracy adalah jawaban dengan semua empat benar/jumlah jawaban. Keduanya berbeda. Toleransi error mentah≤0,5 berbeda definisi dari pembulatan, walaupun sering hasilnya sama; pada tepat 1,5/guru 2,toleransi lolos tetapi kategori tie ke 1 salah.

QWK total siswa dihitung ulang dari pasangan total guru/model, tidak diturunkan dari empat QWK. Contoh sintetis guru[1,2,3,4,5,6],model[2,2,3,4,5,5] memberi RMSE 0,57735 dan QWK 0,92593. Kesepakatan relatif bisa tinggi tanpa semua prediksi persis. Penjumlahan skor juga dapat menutupi error antartrait/soal, sehingga total 100 hanya tambahan.

## Bab 10 — Membaca hasil penelitian sendiri

E47 S3 terpilih pada data baru: test QWK Isi 0,526462/Org 0,278452/Lang 0,325204/Mech 0,486372; macro≈0,4041. Total 100 sum QWK 0,782646 bukan performa utama empat dimensi. Jangan menggabung data 1340/E41 dengan 2690/E47 sebagai protokol identik.

E48 kontrol menang objective OOF minimal RMSE 5 output 0,228224754; tujuh kandidat TPE tidak mengalahkannya. Test macro QWK 0,434555/accuracy 1824/2160=84,44%. Dibanding E47 hanya+1 skor benar,dengan hardware dan epoch refit berbeda; tidak membuktikan gain karena Bayesian optimizer.

E49 kalibrasi skor 1/2 dari OOF meningkatkan recall 1 tetapi menambah 12 benar 1 dan 46 salah 2. Macro QWK test turun 0,434555→0,421495; accuracy 84,44%→82,87%. Raw score/RMSE/Pearson tetap. Ini contoh hasil negatif yang membatasi hipotesis 'cukup ubah ambang'. Jangan memilih hybrid per trait berdasarkan test lalu mengklaim test independen.

ZIP final E50 telah mengidentifikasi tabel chat2148 sebagai kontrol: macroQWK4=0,531715,7191/8592benar. Kandidat rasio1,5 terpilih OOFmacroQWK4=0,541953. Test540jawaban setelahrefit6epoch:macroQWK4=0,418662,NRMSE4=0,255335,1823/2160benar=84,3981%,joint313. E48 testmacroQWK4=0,434555/NRMSE4=0,249730/1824benar. E50 belum menggantikanE48; testlama eksploratif danOOFpostselection. Siapkan kartu angka dengan kolom dataset,kandidat,stage,metrik,unit,sumber; jangan menghafalkan angka tanpa identitas.

Jika S3 tidak unggul: sampaikan pertanyaan, rancangan adil, hasil per trait dan batas. Hipotesis boleh tidak didukung. Nilai ilmiah terletak pada bukti dan analisis yang dapat diperiksa, bukan memaksa angka besar. Kelulusan tetap diputuskan penguji menurut ketentuan akademik; hasil negatif bukan jaminan lulus atau otomatis gagal.

## Bab 11 — Menjawab sidang secara terstruktur

Pola jawaban: kesimpulan langsung → alasan → bukti kode/data/hasil → batas. Mulai 20–40 detik; tambah detail saat diminta. Jangan membuka dengan pendahuluan panjang. Bila ada kesalahan dalam pertanyaan, luruskan istilah dengan sopan dan buktikan; jangan berdebat otoritas.

Contoh 'mengapa metode gabungan?': 'Saya menguji apakah representasi RoBERTa yang diadaptasi ke tugas dan representasi BGE frozen saling melengkapi. Saya tidak menganggap gabungan pasti unggul; buktinya dinilai dengan pembanding dan metrik per dimensi pada split sama.'

Contoh 'novelty apa?': 'Kontribusi yang dapat saya pertanggungjawabkan adalah rancangan/evaluasi dalam lingkup data dan rubrik penelitian serta analisis kesalahan per trait. Komponen encoder/attention bukan penemuan saya. Besar kebaruan harus ditopang tinjauan literatur, bukan hanya menggabungkan dua nama model.' Sesuaikan dengan bukti dan naskah yang disahkan; jawaban ini tidak membuktikan novelty global.

Contoh 'hasil kurang bagus?': 'Kesesuaian masih bervariasi per trait dan deteksi kelas rendah belum kuat. Accuracy tinggi dipengaruhi mayoritas, sehingga saya laporkan QWK,recall dan baseline. Hasil ini membatasi penggunaan model dan menjadi arah perbaikan, bukan bukti siap menggantikan guru.'

Contoh 'mengapa Anda layak diluluskan?': 'Saya telah menyusun pertanyaan, menjalankan metode dan menganalisis bukti dalam cakupan penelitian, serta dapat menjelaskan kode,data,keterbatasan dan perbaikannya. Saya siap mempertanggungjawabkan keputusan dan menerima revisi sesuai standar program studi.' Gunakan hanya bagian yang benar-benar telah dilakukan; jangan mengaku validasi yang belum ada atau meminta lulus karena usaha lama.

Contoh 'tidak tahu': 'Bagian itu belum saya evaluasi. Yang dapat saya tunjukkan saatini adalah... Untuk menjawabnyaperlu... sehingga saya belum mengklaim...' Mengakuitidaktahu harus disertai batas dan langkah pemeriksaan, bukan menebak. Jika ditanya jumlah penilai/uji ulang rubrik, jangan mengulang klaim lama uji 10 jawaban/ulang 10% yang penulis sudah menyatakan tidak dilakukan.

Jika dibantuAI: jelaskan penggunaan sesuai kebijakan kampus dan praktik sebenarnya. Bantuan menulis/koding tidakmengalihkan tanggung jawab verifikasi. Janganmengaku menyusun komponen yang tidak dipahami atau menyebut labelAI sebagai label guru. Siapkan contoh keputusan yang di ambil/diperiksa sendiri danjejakversikode.

## Bab 12 — Presentasi, flow sistem, dan kesiapan bukti

Rancangan presentasi 8–10 menit jika aturan sidang mengizinkan: masalah/pertanyaan 1,5 menit;data/rubrik/split 1,5 menit;alur metode 2 menit;hasil per trait 2 menit;interpretasi/batas/kesimpulan 1,5 menit;sisanya transisi. Durasi ini latihan, bukan aturan kampus. Slides harus memakai versi angka/naskah yangsama.

Tunjukkan diagram teks→dua encoder→fusion→empat head dan head subtotal dengan label yang jelas; bedakan alur training dan inferensi. Siapkan satu contoh privat yangdiizinkan untukdemonstrasi dan hasil prediksi tersimpan; jelaskan jika demo offline, bukan berpura-pura inferensirealtime. Jangan menjalankan training berjam-jam saat presentasi.

Checklist materi: naskah terbaru,panduan resmi kampus,slidePDF,kartu identitas,kamus data,rubrik,manifest versi data,notebook tanpa output privat untuk publik,hasil ZIP privat,kartu metrik,daftar referensi,backup file lokal. Tidak membuka informasi pribadi siswa saat presentasi. Pastikan klaim generalisasi,etika penggunaan dan batas operasional tidakmelebihibukti.

## Bab 13 — Metodologi, tinjauan pustaka dan penulisan ilmiah

Desain penelitian terbaru bersifat eksperimen komputasional kuantitatif: sistem dilatih dan diukur pada data berlabel dengan pembanding. Data observasional sekolah tidak menjadi eksperimen acak pada siswa hanya karena modelnya diuji. Bedakan eksperimen algoritma dengan klaim efek pendidikan pada siswa. Variabel bebas dapat berupa konfigurasi metode/loss/fusion, variabel terikat berupa metrik prediksi, dan variabel yang dikendalikan meliputi data, split, resep training serta aturan seleksi. Jika beberapa variabel berubah, hasil tidak boleh diatribusikan ke satu komponen saja.

Naskah menyebut CRISP-DM: pemahaman masalah, pemahaman data, persiapan data, pemodelan, evaluasi dan deployment. Gunakan kerangka itu untuk menata pekerjaan, bukan menyatakan semua tahap sudah selesai. Jika cakupan hanya sampai evaluasi, deployment sekolah belum dilakukan. Prototype notebook/inferensi juga tidak otomatis menjadi aplikasi produksi. Sebut apa yang dihasilkan dan yang belum dievaluasi.

Rumusan, tujuan, metode, hasil dan kesimpulan harus saling menjawab. Bila rumusan membandingkan S1/S2/S3, hasil tiga sistem perlu tersedia pada protokol yang dapat dibandingkan. E50 hanya melatih S3; pembanding historis harus diberi identitas dan batas. Jika rumusan membahas per trait, jangan hanya menyimpulkan dari total 100. Jika rumusan membahas generalisasi soal baru, split yang mempertahankan soal di training belum cukup untuk menjawabnya.

Hipotesis adalah dugaan yang bisa diuji, bukan kesimpulan yang harus dipaksakan. 'S3 diharapkan memperbaiki kesesuaian' perlu diterjemahkan ke metrik/protokol yang ditetapkan. Selisih numerik satu run bukan bukti signifikansi atau stabilitas. Confidence interval, uji berpasangan, bootstrap kelompok atau pengulangan seed hanya boleh diklaim jika benar-benar dilakukan dengan unit dan asumsi yang sesuai. Jangan menyebut seluruh hasil signifikan karena QWK naik 0,01.

Tinjauan pustaka yang berguna menuliskan masalah, data/rubrik/bahasa, metode, protokol evaluasi, hasil, keterbatasan dan hubungannya ke rancangan sendiri. Sumber primer lebih baik untuk menyatakan apa yang dilakukan penulis. Pisahkan paper pembentuk backbone, paper metodologi umum dan paper AES langsung. Verifikasi identitas artikel, tahun, indeks dan kuartil pada bukti yang tersedia; kuartil venue pada satu tahun bukan jaminan indeks tiap artikel atau tahun berbeda.

Contoh pembacaan literatur proyek: ProTACT/TRATES relevan multi-trait lintas prompt, tetapi status kuartil prosiding belum terverifikasi. PaSTO-GNN adalah holistik dan melaporkan validation yang dipakai tuning/kalibrasi, sehingga angka QWK 0,8329 tidak menjadi patokan wajib untuk test empat trait penelitian ini. Komponen lama seperti AdamW/attention dapat dipakai sebagai fondasi tanpa diklaim memenuhi filter paper inti lima tahun. Daftar fusion dosen adalah peta ide, belum bukti keberhasilan atau resep numerik terverifikasi.

Penulisan paragraf: mulai satu gagasan, beri bukti/sitasi, jelaskan implikasinya terhadap masalah, lalu hubungkan ke paragraf berikutnya. Kutipan tidak menggantikan analisis. Hindari 'belum pernah ada', 'pasti akurat', 'bebas bias' dan 'menghemat waktu' jika bukti tidak cukup. Definisikan singkatan sekali; bedakan rencana masa depan dengan pekerjaan yang sudah dilakukan. Gunakan nama S1/S2/S3 dalam pembahasan naskah sesuai keputusan penulis; identitas E digunakan untuk keterlacakan run, bukan mengganti penjelasan metode.

Contoh narasi hasil yang aman: 'Pada pengujian ini, perubahan meningkatkan QWK Kebahasaan tetapi menurunkan Organisasi dan Mekanik. Oleh sebab itu, hasil belum mendukung peningkatan menyeluruh. Ke simpulan dibatasi pada data, seed dan protokol yang digunakan.' Tuliskan angka dan sumber yang cocok sesudah kalimat itu; jangan mengambil angka kandidat lain untuk menutupi dimensi yang turun.

## Bab 14 — Latihan terintegrasi untuk penguji database dan kode

Pertanyaan latihan: bagaimana memastikan setiap jawaban punya identitas unik dan skor yang konsisten? Pada tabel datar, hitung duplikasi pasangan ID_Siswa/No_Soal, cek teks wajib, jenis skor dan kesamaan Skor_Total dengan jumlah empat trait. Verifikasi ini dilakukan Python pada pipeline aktual. Dalam DBMS, sebagian aturan dapat diterjemahkan ke primary/unique/foreign-key/check constraint dan transaksi.

Contoh SQL di bawah hanya ilustrasi pengetahuan database, bukan kode yang dijalankan E50:

```sql
SELECT ID_Siswa, No_Soal, COUNT(*) AS jumlah
FROM Jawaban
GROUP BY ID_Siswa, No_Soal
HAVING COUNT(*) > 1;
```

Query tersebut menemukan pasangan yang berulang pada tabel yang diasumsikan memiliki kolom itu. Jika tabel berbeda skema, query harus disesuaikan. Hasil kosong tidak membuktikan teks bebas duplikasi atau label valid. Untuk keunikan teks diperlukan pemeriksaan terpisah, dan teks identik belum membuktikan plagiarisme.

Pertanyaan lanjutan: apakah primary key mencegah leakage? Tidak. Primary key menjaga keunikan identitas baris, sedangkan leakage ditentukan aliran informasi dan pembagian kelompok. Dua ID berbeda dapat membawa teks identik. Sebaliknya, menjaga satu siswa dalam satu kelompok tidak membuktikan sampel representatif semua sekolah.

Latihan kode: tulis masukan sintetis satu soal, satu kunci dan satu jawaban; gambarkan apa yang tersedia pada saat inferensi. Lalu tambahkan empat label guru hanya pada jalur evaluasi. Ubah label di gambar menjadi tidak tersedia; sistem masih boleh menghasilkan prediksi, tetapi tidak boleh mengklaim RMSE/QWK untuk jawaban itu tanpa acuan. Ini menjelaskan perbedaan aplikasi penskoran dengan evaluasi penelitian.


### Pembaruan 3 Desember: hipotesis eksperimen berikutnya

E51 mempertahankan dua cabang berukuran768dan256. Weighted concat belajar dua
bobot global; gated concat membuat dua bobot dari fitur setiap jawaban/trait.
Keduanya mempertahankan keluaran1024. Gate bukan memilih skenarioS1/S2,
dan bobotnya bukan penjelasan kausal. Satu mode dipilih sebelum running;
mode berbeda memakai identitas folder berbeda, bukan hybrid hasil test.

E52 mempertahankan MSE skor guru dan head subtotal. Loss konsistensi tambahan
mendorong subtotal prediksi mendekati jumlah empat prediksi trait. Pada skala0–1,
jumlah itu `(3*pIsi+pOrganisasi+pKebahasaan+pMekanik)/6`, bukan meanempatp
karena lebar rentang berbeda. Koefisien0,10 adalah pilotlokal, bukan optimum paper.
Head subtotal tetap punya targetguru yang merupakan jumlah labeltrait.
Konsistensi bisa membantu atau malah memaksa kompromi; wajib diuji.
Belumada hasilGPUE51/E52, bukan temuan penelitian. Evaluasiutama tetapempattrait.
