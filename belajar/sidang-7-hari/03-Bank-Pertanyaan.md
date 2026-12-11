# Tanya jawab skripsi AES multi-trait

Materi mengikuti masalah, rancangan dan hasil naskah terbaru. Pertanyaan program studi atau database umum tidak dijadikan pokok bahasan.

## Fondasi dan integritas

1. **Apakah semua penelitian adalah skripsi?** Tidak. Skripsi merupakan karya akademik yang memenuhi ketentuan program studi, pembimbingan dan penilaian, sedangkan penelitian dapat dilakukan dalam banyak bentuk. Tingkat kontribusi ditentukan standar kampus.

2. **Apa unit analisis dan unit evaluasinya?** Satu observasi data ialah satu jawaban siswa terhadap satu soal. Setiap observasi mempunyai empat skor trait yang dievaluasi per dimensi. Siswa menyumbang beberapa jawaban sehingga pembagian data menjaga grup siswa dan duplikasi teks.

3. **Siapa memberi label dan bagaimana reliabilitasnya?** Acuannya skor guru pada sumber berdasarkan rubrik. Identitas/jumlah penilai lintas sumber dan reliabilitas antarpenilai perlu dibuktikan dari dokumentasi. Saya tidak mengklaim uji ulang 10% atau pilot rubrik yang tidak dilakukan.

4. **Apa bedanya AI, ML dan DL?** AI lingkup sistem cerdas; ML mempelajari pola dari data; DL merupakan pendekatan ML dengan jaringan neural bertingkat. Transformer dan MLP adalah arsitektur dalam lingkup jaringan neural.

5. **Apa itu MLP?** Susunan layer linear dan aktivasi nonlinear yang memetakan fitur ke keluaran. Di sini head mempelajari hubungan representasi jawaban dengan skor; tidak otomatis memahami rubrik seperti penilai manusia.

6. **Apa parameter dan hyperparameter?** Parameter dipelajari, misalnya bobot encoder trainable/head/ScalarMix. Hyperparameter ditetapkan atau dicari, misalnya LR, epoch, batch, dropout dan rasio loss. Menentukan LayerNorm sebagai komponen berbeda dari gamma/beta yang dipelajarinya.

7. **Apa yang dilakukan forward, loss, backward dan optimizer?** Forward menghitung keluaran model dari input. Setelah itu fungsi loss membandingkan keluaran dengan target guru. Backward menghitung gradien loss terhadap parameter, kemudian optimizer memperbarui parameter. Saat inferensi jawaban baru, proses utama menghitung prediksi melalui forward.

8. **Mengapa perlu aktivasi?** Tanpa nonlinearitas, komposisi layer linear tetap setara pemetaan linear. GELU memberi nonlinearitas; pemilihan jenisnya tetap perlu dikaitkan dengan resep yang dipakai.

9. **Apa arti tensor [N,D]?** N banyak contoh dalam representasi itu, D jumlah fitur. Pada token/window dapat ada dimensi tambahan; banyak window tidak sama dengan jumlah siswa. Salah dimensi dapat menghasilkan error atau agregasi yang keliru.

10. **Mengapa tidak membuat model dari nol?** Pretraining menyediakan representasi yang dapat diadaptasi dengan data berlabel yang lebih terbatas. Saya tetap perlu menguji transfer; memakai pretrained tidak menjamin cocok untuk semua bahasa/rubrik.

11. **Apakah urutan teks berarti model belajar secara bertahap?** Tidak. RoBERTa bidirectional memproses urutan input menurut attention mask. Penyusunan konteks bukan tiga tahap training terpisah.

12. **Mengapa dua encoder?** Hipotesisnya representasi RoBERTa yang diadaptasi dan BGE frozen dapat saling melengkapi. Hipotesis harus diuji; dua encoder dapat juga menambah biaya atau redundansi.

13. **Apa projection 1024 ke 256?** Layer trainable yang mengubah dimensi vektor BGE, mengadaptasi fitur dan mengendalikan ukuran fusion. Bukan mengubah jumlah token. Tanpa kompresi, head penerima perlu disesuaikan dan kapasitas berubah.

14. **Apakah attention menjelaskan alasan nilai?** Bobot attention menunjukkan pembobotan dalam komputasi, bukan bukti penjelasan kausal atau rubrik dipahami. Perlu evaluasi penjelasan tersendiri sebelum mengklaim feedback yang valid.

15. **Mengapa perlu CV dan test?** CV pada development membantu pemilihan model/epoch; test disimpan untuk evaluasi setelah keputusan terkunci. Mengulang peninjauan test untuk memilih teknologi membuat klaim independensi melemah.

16. **Mengapa tidak split acak per baris?** Jawaban satu siswa atau teks identik dapat tersebar ke train/validasi lalu membocorkan pola. Group split mengurangi risiko tersebut; ia tidak otomatis menjamin generalisasi ke sekolah atau soal baru.

17. **Apa OOF?** Prediksi untuk tiap contoh development dari fold model yang tidak melatih contoh tersebut. Jika OOF dipakai memilih kandidat atau kalibrasi, hasil sesudah seleksi bukan estimasi yang sepenuhnya independen.

18. **WD dan warmup hyperparameter atau bukan?** Keduanya hyperparameter pelatihan. WD mengatur regularisasi bobot; warmup mengatur jadwal LR awal. Keduanya berbeda dari hyperparameter arsitektur dan parameter bobot yang dipelajari.

19. **RMSE 0,56 berarti 56% salah?** Tidak. RMSE bersatuan poin skor mentah. Ia akar rata-rata error kuadrat, bukan error rate atau proporsi semua prediksi salah.

20. **QWK 0,5 berarti separuh jawaban benar?** Tidak. QWK koefisien kesepakatan berbobot yang memperhitungkan distribusi marginal. Accuracy kategori adalah ukuran proporsi tepat yang berbeda.

21. **Mengapa accuracy 90% tetapi QWK rendah?** Pada data didominasi satu kategori, banyak tebakan mayoritas benar tanpa kemampuan kelas minoritas yang kuat. Baca confusion, recall kedua kelas dan majority baseline sebelum menyimpulkan.

22. **Mengapa AC2 tinggi saat QWK rendah?** Model peluang kedua koefisien berbeda. AC2 tinggi tidak membuktikan recall kelas1 baik; laporkan keduanya sesuai protokol, jangan memilih yang menguntungkan saja.

23. **Mengapa QWK total lebih bagus dari per trait?** Total dihitung ulang setelah penjumlahan. Kesalahan kelebihan/kekurangan dapat saling mengimbangi. QWK total bukan rata-rata QWK per trait dan tidak menggantikan hasil utama analitik.

24. **Pearson tinggi sudah cukup?** Tidak. Hubungan linear dapat tinggi meskipun prediksi bergeser sistematis. RMSE dan agreement diperlukan untuk menilai aspek kesalahan lain.

25. **Kenapa perlu recall dan balanced accuracy?** Recall menunjukkan kelas guru mana yang dikenali; balanced accuracy merata-ratakan recall kelas yang hadir. Keduanya membantu membaca ketimpangan kelas, tanpa menggantikan metrik utama.

26. **Apakah Anda gagal?** Hasil yang tidak mendukung hipotesis tidak otomatis membatalkan penelitian yang sah. Namun kelayakan skripsi tetap bergantung rancangan, pelaksanaan, analisis dan ketentuan kampus; hasil negatif tidak menjadi alasan mengabaikan kualitas metode.

27. **Mengapa Anda layak diluluskan?** Saya siap mempertanggungjawabkan masalah, rancangan, data, kode, hasil dan batas yang benar-benar dikerjakan serta menerima revisi. Saya tidak menjadikan lamanya usaha atau angka target sebagai satu-satunya alasan; penilaian tetap kewenangan penguji.

28. **Mengapa tidak menambah teknologi sampai QWK tinggi?** Banyak perubahan sekaligus membuat penyebab hasil sulit ditelusuri dan meningkatkan risiko memilih dari test. Saya memilih perubahan terkontrol berdasarkan hipotesis dan bukti, serta melaporkan hasil yang tidak membaik.

29. **Apakah otomatisasi menjamin penilaian objektif?** Otomatisasi memberi aturan komputasi yang dapat dijalankan kembali. Hasil tetap dapat dipengaruhi sampel, skor acuan guru, distribusi kelas dan keputusan model. Konsistensi menjalankan kode dan objektivitas penilaian pendidikan perlu diperiksa dengan bukti yang sesuai.

30. **Apakah sudah siap digunakan sekolah?** Bukti sekarang belum cukup untuk penggunaan mandiri berisiko tinggi. Perlu validasi data baru, penilaian manusia, pemeriksaan reliabilitas/fairness, pemantauan dan prosedur peninjauan guru.

31. **Kalau dibantu AI, apa kontribusi Anda?** Jelaskan bantuan yang benar-benar digunakan sesuai kebijakan kampus, lalu tunjukkan keputusan, verifikasi, analisis dan pemahaman kode sendiri. Jangan menyembunyikan bantuan yang wajib diungkap atau mengklaim menguasai bagian yang tidak dipahami.

32. **Bagaimana jika tidak tahu jawabannya?** Nyatakan bagian yang belum dievaluasi, bukti yang tersedia dan langkah untuk memeriksanya. Hindari menebak angka atau mengarang pengujian. Akui koreksi jika pertanyaan menunjukkan kekeliruan nyata.

## Penelitian AES

33. **Apa tugas AES dalam skripsi Anda?** Model memperkirakan empat skor analitik untuk satu jawaban esai dari teks soal, kunci dan jawaban. Penelitian menguji perbandingan tiga sistem serta pola kesalahan per trait terhadap guru. Bukti:BabI1.2.

34. **Apa masalah utama penelitian Anda?** Fokus saya adalah mengukur kesesuaian prediksi skor analitik dengan skor acuan guru pada data yang tersedia. Empat aspek dapat memiliki distribusi dan tingkat kesulitan berbeda, sehingga satu skor agregat belum menjelaskan kemampuan model per aspek. Saya tidak mengklaim inkonsistensi guru atau penghematan waktu telah terbukti tanpa pengukuran langsung. Bukti: Rumusan masalah dan empat metrik per trait.

35. **Apa gap dan kontribusinya?** Kontribusi lokalnya adalah evaluasi tiga skenario encoder pada data esai Bahasa Indonesia dengan empat target dan pembagian kelompok yang sama. Hasil memperlihatkan aspek yang lebih sulit, khususnya Organisasi, serta perlunya membaca agreement bersama error dan distribusi kategori. Klaim kebaruan universal memerlukan telaah literatur yang lebih luas. Bukti: S1/S2/S3; tabel metrik per trait; distribusi skor.

36. **Apakah penelitian ini hanya membuat aplikasi?** Objek analisis utamanya adalah data dan performa model penskoran empat trait. Aplikasi adalah media penyajian prediksi untuk mendukung penggunaan hasil. Keberhasilan UI tidak menggantikan bukti evaluasi model. Bukti: Bab IV bagian hasil model dan penyajian pendukung.

## Data

37. **Apa unit analisis dan jumlah datanya?** Unit analisis model adalah satu jawaban esai dengan empat skor acuan. Sumber berisi 2.690 jawaban dari 269 siswa; pembagian mengelompokkan siswa dan teks duplikat agar keterkaitan jawaban tidak melintasi partisi. Banyak jawaban tidak sama dengan banyak siswa independen. Bukti: Bundle; split manifest; 2.130 development dan 560 test.

38. **Mana fitur, label, parameter, dan hyperparameter?** X mentah adalah soal, kunci, dan jawaban siswa; tokenizer lalu encoder membentuk fitur numerik. Y adalah empat skor guru untuk loss dan evaluasi. Bobot layer, ScalarMix dan alpha adalah parameter yang dipelajari; LR, dropout, rank dan seed adalah hyperparameter yang ditetapkan sebelum fit. Bukti: pair_content_windows; Bundle.y; CommonAttentionModel; configure_scenario.

39. **Mengapa nilai nol dipertahankan?** Kategori nol sah menurut rubrik yang dipakai, sehingga bukan otomatis data hilang atau kesalahan label. Semua 2.690 jawaban dipertahankan dan divalidasi terhadap domain rubrik. Dua jawaban seluruh trait nol berada pada test; dukungan nol di development tidak tersedia dan membatasi pembelajaran kategori itu. Bukti: Rubrik 0–4 / 0–2 dan distribusi label per partisi.

40. **Apakah rubrik diberikan ke encoder?** Deskriptor rubrik tidak dimasukkan ke encoder pada kode final. Rubrik menetapkan kategori, domain label, dan interpretasi skor. Guru memberi label empat trait yang dipakai sebagai target training. Bukti: rubric_input=reference_only; raw_joint_targets.

41. **Bagaimana mencegah kebocoran data?** Jawaban siswa yang sama dan teks duplikat yang terhubung ditempatkan dalam kelompok sebelum pembagian. Label guru hanya dipakai pada loss atau evaluasi, bukan input forward. Ini mengurangi kebocoran yang ditangani oleh aturan tersebut; tidak membuktikan seluruh bias atau kemiripan semantik telah dihilangkan. Bukti: read_joint_data; split manifest; JointEngine.forward.

42. **Apakah skor guru pasti benar?** Skor guru adalah acuan empiris penelitian ini. Validasi rentang dan checksum hanya memeriksa skema serta identitas versi, bukan membuktikan validitas seluruh penilaian. Reliabilitas antar-guru belum diukur, sehingga harus dicatat sebagai keterbatasan. Bukti: Validasi label dan batas penelitian.

## Metode

43. **Mengapa pendekatan kuantitatif?** Pertanyaannya menilai hubungan prediksi dan skor acuan yang dapat diukur. Saya membandingkan skenario dengan RMSE, Pearson, QWK dan AC2 pada pasangan data yang sama. Wawancara atau pengalaman pengguna dapat menjadi studi lanjutan, tetapi bukan bukti hasil eksperimen numerik ini. Bukti: Metode penelitian; Sugiyono sesuai edisi yang dirujuk.

44. **Mengapa CRISP-DM?** CRISP-DM membantu menata kebutuhan penilaian, pemahaman data, persiapan, pemodelan, evaluasi, dan penyajian hasil. Alur ini menghubungkan tujuan informasi dengan proses pengolahan data. Prototipe belum membuktikan deployment operasional atau penerimaan pengguna. Bukti: Tahap CRISP-DM pada Bab III.

45. **Mengapa teori yang dipakai tidak semuanya?** Saya memilih teori sesuai fungsi: encoder untuk representasi teks, LMF untuk interaksi fitur, dan teori evaluasi untuk membaca kualitas prediksi. Literatur LLM atau lintas prompt memberi konteks, tetapi metode tersebut tidak otomatis menjadi operasi di kode saya. Setiap klaim harus merujuk teori yang memang mendukungnya. Bukti: Bab II dan asal teknologi di lampiran.

46. **Mengapa metode ini, bukan metode lain?** Pilihan dua representasi dan residual LMF adalah rancangan untuk mempelajari interaksi fitur pada tugas empat trait. Kelayakannya dinilai dari eksperimen, bukan hanya karena metode berbeda dari penelitian lain. Hasil yang ada belum membuktikan LMF unggul konsisten atas semua alternatif. Bukti: Arsitektur final dan hasil S1/S2/S3.

47. **Apa beda CV, OOF, refit dan test?** Lima CV melatih dan memvalidasi model pada development; setiap jawaban menjadi validasi sekali sehingga membentuk prediksi OOF. Best epoch lima fold menentukan jumlah epoch refit pada seluruh development. Model refit lalu menghasilkan prediksi test terpisah. Bukti: train_joint; run_cross_validation; selection_score.

48. **Mengapa split bukan tepat 80:20?** Pembagian dilakukan atas kelompok terkait, bukan tiap baris secara bebas. Karena ukuran kelompok berbeda, hasilnya 2.130 development dan 560 test. Tujuannya menjaga pemisahan kelompok, bukan memaksakan jumlah baris tepat 80:20. Bukti: split manifest seed 42.

## Kode

49. **Apa perbedaan tiga skenario?** S1 menggunakan tokenizer dan encoder Indonesian RoBERTa; S2 menggunakan BGE-M3 frozen; S3 menjalankan kedua jalur kemudian residual LMF. Ketiganya memakai ScalarMix, prompt attention, pooling rata-rata dan empat MLP dengan output linear. Lebar input MLP mengikuti dimensi fitur tiap skenario. Bukti: JointEngine; LayerTokenPooling; CommonAttentionModel.

50. **Apakah ada tiga encoder atau model penilai ketiga?** Ada dua jenis encoder pada S3: RoBERTa dan BGE-M3. LMF bekerja setelah fitur terbentuk dan bukan tokenizer atau encoder ketiga. Empat head memetakan fitur menjadi empat skor. Bukti: Fusion setelah proyeksi BGE 1024→256 dan RoBERTa 768.

51. **Bagaimana rumus residual LMF?** Fitur dasar dibentuk concat(R768,B256). Faktor low-rank mempelajari interaksi kedua fitur dengan rank 4, menghasilkan 1.024 dimensi yang dinormalisasi L2 dan dikali 32. Hasil akhirnya concat ditambah alpha kali interaksi; alpha merupakan skalar trainable awal nol. Bukti: ResidualLowRankFusion.forward.

52. **Mengapa concat masih ada?** Concatenation merupakan operasi internal fitur dasar pada residual LMF final. Menjelaskan operasi tersebut diperlukan untuk membaca forward. Penelitian yang disajikan tetap tiga skenario S1/S2/S3, tanpa analisis varian pembanding keempat. Bukti: ResidualLowRankFusion.forward; keputusan naskah 10 Desember.

53. **Apa fungsi alpha dan berapa hasilnya?** Alpha mengalikan kontribusi residual LMF dan ikut dilatih, tanpa batas sigmoid. Nilai EMA refit S3 yang diaudit sekitar −0,0000988588; tanda negatif sah pada rumus residual. Besarnya alpha saja tidak menjadi ukuran kausal kepentingan encoder. Bukti: Konfigurasi dan bobot agregat run; tidak mengubah alpha memakai test.

54. **Mengapa empat MLP dan tanpa sigmoid?** Setiap trait memiliki bobot MLP sendiri: fitur→256→GELU→dropout→Linear1. Output linear digunakan untuk regresi empat target; GELU adalah aktivasi hidden, bukan pengganti fungsi output. Skor kontinu di luar domain tetap dihitung pada RMSE/Pearson; salinannya dipotong untuk kategorisasi. Bukti: CommonAttentionModel.forward; four_metrics.

55. **Apa yang dilatih jika BGE frozen?** Bobot backbone BGE tidak diperbarui. ScalarMix, attention, proyeksi, normalisasi dan MLP di atas representasinya tetap menerima pembaruan loss. Pada S3, RoBERTa juga di-fine-tune. Bukti: Optimizer groups dan requires_grad.

56. **Bagaimana tokenisasi esai panjang?** Tiga teks digabung berurutan soal→kunci→jawaban, lalu tiap jalur memakai tokenizer sendiri. Window RoBERTa maksimal 512 dan BGE 1.024 token, overlap 128, termasuk special token. Mean antarwindow menggabungkan fitur; ini tidak memberi attention global langsung ke seluruh esai. Bukti: pair_content_windows; pooled_role.

57. **Apa ScalarMix, prompt attention dan intertrait attention?** ScalarMix mempelajari bobot empat layer terakhir per trait. Prompt attention menggunakan representasi soal untuk membobot token jawaban. Intertrait attention menghubungkan hidden tiap trait dengan tiga trait lain sebelum output; ketiganya berbeda fungsi. Bukti: LayerTokenPooling.forward dan CommonAttentionModel.forward.

58. **Bagaimana label memengaruhi pembelajaran?** Empat skor guru dinormalisasi menurut rentang rubrik dan dibandingkan dengan empat prediksi melalui MSE. Backward menghitung gradien dan AdamW memperbarui parameter trainable. Nilai guru tidak disisipkan sebagai petunjuk pada input inferensi. Bukti: raw_joint_targets; joint_loss; loss.backward.

59. **Apa fungsi EMA dan best epoch?** Online menerima pembaruan optimizer, sedangkan EMA merata-ratakan bobot pada update berhasil. Validasi EMA memilih best epoch berdasarkan RMSE normalisasi gabungan empat trait. Jumlah epoch refit adalah ceil median best epoch lima fold; aktual S1=5, S2=10 dan S3=4. Bukti: train_joint; EMA; pemilihan epoch.

## Hasil

60. **Apa hasil utama S3?** Pada 560 jawaban test, macro QWK S3 sekitar 0,441157; RMSE 0,319913 poin rubrik; Pearson 0,524900; AC2 0,970685. Masing-masing macro adalah rata-rata empat metrik trait. Angka itu harus dibaca bersama dukungan kategori dan error, bukan disebut 97% akurasi. Bukti: Ringkasan_Penelitian.xlsx dan Excel04 S3.

61. **Apakah S3 pasti paling bagus?** S3 mempunyai QWK nominal 0,441157, sangat dekat dengan S1 0,440312; S2 0,352356. S1 memiliki RMSE sedikit lebih kecil. Satu seed tanpa uji inferensial tidak mendukung klaim keunggulan konsisten atau signifikan. Bukti: Metrik test S1/S2/S3.

62. **Mengapa AC2 tinggi tetapi QWK lebih rendah?** Keduanya mengoreksi peluang kesepakatan dengan cara berbeda sehingga sensitif terhadap distribusi kategori secara berbeda. Dominasi kategori mayoritas dapat menghasilkan banyak tebakan benar dengan diskriminasi kategori minoritas rendah. Saya melihat baseline, distribusi prediksi, confusion matrix dan error sebelum menyimpulkan. Bukti: Baseline, distribusi, QWK dan AC2 per trait.

63. **Apa makna QWK nol?** QWK nol berarti ketidaksepakatan berbobot setara dengan harapan berdasarkan marginalnya. Model yang selalu memilih satu kategori dapat memperoleh QWK nol walaupun kategori mayoritas sering benar. Periksa variasi kategori prediksi sebelum menyimpulkan penyebabnya. Bukti: Definisi QWK dan confusion matrix.

64. **Apakah AC2 memerlukan dua guru?** Perhitungan agreement memerlukan sedikitnya dua rangkaian penilaian pada objek yang sama. Pada evaluasi model, rangkaian skor guru dan kategori prediksi model dapat dibandingkan. Ini tidak mengukur reliabilitas antar-guru jika hanya satu rangkaian skor acuan manusia tersedia. Bukti: Pasangan kategori guru–model pada Excel04.

65. **Berapa prediksi yang benar?** S3 test: 324 dari 560 jawaban memiliki seluruh empat kategori benar sekaligus, sekitar 57,86%. Jika setiap trait dihitung sebagai satu keputusan, 1.914 dari 2.240 keputusan benar, sekitar 85,45%. Penyebut dan definisinya berbeda; keduanya bukan nilai QWK. Bukti: Exact-category accuracy TEST saja.

66. **Mengapa Organisasi paling sulit?** QWK Organisasi S3 sekitar 0,260806, lebih rendah dari Isi 0,519753, Kebahasaan 0,334008 dan Mekanik 0,650061. Distribusi label dan pemisahan kategori perlu diperiksa untuk menjelaskan pola itu. Saya belum menyimpulkan penyebab kausal atau menyalahkan encoder tanpa eksperimen pendukung. Bukti: Metrik per trait dan confusion matrix S3.

67. **Mengapa metrik total tidak dipakai?** Tujuannya penilaian multi-trait, sehingga tiap aspek dievaluasi pada domain rubrik masing-masing. Ringkasan QWK adalah rata-rata QWK empat trait, bukan QWK atas penjumlahan skor atau label yang diratakan. Jumlah skor hanya informasi tambahan dan tidak memiliki head/loss sendiri. Bukti: four_metrics dan macro.

68. **Apa nilai signifikan dari penelitian?** Secara substantif, penelitian menunjukkan kualitas prediksi berbeda menurut trait dan metrik, sehingga persentase kategori benar saja belum cukup. Saya tidak menyatakan signifikansi statistik karena belum melakukan uji yang mendukung klaim itu. Manfaatnya adalah evaluasi yang lebih dapat ditelusuri untuk penggunaan penilaian. Bukti: Temuan dan batas klaim Bab IV–V.

69. **Apakah hasil bisa digeneralisasi ke sekolah atau prompt baru?** Belum dapat disimpulkan. Evaluasi ini memakai pembagian kelompok pada dataset yang tersedia, bukan rancangan khusus leave-one-school-out atau cross-prompt. Pengujian eksternal diperlukan untuk klaim konteks baru. Bukti: Desain split dan keterbatasan.

## Sidang

70. **Referensi mana yang paling relevan?** Sumber multi-trait menjelaskan penilaian analitik dan relasi trait; LMF menjelaskan prinsip faktorisasi interaksi; sumber evaluasi menjelaskan agreement dan error. Saya harus membedakan adaptasi lokal dari metode asli paper. Status tahun dan indeks jurnal dicocokkan dengan audit sitasi yang masih memerlukan bukti kuartil. Bukti: Daftar pustaka dan audit indeks; jangan menyebut semua telah terverifikasi.

71. **Bagian mana AI digunakan?** Jelaskan penggunaan yang benar-benar dilakukan: bantuan kode, penyusunan materi belajar, perapian naskah atau pencarian awal referensi jika memang digunakan. Tunjukkan pemeriksaan source, hasil dan referensi yang sudah dilakukan. Jangan mengaku seluruh analisis ditulis sendiri atau seluruh sitasi diverifikasi bila bukti belum ada. Bukti: Riwayat penggunaan alat dan verifikasi aktual penulis.

72. **Kalau penelitian diulang, apakah hasil sama?** Source, split, seed, konfigurasi, revision encoder dan checksum membantu reproduksi. GPU, library dan operasi numerik tetap dapat menyebabkan variasi. Saya menyediakan identitas run dan checkpoint, tetapi belum mengukur variasi banyak seed. Bukti: configuration.json; split; complete.json.

73. **Apa yang diperbaiki jika ada waktu satu bulan?** Prioritasnya evaluasi eksternal yang belum sering diamati, pemeriksaan label bersama ahli, dan pengukuran variasi seed. Untuk aplikasi, perlu parity notebook, pengujian file nyata dan kinerja. Perubahan resep model harus dievaluasi pada development, bukan dipilih dari hasil test lama. Bukti: Batas penelitian dan pekerjaan lanjutan.

74. **Bagaimana menjawab saat tidak tahu?** Minta pertanyaan diperjelas, lalu nyatakan bagian yang didukung data. Contoh: Untuk pengaruh kausal LMF terhadap Organisasi saya belum memiliki bukti terisolasi; yang dapat saya tunjukkan adalah metrik dan distribusi prediksi pada evaluasi ini. Catat saran penguji untuk revisi yang dapat dibuktikan. Bukti: Tunjukkan tabel/fungsi, jangan mengarang.

75. **Apakah aplikasi sudah terintegrasi penuh?** Source UI dan kontrak loader tersedia serta UI sudah diuji secara teknis. Pemuatan checkpoint privat, parity empat skor dengan notebook dan deployment aktif belum terverifikasi dalam catatan yang tersedia. Saya membatasi klaim aplikasi pada bukti yang sudah diuji. Bukti: SERAH_TERIMA_AI.md 10 Desember 2026.

## Skripsi terbaru

76. **Apa rumusan masalah yang harus dijawab?** Bagaimana performa model gabungan BGE-M3 dan RoBERTa dibandingkan dengan RoBERTa yang di-fine-tuning dan BGE-M3 yang dibekukan dalam memprediksi skor esai per dimensi berdasarkan penilaian guru? Bagaimana performa dan pola kesalahan model gabungan pada setiap dimensi penilaian esai berdasarkan rubrik guru? Acuan:1.2.3.

77. **Mengapa penilaian multi-trait diperlukan?** Isi, Organisasi, Kebahasaan dan Mekanik menangkap aspek berbeda. Jumlah skor dapat sama walau kesalahan peraspek berbeda; karena itu metrik utama dihitung pertrait, lalu dirata-ratakan.

78. **Apakah hipotesis gabungan terbukti?** Belum didukung secara konsisten pada seluruh ukuran. S3 unggul tipis pada macroQWK uji, sedangkan S1 unggul pada RMSE,Pearson danAC2; QWK OOF S1 juga lebih tinggi. Acuan:4.2.12 dan5.1.

79. **Apakah satu baris merupakan esai argumentasi panjang?** Satu baris adalah satu jawaban atas satu dari10soal Bahasa Indonesia, bukan otomatis karangan argumentasi lima paragraf. Ada269siswa dan2690jawaban dari empat sekolah. Acuan:3.2.1.

80. **Trait mana dimenangkan setiap model pada uji?** Menurut QWK uji: Isi danMekanik padaS1, Organisasi padaS2, Kebahasaan padaS3. Hasil makro tertinggi tidak berarti kemenangan seluruhdimensi. Acuan:4.2.3.

81. **Mengapa pembanding mayoritas penting pada AES ini?** Distribusi skor dominan kategori tinggi. Pembanding mayoritas sudah dapat menghasilkanAC2 sekitar0,9644 tetapiQWK0. Model perlu dinilai dari kemampuan menangkap perbedaan skor dan kategori rendah, bukan hanya banyak prediksi kategori tinggi yang tepat. Acuan:4.2.6 dan5.1.
