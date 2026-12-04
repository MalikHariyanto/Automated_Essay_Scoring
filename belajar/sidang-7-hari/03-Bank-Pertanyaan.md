# Bank pertanyaan dan contoh jawaban sidang AES

Gunakan sebagai pola berpikir, bukan naskah hafalan. Jawaban harus sesuai versi naskah, data, kode dan hasil yang benar-benar dibawa sidang. Jawaban 20–40 detik: simpulan → alasan → bukti → batas. Setelah menjawab, tunjukkan artefaknya. Bila suatu fakta belum tersedia, nyatakan belum diverifikasi.

## A. Identitas, latar belakang dan kontribusi

1. **Skripsi ini membahas apa?** Penilaian otomatis empat dimensi jawaban esai Bahasa Indonesia menggunakan representasi teks dan skor guru sebagai acuan. Pembanding penelitian adalah RoBERTa, BGE frozen dengan head terlatih, dan model gabungan. Tunjukkan rumusan serta tabel hasil pada versi yang konsisten.
2. **Apa masalah yang melatarbelakangi penelitianmu?** Penilaian esai Bahasa Indonesia masih dilakukan manual dan berpotensi subjektif karena guru menafsirkan rubrik pada jawaban yang bervariasi. Hal ini mendorong kebutuhan alat bantu penilaian yang konsisten per dimensi. S1/S2/S3 adalah rancangan solusi AES yang saya uji setelah menelaah gap penelitian terdahulu. Besar subjektivitas atau penghematan waktu pada data ini perlu diukur jika hendak dinyatakan sebagai hasil.
3. **Apa tujuan dan manfaat penelitianmu?** Tujuannya mengembangkan dan mengevaluasi solusi AES empat dimensi, membandingkan S1/S2/S3, dan menganalisis kesalahan prediksi terhadap skor guru. Manfaat yang diharapkan ialah membantu konsistensi serta mengurangi beban penilaian manual. Bukti kinerja prediksi dan bukti manfaat penggunaan mempunyai indikator pengukuran masing-masing.
4. **Mengapa bukan hanya satu skor?** Skor analitik mempertahankan informasi aspek yang berbeda. Jumlah total yang tepat dapat menyembunyikan kesalahan antardimensi, sehingga tiap trait tetap dievaluasi.
5. **Novelty Anda apa?** Kandidat kontribusinya evaluasi empiris rancangan gabungan pada lingkup data/rubrik yang dipakai dan analisis kesalahan per trait. Saya tidak mengklaim menciptakan encoder/attention. Klaim kebaruan harus dibandingkan dengan paper relevan; penggunaan dataset lokal saja belum membuktikan novelty yang kuat.
6. **Apakah semua penelitian adalah skripsi?** Tidak. Skripsi merupakan karya akademik yang memenuhi ketentuan program studi, pembimbingan dan penilaian, sedangkan penelitian dapat dilakukan dalam banyak bentuk. Tingkat kontribusi ditentukan standar kampus.
7. **Bagaimana hubungan masalah, gap dan solusi?** Penilaian manual yang berpotensi subjektif menjadi masalah awal. Tinjauan studi terdahulu memberi dasar research gap tentang solusi AES dalam lingkup bahasa, empat trait, serta konteks soal dan referensi. Gap itu menjadi alasan menawarkan S1/S2/S3. Selanjutnya pertanyaan penelitian, metode eksperimen dan hasil digunakan untuk menguji rancangan solusi.
8. **Mengapa topik ini layak diteliti?** Kebutuhan membantu penilaian manual memberi kepentingan praktis. Kajian penelitian terdahulu memberi alasan ilmiah untuk menguji solusi AES empat dimensi pada konteks Bahasa Indonesia. Kinerja solusi tersebut dapat diukur melalui prediksi terhadap skor guru dan analisis kesalahan per trait.

## B. Data, database dan integritas

9. **Berapa siswa dan jawaban?** Dataset acuan baru berisi 269 siswa dan 2.690 jawaban. Dua jawaban berskor nol dikecualikan saat preprocessing eksperimen sehingga menjadi 2.688 jawaban. Ini berbeda dari dataset historis 1.340 jawaban.
10. **Apa unit analisis dan unit evaluasinya?** Satu observasi data ialah satu jawaban siswa terhadap satu soal. Setiap observasi mempunyai empat skor trait yang dievaluasi per dimensi. Siswa menyumbang beberapa jawaban sehingga pembagian data menjaga grup siswa dan duplikasi teks.
11. **Mengapa ID siswa bukan primary key?** Karena satu siswa mempunyai beberapa jawaban. Di workbook ringkas, pasangan ID_Siswa dan No_Soal unik dalam versi ini; dalam database usulan dapat memakai ID_Jawaban dan UNIQUE constraint yang sesuai.
12. **Apakah notebook memakai database?** E48 tidak memakai DBMS/SQL. Data diolah dengan Excel dan DataFrame; JSON/NPZ/PT untuk konfigurasi, cache dan bobot. Konsep database tetap berguna untuk menjelaskan integritas dan rancangan penyimpanan.
13. **Mengapa nama sekolah/soal berulang?** Dataset datar memudahkan pipeline ML. Dalam database operasional, atribut dapat dipisah dan di-join saat ekspor. Redundansi pada ekspor tidak otomatis berarti database telah dirancang buruk.
14. **Sudah 3NF?** Saya tidak mengklaim demikian hanya dari bentuk Excel. 3NF memerlukan analisis functional dependency dan rancangan relasi. Diagram yang saya tunjukkan adalah usulan konseptual, bukan DBMS yang telah diimplementasikan.
15. **Mengapa skor nol dihapus?** Dua jawaban dikecualikan untuk cakupan model yang memakai kategori minimum satu sesuai keputusan eksperimen. Sumber asli tetap dipertahankan. Ini bukan bukti bahwa nilai guru salah atau boleh diganti menjadi satu.
16. **Siapa memberi label dan bagaimana reliabilitasnya?** Acuannya skor guru pada sumber berdasarkan rubrik. Identitas/jumlah penilai lintas sumber dan reliabilitas antarpenilai perlu dibuktikan dari dokumentasi. Saya tidak mengklaim uji ulang 10% atau pilot rubrik yang tidak dilakukan.

## C. Fondasi ML, Python dan MLP

17. **Apa bedanya AI, ML dan DL?** AI lingkup sistem cerdas; ML mempelajari pola dari data; DL merupakan pendekatan ML dengan jaringan neural bertingkat. Transformer dan MLP adalah arsitektur dalam lingkup jaringan neural.
18. **Ini regresi atau klasifikasi?** Target rubrik ordinal. S3 memakai distribusi kategori dan expected score kontinu. Loss MSE dan RMSE menggunakan skor kontinu, sedangkan QWK/AC2 memakai kategori; jelaskan kedua jalur ini, bukan memberi label tunggal yang menutupi implementasinya.
19. **Apa itu MLP?** Susunan layer linear dan aktivasi nonlinear yang memetakan fitur ke keluaran. Di sini head mempelajari hubungan representasi jawaban dengan skor; tidak otomatis memahami rubrik seperti penilai manusia.
20. **Apa parameter dan hyperparameter?** Parameter dipelajari, misalnya bobot encoder trainable/head/ScalarMix. Hyperparameter ditetapkan atau dicari, misalnya LR, epoch, batch, dropout dan rasio loss. Menentukan LayerNorm sebagai komponen berbeda dari gamma/beta yang dipelajarinya.
21. **Apa yang dilakukan forward, loss, backward dan optimizer?** Forward menghitung keluaran model dari input. Setelah itu fungsi loss membandingkan keluaran dengan target guru. Backward menghitung gradien loss terhadap parameter, kemudian optimizer memperbarui parameter. Saat inferensi jawaban baru, proses utama menghitung prediksi melalui forward.
22. **Mengapa perlu aktivasi?** Tanpa nonlinearitas, komposisi layer linear tetap setara pemetaan linear. GELU memberi nonlinearitas; pemilihan jenisnya tetap perlu dikaitkan dengan resep yang dipakai.
23. **Apa arti tensor [N,D]?** N banyak contoh dalam representasi itu, D jumlah fitur. Pada token/window dapat ada dimensi tambahan; banyak window tidak sama dengan jumlah siswa. Salah dimensi dapat menghasilkan error atau agregasi yang keliru.
24. **Mengapa tidak membuat model dari nol?** Pretraining menyediakan representasi yang dapat diadaptasi dengan data berlabel yang lebih terbatas. Saya tetap perlu menguji transfer; memakai pretrained tidak menjamin cocok untuk semua bahasa/rubrik.

## D. Input, dua encoder dan komponen arsitektur

25. **Apa tepatnya input model?** Pertanyaan dan referensi dijadikan satu konteks, lalu jawaban siswa. Skor guru masuk loss/evaluasi, tidak dimasukkan ke teks atau fitur saat inferensi.
26. **Apakah urutan teks berarti model belajar secara bertahap?** Tidak. RoBERTa bidirectional memproses urutan input menurut attention mask. Penyusunan konteks bukan tiga tahap training terpisah.
27. **Mengapa dua encoder?** Hipotesisnya representasi RoBERTa yang diadaptasi dan BGE frozen dapat saling melengkapi. Hipotesis harus diuji; dua encoder dapat juga menambah biaya atau redundansi.
28. **Mengapa BGE frozen?** Membatasi pembaruan parameter dan biaya training sambil mempertahankan representasi pretrained. Projection/head tetap belajar. Keputusan ini tidak menjamin representasi BGE paling sesuai untuk rubrik.
29. **Apa projection 1024 ke 256?** Layer trainable yang mengubah dimensi vektor BGE, mengadaptasi fitur dan mengendalikan ukuran fusion. Bukan mengubah jumlah token. Tanpa kompresi, head penerima perlu disesuaikan dan kapasitas berubah.
30. **Apa ScalarMix?** Kombinasi layer representasi dengan bobot yang dipelajari dan faktor skala. Bukan optimizer. Satu encoder RoBERTa menyediakan hidden states untuk empat jalur trait.
31. **Apakah attention menjelaskan alasan nilai?** Bobot attention menunjukkan pembobotan dalam komputasi, bukan bukti penjelasan kausal atau rubrik dipahami. Perlu evaluasi penjelasan tersendiri sebelum mengklaim feedback yang valid.
32. **Ada empat atau lima target?** Empat skor trait utama dan satu head subtotal terlatih. Target subtotal berasal dari penjumlahan empat label; ia bukan skor holistik independen. Total100 siswa adalah agregasi tambahan.

## E. Training dan desain eksperimen

33. **Mengapa perlu CV dan test?** CV pada development membantu pemilihan model/epoch; test disimpan untuk evaluasi setelah keputusan terkunci. Mengulang peninjauan test untuk memilih teknologi membuat klaim independensi melemah.
34. **Mengapa tidak split acak per baris?** Jawaban satu siswa atau teks identik dapat tersebar ke train/validasi lalu membocorkan pola. Group split mengurangi risiko tersebut; ia tidak otomatis menjamin generalisasi ke sekolah atau soal baru.
35. **Apa OOF?** Prediksi untuk tiap contoh development dari fold model yang tidak melatih contoh tersebut. Jika OOF dipakai memilih kandidat atau kalibrasi, hasil sesudah seleksi bukan estimasi yang sepenuhnya independen.
36. **Apa refit dan mengapa epoch median?** Refit melatih konfigurasi terpilih pada seluruh development sebelum test. E48 memakai ceil median best epoch lima fold sebagai aturan lokal yang ditetapkan, bukan angka optimum universal dari paper.
37. **WD dan warmup hyperparameter atau bukan?** Keduanya hyperparameter pelatihan. WD mengatur regularisasi bobot; warmup mengatur jadwal LR awal. Keduanya berbeda dari hyperparameter arsitektur dan parameter bobot yang dipelajari.
38. **Apa EMA?** Rata-rata bergerak bobot yang dipakai untuk evaluasi/inferensi sesuai resep. Bobot online tetap menerima gradien. EMA tidak menambah label dan bukan optimizer lain.
39. **Bagaimana E48 memilih resep?** Dengan minimum RMSE ternormalisasi lima output OOF. Nilai kontrol 0,228224754 lebih baik daripada tujuh kandidat TPE. QWK empat trait tetap dilaporkan sebagai ukuran kesepakatan.
40. **Apa hasil pencarian E48?** Resep kontrol E48_00_control terpilih. Konfigurasi yang dipelajari memakai LR RoBERTa 5e-6, LR proyeksi/head 1e-4, dropout MLP 0,20 dan bobot subtotal 0,50. Refit berlangsung empat epoch.

## F. Metrik dan interpretasi

41. **RMSE 0,56 berarti 56% salah?** Tidak. RMSE bersatuan poin skor mentah. Ia akar rata-rata error kuadrat, bukan error rate atau proporsi semua prediksi salah.
42. **Mengapa Isi RMSE terbesar tetapi NRMSE terkecil?** Pada test E48, RMSE Isi 0,532147 dibagi rentang rubrik 3 menjadi NRMSE 0,177382. RMSE Organisasi 0,247414 dibagi rentang 1 tetap 0,247414. NRMSE memungkinkan perbandingan besar error relatif terhadap rentang masing-masing dimensi. QWK dibaca tersendiri untuk kesepakatan kategorinya.
43. **QWK 0,5 berarti separuh jawaban benar?** Tidak. QWK koefisien kesepakatan berbobot yang memperhitungkan distribusi marginal. Accuracy kategori adalah ukuran proporsi tepat yang berbeda.
44. **Mengapa accuracy 90% tetapi QWK rendah?** Pada data didominasi satu kategori, banyak tebakan mayoritas benar tanpa kemampuan kelas minoritas yang kuat. Baca confusion, recall kedua kelas dan majority baseline sebelum menyimpulkan.
45. **Mengapa AC2 tinggi saat QWK rendah?** Model peluang kedua koefisien berbeda. AC2 tinggi tidak membuktikan recall kelas1 baik; laporkan keduanya sesuai protokol, jangan memilih yang menguntungkan saja.
46. **Mengapa QWK total lebih bagus dari per trait?** Total dihitung ulang setelah penjumlahan. Kesalahan kelebihan/kekurangan dapat saling mengimbangi. QWK total bukan rata-rata QWK per trait dan tidak menggantikan hasil utama analitik.
47. **Pearson tinggi sudah cukup?** Tidak. Hubungan linear dapat tinggi meskipun prediksi bergeser sistematis. RMSE dan agreement diperlukan untuk menilai aspek kesalahan lain.
48. **Kenapa perlu recall dan balanced accuracy?** Recall menunjukkan kelas guru mana yang dikenali; balanced accuracy merata-ratakan recall kelas yang hadir. Keduanya membantu membaca ketimpangan kelas, tanpa menggantikan metrik utama.

## G. Hasil lemah, kontribusi, etika dan pertanyaan sulit

49. **Bagaimana menyimpulkan hasil solusi gabungan?** Gunakan hasil pada data dan protokol yang dapat dibandingkan untuk menjawab kinerja S1/S2/S3. E48 menyediakan rincian S3 dengan macro QWK test 0,434555 dan NRMSE empat trait 0,249730. Kesimpulan tentang prediksi mengikuti hasil itu. Pengurangan subjektivitas dan beban guru memerlukan bukti penggunaan yang sesuai.
50. **Apakah Anda gagal?** Hasil yang tidak mendukung hipotesis tidak otomatis membatalkan penelitian yang sah. Namun kelayakan skripsi tetap bergantung rancangan, pelaksanaan, analisis dan ketentuan kampus; hasil negatif tidak menjadi alasan mengabaikan kualitas metode.
51. **Mengapa Anda layak diluluskan?** Saya siap mempertanggungjawabkan masalah, rancangan, data, kode, hasil dan batas yang benar-benar dikerjakan serta menerima revisi. Saya tidak menjadikan lamanya usaha atau angka target sebagai satu-satunya alasan; penilaian tetap kewenangan penguji.
52. **Mengapa tidak menambah teknologi sampai QWK tinggi?** Banyak perubahan sekaligus membuat penyebab hasil sulit ditelusuri dan meningkatkan risiko memilih dari test. Saya memilih perubahan terkontrol berdasarkan hipotesis dan bukti, serta melaporkan hasil yang tidak membaik.
53. **Apakah otomatisasi menjamin penilaian objektif?** Otomatisasi memberi aturan komputasi yang dapat dijalankan kembali. Hasil tetap dapat dipengaruhi sampel, skor acuan guru, distribusi kelas dan keputusan model. Konsistensi menjalankan kode dan objektivitas penilaian pendidikan perlu diperiksa dengan bukti yang sesuai.
54. **Apakah sudah siap digunakan sekolah?** Bukti sekarang belum cukup untuk penggunaan mandiri berisiko tinggi. Perlu validasi data baru, penilaian manusia, pemeriksaan reliabilitas/fairness, pemantauan dan prosedur peninjauan guru.
55. **Kalau dibantu AI, apa kontribusi Anda?** Jelaskan bantuan yang benar-benar digunakan sesuai kebijakan kampus, lalu tunjukkan keputusan, verifikasi, analisis dan pemahaman kode sendiri. Jangan menyembunyikan bantuan yang wajib diungkap atau mengklaim menguasai bagian yang tidak dipahami.
56. **Bagaimana jika tidak tahu jawabannya?** Nyatakan bagian yang belum dievaluasi, bukti yang tersedia dan langkah untuk memeriksanya. Hindari menebak angka atau mengarang pengujian. Akui koreksi jika pertanyaan menunjukkan kekeliruan nyata.

## H. Reproduksi, naskah dan demo

57. **Kenapa naskah 1340 tetapi kode 2690?** Itu dua versi data. Sebelum sidang harus ditetapkan dan diselaraskan dengan pembimbing. Jangan menyebut hasil dataset lama sebagai hasil data baru atau menggabungkan angka tanpa versi yang jelas.
58. **Kenapa tabel n2148 disebut belum test?** Pada pembagian data baru, 2148 adalah development OOF dan 540 adalah test. Stage, kandidat dan sumber harus dicantumkan; jumlah baris saja juga tidak menggantikan validasi identitas run.
59. **Bisa dijalankan ulang persis?** Kode, revisi encoder, data/rubrik, seed, split, konfigurasi dan versi pustaka dicatat. Hardware dan operasi nondeterministik dapat menimbulkan perbedaan; jangan menjamin identik lintas lingkungan tanpa pembuktian.
60. **Apa manfaat checksum?** Memastikan byte artefak cocok dengan versi yang dicatat dan mendeteksi perubahan. Checksum tidak membuktikan skor guru valid secara pendidikan atau metode bebas bias.
61. **KeyboardInterrupt merusak hasil?** Menandakan interupsi. Fold lengkap dapat dipakai ulang setelah pemeriksaan kontrak/checksum; fold belum lengkap diulang. Tidak ada resume per epoch dalam E48 saat ini.
62. **Apakah fungsi yang ada semuanya dijalankan?** Tidak. Notebook mewarisi beberapa definisi S1/S2 dan helper lama. Telusuri alur pemanggilan yang aktif pada S3/E48; keberadaan definisi bukan bukti fitur dipakai.
63. **Kalau demo internet gagal?** Tampilkan artefak offline yang sudah disiapkan dan jelaskan statusnya dengan jujur. Bedakan hasil tersimpan dari inferensi langsung; jangan menampilkan angka lama seolah baru dihitung.
64. **Bagaimana menjelaskan penelitian secara utuh?** Mulai dari penilaian esai manual yang berpotensi subjektif, jelaskan gap literatur, lalu solusi S1/S2/S3. Uraikan data dan skor guru, rancangan eksperimen, training serta evaluasi dengan acuan S3 E48. Akhiri dengan temuan per trait dan batas manfaat yang benar-benar terukur.

## Pertanyaan lanjutan untuk latihan menunjuk bukti

Untuk setiap jawaban: di mana buktinya di naskah? fungsi mana yang mengerjakannya? angka mana yang mendukung? apakah ada jawaban lain yang konsisten? apa batas yang belum diuji? Tuliskan rujukan file/cell, bukan hanya warna hijau di daftar belajar.
