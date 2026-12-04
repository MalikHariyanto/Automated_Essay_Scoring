> **Update 4 Desember2026:** kedua PDF Wang & Yu dan Doi kini telah dibaca lengkap. [Hasil baru dan perbandingan](PERBANDINGAN_DUA_PAPER_DAN_ARAH_TREATMENT.md) menggantikan batas pembacaan abstrak di catatan historis berikut. Doi meningkatkan holistik, tetapi grammar auxiliary hampir nol; TCL Wang & Yu sendirian juga menurunkan kedua trait sasaran.

# Referensi lanjutan untuk Organisasi dan Kebahasaan

4 Desember 2026. Pengguna meminta referensi lain yang lebih relevan; kode langsung dibuat hanya bila GroupDRO merupakan satu-satunya acuan. Ditemukan sumber AES yang lebih dekat secara domain, sehingga hasil pemeriksaan disampaikan dahulu. Tidak membuat notebook E57 atau menganggap pengguna telah memilih metode lain. Ada paper relevan tidak sama dengan ada treatment baru yang sudah memenuhi seluruh filter dan belum pernah diuji.

## Sumber yang diperiksa

Metadata dan abstrak penerbit ACL dibaca ulang melalui XML resmi `acl-org/acl-anthology`: `data/xml/2025.findings.xml`, `2024.bea.xml`, `2024.findings.xml`, `2023.findings.xml`. README penulis ProTACT, ArTS dan Choi dibaca ulang. Ini bukan klaim seluruh PDF dibaca atau hasil direplikasi. Halaman penerbit/arXiv/OpenReview sebelumnya dibatasi akses; XML resmi penerbit dan repositori penulis merupakan bukti yang benar-benar tersedia.

## 1. Wang dan Yu (2025): paling dekat dengan masalah generalisasi skor multi-trait

Jiong Wang & Shengquan Yu. *Improving Prompt Generalization for Cross-prompt Essay Trait Scoring from the Scoring-invariance Perspective*. Findings of EMNLP 2025, 2633–2646. DOI: [10.18653/v1/2025.findings-emnlp.142](https://aclanthology.org/2025.findings-emnlp.142/).

Abstrak penerbit secara eksplisit menyebut scoring-invariant learning objective, trait feature extraction melalui routing gates, dan trait consistency scoring objective. Ini lebih dekat ke skor multi-trait dan generalisasi daripada eksperimen gambar/NLI GroupDRO. Tetapi cross-prompt menguji prompt yang tidak terlihat; split penelitian lokal berdasarkan kelompok siswa tidak otomatis sama dengan cross-prompt.

**Riwayat:** gate encoder per trait E6/E15/E16/E53 sudah memiliki rujukan ini. Menambah gate lagi tidak memenuhi syarat hipotesis baru. Gate dua encoder lokal bukan bukti seluruh objective paper sudah direplikasi. Scoring-invariance/consistency memerlukan pembacaan metode penuh dan pencocokan terhadap seluruh kode sebelum diusulkan sebagai treatment baru; kata consistency sendiri juga pernah dipakai E52 dengan arti penjumlahan subtotal, sehingga jangan menyamakan hanya dari namanya.

**Filter:** tahun sesuai; Findings adalah prosiding. Bukti Q1–Q3/SINTA sesuai syarat belum terverifikasi. Tidak menyebutnya jurnal Q1.

## 2. Doi, Sudoh dan Nakamura (2024): paling langsung ke grammar

Kosuke Doi, Katsuhito Sudoh & Satoshi Nakamura. *Automated Essay Scoring Using Grammatical Variety and Errors with Multi-Task Learning and Item Response Theory*. BEA 2024, 316–329. [Paper](https://aclanthology.org/2024.bea-1.26/).

Abstrak penerbit menyebut fitur grammar yang digunakan benar dan jumlah error grammar, tugas utama skor holistik, tugas bantu skor grammar, serta kemampuan grammar yang diestimasi menggunakan Item Response Theory (IRT). Pembobotan tingkat kesulitan grammatical items juga dievaluasi. Ini acuan langsung untuk pemodelan grammar, tetapi bukan eksperimen empat head dengan Organisasi dan Kebahasaan masing-masing biner seperti data lokal.

**Riwayat:** E43/E44 sudah memasukkan fitur bahasa/mekanik. Fitur permukaan E43 tidak identik dengan item grammar/IRT pada paper ini, tetapi ide umum menambah fitur bahasa tidak baru. Belum mengklaim IRT siap dipakai: perlu pemeriksaan instrumen, item grammar dan label yang tersedia dalam Bahasa Indonesia.

**Filter:** tahun sesuai; BEA adalah prosiding/workshop, kuartil sesuai syarat belum terverifikasi.

## 3. Do, Kim dan Lee (2023): multi-trait dan trait yang lemah

Heejin Do, Yunsu Kim & Gary Geunbae Lee. *Prompt- and Trait Relation-aware Cross-prompt Essay Trait Scoring (ProTACT)*. Findings of ACL 2023, 1538–1551. DOI: [10.18653/v1/2023.findings-acl.98](https://aclanthology.org/2023.findings-acl.98/). [Kode penulis](https://github.com/doheejin/ProTACT).

Paper membahas representasi essay yang mempertimbangkan prompt, topic coherence dan trait-similarity loss. Abstrak menyoroti trait yang performanya lemah serta prompt minim data. Ini langsung relevan sebagai pembanding AES multi-trait.

**Riwayat:** sudah menjadi fondasi adaptasi E9–E13 dan turunannya. Bukan rekomendasi mengulang prompt/intertrait attention atau relation loss seolah baru.

**Filter:** tahun sesuai; kuartil Findings sesuai kriteria pengguna belum terverifikasi.

## 4. Choi dkk. (2026): rujukan jurnal dan evaluasi berbasis trait

Hongseok Choi, Myeong-Cheol Kang, Jin Seong & Jin-Xia Huang. *Exploring Zero-Shot Essay Scoring: From Feature-Based to LLM-Based Approaches*. Data Mining and Knowledge Discovery, 40(3), 2026. DOI: [10.1007/s10618-026-01193-z](https://doi.org/10.1007/s10618-026-01193-z). [Repositori penulis](https://github.com/hongking9/exploring_zero_shot_aes).

README penulis memuat dua framework: EASY (panjang, keragaman kosakata, kualitas grammar) dan CAnUSe (LLM pairwise comparison dan uncertainty-aware self-training dengan model BERT-like), dengan ASAP++, ELLIPSE dan TOEFL11. Relevan untuk konstruk trait dan alternatif penilaian, bukan bukti bahwa tiga fitur otomatis menaikkan QWK pada E48 atau bahwa metode tanpa LLM dijamin cukup.

**Riwayat:** ide fitur linguistik sudah dipertimbangkan E43; teacher/pairwise E45 juga berhubungan dengan keluarga pendekatan ini. Tidak diusulkan ulang sebagai hipotesis baru.

**Filter:** tahun sesuai. Snapshot mirror SJR yang tersimpan menunjukkan jurnal ini **Q1 tahun 2025** pada beberapa kategori komputer (sourceid 13579); ini tidak membuktikan kuartil 2026 atau indeks artikel individual. Bukti: `../e43/sjr_venue_extract.json`. Tahun/venue/DOI artikel dibaca dari sumber penulis; fulltext penerbit belum diperiksa ulang.

## Alternatif arsitektur yang kurang cocok untuk improvement E48 satu treatment

Do, Kim & Lee (2024), *Autoregressive Score Generation for Multi-trait Essay Scoring (ArTS)*, Findings of EACL 2024, 1659–1666. [Paper](https://aclanthology.org/2024.findings-eacl.115/) dan [kode](https://github.com/doheejin/ArTS). Menggunakan T5 untuk menghasilkan urutan skor sehingga prediksi trait berikutnya dikondisikan pada skor sebelumnya. Langsung multi-trait, tetapi berpindah ke T5 generatif mengubah backbone dan formulasi tugas, sehingga bukan treatment kecil pada E48. Kuartil sesuai syarat belum terverifikasi. Jangan tertukar dengan paper ARTS tentang readability pada Findings EMNLP 2024.

## Keputusan saat ini

Ada beberapa paper yang lebih relevan secara domain daripada GroupDRO. Belum terverifikasi ada paper yang secara langsung menguji GroupDRO per pasangan soal–trait pada AES dan sekaligus memenuhi seluruh filter pengguna. Ini batas temuan, bukan klaim paper demikian tidak ada. Dengan demikian GroupDRO bukan satu-satunya ide dalam literatur, tetapi dukungan spesifik adaptasi lokalnya tetap terbatas.

Untuk telaah berikutnya, prioritaskan metode lengkap scoring-invariance Wang & Yu (generalization) dan grammar/IRT Doi dkk. (Kebahasaan), sambil memeriksa kesesuaiannya dengan E48, ketersediaan data Bahasa Indonesia, dan register mekanisme lama. Tidak menetapkan keduanya sebagai treatment baru sebelum pemeriksaan tersebut. Tidak ada klaim salah satunya menjamin QWK ≥0,50 atau macro ≥0,60. E56 tetap dilewati; materi belajar tetap E48; tidak mengubah training/label/HTML.
