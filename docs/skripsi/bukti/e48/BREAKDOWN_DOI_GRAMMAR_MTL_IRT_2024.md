# Doi, Sudoh & Nakamura (2024): grammar, MTL dan IRT dari PDF lengkap

Dibaca 4 Desember 2026 setelah pengguna mengunggah PDF, selama breakdown Wang & Yu berlangsung. Seluruh 14 halaman termasuk Appendix A dan B dibaca; Table 7 grammar auxiliary diperiksa secara visual. Target lokal tetap Organisasi dan Kebahasaan masing-masing QWK≥ 0,50. Tidak membuat atau menjalankan training.

## Sumber

Kosuke Doi, Katsuhito Sudoh & Satoshi Nakamura. *Automated Essay Scoring Using Grammatical Variety and Errors with Multi-Task Learning and Item Response Theory*. BEA 2024, 316–329. [Paper](https://aclanthology.org/2024.bea-1.26/). PDF 1.476.550 byte, SHA256 `f381bb4ad69bd8d1b87d9a62a418f4e0d3ab684bd68caf9e50510d01762b6905`. [Kode resmi yang dinyatakan paper](https://github.com/ahclab/aes-grammar-mtl-irt); kode belum diaudit pada giliran ini. [Bukti terstruktur kedua PDF](BUKTI_PDF_WANG_YU_DOI_2026-12-04.json).

## Temuan paling penting untuk tujuan pengguna

**Paper meningkatkan prediksi skor holistik, sementara prediksi grammar sebagai tugas bantu justru mendekati QWK nol.** Jangan membaca hasil holistik 0,779 atau multi-IRT0,778 sebagai QWK grammar atau macro multi-trait. Ini mengubah penilaian relevansi dari saat hanya abstrak yang tersedia: paper relevan untuk fitur grammar, tetapi tidak menyediakan bukti keberhasilan langsung menaikkan output Kebahasaan ke0,50.

## 1. Apa yang diuji?

Target utama satu skor holistik. Model memakai BERT untuk esai dan fitur grammar eksplisit. Tugas bantu memprediksi grammar score manusia atau kemampuan grammar laten dari IRT. Organisasi bukan target prediksi utama terpisah dalam eksperimen mereka.

Dataset ASAP/ASAP++ Inggris, delapan prompt. Model dibuat per prompt, dengan5 fold train/dev/test60/20/20 dan3 seed. Skor grammar memakai Conventions pada P1/P2/P7/P8 serta Language pada P3–P6 (footnote7,320). Konstruk itu tidak otomatis sama dengan Kebahasaan rubrik Indonesia.

## 2. Dua jenis fitur yang berbeda

### Positive features: `type256`

CEFR-J Grammar Profile menggunakan pola regex linguistik untuk501 bentuk, dipetakan ke256 item grammar. Setiap item menjadi indikator0/1 apakah digunakan dalam esai. Ini merepresentasikan variasi struktur grammar, bukan sekadar jumlah kata/panjang kalimat atau tingkat typo.

### Negative features: `err54`

GECToR-large menghasilkan koreksi; ERRANT mengelompokkan54 jenis error, dihitung relatif per 100 kata. Ini proxy otomatis yang dapat salah, bukan anotasi guru atau bukti bahwa setiap koreksi model pasti benar.

Keduanya perangkat berbahasa Inggris. Menjalankan CEFR-J/GECToR/ERRANT Inggris pada esai Indonesia tidak mereplikasi konstruk grammar yang benar. Paper sendiri (Limitations,324) mengakui pembuatan alat serupa bahasa lain sulit; Universal Dependencies disebut sebagai arah alternatif dengan keterbatasan.

## 3. IRT dalam paper ini

Setiap item grammar diperlakukan seperti item pengukuran. Model2PL (Persamaan1,318):

\[
P_{ij}(\theta_i)=\frac{1}{1+\exp[-a_j(\theta_i-b_j)]},\quad D=1.
\]

`theta_i` kemampuan grammar penulis/esai, `a_j` daya diskriminasi item dan `b_j` kesulitan item. Parameternya diestimasi dari pola penggunaan grammar tanpa memerlukan skor grammar manusia, lalu **dibekukan** selama training scorer.

Bukan berarti cukup memasukkan kolom skor1–2 ke IRT: diperlukan matriks penggunaan item grammar. Paper juga mengakui item tidak muncul bisa disebabkan topik, bukan penulis tidak mampu.

Empat transformasi `g_ij` yang diuji (319):

- `multiply_b`: g×kesulitan item b.
- `prob`: g diganti probabilitas2PL.
- `multiply_prob`: g×probabilitas.
- `add_prob`: 0,5g+0,5probabilitas.

`multiply_b` terbaik untuk skor holistik. Mengganti/menggabungkan dengan probabilitas kemampuan tidak lebih baik daripada `type256` dalam rerata hasil mereka. Jika diadaptasi lokal, estimator item/kemampuan dan scaler harus memiliki batas TRAIN fold yang jelas; dokumen ini tidak mengklaim telah mengaudit batas fitting kode penulis.

## 4. Empat arsitektur

- `cat`: concat CLS BERT dan vektor grammar → FFNN.
- `net`: grammar → FFNN, concat hasilnya dengan CLS → FFNN skor.
- `multi`: bentuk net dengan keluaran skor utama dan grammar dari bagian atas yang dibagi bersama.
- `dual`: skor grammar diprediksi dari FFNN grammar, sedangkan skor utama dari gabungan fitur grammar dan BERT.

`-hum` memakai target grammar manusia; `-irt` memakai kemampuan IRT sebagai target bantu. Figure1 dan Bagian3.2 (319–320) menjelaskan perbedaan ini. Dual bukan dua model S3 lengkap; dua tugas berasal dari satu sistem.

## 5. Pengaturan training asli

| Parameter | Paper |
|---|---|
| Backbone | bert-base-uncased |
| Maksimum input | 512 token |
| Normalisasi target | −1 sampai1 |
| Loss | MSE, tugas utama dan bantu |
| Bobot utama yang diuji | 0,8 atau0,6; eksperimen lanjut utama 0,8/bantu0,2 |
| Optimizer/LR | Adam/1e−5 |
| Epoch | 10 |
| Batch dicari | 4/8/16/32, dipilih dev per prompt |
| Dropout/activation | 0,2/ReLU |
| Grammar FFNN | 3 hidden layers; unit setengah dimensi fitur |
| Top FFNN | hidden 512; depth dipilih di devP1; MTL terbaik3 layer |
| Repetisi | 5 fold×3 seed; rerata hasil |

Ini resep BERT-hybrid paper, bukan nilai optimal RoBERTa+BGE. Mengganti seluruh optimizer/backbone/loss/arsitektur E48 sekaligus tidak menjadi satu treatment yang terisolasi.

## 6. Hasil utama: skor holistik

Tabel 3/4,321–322:

| Model/fitur | Rerata QWK holistik |
|---|---:|
| BERT baseline | 0,760 |
| cat + type256 | 0,767 |
| net + type256 | 0,770 |
| multi-hum + type256 | 0,773 |
| dual-hum + type256 | 0,775 |
| dual-hum + err54 | 0,774 |
| dual-hum + type256+err54 | 0,775 |
| dual-hum + multiply_b | **0,779** |

Kenaikan terbaik+0,019QWK. Menggabungkan fitur positif dan error tidak memberi sinergi tambahan dalam rerata. Table 6: multi-IRT0,778 dan dual-IRT0,772 juga **holistik**, bukan akurasi memprediksi kemampuan grammar.

Penulis menyatakan hasil0,779 belum melampaui pembanding yang dilaporkan0,794/0,791 (323). Tidak menyebut metode ini SOTA universal atau unggul pada semua prompt. Perbandingan dengan E48macro4trait0,434555 tidak sepadan karena target, data dan protokol berbeda.

## 7. Hasil tugas bantu grammar: bagian yang tidak boleh dilewatkan

Appendix A, Table 7,327, model-model dari Table 4:

| Fitur | Rerata QWK grammar auxiliary |
|---|---:|
| type256 | **0,016** |
| err54 | **0,008** |
| type256+err54 | **0,039** |
| multiply_b | **−0,001** |
| prob | 0,008 |
| multiply_prob | 0,018 |
| add_prob | 0,011 |

Paper menjelaskan prediksi mendekati modus per prompt. Bobot grammar0,2 dianggap salah satu kemungkinan; ketika dinaikkan ke0,4, prediksi utama memburuk. Mereka menyatakan perlu penelitian lebih lanjut untuk memprediksi berbagai trait bersamaan.

**Implikasi langsung:** kemampuan fitur grammar membantu prediksi total tidak membuktikan model menjadi penilai grammar yang baik. Kandidat terbaik holistik `multiply_b` malah memiliki auxiliary QWK −0,001. Tabel ini tidak membuktikan semua metode berbasis grammar/IRT gagal; cakupannya model dan konfigurasi yang dilaporkan.

Appendix B menampilkan confusion matrix penjumlahan5 fold×3 seed. Jangan menjadikan hitungannya jumlah prediksi unik satu TEST run atau membandingkan denominatornya langsung dengan540jawaban TEST E48.

## 8. Hubungan dengan seri lokal dan keputusan

E43/E44 sudah menguji fitur bahasa/mekanik permukaan. `type256`/`err54`/IRT lebih khusus dan tidak identik dengan8/10fitur lokal, tetapi ide umum menambah fitur bahasa sudah memiliki riwayat. E48 juga sudah multi-trait; menambah label grammar yang sama dengan Kebahasaan tidak otomatis menjadi tugas bantu baru.

Untuk target Org/Lang≥ 0,50, paper ini **bukan pilihan utama treatment berikutnya**: hasil utamanya holistik, auxiliary grammar hampir nol, tidak memberi target Organisasi tersendiri, dan ekstraktor Inggris tidak siap dipindahkan ke Indonesia. Tetap berguna sebagai referensi konstruk, desain eksperimen, serta contoh bahwa peningkatan total tidak menjamin peningkatan semua aspek.

Tidak mengganti label guru dengan theta IRT atau keluaran GEC tanpa validasi. Tidak mengklaim IRT siap dipakai dari tabel skor saja. Belum mengimplementasikan E57. Tahun2024 sesuai jendela; bukti indeks kuartil BEA sesuai ketentuan pengguna belum terverifikasi.
