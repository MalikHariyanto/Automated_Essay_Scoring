# Wang & Yu (2025): breakdown dan hubungan dengan E48

4 Desember 2026. Pengguna meminta breakdown paper, belum meminta implementasi atau menetapkan treatment E57. Target pengguna tetap QWK Organisasi dan Kebahasaan masing-masing ≥0,50; E56 dilewati.

## Identitas dan batas pemeriksaan

Jiong Wang & Shengquan Yu. *Improving Prompt Generalization for Cross-prompt Essay Trait Scoring from the Scoring-invariance Perspective*. Findings of EMNLP 2025, 2633–2646. DOI [10.18653/v1/2025.findings-emnlp.142](https://aclanthology.org/2025.findings-emnlp.142/).

Sumber primer yang berhasil dibaca: metadata dan abstrak resmi penerbit dalam [XML ACL Anthology](https://github.com/acl-org/acl-anthology/blob/master/data/xml/2025.findings.xml), volume `emnlp`, paper `142`. PDF `https://aclanthology.org/2025.findings-emnlp.142.pdf` kembali mengembalikan HTTP 403. Pencarian repositori publik tidak menemukan sumber metode lengkap yang dapat dipastikan milik paper ini. File pihak ketiga ACL-Data yang ditemukan hanya memuat metadata, bukan isi paper. Jangan menyatakan PDF/full method/kode penulis sudah dibaca.

Karena itu breakdown di bawah menjelaskan bagian yang terverifikasi dan memberikan ilustrasi konseptual. Tidak mengarang rumus objective, cara membentuk pasangan, augmentation, backbone, dataset, jumlah trait, learning rate, lambda loss, angka QWK atau ablation.

## 1. Masalah teknis yang dibahas

Paper membahas **cross-prompt essay trait scoring**: mempelajari kemampuan penskoran dari prompt sumber agar dapat menilai trait esai pada prompt lain. Model perlu mempelajari indikator kualitas tulisan yang dapat dipakai lintas topik, bukan hanya pola yang berguna pada prompt sumber.

Ini masalah teknis pada solusi AES. Dalam penelitian pengguna, masalah praktis tetap penilaian manual, beban penilaian dan potensi subjektivitas. S1/S2/S3 merupakan rancangan solusi/pembanding, bukan masalah praktisnya. Paper Wang & Yu memberi acuan untuk kemungkinan keterbatasan generalisasi dari solusi otomatis tersebut.

Hipotesis tentang shortcut topik adalah motivasi yang masuk akal dari tugas ini, tetapi penurunan skor E48 sendiri belum membuktikan model lokal memakai shortcut tersebut.

## 2. Tiga komponen yang disebut abstrak

### A. Scoring-invariant learning objective

Abstrak membedakan pendekatan ini dari penelitian yang terutama mempelajari representasi prompt-invariant. Objective yang diusulkan diarahkan agar model memperhatikan informasi intrinsik esai yang mencerminkan kualitasnya dan mempelajari fitur penskoran yang umum.

Ilustrasi, bukan contoh eksperimen paper: dua jawaban tentang lingkungan dan kesehatan sama-sama memiliki urutan gagasan yang runtut. Dengan rubrik Organisasi yang sepadan, model diharapkan menggunakan bukti keruntutan, alih-alih menganggap kata tertentu dari topik latihan sebagai penentu mutu organisasi.

Invariance tidak berarti semua jawaban harus mendapat skor sama, isi tidak perlu sesuai soal, atau semua prompt selalu memiliki rubrik identik. Cara penulis membentuk constraint, pasangan, lingkungan atau penalti belum diketahui dari sumber yang dapat dibaca. Jangan mengisi kekosongan ini dengan IRM, GroupDRO, contrastive loss atau augmentasi acak lalu mengklaim itu rumus Wang & Yu.

### B. Trait feature extraction network dengan routing gates

Abstrak menyebut routing gates untuk mengekstraksi fitur spesifik trait. Secara konseptual, tiap trait dapat membutuhkan bagian informasi yang berbeda: bukti kualitas Organisasi tidak sama dengan bukti Kebahasaan.

Routing gate mengatur aliran fitur untuk membantu pemisahan tersebut. Namun abstrak tidak cukup untuk menentukan jumlah cabang/expert, input gate, bentuk aktivasi, dimensi atau persamaan routing yang dipakai penulis.

**Pembedaan penting untuk E48:** paper ini tidak terverifikasi menggunakan RoBERTa+BGE-M3. Gate dua encoder dalam E6/E15/E16/E53 adalah adaptasi lokal. Menyebut rujukan yang sama tidak membuktikan arsitekturnya replika paper.

### C. Trait consistency scoring objective

Menurut abstrak, objective ini mendorong keseimbangan antara keragaman fitur khusus trait dan konsistensi penskoran antartrait.

Secara konsep, model tetap memiliki representasi yang sesuai masing-masing aspek, sambil belajar menghasilkan penilaian yang koheren terhadap bukti tulisan. Ini **tidak menyatakan skor Organisasi harus sama dengan skor Kebahasaan**. Dalam rubrik lokal, jawaban boleh runtut tetapi banyak masalah bahasa. Konsistensi tidak membenarkan menghapus perbedaan itu.

Bentuk matematis konsistensi dan peran label/correlation belum dapat ditetapkan dari abstrak. Tidak boleh langsung disamakan dengan menjumlahkan skor, penalti beda angka antartrait, atau memaksa korelasi tinggi.

## 3. Gambaran konseptual, bukan diagram arsitektur asli

```mermaid
flowchart LR
    A[Esai] --> B[Representasi esai]
    B --> C[Routing fitur per trait]
    C --> D[Prediksi skor tiap trait]
    E[Scoring-invariance objective] -. mengarahkan training .-> B
    F[Trait consistency objective] -. mengarahkan training .-> D
```

Diagram hanya memetakan fungsi yang disebut abstrak. Letak pasti objective, cabang/jaringan lengkap dan aliran gradien harus diperiksa dari PDF, bukan disimpulkan dari diagram ini.

## 4. Hasil yang boleh dan belum boleh dinyatakan

Abstrak menyatakan eksperimen menunjukkan manfaat pada penskoran multi-trait dan peningkatan pada prompt dengan data terbatas. Ini klaim kualitatif penulis, belum penghitungan ulang hasil.

| Detail | Status |
|---|---|
| Topik cross-prompt dan multi-trait | Terverifikasi dari judul/abstrak resmi |
| Tiga komponen di atas | Terverifikasi dari abstrak resmi |
| Angka QWK Organisasi/Kebahasaan, rerata dan baseline | Belum diperiksa dari tabel hasil |
| Dataset, pembagian train/dev/test dan jumlah seed | Belum diperiksa dari metode lengkap |
| Backbone, LR, batch, epoch, bobot loss | Belum diperiksa dari metode lengkap |
| Ablation tiap objective dan routing | Belum diperiksa |
| Kode resmi penulis untuk paper ini | Belum ditemukan/terverifikasi |

Jangan memasukkan angka hasil E48/E53 sebagai angka paper, atau memakai hyperparameter lokal E48 seolah rekomendasi Wang & Yu.

## 5. Hubungan dengan protokol dan riwayat penelitian lokal

| Komponen/persoalan | Penelitian lokal | Implikasi |
|---|---|---|
| Cross-prompt | Split E48 berdasarkan connected groups siswa pada kumpulan soal yang sama, bukan otomatis prompt baru | Penurunan TEST E48 tidak sama dengan bukti kegagalan cross-prompt; manfaat paper tidak langsung dapat dipindahkan |
| Routing per trait | E6/E15/E16/E53 sudah keluarga gate encoder per trait | Mengulang gate bukan hipotesis baru |
| Hubungan/regularisasi antartrait | E9 menggabungkan MSE dengan relation_error pada pasangan trait; E10 mengablasi relation loss; E33/E34 mengubah intertrait processing | Trait consistency Wang & Yu belum boleh dinyatakan baru atau sama sebelum rumus dibandingkan |
| Subtotal consistency | E52 menghubungkan prediksi subtotal dengan penjumlahan trait | Arti consistency E52 berbeda dari deskripsi umum consistency pada abstrak Wang & Yu; kesamaan nama bukan bukti mekanisme sama |
| Scoring-invariant objective | Belum dapat dicocokkan persamaan aslinya | Ini kandidat telaah, bukan treatment baru yang kebaruannya sudah disahkan |

Catatan E53 sendiri menyatakan gate dua encoder adalah adaptasi lokal berdasarkan metadata/abstrak, bukan replikasi rumus/angka paper. Audit ini mempertahankan batas tersebut.

## 6. Apa artinya untuk target QWK ≥0,50

E48 Organisasi OOF/TEST 0,486437/0,309824; Kebahasaan 0,520858/0,377567. Penurunan TEST memberi alasan menguji generalisasi dan stabilitas, tetapi belum menentukan penyebab. Distribusi label, kelompok siswa, ketidakpastian sampel dan mutu konstruk/rubrik juga perlu dipertimbangkan.

Pelajaran yang relevan dari paper adalah mempertanyakan apakah informasi yang dipakai untuk menilai trait dapat dipakai pada konteks lain. Tidak ada bukti terverifikasi di sini bahwa menambah gate atau objective tertentu akan membuat dua QWK lokal melewati 0,50.

Sebelum implementasi, diperlukan PDF/metode lengkap untuk (1) menentukan definisi scoring-invariance dan trait consistency, (2) membandingkan persamaan dengan E9/E10/E33/E34/E52/E53, (3) memeriksa kebutuhan data dan kecocokan protokol, serta (4) memilih satu treatment yang benar-benar berbeda. Backbone dan hyperparameter E48 tetap acuan jika nantinya dipilih improvement, satu S3+treatment, input/perangkat otomatis. Tidak membundel routing dan dua objective sekaligus lalu mengklaim satu perubahan yang terisolasi.

## 7. Status standar literatur

Tahun 2025 sesuai jendela lima tahun. Venue Findings of EMNLP adalah prosiding; bukti kuartil Q1–Q3/SINTA sesuai ketentuan pengguna belum terverifikasi. Jangan menyamakan reputasi konferensi dengan bukti indeks yang diminta. Paper ini acuan teknis relevan dengan batas tersebut, belum seluruh standar penelitian terpenuhi.
