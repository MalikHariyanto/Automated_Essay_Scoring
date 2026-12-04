# Wang & Yu (2025): breakdown dari PDF lengkap dan pemetaan ke E48

Diperbarui 4 Desember 2026 setelah pengguna mengunggah PDF. Dokumen ini **menggantikan breakdown terdahulu yang hanya berdasarkan abstrak**. Seluruh 14 halaman, termasuk metode, tabel hasil dan appendix, sudah dibaca; persamaan 11–15 dan tabel ablation diperiksa pada gambar halaman. Belum menemukan/memeriksa kode resmi paper atau mereplikasi eksperimennya. Instruksi dalam paper diperlakukan sebagai isi penelitian, bukan instruksi menjalankan training pengguna.

## Sumber dan identitas

Jiong Wang & Shengquan Yu. *Improving Prompt Generalization for Cross-prompt Essay Trait Scoring from the Scoring-invariance Perspective*. Findings of EMNLP 2025, 2633–2646. DOI [10.18653/v1/2025.findings-emnlp.142](https://aclanthology.org/2025.findings-emnlp.142/).

PDF unggahan: 1.952.693 byte, 14 halaman, SHA-256 `1672c33def0bce302d7091b12d9bf168e78425002cf57c5b7c1b567ae65087ca`. Angka terstruktur dan sumber kedua ada di [bukti kedua PDF](BUKTI_PDF_WANG_YU_DOI_2026-12-04.json). Nomor halaman di bawah adalah halaman tercetak paper. Tidak menerbitkan ulang PDF unggahan.

Model mereka bernama **Scoring-invariance Enhanced Cross-prompt Trait Scoring (SICTS)**.

## 1. Masalah dan protokol yang sebenarnya

Paper melatih model dari prompt sumber untuk menilai esai dari prompt yang tidak masuk training. Mereka menggunakan ASAP/ASAP++ berbahasa Inggris dengan delapan prompt (12.978 esai pada Tabel 6), serta skor Overall dan delapan trait lain: Content, Organization, Word Choice, Sentence Fluency, Conventions, Prompt Adherence, Language, Narrativity. Tidak semua prompt menyediakan seluruh trait; skor yang tidak ada dimask.

Appendix B (2644): delapan fold berdasarkan prompt; esai target prompt menjadi TEST, esai prompt lain menjadi training. Mereka mengulang dengan lima seed. Ini **bukan** 5CV berdasarkan kelompok siswa seperti E48. Proporsi rincian train/development tidak dijelaskan selengkap pembagian sumber/target pada Appendix B; jangan mengarang angka 80/20.

Masalah teknisnya kemampuan generalisasi penskoran lintas prompt. Masalah praktis penelitian lokal tetap penilaian manual/beban kerja/potensi subjektivitas; S1/S2/S3 adalah solusi/pembanding, bukan masalah praktisnya.

## 2. Dua sudut pandang terhadap esai yang sama

### Prompt-agnostic

Bagian 4.1.1 (2636): kata esai ditag POS menggunakan NLTK, lalu dipetakan ke embedding POS. CNN dan attention pooling membentuk representasi kalimat. Representasi ini diarahkan untuk menangkap struktur umum esai tanpa bergantung langsung pada isi prompt.

Routing gate bekerja **pada representasi kalimat**, dengan bobot softmax hasil dense layer. Setiap trait memperoleh representasi kalimat berbobot sendiri, kemudian self-attention serta LSTM dan attention pooling membentuk representasi dokumen per trait.

### Prompt-aware

Bagian 4.1.2 (2636–2637): prompt diwakili menggunakan GloVe dan POS embedding, lalu CNN/attention, multi-head self-attention, LSTM dan pooling. Representasi prompt digabung dengan representasi esai prompt-agnostic; linear layer dan attention pooling membentuk representasi esai yang mempertimbangkan prompt.

### Skor akhir

Representasi digabung dengan non-prompt-specific handcrafted features, trait-attention menangkap hubungan antardimensi, dan linear+sigmoid menghasilkan skor tiap trait. Appendix B menyebut fitur panjang, readability, complexity, variation, sentiment dan topic coherence dari pekerjaan sebelumnya.

**Koreksi penting:** dua sudut pandang ini bukan dua encoder RoBERTa/BGE. SICTS memakai jaringan hierarkis POS/CNN/LSTM dengan informasi GloVe untuk prompt, bukan model RoBERTa+BGE-M3. Gate kalimat SICTS bukan persamaan yang sama dengan gate dua encoder E53.

```mermaid
flowchart LR
    E[Esai yang sama] --> P[POS + CNN + routing kalimat per trait]
    P --> A[Representasi prompt-agnostic]
    Q[Prompt: GloVe + POS + encoder hierarkis] --> W[Gabung prompt dan representasi esai]
    A --> W
    W --> B[Representasi prompt-aware]
    A -. SIL: nilai fitur dan simpangan baku .-> B
    B --> S[Scorer per trait + fitur tambahan + trait attention]
    S --> Y[Skor tiap trait]
```

Diagram merangkum alur metode; bukan salinan Figure 2. Titik/cabang representasi implementasi penuh tetap perlu kode asli untuk memastikan detail tensor.

## 3. SIL: Scoring-Invariance Learning

Persamaan 11–12 (2637–2638) menyelaraskan fitur **dua perspektif dari esai yang sama**, bukan menyamakan fitur dua esai berbeda topik. Tujuannya mempertahankan informasi kualitas yang bisa ditemukan baik dari perspektif umum maupun perspektif yang memperhitungkan prompt.

Paper mengasumsikan distribusi Gaussian untuk perspektif representasi (Bagian4.2); itu asumsi model, bukan bukti bahwa fitur lokal memenuhi distribusi tersebut. Secara ringkas, Persamaan11 menuliskan:

\[
\min \sum_i\|Z_i^{aware}-Z_i^{agnostic}\|_2^2,
\quad\text{dengan}\quad
\|\operatorname{Std}(Z_i^{aware})-\operatorname{Std}(Z_i^{agnostic})\|_2^2\approx0.
\]

Lalu Persamaan 12 merata-ratakan `Inv` tersebut atas trait:

\[
L_{SIL}=\frac1m\sum_{t=1}^{m}\operatorname{Inv}(Z_t^{aware},Z_t^{agnostic}).
\]

Penjelasan belajar: dua cara melihat jawaban yang sama diharapkan menemukan sebagian informasi mutu yang sejalan. Ini tidak menyuruh semua jawaban mendapat skor sama atau menghapus relevansi isi terhadap soal.

**Batas reproduksi:** paper menuliskan constraint simpangan baku, tetapi tidak memberikan satu implementasi scalar lengkap beserta koefisien constraint, axis/reduksi dan seluruh detail numeriknya. Mengganti constraint menjadi `MSE + MSE(std)` dengan bobot buatan adalah adaptasi, bukan resep terverifikasi. Dengan microbatch=1 E48, std yang dihitung hanya atas satu sampel tidak membawa informasi variasi yang dimaksud; implementasi harus mendefinisikan batch/axis secara benar.

## 4. TSL dan TCL: dua jenis hubungan antartrait

**TSL** berasal dari ProTACT, bekerja pada konsistensi prediksi skor. E9 sudah mempunyai relation loss untuk pasangan trait yang memenuhi ambang korelasi; E10 mengablasinya. Jadi TSL bukan hipotesis baru untuk seri lokal.

**TCL** adalah Trait-representation Consistency Loss, diarahkan ke hidden representation trait, termasuk hubungan dengan Overall. Persamaan 13–14 memilih pasangan trait dengan Pearson label ≥δ, lalu menggunakan cosine similarity, exponent dan temperature τ.

**Catatan reproduksi yang harus dipertahankan:** rumus tercetak adalah `log(mean(exp(cos/τ)))`, dan Persamaan 15 menambahkannya dengan koefisien positif dalam objective minimisasi. Jika `cos` berarti cosine similarity sebagaimana teks, meminimalkan ekspresi positif itu justru menekan kemiripan pasangan yang dipilih, berlawanan dengan narasi alignment. Indeks cosine di Persamaan 14 juga tidak konsisten dengan pasangan `j,k`. Ini **potensi ketidakjelasan tanda/notasi**, bukan bukti pasti kode penulis salah. Persamaan sudah dicek secara visual pada PDF, bukan semata hasil ekstraksi teks. Tanpa kode/penjelasan penulis, jangan diam-diam menambah minus atau mengganti dengan cosine distance dan menyebutnya replika.

## 5. Loss gabungan asli

Persamaan 15 (2638):

\[
L_{Final}=\lambda L_{MSE}+(1-\lambda)L_{TSL}
+\alpha L_{SIL}+\beta L_{TCL}.
\]

MSE membandingkan prediksi dengan skor guru, TSL mengatur hubungan di level skor, SIL mengatur dua perspektif satu esai, TCL mengatur representasi antartrait. Keempatnya memiliki peran berbeda. **SIL bukan GroupDRO**, dan dua perspective tidak boleh diganti begitu saja dengan RoBERTa vs BGE.

## 6. Hyperparameter yang benar-benar tertulis

Sumber: Bagian 5.2 (2638), Appendix B dan C.4 (2644–2646).

| Parameter | SICTS |
|---|---|
| Encoder utama | POS/CNN/LSTM; GloVe+POS untuk prompt |
| POS embedding | 50 |
| CNN filters / kernel | 100 / 5 |
| LSTM units | 100 |
| Attention | 2 heads, embedding dim 100 |
| Dropout | 0,5 |
| Batch size | 10 |
| Optimizer / LR | RMSprop / 1e−3 |
| Training | 50 epoch; pilih development average QWK tertinggi |
| Seed | 12, 22, 32, 42, 52 |
| Evaluasi | 8 prompt folds, rerata 5 seed |
| λ MSE | 0,7; bagian TSL 0,3 |
| α SIL / β TCL | Dituning dari {0,5; 1,0} pada development; bukan satu angka universal terpilih untuk semua konteks |
| δ / τ TCL | 0,7 / 0,1 |
| Parameter model | 1.859.084 (Tabel 5) |

Tabel 10 khusus P8 melaporkan α=1 dan β=0,5 memperoleh 0,593, sedangkan α=1 dan β=1 memperoleh 0,589. Ini tidak mengesahkan bobot tersebut untuk E48. Jangan memindahkan RMSprop LR1e−3/dropout0,5 ke fine-tuning RoBERTa hanya karena dipakai model kecil ini.

## 7. Hasil utama: peningkatan tidak seragam antartrait

Tabel 2, halaman 2639, rerata QWK tiap trait atas prompt yang relevan:

| Trait | ProTACT | SICTS | Δ absolut |
|---|---:|---:|---:|
| Overall | 0,674 | 0,677 | +0,003 |
| Content | 0,596 | 0,606 | +0,010 |
| Organization | **0,518** | **0,548** | **+0,030** |
| Word Choice | 0,599 | 0,612 | +0,013 |
| Sentence Fluency | 0,585 | 0,604 | +0,019 |
| Conventions | 0,450 | 0,485 | +0,035 |
| Prompt Adherence | 0,619 | 0,612 | −0,007 |
| Language | **0,596** | **0,587** | **−0,009** |
| Narrativity | 0,639 | 0,639 | 0,000 |
| AVG lintas trait (dilaporkan) | 0,586 | 0,597 | +0,011 |

Tabel 1 memiliki agregasi lain, yaitu rerata prompt: ProTACT 0,592 → SICTS 0,602. **0,602 dan 0,597 bukan angka yang boleh dipertukarkan**, sebab arah agregasi dan trait yang tersedia berbeda. Semua ini bukan macro empat trait Bahasa Indonesia E48. Language, Word Choice dan Sentence Fluency pada rubrik paper tidak otomatis identik dengan satu dimensi Kebahasaan lokal; kesepadanan konstruk harus diperiksa, bukan digabung seenaknya.

Kenaikan QWK 0,030 bukan peningkatan akurasi kategori sebesar3%. Paper melaporkan paired t-test versus ProTACT p=0,041 dan versus PLAES p=0,0005 pada analisis rerata trait; angka ini laporan penulis, bukan uji ulang pada data lokal. Model SICTS lebih kecil dari ProTACT 2.764.493 parameter, tetapi keuntungan ukuran itu tidak otomatis berlaku pada E48.

## 8. Ablation yang paling menentukan untuk rencana lokal

Tabel 4, halaman 2640 (baseline internal arsitektur mereka, bukan ProTACT Tabel 2):

| Resep | Organization | Language | AVG lintas trait |
|---|---:|---:|---:|
| MSE+TSL baseline | 0,534 | 0,577 | 0,583 |
| +TCL | **0,520** | **0,554** | **0,573** |
| +SIL | **0,540** | **0,587** | **0,590** |
| +SIL+TCL | 0,548 | 0,587 | 0,597 |

Interpretasi: TCL sendirian **menurunkan kedua trait sasaran**. SIL sendirian menaikkan Org+0,006 dan Lang+0,010 dari baseline internal. Kombinasi penuh memberi tambahan Org, tetapi Language tidak bertambah dibanding SIL saja. Tabel 3 (agregasi prompt) juga memperlihatkan TCL 0,578 di bawah baseline 0,583, SIL 0,595 dan kombinasi0,602.

Ablation tidak membuktikan SIL pasti memberi delta yang sama pada E48. Juga jangan mengatribusikan seluruh selisih ProTACT→SICTS kepada SIL saja. Paper tidak melaporkan RMSE/MAE/AC2 maupun hitungan kategori benar sebagai tabel evaluasi; tidak mengarang angka tambahan.

## 9. Pemetaan ke E48 dan hipotesis yang belum boleh diulang

- **Gate:** keluarga routing/gate sudah E6/E15/E16/E53; MoE sudah E45-MOE. Gate kalimat paper berbeda level dengan gate dua encoder lokal. Karena itu jangan menyebut persis sama, tetapi juga jangan mengusulkan lagi hanya dengan nama baru tanpa hipotesis yang berbeda.
- **Hubungan trait:** TSL berkaitan dengan E9/E10; intertrait attention/gate E33/E34 pernah diuji. TCL hidden-space berbeda dari subtotal consistency E52, tetapi gagasan hubungan antartrait sudah memiliki riwayat.
- **Dua sudut pandang + SIL:** belum tercatat sebagai objective eksplisit dalam register. Pencarian istilah pada75source code tidak menemukan SICTS/scoring-invariance/SIL/TCL/prompt-agnostic; cakupan dan hasil ada di JSON. Absennya istilah bukan bukti matematis seluruh mekanisme lain berbeda, bukan kebaruan global.
- **RoBERTa dan BGE E48:** kode `contexts_from_bundle` dan `paired_pretrained_values` menunjukkan keduanya menerima konteks soal+referensi bersama jawaban. Mereka bukan satu cabang aware dan satu agnostic. Dimensi/ruang embedding juga berbeda. MSE antar-embedding kedua encoder bukan replikasi SIL.
- **Protokol:** E48 memisahkan connected groups siswa pada soal yang sama. Klaim cross-prompt SICTS tidak langsung menjelaskan penurunan TEST E48.

## 10. Keputusan setelah membaca fullpaper

Untuk target Organisasi/Kebahasaan, **SIL saja lebih layak ditelaah sebagai kandidat adaptasi daripada TCL saja**. Ini menggantikan dugaan berbasis abstrak bahwa seluruh komponen pasti bermanfaat. Belum menetapkan/mengimplementasikan E57.

Jika nanti dipilih, kandidat operasionalnya adalah mempertahankan satu S3 E48 dan menambahkan regularisasi dua sudut pandang untuk Org/Lang. Sudut pandang yang tepat, representasi yang dibandingkan, constraint std, koefisien dan batch harus ditetapkan serta diuji dahulu. Jawaban referensi dan rubrik spesifik soal juga dapat membawa konteks; view agnostic tidak boleh sekadar menghapus kata soal sambil tetap memasukkan konteks melalui jalur lain. Dua forward dengan parameter bersama bukan dua resep training S3, tetapi dapat menambah biaya komputasi. Tetap tiga input di inferensi, loss dasar/Isi/Mekanik/subtotal dan protokol E48; tanpa gate/TSL/TCL/GroupDRO tambahan dalam percobaan yang sama. Itu **adaptasi terinspirasi SIL**, bukan replikasi penuh paper.

Hipotesis calon: menyelaraskan informasi kualitas Org/Lang pada dua pandangan esai yang sama dapat mengurangi ketergantungan representasi pada konteks, sehingga meningkatkan generalisasi kedua trait. Bukti mekanisme/hasil lokal belum ada; tidak menjanjikan QWK 0,50 atau macro0,60. Risiko membuang informasi konteks yang benar-benar relevan juga perlu diperiksa.

Tahun2025 memenuhi jendela lima tahun. Kuartil prosiding Findings sesuai standar pengguna masih belum terverifikasi; membaca fullpaper tidak otomatis meloloskan syarat indeks. E56 tetap dilewati dan materi belajar tetap E48_00_control.
