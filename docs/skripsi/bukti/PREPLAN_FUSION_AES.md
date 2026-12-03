# Preplan eksperimen fusion untuk S3 AES

**Pembaruan keputusan penulis:** pelaksanaan berikutnya satu perubahan/satu konfigurasi baru per eksperimen, berurutan. Daftar F0–F14 merupakan inventaris opsi; tidak dijalankan sebagai satu notebook berisi seluruh kandidat. Bagian screening beberapa kandidat di bawah adalah rancangan awal sebelum keputusan ini. Pembanding kontrol harus tetap setara, dan kebutuhan mengulang kontrol dijelaskan terpisah.

Disusun 3 Desember 2026 dari daftar metode yang diberikan penulis dan inspeksi
kode E50. Status: **rencana awal, belum implementasi, belum hasil penelitian**.
E50 tetap berjalan sesuai resepnya; dokumen ini tidak mengubah notebook E50.
Kode F0–F14 di bawah adalah identitas kandidat rencana, bukan nomor run GPU.
Nomor eksperimen implementasi diberikan berurutan setelah E50.

## 1. Pertanyaan dan kontrol

Pertanyaan: apakah cara menggabungkan representasi RoBERTa dan BGE-M3 membantu
prediksi empat trait setiap jawaban, dibandingkan concatenation saat ini?
Keduanya mengolah teks, sehingga ini fusion dua representasi teks, bukan
eksperimen vision-language atau dua modalitas fisik yang berbeda.

S3 E50 memakai satu encoder RoBERTa dan empat jalur ScalarMix per trait. Untuk tiap trait:
CLS/window pooling -> LayerNorm768. BGE frozen memberi vektor1024, lalu
Linear1024→256 + LayerNorm256. Concatenation menghasilkan fitur1024 yang
diteruskan ke jalur head/attention. Head subtotal1024→64→1 memakai rerata fitur
fusion keempat trait. Attention soal/rubrik/antartrait sudah ada, tetapi itu
tidak sama dengan attention untuk menggabungkan kedua encoder.

Kontrol F0 menggunakan resep training E50 yang dibekukan sebelum eksperimen
fusion. Default rencana: loss kontrol E50 (rasio Org1,2/Lang1/Mech1). Jika hasil
E50 sudah lengkap, resep pemenang development dapat ditetapkan dahulu sebagai
kontrol baru, dengan catatan eksplisit. Jangan memilih resep dari hasil test
atau mengganti loss ketika membandingkan operator fusion.

Hipotesis umum: penggabungan yang mempertimbangkan kesesuaian/reliabilitas
representasi dapat membantu membedakan kualitas jawaban. Ini tidak berarti
fusion baru otomatis mengatasi ketimpangan kelas atau menaikkan seluruh metrik.

## 2. Ruang fitur dan perbandingan yang adil

Untuk operator yang memerlukan dimensi sama, definisikan tiap trait t:

    u_t = LayerNorm(P_R(r_t)), r_t berdimensi768
    v   = LayerNorm(P_B(b)),   b berdimensi1024
    u_t, v berdimensi d; d=256 adalah setelan pilot lokal awal
    z_t = Fusion(u_t, v)
    h_t = adapter(z_t) -> dimensi1024 untuk jalur head lama

P_R/P_B adalah pemetaan trainable. Menyamakan jumlah dimensi saja tidak
menjamin koordinat kedua encoder mempunyai makna yang sama; pemetaan dipelajari
melalui training. Normalisasi cabang diterapkan konsisten antarkandidat.

F1 adalah concatenation dengan alignment/adapter yang sama keluarga desainnya,
sebagai kontrol terhadap penambahan proyeksi RoBERTa dan adapter. Bandingkan
F1 dengan F0 sebelum mengatribusi perubahan kandidat pada operator fusion.
Lebar input adapter berbeda antara concat dan sum/gate. Karena itu catat
jumlah parameter dan kapasitas, dan gunakan kontrol kapasitas yang mendekati
untuk konfirmasi. Jangan menyebutnya ablasi operator murni bila adapter atau
parameter trainable berbeda. Sesuaikan jalur subtotal secara konsisten melalui
fitur1024; jangan diam-diam mengubah jumlah head atau tugas yang dilatih.

## 3. Kandidat fusion dan hipotesis

| ID | Metode / implementasi awal | Fungsi dan hipotesis pada AES | Batas dan prioritas |
|---|---|---|---|
| F0 | Concat asli: [RoBERTa768; BGE256] | Kontrol dua representasi yang sudah berjalan | Wajib sebagai acuan |
| F1 | Concat dengan alignment u/v dan adapter | Mengukur dampak pemetaan/adapter sebelum mengganti operator | Wajib untuk perbandingan operator dimensi sama |
| F2 | Sum: u+v; mean=(u+v)/2 | Menggabungkan kedua sumber secara ringan; menguji apakah keduanya cukup saling melengkapi tanpa concat | Prioritas awal. Sum/mean hanya beda faktor konstan yang dapat diserap layer berikutnya; jangan keduanya dianggap teknologi terpisah |
| F3 | Hadamard: u⊙v | Memodelkan interaksi per koordinat; fitur kuat bersama dapat menjadi sinyal kualitas | Prioritas awal kedua; nilai kecil dapat menekan informasi berguna. Perlu alignment trainable |
| F4 | Element-wise max | Memilih respons terbesar setiap koordinat; menguji penggabungan sinyal kuat dari salah satu encoder | Prioritas rendah; dapat kehilangan informasi sumber dan koordinat negatif |
| F5 | Weighted sum: alpha*u+(1-alpha)*v, alpha=sigmoid(a) | Satu bobot global dipelajari dari loss; menguji apakah porsi tetap kedua encoder lebih baik daripada porsi sama | Prioritas awal, baseline ringan untuk gate dinamis. Alpha0,5 sama dengan mean |
| F6 | Gated fusion: g=sigmoid(W[u;v]+c), z=g⊙u+(1-g)⊙v | Bobot bergantung fitur jawaban; menguji apakah kontribusi encoder perlu berbeda antarjawaban/trait | Prioritas awal. Mulai router shared antartrait agar parameter terkendali; gate yang sama tetap memberi nilai berbeda karena u_t berbeda. GMU adalah varian formal dengan transformasi cabang, bukan otomatis eksperimen tambahan identik |
| F7 | Bilinear/tensor: mulai satu versi low-rank, misalnya MLB atau LMF | Menangkap interaksi lintas koordinat yang tidak eksplisit pada sum/concat | Tahap kedua. Pilih satu resep setelah audit paper; MCB/MFB/MFH/MUTAN/BLOCK adalah alternatif keluarga, bukan semuanya wajib dijalankan |
| F8 | FiLM: gamma(v)⊙u+beta(v); lalu arah balik sebagai ablasi terpisah | BGE mengondisikan fitur RoBERTa; menguji apakah representasi semantik dapat memodulasi fitur penilaian | Tahap kedua; arah modulasi adalah variabel eksperimen. Conditional LayerNorm dapat diuji terpisah. Conditional BatchNorm/AdaIN tidak menjadi default untuk vektor teks/microbatch1 |
| F9 | Cross-attention, lalu co-attention atau self-attention fitur gabungan sebagai varian berbeda | Pertukaran informasi pada token/window, bukan hanya vektor akhir | Tahap lanjutan; memerlukan perubahan fitur/caching BGE. Jangan menganggap semua varian satu perubahan |
| F10 | Late fusion skor S1/S2: rata-rata, bobot learned OOF, kemudian stacking jika layak | Menguji apakah menggabungkan keputusan sudah cukup tanpa interaksi fitur | Jalur pembanding terpisah. Stacking perlu group cross-fitting/nested evaluation; melatih dan mengevaluasi meta-model pada OOF yang sama bukan validasi independen |
| F11 | Graph-based fusion pada node encoder/window/trait | Menguji pertukaran informasi terstruktur | Eksploratif; definisi node/edge harus jelas dan tidak memasukkan skor guru sebagai fitur. Attention antartrait sudah ada dalam kontrol |
| F12 | Mixture of Experts khusus level fusion | Router memilih cara/expert penggabungan representasi | Eksploratif. E45 MoE pernah diuji pada hidden trait, sehingga bukan eksperimen fusion encoder yang identik; manfaat lama sangat kecil |
| F13 | Contrastive alignment + fusion yang tetap | Menyelaraskan representasi kedua encoder dari jawaban yang sama sebelum scoring | Objective tambahan, bukan operator fusion langsung. Uji sebagai eksperimen loss terpisah; microbatch1/gradient accumulation tidak otomatis menyediakan in-batch negatives |
| F14 | Bottleneck tokens / attention bottlenecks | Membatasi pertukaran token/window melalui sedikit token penghubung | Tahap lanjutan setelah F9, jika biaya token-level menjadi masalah; jumlah token bottleneck adalah hyperparameter lokal |

Bilinear penuh z_k=u^T W_k v dan TFN penuh tidak menjadi prioritas awal:
outer product [u;1]⊗[v;1] pada d256 menghasilkan66049fitur. Menyalurkannya
langsung ke1024dimensi dapat memerlukan puluhan juta parameter. Dengan269siswa,
biaya dan kapasitas itu perlu alasan lebih kuat daripada sekadar ekspresivitas.
SE-block pada vektor fitur dapat dipertimbangkan sebagai channel gating;
CBAM/spatial attention tidak dipindahkan utuh dari citra tanpa definisi spasial
yang relevan pada representasi teks.

## 4. Attention: perubahan informasi yang harus dipisahkan

Saat ini BGE dicache menjadi satu vektor per jawaban. Cross-attention satu
query terhadap hanya satu key memberi softmax=1, sehingga tidak menguji
pemilihan informasi yang berarti. F9 perlu beberapa token/window BGE sebagai
key/value, beserta mask dan aturan pooling.
Jika jawaban hanya memiliki satu window, memakai satu vektor per window tetap
memberi satu key; periksa cakupan multi-key sebelum memilih desain tersebut.

Tokenizer RoBERTa dan BGE berbeda; indeks token yang sama tidak diasumsikan
merepresentasikan kata yang sama. Menambah akses token/window juga mengubah
informasi yang tersedia. Maka bandingkan F9 dengan kontrol concat/pooling
yang memperoleh informasi token/window yang sama, selain kontrol vektor F0.
Catat biaya cache/memori/waktu. Tidak memasukkan label guru atau prediksi test
ke attention, gate, fitur graph, atau fitur meta-model.

## 5. Tahapan fusion adalah klasifikasi desain

- Early/input fusion: penggabungan di input/fitur sangat awal. Dalam penelitian
  ini penggabungan soal+kunci adalah penyusunan konteks input; tidak otomatis
  merupakan penggabungan representasi dua encoder. Mengubah desain input perlu
  eksperimen tersendiri karena dapat mengubah tugas/tokenisasi.
- Intermediate/feature fusion: F0–F9 terutama menggabungkan fitur encoder;
  S3 saat ini termasuk kelompok ini.
- Late/decision fusion: F10 menggabungkan prediksi masing-masing sistem.
- Hybrid: penggabungan beberapa tahap; dilakukan setelah komponen tunggal
  dipahami, agar penyebab perubahan hasil tetap dapat ditelusuri.

## 6. Urutan yang disarankan

1. Bekukan resep kontrol, identitas data/rubrik, fold dan kriteria seleksi.
2. Prioritas praktis pertama: F0/F1, sum F2, weighted sum F5, gate F6.
   Hadamard F3 menyusul sebagai pembanding interaksi sederhana.
3. Screening pada dua fold development yang ditetapkan sebelumnya; hasil
   screening bukan hasil CV lima fold. Jangan mengganti fold dari hasilnya.
4. Jalankan dua kandidat menjanjikan dan kontrol pada seluruh lima fold.
   Fold screening hanya direuse jika kontrak kode/resep/indeks/seed sama persis.
5. Setelah operator dipilih, uji ukuran proyeksi secara terpisah, misalnya
   d128/256/512 sebagai pilot lokal. Untuk pertanyaan khusus kompresi BGE,
   gunakan concat tetap dan bandingkan256/512/tanpa kompresi1024. Bedakan
   identity1024 dari Linear1024→1024 karena kapasitas adaptasinya berbeda.
6. Jika dibutuhkan, lanjutkan satu low-rank fusion F7 atau FiLM F8. Metode
   token-level/graph/MoE/alignment menunggu hipotesis dan paper yang memadai.

Tidak menjalankan semua nama metode sekaligus atau menambah banyak operator
dalam satu kandidat. Jika sumber daya memungkinkan, konfirmasi finalis pada
seed tambahan dengan kontrol yang sama sebelum membuat klaim stabilitas.

## 7. Evaluasi dan hipotesis keberhasilan

Gunakan skor guru pada setiap jawaban sebagai acuan. Per trait laporkan RMSE,
MAE, Pearson, QWK dan GwetAC2. QWK/AC2 memakai aturan pembulatan yang sama,
tanpa ambang E49. MAE adalah metrik tambahan, tidak otomatis ditambahkan ke loss.
Seleksi tetap macro QWK4, tie NRMSE4. Seluruh RMSE asli per trait tetap tampak.
Head subtotal tetap loss lambda0,50 kecuali ada eksperimen loss terpisah.

Diagnosis: recall1/2, support, confusion, accuracy dan balanced accuracy.
Bandingkan delta terhadap kontrol pada fold/ID yang sama; pisahkan hasil
yang meningkat pada satu trait namun merugikan trait lain. Gate/alpha dan
norma cabang dapat dicatat untuk diagnosis, bukan bukti penjelasan kausal.
Catat parameter trainable, memori dan durasi agar biaya manfaat dapat dinilai.

Model fusion dinilai menjanjikan bila memperbaiki kesepakatan per trait dengan
pertukaran RMSE/Pearson/AC2 dan kesalahan kelas yang dapat dipertanggungjawabkan.
Kenaikan recall1 saja, accuracy di atas80% saja, atau QWK total siswa yang
tinggi tidak cukup. Subtotal/total100 tetap tabel tambahan.

Seluruh pemilihan dari development; test hanya setelah keputusan terkunci.
Holdout yang sama telah diperiksa sejak E47, sehingga pengujian berikutnya
tetap eksploratif. OOF yang dipakai screening/seleksi juga post-selection,
bukan estimasi generalisasi independen.

## 8. Syarat literatur sebelum implementasi

Daftar ini memetakan ide dosen ke arsitektur AES yang tersedia, bukan bukti
semua metode memenuhi filter paper penulis. Sebelum implementasi tiap keluarga,
cari dan baca paper relevan Transformer/AES multi-trait dalam lima tahun
terakhir, verifikasi Q1–Q3/SINTA1–2 dan rincian metode. Rujukan fondasi lama
dapat menjelaskan operator, tetapi tidak menggantikan bukti sesuai filter.
Bedakan resep asli, adaptasi dua encoder teks, dan angka pilot lokal.

Inspeksi kode: notebook E50, kelas MultiTraitModel/PromptAwareHeads dan
FusionJoint dari scripts/reset_e47_joint.py. Preplan tidak mengubah mekanisme
training atau menambahkan teknologi ke run E50 yang sedang berlangsung.
