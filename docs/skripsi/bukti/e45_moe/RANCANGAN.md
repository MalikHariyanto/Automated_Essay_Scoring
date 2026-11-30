# E45 baru dengan Mixture of Experts per trait

Pengguna menghentikan arah teacher LLM dan menyetujui pengganti E45 dengan
E41 sebagai acuan. E46 tetap kontrol supervised yang sudah dibuat.
Notebook aktif pada branch `codex/e45-trait-moe` adalah
`AES_Reset_E45_S3_Trait_MoE_GPU.ipynb`.

## Metode dan hipotesis

MoE menerima hidden64 tiap trait sesudah fusion, attention soal/rubrik,
GELU dan dropout E41, sebelum attention antartrait. Dua expert bersama
memakai Linear64→64 dan GELU. Satu expert privat dengan susunan yang sama
tersedia untuk setiap trait. Empat router Linear64→3 memilih campuran
softmax dua expert bersama dan expert privat terkait.

Campuran masuk proyeksi residual64→64 tanpa bias dan ditambahkan ke hidden
asal. Router dimulai dengan bobot/bias nol, campuran awal1/3. Proyeksi
residual dimulai nol. Parameter baru berjumlah42.124, memakai LR1e-4.
Inisialisasi dilakukan dalam fork RNG sehingga bobot serta RNG komponen
E41 terjaga. Prediksi awal diperiksa identik dengan E41 pada fixture teknis.

Hipotesisnya adalah pemisahan representasi bersama dan privat membantu
membedakan kualitas jawaban per trait dengan trade-off yang lebih kecil.
Isi2–3–4, Isi1, seluruh dimensi dan kelima fold diperiksa. Router yang berubah
atau residual nonzero hanya menunjukkan modul terpakai. Manfaatnya ditentukan
dari metrik terhadap skor guru. Risiko meliputi expert belajar fitur serupa,
router memakai campuran yang hampir tetap, dan tambahan kapasitas overfitting.

## Resep pembanding

RoBERTa+BGE frozen, ScalarMix per trait, attention soal/rubrik/antartrait,
head distribusi4/2/2/2, MSEguru dan EMA mengikuti E41. CE0 dan relationloss0.
LRencoder5e-6,proyeksi/head/ScalarMix1e-4,rubrik3e-5;dropoutMLP0,2,
weightdecay0,01,warmup0,1,clip1,batchmicro1/effective8.
Lima fold seed45–49,splitseed2026,25epoch/patience5. Aturan checkpoint
A minimum RMSE dan B macroQWK dalam margin RMSE0,01 tetap.
Penambahan expert dilatih melalui loss skor guru pada training fold.

GPU CUDA T4/L4/A100 diterima. GPU,dtype dan versi pustaka aktual dicatat.
Gunakan kondisi runtime sepadan dengan E46 untuk menilai pengaruh MoE.
Tahap saat ini hanya development CV. Test dan refit tidak dijalankan.
Tidak menambah pencarian hyperparameter atau aturan khusus fold.

## Provenance paper

Wang,Jiong dan Liu,Jie(2025),T-MES:Trait-Aware Mix-of-Experts Representation
Learning for Multi-trait Essay Scoring,COLING2025,1224–1236.
https://aclanthology.org/2025.coling-main.81/

Metadata dan abstrak penerbit dibaca dari arsip ACL resmi:
https://github.com/acl-org/acl-anthology/blob/cbf1d983e2da83d2d5c01cca16a92f329a789aef/data/xml/2025.coling.xml

Abstrak menerangkan trait-specific MoE, keberagaman expert dan hubungan trait.
Susunan2shared+1private,lebar64,penempatanresidual,zero-init danLR1e-4
merupakan adaptasi lokal yang disetujui. Implementasi ini memakai MSEguru
E41 tanpa objective diversifikasi baru. Full paper/resep lengkap dan bukti
kuartilQ1–Q3 belum terverifikasi. Statusnya kandidat teknis yang relevan.

## Notebook dan keluaran

Drive/dataset dan upload ulang Excel rubrik sheetRubrik mengikuti E41.
Progres berjalan per fold. Hasil fold lengkap dapat dipakai ulang hanya jika
kode, pembagian, seed, dan konfigurasi MoE cocok.
ZIP final `Hasil_AES_Reset_E45_MoE_Validasi_04_05.zip` memuat Excel04/05
dan manifest. Sheet `MoE Validasi B` mencatat rerata/simpangan/rentang bobot
expert, entropi router, norma dan rasio residual pada checkpointB.
Sheet pembagian LR menunjukkan enam grup optimizer.
Pembanding agregat E41 dan E44 disertakan. Hasil E46 ditambahkan setelah tersedia.
Data, teks, skor/prediksi individual dan ZIP penelitian tetap privat.
Belum ada hasil training pretrained GPU atau bukti kenaikan performa AES.
