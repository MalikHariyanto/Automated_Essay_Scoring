# E40: pemeriksaan implementasi, 30 November 2026

Resep E37 dengan head kategori4/2/2/2; expected-score regression dan
0,02×mean CE/log(K). Tidak ada klaim hasil pretrained/GPU atau perbaikan AES.

## Identitas dan pengujian

Cwd `/workspace/Automated_Essay_Scoring`.
Base builder: notebook E39 dan representasi E37 yang sudah tersimpan di repo.
SHA256 notebook: `17e73b8d3e32dead7008b130868257ba93065c6d3b32f211846e00c700770f88`.
Fingerprint kode: `105d6c715abfe8a59bbb2b5a72632449d9c44a139620276dab259db4ef6d7449`.

Perintah: `HF_HOME=/tmp/e40-hf .venv/bin/python -m pytest tests/test_reset_e40_distribution.py -q --tb=short`.
Hasil akhir: **3 passed, 0 failed, 0 skipped, 0 xfailed**,21,32detik.
Log lokal `/tmp/e40-verification.log`, tidak berisi hasil penelitian.
Torch2.6.0+cpu/Transformers4.44.2; runtime pengguna T4 belum dijalankan di sini.

1. Bobot representasi bersama dan RNG sama E37, tepat390parameter output baru.
   Peluang ternormalisasi, expected score sesuai rumus dan tetap0–1; CE sesuai
   hitungan independen, label invalid ditolak, logit ekstrem finite. Gradien
   classifier dan hidden nonzero, optimizer mencakup semua parameter tepat sekali;
   save/load menjaga prediksi.
2. Notebook compile/fingerprint valid, output kosong dan dua salinan identik.
   Split/metrik/rubrik/pengunggah/BGE/optimizer E37 utuh. Tidak ada query konteks
   E39, threshold baru atau penambahan loop seed. Builder dapat direproduksi.
3. Engine asli dengan tokenizer fixture/Transformer RoBERTa acak4layer,20baris
   sintetis,CPU,2epoch per fold menjalankan5fold,training MSE+CE,EMA,checkpoint
   A/B,reuse cache,OOF dan ZIP dua Excel+manifest. Sheet Loss Distribusi cocok
   kontribusi0,02×CE dan total loss; semua prediksi di rentang rubrik. Tabel
   pembanding E37/E39, audit AMP dan rubrik tersedia. Metadata test_dievaluasi=False.

Fixture bukan eksekusi seluruh cell interaktif Colab: unggah browser/Drive dan
encoding checkpoint pretrained asli tidak dilakukan. Tidak membuktikan angka
hasil, waktu GPU, manfaat klinis/pendidikan atau optimalitas hyperparameter.

## Literatur dan publikasi

Output distribusi dan koefisien adalah adaptasi lokal. Referensi langsung yang
memenuhi filter AESmulti-trait/5tahun/ScopusQ1–Q3 atauSINTA1–2 untuk komponen
baru belum terverifikasi; jangan mengeklaim seluruh syarat literatur terpenuhi.
Tidak mempublikasikan dataset, rubrik privat baru, output siswa atau bobot.
