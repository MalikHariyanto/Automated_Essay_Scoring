# S3 dengan dua representasi rubrik

[Buka Colab](https://colab.research.google.com/github/MalikHariyanto/Automated_Essay_Scoring/blob/codex/e48-dual-rubric/skripsi_final/notebook/AES_Dual_Rubrik.ipynb) · [Download notebook](https://github.com/MalikHariyanto/Automated_Essay_Scoring/raw/refs/heads/codex/e48-dual-rubric/skripsi_final/notebook/AES_Dual_Rubrik.ipynb)

Varian terpisah dari `AES_Final.ipynb` commit `4ca6cb11be3886fdeafffc785a8e6367a2855ac8`. Kode final E48 sebelumnya tetap tersedia. Jalankan Run all pada runtime GPU baru.

## Perubahan

Teks rubrik guru tetap sama. BGE-M3 mengubahnya menjadi empat vektor1024dimensi, frozen dan dihitung sekali. RoBERTa yang juga membaca input esai meng-encode empat teksrubrik menjadi vektor CLS768dimensi. Bobot RoBERTa ikutdilatih; representasi rubriknya dihitung ulang setiapforward, tidak disimpan sebagai embedding tetap selamatraining.

```text
Rubrik guru → BGE frozen1024 → query BGE64 ─────┐
                                              ├→ jumlah query → attention token jawaban
Rubrik sama → RoBERTa trainable768 → query64 ───┘
```

Proyeksi RoBERTa768→64 dibagi antartrait:49.152parameter tambahan, LRrubrik3e−5. Proyeksi berawal0 supaya initialevaloutput sama dengan E48. Setelah update, proyeksi dapat belajar memberi kontribusi; gradien jalur rubrik RoBERTa mengalir jika proyeksi dan residual attention sudah aktif. Inisialisasi0 bukan pembekuan RoBERTa. Keluaran awal evalidentik tidak berarti trajectorytrainingidentik karena ada forward/dropout/gradien tambahan.

Kedua vektor berbeda cara representasinya; **bukan dua rubrik yang mengubah standar nilai atau dua penilai baru**. Tidak menambah LLMteacher, labelAI atau encoderketiga. PemakaianCLSdan penjumlahanquery merupakan adaptasi lokal, belum bukti peningkatanQWK.

Landasan encoder/attention: [RoBERTa, Liu dkk.2019](https://arxiv.org/abs/1907.11692), [BGE-M3, Chen dkk.2024](https://arxiv.org/abs/2402.03216), [attention, Vaswani dkk.2017](https://arxiv.org/abs/1706.03762). Referensi tersebut bukan bukti bahwa kombinasi querylokal ini adalah resep optimal atau replikasi paperAES tertentu.

## Yang dipertahankan

- S3 saja;5CVbaru→refit→TESTsekali, bukan melanjutkan bobot yang dipilih dari TEST.
- Dataset2690jawaban tetap utuh termasuk2nol; kode memisahkan2recordbelumterverifikasi sehingga2688dianalisis. Dua input GitHub sama: datasetdanrubrik.
- Isi rubrik, split siswa/duplikat, pretrainedrevisions, LRlama, seed44, batch8/micro1, lossweightedMSE, EMA, aturancheckpointdan schedulerrefitdurasiE48.
- Empatmetrik utama:RMSEskalarubrik0–1, Pearson, QWK dan GwetAC2. Koefisien signedasli, NA jika tidakterdefinisi; tidakada recall/MAE.
- S1/S2 tetap pembanding historis E47. Hasil S3 varian baru harus dibandingkan pada tahap dan skalayang sama dengan E48; gainbelumdijamin.

## Output

Excel04/05, grafik dan ZIP laporan mandiri mengikuti kodefinal. Tambahan `rubric_dual_final.npz` berisi vektor rubrikBGE4×1024, RoBERTa4×768, querymasing-masing4×64 dan querygabungan4×64. `rubric_dual_final.json` mencatat modelSHA dan scope: **checkpointEMAfinal**, bukan vektor OOF atau penilaian siswa baru. Nonzeronorm bukan bukti kualitassemantik/gainQWK.

Folderruntime terpisah `/content/AES_Skripsi_Dual_Rubrik`. Paket `AES_Dual_Rubrik_Report_NNN.zip` dapat dibaca langsung; bobot terpisah≤30MB dan satu unduhanperklik. Input dan hasilkodefinal lama tidak ditimpa.

Ada forwardRoBERTatambahan untuk empat rubrik pada setiapmicrobatch, termasuk inferensi. Waktu/memori bisa bertambah; belum benchmark pretrained/T4. Jangan memakai cache embeddingRoBERTa sepanjangtraining karena bobotnya berubah. Uji teknis memakai encoder sintetis; hasil penelitian diperoleh setelah runningGPU yang sebenarnya.
