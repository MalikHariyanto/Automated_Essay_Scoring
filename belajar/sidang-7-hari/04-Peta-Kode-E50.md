# Peta kode E48

Acuan model dan training ialah notebook AES_Reset_E48_S3_Bayesian_MultiTrait_Total_GPU.ipynb. Nomor cell menghitung seluruh sel dari atas.

Ikuti input→grup/split→fitur BGE→CV→seleksi→refit→test→laporan. Resep yang dipelajari adalah E48_00_control, dengan refit empat epoch. Pencarian TPE adalah cara memilih hyperparameter dalam E48.

| Cell | Fungsi atau class | Peran dalam penelitianmu |
|---|---|---|
| 9 | `bge_features` | Menghitung embedding frozen yang dipakai ulang. |
| 9 | `rubric_bge_features` | Mengubah deskriptor empat rubrik menjadi embedding. |
| 9 | `MultiTraitModel` | Memuat RoBERTa, ScalarMix per trait, proyeksi BGE dan jalur trait. |
| 11 | `read_joint_data` | Membaca workbook, memeriksa skor/teks, mengecualikan jawaban nol dan menyusun grup. |
| 11 | `make_joint_split` | Membuat development/test dan lima fold berdasarkan grup. |
| 13 | `FusionJoint` | Menambahkan head subtotal di atas model empat trait. |
| 13 | `JointEngine` | Menyiapkan token/window, memanggil model dan mengembalikan nilai pada skala rubrik. |
| 13 | `joint_loss` | Menggabungkan weighted MSE empat trait dengan MSE subtotal pada target 0–1. |
| 13 | `selection_score` | Menghitung RMSE ternormalisasi lima output untuk seleksi E48. |
| 13 | `one_metric` | Menghitung RMSE, MAE, Pearson, QWK, AC2 dan indikator kategori. |
| 15 | `train_joint` | Melatih satu fit dengan optimizer, scheduler, EMA dan validasi. |
| 15 | `cached_fit` | Memakai ulang fit selesai setelah memeriksa kontraknya. |
| 15 | `run_joint_cv` | Menjalankan lima fold dan mengumpulkan prediksi OOF. |
| 15 | `final_joint_test` | Refit resep terpilih pada development dan memprediksi test. |
| 25 | `e48_search` | Membandingkan kontrol dengan tujuh kandidat TPE melalui objective OOF. |
| 27 | `e48_seal` | Mengunci pemilihan resep sebelum test. |
| 27 | `e48_report` | Mengekspor prediksi, metrik, riwayat, konfigurasi dan manifest. |

Sel training memakai maksimum 25 epoch dan patience 5. Prediksi guru masuk perhitungan loss setelah forward. Saat inference, tiga teks diproses dengan bobot EMA tanpa skor guru.

[Buka notebook E48](https://github.com/MalikHariyanto/Automated_Essay_Scoring/blob/codex/e48-s3-bayesian/notebooks/multitrait_reset/AES_Reset_E48_S3_Bayesian_MultiTrait_Total_GPU.ipynb)
