# Peta kode LMF final

Source terpin: https://github.com/MalikHariyanto/Automated_Essay_Scoring/blob/7287f040fe2fcad48f3d1e5b0e9b757a6822c89d/skripsi_final/notebook/AES_Kode_2_Residual_LMF_Empat_Head_Linear.ipynb

| Fungsi | Peran |
|---|---|
| `read_joint_data` | Validasi 2690 label dan kelompok siswa+duplikat. |
| `pair_content_windows` | Urutan 3 teks dan window/tokenizer perjalur. |
| `LayerTokenPooling` | ScalarMix 4 layer dan promptattention pertrait. |
| `ResidualLowRankFusion` | Concat internal ditambah alpha×LMFrank 4. |
| `CommonAttentionModel` | 4 MLPhidden 256/GELU/outputlinear dan intertraitattention. |
| `joint_loss` | MeanMSE empat target normalisasi. |
| `train_joint` | Backward, AdamW, EMA, validation dan earlystop. |
| `cached_training` | Reuse fit yang sudah complete; fit terputus diulang. |
| `run_cross_validation` | LimaCV, prediksiOOF dan epochrefit terkunci. |
| `four_metrics` | RMSE/Pearsonkontinu,QWK/AC 2 kategori pertrait. |
| `export_report` | EksporExcel 04/05 dan kontrakhasil. |
| `predict_answer` | Empat skor baru dari 3 teks tanpa labelguru. |
