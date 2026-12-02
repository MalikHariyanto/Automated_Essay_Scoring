# E48 — tuning S3 dengan TPE pada lima fold E47

Diotorisasi penulis 2 Desember 2026. Dataset, rubrik, split, arsitektur dan
loss diwarisi dari S3 E47 lambda subtotal 0,50. Empat trait tetap memakai
ScalarMix, attention/rubrik/intertrait dan head distribusi; subtotal memakai
head terlatih. Tidak ada teacher LLM atau E49 consistency loss pada eksperimen ini.

## Input dan anggaran

Notebook meminta tiga upload: Dataset_AES_4Sekolah.xlsx, rubrik Excel yang
sama dengan E47, dan ZIP hasil E47 berisi workbook04/05+manifest. Path Drive
boleh diisi sebagai alternatif eksplisit. Tidak mengambil dataset diam-diam.
Dataset SHA dikunci; dua jawaban0 dikecualikan pada preprocessing tanpa mengubah
workbook sumber.2688jawaban/269siswa;2148development/540test,267siswa lengkap.
OOF kontrol diperiksa terhadap ID/label, split/fold/minimum epoch dan hash rubrik.
Baris TEST tidak masuk objek input pencarian. Manifest diverifikasi sebelum baca.

Delapan konfigurasi termasuk kontrol; tujuh kandidat baru×5fold=35fit CV.
Jika GPU, Python, versi library atau dukungan BF16 berbeda dari kontrol E47,
notebook otomatis menjalankan lima fit kontrol fresh sehingga40fit CV baru.
Ini mengurangi perancu runtime, bukan bukti bahwa semua nondeterminisme hilang.
S1/S2 tidak dilatih ulang dan hanya muncul dalam perbandingan historis final.
Satu refit pemenang; epoch=ceil median epoch terbaik; seed44,fold45–49,
max25epoch/patience5. Tidak ada loop konfirmasi seed atau ensemble otomatis.

## Yang dicari dan dipertahankan

| Parameter | Kontrol | Ruang lokal |
|---|---:|---|
| s3_encoder_lr |5e-6|log1e-6–1e-5|
| s3_mlp_lr |1e-4|log3e-5–3e-4|
| total_head_lr |1e-4|log3e-5–3e-4|
| s3_mlp_dropout |0,20|0,10/0,20/0,30|

Kelompok optimizer E47 memasukkan total_head ke pooling_norm. E48 memisahkan
parameter itu menjadi total_head dengan LR tersendiri; pada nilai awal sama,
pembaruan AdamW harus identik. Tidak mengubah state_dict/model/prediksi awal.
Dropout MLP berlaku pada trait dan subtotal sesuai cara E47 memakai setelan ini.
LR proyeksi/pooling_norm tetap1e-4, rubrik3e-5; WD0,01/warmup0,10/batch8,
EMA, fusionLayerNorm,empatlayerScalarMix,λ0,50 tetap. Setelan head256 S1/S2
historis berbeda dari head64 S3: bukan ablasi encoder murni.

## Pencarian, resume, dan seleksi

Optuna4.5.0 TPESampler, startup3 termasuk anchor, seed dasar lokal20261202,diturunkan pernomortrial/parameter,
satu trial aktif, tanpa pruning. Anchor dimasukkan sebagai observasi trial0;
trial1/2 startup, trial3dst memakai TPE. Setiap konfigurasi menyelesaikan5fold.
SQLite study dan cache fit terikat kontrak kode/data/rubrik/config/runtime/split.
Trial RUNNING yang terputus memakai parameter yang sama; fold lengkap diperiksa
SHA dan dipakai ulang, fold belum lengkap diulang. Tidak menggunakan pickle
sampler atau menjalankan worker training tersembunyi. Jangan membuka dua runtime
penulis pada study Drive yang sama. Memindahkan folder/mengubah konfigurasi
membuat identitas baru; tidak memaksa cache versi lain diterima.

Objective tetap pooled normalized RMSE5output. QWK4trait dan jumlah jawaban
empat trait benar dilaporkan; penurunan ditandai trade-off. Pemilihan minimum
objective, tie memprioritaskan kontrol/trial lebih awal. Seluruh konfigurasi/OOF
terikat selection_locked sebelum refit/test. Maksimum35/40fit bukan janji optimum.
CV ZIP disimpan sebelum refit, sehingga hasil pencarian tidak hilang jika sesi habis.
Final04/05 memuat OOF/test, recall, dua subtotal, total100 siswa lengkap,
HPO/config/history/split. Model finalEMA terpisah di Drive; inferensi tiga teks
memakai bobot final tanpa skor guru/trainingulang.

## Bukti dan batas

Kontrol E47 berasal dari hasil aktual unggahan, bukan fixture. Checkpoint publik
E47.json hanya berisi agregat dan konfigurasi; ZIP asli/prediksi individual tetap
privat. E47 telah membuka test: perbandingan test E48 memakai holdout yang sama
bersifat eksploratif. OOF HPO dipakai untuk seleksi, bukan generalisasi unbiased.
Belum ada hasil penelitian pretrained GPU E48. Uji teknis dan versinya dicatat
pada VERIFIKASI.md setelah perintah pemeriksaan selesai.

Bischl dkk.2023 DOI10.1002/widm.1484 adalah rujukan HPO umum. Bergstra2011/TPE
dan Akiba2019/Optuna DOI10.1145/3292500.3330701 adalah fondasi di luar5tahun;
tidak diklaim paperinti AES multi-trait terindeks sesuai filter pengguna.
Seluruh rentang, budget dan seed di atas keputusan lokal, bukan optimum paper.
