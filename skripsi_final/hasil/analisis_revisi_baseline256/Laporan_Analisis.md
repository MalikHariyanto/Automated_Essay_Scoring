# Analisis hasil AES revisi Baseline256 dan S3 Residual LMF

Analisis atas 10 file yang diunggah pengguna. Tidak ada pelatihan ulang, perubahan skor, atau pemilihan threshold. Teks jawaban dan identitas siswa tidak disalin ke laporan ini.

## Pemeriksaan konsistensi

- Ketiga skenario memiliki data uji identik: 560 jawaban; development/OOF 2.130 jawaban. ID jawaban, siswa, soal, kunci, jawaban, dan label guru cocok antar skenario.
- Tidak ada ID siswa atau ID jawaban yang tumpang tindih antara development dan uji pada berkas yang diperiksa. Ini tidak membuktikan bebas dari seluruh bentuk kebocoran semantik atau kemiripan teks.
- Fingerprint kode c3d0a96135047445272e428b5f68c5bc44b525ef4211552370aa3dfea92c83a5 dan fingerprint split 3de74b74c7fecbedf4a551ff7fb92559b16bd7b976b9b2ea7d406a24ba3f828d sama.
- RMSE, RMSE normalisasi, Pearson, QWK kuadratik, dan Gwet AC2 kuadratik dihitung ulang untuk 36 kombinasi skenario/tahap/trait: semuanya cocok dengan file evaluasi dengan toleransi 1e-10. Kategori prediksi juga cocok dengan clipping dan pembulatan ke kategori terdekat, tie ke bawah.
- Best epoch sesuai minimum RMSE normalisasi validasi pada tiap fold. Tidak tercatat langkah AMP dilewati. EMA hanya aktif di S3.
- Pemeriksaan berbasis berkas laporan dan kode sumber; tidak memuat ulang bobot model atau menjalankan inferensi untuk menguji parity.

## Hasil uji akhir: rata-rata empat trait

| Skenario | RMSE poin, lebih kecil lebih baik | Pearson | QWK | Gwet AC2 |
|---|---:|---:|---:|---:|
| S1 | 0,336721 | 0,447106 | 0,357858 | 0,968740 |
| S2 | 0,345963 | 0,390200 | 0,159867 | 0,968004 |
| S3 | 0,319890 | 0,524998 | 0,439638 | 0,970523 |

S3 unggul pada keempat metrik macro di run ini. Terhadap S1, QWK bertambah 0,081779 dan RMSE turun sekitar 5,00%. RMSE macro poin merata-ratakan trait berbeda rentang; RMSE normalisasi macro S1/S2/S3 masing-masing 0,135704/0,137606/0,127235. Semua ini bukan persentase akurasi.

OOF QWK macro S1/S2/S3 = 0,445169/0,078615/0,475079. Angka tersebut dihitung dari seluruh prediksi OOF yang digabung per trait, lalu macro empat trait. Ini berbeda dengan rata-rata QWK antar-fold: 0,403032/0,076092/0,442590 (SD antar-fold 0,193443/0,018483/0,079525). SD kecil S2 tidak berarti bagus: skornya konsisten rendah.

## Mengapa QWK Organisasi S2 nol?

Pada uji, label guru Organisasi: skor 0 sebanyak 2, skor 1 sebanyak 29, skor 2 sebanyak 529. S2 memprediksi kategori 2 untuk seluruh 560 jawaban. Prediksi kontinu bervariasi dari 1,512274 sampai 2,271004; setelah clipping dan pembulatan, semuanya menjadi 2.

Karena salah satu pihak memberikan kategori konstan sementara pihak lain bervariasi, ketidaksepakatan berbobot teramati sama dengan ketidaksepakatan harapan berdasarkan marginal pada QWK; hasil QWK tepat 0. Ini bukan hanya dugaan berdasarkan metrik dan bukan karena seluruh jawaban salah. Kategori yang benar tetap 529/560 = 94,46%, tetapi seluruh skor guru 0 dan 1 terlewat. Pearson 0,283971 menghitung variasi kontinu, sehingga tetap positif.

Seluruh 2.130 prediksi OOF Organisasi S2 juga berkategori 2; QWK Organisasi pada best epoch kelima fold masing-masing nol. Jadi pola ini bertahan di seluruh CV, bukan hanya fold pertama.

Pada uji, Kebahasaan S2 hanya memprediksi skor 1 sebanyak 4 kali (556 skor 2), Mekanik hanya 7 kali (553 skor 2). Dominasi kategori tinggi menjelaskan lemahnya pembedaan kategori, meskipun RMSE/AC2 terlihat baik. Ketidakseimbangan kategori dan objektif MSE konsisten dengan kecenderungan prediksi menuju nilai rata-rata; kontribusi sebab masing-masing komponen memerlukan eksperimen terkontrol.

AC2 0,982541 Organisasi bukan 98,25% akurasi. AC2 menggunakan koreksi peluang yang berbeda dari QWK dan pembobotan ordinal. Dalam kondisi dominasi kategori tinggi, keduanya perlu dibaca bersama confusion matrix dan recall per skor.

## Keunggulan dan kekurangan S3 per trait

| Trait | QWK S1 | QWK S2 | QWK S3 |
|---|---:|---:|---:|
| Isi | 0,548659 | 0,336722 | 0,519683 |
| Organisasi | 0,273142 | 0,000000 | 0,260806 |
| Kebahasaan | 0,264706 | 0,156627 | 0,334008 |
| Mekanik | 0,344926 | 0,146121 | 0,644054 |

S3 unggul terutama di Mekanik: RMSE 0,247035 versus S1 0,307687; Pearson 0,707186 versus 0,484198. Dari 70 jawaban yang diberi skor 1 oleh guru pada Mekanik, S3 tepat 44 (62,86%), S1 tepat 18 (25,71%), S2 tepat 3 (4,29%).

Untuk Kebahasaan skor guru 1, S3 tepat 10/36 (27,78%), S1 7/36, S2 2/36. Organisasi skor guru 1 tetap sulit: S3 dan S1 sama-sama tepat 5/29 (17,24%). S3 belum menyelesaikan masalah skor minoritas. S1 unggul pada seluruh empat metrik Isi; pada Organisasi S3 lebih baik di RMSE dan Pearson, S1 lebih baik di QWK dan AC2.

## Ketepatan kategori dan pembanding sederhana

| Skenario | Skor trait tepat | Empat trait sekaligus tepat |
|---|---:|---:|
| S1 | 1.907/2.240 (85,13%) | 329/560 (58,75%) |
| S2 | 1.879/2.240 (83,88%) | 294/560 (52,50%) |
| S3 | 1.913/2.240 (85,40%) | 324/560 (57,86%) |

Skor total yang sama tidak menjamin empat trait sama. S3 unggul macro empat metrik dan jumlah sel trait benar, tetapi S1 unggul ketepatan empat trait sekaligus. Jangan mengubah kriteria utama setelah melihat hasil.

Pembanding yang selalu memilih kategori mayoritas TRAIN (4,2,2,2) sudah mencapai 1.850/2.240 (82,59%) dan 295/560 (52,68%) empat trait sekaligus, dengan QWK nol. Jadi akurasi kategori tinggi sebagian didukung dominasi skor tinggi. S2 bahkan sedikit di bawah pembanding mayoritas dalam ketepatan empat trait sekaligus. S3 melampaui pembanding ini sebesar 2,81 poin persentase pada ketepatan sel trait, bukan puluhan poin.

## Skor nol dan ketidakseimbangan

Dua jawaban berskor 0 pada semua trait semuanya terdapat di data uji. Development tidak mempunyai contoh label 0 pada keempat trait. Semua model gagal memprediksi kategori 0 pada kedua jawaban tersebut. Ini keterbatasan cakupan label training, bukan alasan untuk menghapus skor 0 atau memindahkan baris setelah melihat hasil.

Label guru data uji: Isi {0:2,1:1,2:32,3:214,4:311}; Organisasi {0:2,1:29,2:529}; Kebahasaan {0:2,1:36,2:522}; Mekanik {0:2,1:70,2:488}. Kesimpulan untuk kategori dengan hanya 1–2 contoh sangat terbatas.

## Arsitektur yang tercatat

S1: RoBERTa fine-tuned, last-layer CLS, mean antarwindow, proyeksi 768→256, empat MLP; bobot online. S2: BGE frozen, last-layer CLS, mean antarwindow dan L2, proyeksi 1024→256, empat MLP; bobot online. Keduanya tanpa ScalarMix/attention/LMF/EMA. S3: fusion Residual LMF dengan input head 1024, hidden 256, empat head, ScalarMix, prompt/intertrait attention dan EMA. Rubrik reference_only, tidak dimasukkan ke encoder. Seed 42 dan loss seragam empat trait.

Jumlah parameter dilatih tercatat S1 124.516.100, S2 526.596, S3 130.474.801. Parameter BGE backbone dikelola di luar model task; kolom frozen_parameters_in_model=0 bukan berarti BGE ikut dilatih atau tidak ada backbone frozen.

Karena banyak komponen berbeda, perbandingan ini membandingkan sistem lengkap. Hasil tidak membuktikan keunggulan disebabkan LMF saja, ataupun bahwa lebar 256 menyebabkan baseline menurun. Uji ablasi diperlukan untuk kesimpulan sebab-akibat.

Alpha LMF bobot refit S3 sekitar -0,000102. Tanda negatif legal untuk alpha tanpa pembatas. Besarnya alpha saja tidak menunjukkan persentase kontribusi atau bukti LMF dominan; harus memperhitungkan norma cabang dan ablasi.

## Training dan durasi tercatat

| Skenario | Best epoch fold 1–5 | Epoch refit | CV+refit (menit) |
|---|---|---:|---:|
| S1 | 1,7,7,8,4 | 7 | 154,97 |
| S2 | 17,18,25,24,23 | 23 | 423,28 |
| S3 | 5,5,4,4,4 | 4 | 343,23 |

Durasi merupakan penjumlahan fit yang dicatat, bukan keseluruhan download, tokenisasi, ekspor, waktu berhenti, atau benchmark hardware terkontrol. S2 mencapai batas 25 epoch pada fold 3–5; jangan menyatakan seluruh fold berhenti karena early stopping. Waktu lebih lama tidak menjamin performa lebih baik.

## Implikasi untuk skripsi

Hasil layak dilaporkan dengan keterbatasannya. Rumusan masalah pertama dijawab perbandingan tiga sistem; kedua dengan analisis per trait, confusion matrix, distribusi prediksi, dan contoh kesalahan. S3 unggul secara deskriptif pada macro empat metrik, terutama Mekanik, tetapi tidak pada setiap trait atau ukuran ketepatan.

Satu seed dan lima fold bukan lima eksperimen independen. Belum dilakukan uji signifikansi atau interval kepercayaan yang mempertimbangkan kelompok siswa/duplikasi. Jangan menulis peningkatan signifikan secara statistik. Pada riwayat penelitian, test ini telah digunakan dalam eksperimen sebelumnya; revisi sesudah melihat test perlu diungkapkan sebagai analisis lanjutan, bukan test baru yang sepenuhnya belum pernah dilihat. Metadata test_used_for_selection=Tidak merujuk pemilihan epoch otomatis di run ini, bukan menghapus riwayat penggunaan test.

Prediksi kontinu linear bisa melewati rentang rubrik, dan itu terjadi pada file ini. RMSE/Pearson dihitung dari nilai mentah; QWK/AC2 dari kategori sesudah clipping/pembulatan. Pertahankan kebijakan ini secara konsisten dan jelaskan pada metode.

## Contoh narasi hasil

Pada data uji sebanyak 560 jawaban, skenario S3 menghasilkan RMSE rata-rata empat dimensi sebesar 0,319890, Pearson 0,524998, QWK 0,439638, dan Gwet AC2 0,970523. Secara deskriptif, hasil tersebut lebih baik daripada S1 dan S2 pada keempat metrik rata-rata. Namun, keunggulan tidak merata di seluruh dimensi. S1 memiliki QWK lebih tinggi pada Isi dan Organisasi, sedangkan S3 lebih tinggi pada Kebahasaan dan Mekanik. Analisis kesalahan menunjukkan bahwa S3 lebih mampu mengenali skor 1 pada Mekanik, tetapi masih kesulitan pada kategori minoritas Organisasi. S2 menghasilkan QWK Organisasi sebesar nol karena seluruh prediksi kategori pada data uji bernilai 2. Temuan ini menegaskan perlunya membaca metrik agregat bersama distribusi kategori dan matriks konfusi.

Rincian hitung ulang, distribusi, confusion matrix, recall, rentang prediksi dan pembanding terdapat dalam Analisis_Hasil_AES_Revisi.xlsx.
