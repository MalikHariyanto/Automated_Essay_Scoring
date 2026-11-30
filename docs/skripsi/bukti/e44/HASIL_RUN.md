# Hasil E44 · 30 November 2026

Lima fold selesai;1070developmentOOF,51epoch,111,04menit training tercatat.
AktualTeslaT4/Torch2.14.1+cu130/Transformers4.48.3/sklearn1.6.1.
Dua SHA workbook cocok manifest. Fingerprint kode cocok notebook E44.
Dataset/split SHA sama E43/E41. Tidak mengevaluasi test.
ZIP asli dan prediksi per siswa tetap privat; checkpoint JSON hanya agregat.

Mean antar lima fold, B: RMSE0,417353/macroQWK0,519633.
E43 0,418381/0,515863; E41 0,416036/0,521385.
MeanA RMSE0,415440/QWK0,489837; banding E41A0,415025/0,512949.
E44 membaik tipis dari E43, belum menggantikan E41 secara keseluruhan.
B lebih tinggi QWK tetapi lebih tinggi RMSE daripada A; checkpoint bukan metrik yang sama.

PooledOOF B:
|Trait|RMSE|Pearson|QWK|AC2|Akurasi kategori|
|---|---:|---:|---:|---:|---:|
|Isi|0,598699|0,635953|0,601348|0,884172|62,71%|
|Organisasi|0,314964|0,487616|0,460445|0,827292|86,92%|
|Kebahasaan|0,354695|0,506257|0,493653|0,768666|84,11%|
|Mekanik|0,342343|0,573051|0,560687|0,788158|85,70%|

Semuaempatkategori benar552/1070=51,59%;E43 547,E41 560.
Organisasi majoritybaseline85,23%, balancedaccuracy72,18%;akurasi86,92%
tidak menunjukkan kelas minoritas selesai. RecallIsi1 masih0/17.
RMSE/lebar rentang: Isi0,199566;Organisasi0,314964;Kebahasaan0,354695;
Mekanik0,342343. Semua belum targetrelatif0,10.

VersusE43: RMSE turun diempat trait; Pearson danAC2 naiksemua;QWK naik
Isi/Organisasi/Kebahasaan,turunMekanik.15dari16arahmetrik membaik nominal.
VersusE41: Organisasi seluruhmetrik memburuk;Isi3dari4memburuk;
KebahasaanQWK/AC2naik tetapiRMSE/Pearsonmemburuk;MekanikRMSEmemburuk,
Pearson/QWK/AC2naik. Tidak klaim perbedaan signifikan atau optimum.

Fold2vsE43 membaikRMSE/QWK;fold4RMSEmemburuk,QWKnaiktipis;
fold5RMSEmembaik,QWKturun. Fold2/4masihkalahE41;fold5mengungguliE41keduanya.

Diagnostik B, rerata1070jawaban dari ratio norm per jawaban:
Isi12,19%;Organisasi0%;Kebahasaan0,216%;Mekanik0,232%.
Tidak ada hiddennormnol;organisasiinactive/residualnol sesuaiablasi.
Norma kecil tidak membuktikan tidak berguna;norma besar tidak membuktikan
perbaikan. Ini diukur sebelum residual masuk aktivasi/attention, bukan
persentase kontribusi skor. Jangan menaikkan gain puluhan kali berdasarkan
angka ini saja. Pertimbangkan normalisasi/gain terkontrol pada jalur fitur
sebagai hipotesis berikutnya, setelah memeriksa distribusi/outlier/gradien;
pertahankan split/resep dan banding baseline sama, tanpa membuka test.
Ablasi organisasi memperbaiki paketE43secara nominal;belum membuktikan
BiGRU selalu merugikan atau sebab tunggal. Satu rangkaian5fold, bukan5seedrepeats.
