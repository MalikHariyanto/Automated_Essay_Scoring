# E54 multi-trait · Cross-entropy organisasi dan kebahasaan

Dua resep memakai concat, split dan seed E48 serta seleksi macro QWK empat
trait dari kontrol E50, dengan NRMSE sebagai pemecah seri. Kontrol memakai
weighted MSE. Kandidat mengganti MSE pada organisasi dan kebahasaan dengan
cross-entropy dari logit dua kelas. Rasio bobot lokal dari kontrol E50
tetap 1,2 untuk organisasi dan 1,0 untuk kebahasaan. Bobot rata-rata satu
dihitung dari bagian latih tiap fit. Isi, mekanik dan subtotal memakai loss
kontrol. Kedua resep menjalankan lima fold. Pemenang OOF menjalani satu refit
dan evaluasi eksploratif pada holdout yang sudah ditinjau.

Sumber dataset dan rubrik dipin ke commit 8f1fd236. Kedua URL dan SHA-256
diperiksa. Notebook disusun dari source E50 pada commit 35b79a09, divalidasi
dengan nbformat, dan seluruh sel kode dikompilasi. Setelan loss dan bobot
merupakan desain lokal. Hasil training GPU belum tersedia.
