"""Reviewed defense arguments, anchored to the thesis and prior run aggregates."""
import json

RQ1 = 'Bagaimana performa model gabungan BGE-M3 dan RoBERTa dibandingkan dengan RoBERTa yang di-fine-tuning dan BGE-M3 yang dibekukan dalam memprediksi skor esai per dimensi berdasarkan penilaian guru?'
RQ2 = 'Bagaimana performa dan pola kesalahan model gabungan pada setiap dimensi penilaian esai berdasarkan rubrik guru?'

def build_fundamentals(root, render):
    evidence = json.loads((root/'docs/snapshots/lmf_learning_evidence.json').read_text())
    scenarios = evidence['scenarios']
    delta = scenarios['S3']['macro']['QWK'] - scenarios['S1']['macro']['QWK']
    answer = '''Saya mengimplementasikan S3 karena model gabungan Indonesian RoBERTa dan BGE-M3 dengan Residual LMF merupakan model usulan yang menjadi objek penelitian ini. Rumusan masalah pertama dijawab melalui perbandingan S1, S2, dan S3 pada data uji yang sama. Rumusan masalah kedua berfokus pada performa dan pola kesalahan model gabungan di setiap dimensi.

Hasilnya menunjukkan bahwa S1 lebih baik pada RMSE, Pearson, dan Gwet AC2, sedangkan S3 memiliki QWK sedikit lebih tinggi. Karena peningkatannya belum konsisten, saya tidak menyatakan S3 unggul secara keseluruhan. S3 ditampilkan di Streamlit untuk mendemonstrasikan prediksi model usulan dan memperlihatkan perbandingan empat skor model dengan skor guru.'''
    short = 'S3 ditampilkan karena merupakan model usulan dan objek analisis pada rumusan masalah kedua. Perbandingan ketiga skenario tetap dilaporkan untuk menjawab rumusan masalah pertama. Hasil uji menunjukkan keunggulan yang berbeda antar metrik, sehingga saya tidak mengklaim S3 sebagai model terbaik secara keseluruhan.'
    questions = [
        ('Kalau S1 lebih baik, kenapa aplikasi memakai S3?',
         'Pemilihan S3 untuk prototipe mengikuti objek yang sedang diteliti. Pada hasil uji, S1 memang lebih baik pada tiga metrik. Hal itu tetap saya laporkan. Aplikasi memperlihatkan bagaimana model gabungan menghasilkan empat skor dan di mana prediksinya berbeda dari guru.',
         'Bedakan alasan implementasi dengan keputusan pemilihan model untuk penggunaan operasional. Jika tujuan berubah menjadi memilih model paling akurat untuk dipakai sehari-hari, kriteria metrik, biaya, dan pengujian lanjutan harus ditentukan terlebih dahulu.',
         'Tabel perbandingan tiga skenario pada tab Bukti. Bab IV bagian hasil uji dan Bab V bagian kesimpulan.'),
        ('Apakah S1 dan S2 harus dapat dicoba di Streamlit?',
         'Untuk dua rumusan masalah ini, perbandingan S1 dan S2 sudah diberikan melalui hasil eksperimen pada split yang sama. Prototipe difokuskan pada S3. Penguji tetap dapat menilai posisi S3 melalui tabel perbandingan dan analisis per dimensi dalam laporan.',
         'Kedua rumusan masalah tidak secara eksplisit meminta tiga pilihan inferensi di antarmuka. Ikuti juga persyaratan implementasi yang benar-benar tertulis pada naskah atau ditetapkan pembimbing.',
         'Bab I §1.2.3 dan Bab IV hasil S1/S2/S3. Menu aplikasi merupakan demonstrasi, sedangkan tabel eksperimen menyediakan pembanding.'),
        ('Apakah hipotesis fusion gagal kalau S3 tidak menang?',
         'Hasil ini belum mendukung klaim bahwa penggabungan encoder meningkatkan performa secara konsisten. Saya menjawab hipotesis sesuai bukti yang diperoleh. Kontribusinya mencakup evaluasi tiga skenario pada data yang sama dan analisis kekuatan serta kesalahan empat dimensi.',
         'Hindari menyatakan perbedaan signifikan tanpa uji statistik yang sesuai. Satu seed dan hasil yang hampir sama belum membuktikan keunggulan umum ataupun kesetaraan kedua model.',
         'S3−S1 pada QWK sekitar '+f'{delta:.8f}'+'. S1 lebih baik pada tiga metrik lainnya. Bab IV pembahasan hipotesis dan keterbatasan.'),
        ('Apa yang sebenarnya dianalisis dari S3?',
         'Saya menilai Isi, Organisasi, Kebahasaan, dan Mekanik secara terpisah menggunakan RMSE, Pearson, QWK, serta Gwet AC2. Saya kemudian memeriksa distribusi kategori, confusion matrix, selisih skor guru dan model, serta kecenderungan skor terlalu tinggi atau terlalu rendah.',
         'Total merupakan jumlah empat skor. Total yang sama dapat berasal dari kombinasi trait yang berbeda. Analisis harus kembali ke setiap dimensi agar kesalahan tidak tertutup oleh penjumlahan.',
         '04_Prediksi_dan_Evaluasi.xlsx pada folder S3, terutama Metrik per Trait, Matriks Kesalahan, Prediksi Uji, dan Distribusi Skor. Data individual tetap privat.'),
        ('Kenapa AC2 hampir 0,97 tetapi QWK sekitar 0,44?',
         'Keduanya mengoreksi kesepakatan dengan cara menghitung kesepakatan kebetulan yang berbeda. Distribusi kategori yang sangat tidak seimbang ikut memengaruhi nilainya. Karena itu saya membaca QWK dan AC2 bersama error, korelasi, distribusi skor, dan pembanding mayoritas.',
         'AC2 0,97 tidak berarti 97% jawaban tepat. Pada S3, keempat trait tepat sekaligus terjadi pada 324 dari 560 jawaban, sedangkan skor trait yang tepat berjumlah 1.914 dari 2.240 pasangan. Kedua hitungan memakai kategori hasil pembulatan.',
         'Snapshot audit agregat, tab Bukti, dan Bab IV pembanding mayoritas serta analisis ketepatan. Lihat juga Bab 9 dan 10 di Materi inti.'),
        ('Apa fungsi aplikasi bagi penelitian yang berfokus pada data?',
         'Aplikasi menjadi sarana demonstrasi inferensi model gabungan. Satu siswa dapat diunggah dengan sepuluh jawaban untuk menghasilkan empat skor setiap soal, kemudian dibandingkan dengan skor guru yang tersedia. Bukti performa utama tetap berasal dari evaluasi terpisah pada data uji.',
         'Demonstrasi beberapa jawaban tidak menggantikan evaluasi 560 jawaban. Skor guru hanya menjadi pembanding pada inferensi. Skor itu tidak dimasukkan sebagai fitur untuk menghasilkan prediksi.',
         'Alur kode inference dan student_batch pada Aplikasi-AES serta tabel hasil eksperimen pada workbook. Kemampuan antarmuka tidak membuktikan validitas penilaian secara otomatis.'),
        ('Kalau naskah awal menjanjikan model terbaik yang diimplementasikan?',
         'Saya perlu menyelaraskan uraian implementasi dengan keputusan yang benar-benar dilakukan dan menjelaskan alasannya secara terbuka. Prototipe ini menggunakan S3 sebagai model usulan. Hasil perbandingan tetap dilaporkan lengkap, termasuk keunggulan S1 pada tiga metrik.',
         'Perubahan tujuan implementasi perlu dinyatakan konsisten pada metode, hasil, dan kesimpulan. Jangan menggambarkan pemilihan S3 sebagai keputusan sebelum eksperimen jika keputusan itu baru dibuat setelah membaca hasil. Bila ada ketentuan pembimbing tentang model terbaik, selesaikan kesesuaiannya dengan ketentuan tersebut.',
         'Periksa kalimat pemilihan model pada Bab III, implementasi pada Bab IV, dan kesimpulan pada Bab V. Paket belajar ini tidak otomatis mengubah DOCX.'),
    ]
    roles = '''| Skenario | Peran dalam penelitian | Peran pada aplikasi |
| --- | --- | --- |
| S1 — RoBERTa fine-tuning | Pembanding encoder tunggal | Hasilnya dilaporkan dalam penelitian |
| S2 — BGE-M3 frozen | Pembanding encoder tunggal | Hasilnya dilaporkan dalam penelitian |
| S3 — Residual LMF | Model gabungan yang diusulkan | Menjalankan prediksi empat trait |

Rumusan masalah pertama membutuhkan hasil ketiga skenario untuk dibandingkan. Rumusan masalah kedua menempatkan model gabungan sebagai objek analisis per dimensi. Pembagian ini mendasari fokus prototipe pada S3.'''
    rows = ['| Skenario | RMSE ↓ | Pearson ↑ | QWK ↑ | Gwet AC2 ↑ |', '| --- | --- | --- | --- | --- |']
    for name,s in scenarios.items():
        rows.append('| '+name+' | '+' | '.join(f'{s["macro"][m]:.6f}' for m in ['RMSE (poin)','Pearson','QWK','Gwet AC2'])+' |')
    metrics = '\n'.join(rows)+f'''

Semua baris berasal dari tahap **Uji, 560 jawaban**, seed 42. Nilai merupakan rata-rata aritmetika empat metrik per trait. RMSE ditampilkan dalam poin rubrik asli. Selisih QWK S3−S1 adalah **{delta:.8f}**. Tabel ini tidak menyediakan uji signifikansi.

Rata-rata QWK = (QWK Isi + QWK Organisasi + QWK Kebahasaan + QWK Mekanik) / 4.

QWK dari skor total dan QWK dari seluruh trait yang digabung menjadi satu deret adalah perhitungan berbeda. Keduanya tidak digunakan untuk menggantikan rata-rata di atas.'''
    traits = ['| Dimensi S3 | Rentang | QWK |', '| --- | --- | --- |']
    labels = ['Isi','Organisasi','Kebahasaan','Mekanik']
    for label,t in zip(labels,scenarios['S3']['traits']):
        traits.append(f'| {label} | {"0–4" if label=="Isi" else "0–2"} | {t["QWK"]:.6f} |')
    return dict(
        answer=render(answer),short=short,roles=render(roles),metrics=render(metrics),traits=render('\n'.join(traits)),
        research=[RQ1,RQ2],questions=[dict(question=q,answer=render(a),note=render(n),proof=render(p)) for q,a,n,p in questions],
        provenance=render('''**Sumber angka** merupakan audit workbook run final yang telah tersedia, disalin ke snapshot agregat LMF. Tidak menjalankan pelatihan atau pengujian baru untuk halaman ini.

[Unduh angka pembanding untuk Excel](Bukti_Metrik_Uji_LMF.csv) · [Buka bukti agregat dan checksum sumber](Bukti_Agregat_LMF.json).

Di output asli, gunakan Ringkasan_Penelitian.xlsx serta 04_Prediksi_dan_Evaluasi.xlsx untuk setiap skenario. Pada workbook S3, tahap Uji menjadi acuan evaluasi akhir. Sheet Semua Jawaban mencampurkan OOF dan uji sehingga tidak dipakai sebagai satu set uji baru.

**Acuan naskah** adalah SKRIPSI MALIK HARIYANTO.docx unggahan terbaru, Bab I §1.2.3, Bab IV hasil pengujian dan analisis kesalahan, serta Bab V kesimpulan. Rumusan masalah disalin sesuai konteks naskah. Jawaban sidang di sini merupakan susunan penjelasan berdasarkan naskah dan hasil, bukan kutipan langsung dari paper.

**Batas bukti** mencakup satu seed, data uji yang telah dilihat dalam rangkaian eksperimen, belum ada uji keunggulan signifikan, dan belum ada pengujian generalisasi eksternal. Implementasi S3 tidak membuktikan keunggulan operasional.'''))
