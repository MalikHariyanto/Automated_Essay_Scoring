# Belajar dan persiapan sidang AES: 4–13 Desember 2026

Sidang diasumsikan 13 Desember sesuai permintaan penulis, bukan jadwal kampus yang dikonfirmasi. Tujuh hari utama:4–10 Desember; 11–12 Desember untuk pemantapan dan simulasi. Materi pendamping ada di 02-Materi-Inti.md, 03-Bank-Pertanyaan.md dan 04-Peta-Kode-E48.md. Baca 05-Sumber-dan-Batas.md untuk akses Instagram/YouTube.

## Ritme yang dipilih penulis

Satu putaran: fokus 10 menit → jeda 5 menit → fokus 10 menit → jeda 5 menit → fokus 10 menit. Setelah itu istirahat 20–30 menit. Satu putaran berisi 30 menit fokus dan 40 menit waktu berjalan; jangan menambahkan jeda 5 menit lagi sebelum jeda panjang.

Target awal empat putaran/hari=12 blok=120 menit fokus. Dengan tiga jeda panjang, waktu berjalan sekitar 3 jam 40 menit–4 jam 10 menit. Tujuh hari memberi 14 jam fokus: cukup untuk membangun pertanggungjawaban inti, belum untuk menguasai seluruh data science dari nol. Jika masih bugar, tambah satu atau dua putaran untuk memperdalam bagian lemah. Enam putaran berarti 180 menit fokus dan sekitar 5 jam 40 menit–6 jam 30 menit waktu berjalan. Ini pilihan kapasitas, bukan kewajiban.

Pola tiap tiga blok: (1) baca konsep; (2) hubungkan ke data/kode; (3) tutup bahan dan jelaskan dengan kata sendiri. Bila mentok, tandai istilahnya dan baca ulang; jangan hanya mengulang kalimat buku. Gunakan kertas/catatan, bukan menambah eksperimen GPU untuk setiap latihan.

Setiap blok 10 menit: 1 menit menetapkan satu pertanyaan, 6 menit membaca/menelusuri contoh, 3 menit merangkum atau berbicara. Waktu ini fleksibel. Saat jeda, berdiri, minum atau melihat jauh; hindari aktivitas yang membuat sulit kembali belajar. Kurangi beban jika lelah; tidur cukup tetap bagian persiapan.

## Hari 1 — 4 Desember: identitas dan alasan penelitian

Materi: Bab1 dan Bab13 pada 02-Materi-Inti; kelompokA pada bank pertanyaan.

| Putaran | Blok 1 | Blok 2 | Blok 3 dan keluaran |
|---|---|---|---|
| 1 | Skripsi, penelitian, masalah praktis | Research gap, solusi, rumusan dan tujuan | Jelaskan penelitian dalam 60 detik |
| 2 | Latar belakang runtut | Gap dan bukti literatur | Tulis enam kerangka paragraf latar belakang |
| 3 | Kontribusi vs novelty | Batas klaim manfaat | Susun kartu identitas penelitian satu halaman |
| 4 | Cocokkan naskah dengan dataset | Cocokkan metode dengan hasil aktual | Buat daftar kontradiksi yang harus diselesaikan |

Kartu identitas: judul resmi; masalah penilaian manual dan potensi subjektivitas; research gap dari literatur; solusi yang diusulkan; pertanyaan pengujian; tujuan; objek/unit analisis; masukan/target; tiga sistem; data/split; metrik utama; kontribusi yang dapat dibuktikan; batas generalisasi. Judul lama tetap sesuai keputusan penulis, kecuali ada persetujuan resmi perubahan.

Penting: PDF naskah repo yang dibaca masih memuat 1340 jawaban/134 siswa dan SMA1Bangkalan. Data eksperimen terkini 2690 jawaban/269 siswa/empat sekolah. Jangan menghafalkan dua versi sebagai satu penelitian. Tentukan dengan pembimbing versi data/metode/hasil yang masuk naskah sidang. Paket ini mengajarkan kode E48 terkini; tidak menetapkannya otomatis sebagai metode final skripsi.

Tanda siap: dapat menjawab masalah, tujuan dan kontribusi tanpa menyebut teknologi terlebih dahulu. Bagian yang belum terbukti diberi label, bukan diisi asumsi.

## Hari 2 — 5 Desember: dataset, statistik dasar dan database

Materi: Bab2–3 dan Bab14; bank kelompokB.

| Putaran | Blok 1 | Blok 2 | Blok 3 dan keluaran |
|---|---|---|---|
| 1 | Satu baris dan satu siswa | Kolom fitur, label, ID | Jelaskan 269 siswa vs2690 jawaban |
| 2 | Rubrik dan distribusi kategori | Dua jawaban nol dan eksklusi | Buat kamus data serta catatan pembersihan |
| 3 | Primary key dan foreign key | Redundansi dan normalisasi database | Gambar skema relasional sebagai ilustrasi |
| 4 | Group split siswa/duplikat | Sampel, populasi, imbalance, leakage | Jawab pertanyaan penguji database secara lisan |

Keluaran: kamus data 11 kolom ringkas; kunci(ID_Siswa,No_Soal); tabel kategori dan jumlahnya yang dihitung dari workbook sendiri; diagram konseptual sekolah–siswa–jawaban–pertanyaan. Diagram adalah usulan penyimpanan, bukan implementasi SQL E48.

Tanda siap: tahu mengapa ID_Siswa tidak unik di tabel jawaban; dapat menjelaskan perbedaan normalisasi database, fitur, target dan error.

## Hari 3 — 6 Desember: fondasi data science, Python, ML dan MLP

Materi: Bab4–5; bank kelompokC.

| Putaran | Blok 1 | Blok 2 | Blok 3 dan keluaran |
|---|---|---|---|
| 1 | AI, ML, DL, supervised learning | Fitur, target, prediksi | Kelompokkan komponen penelitian sendiri |
| 2 | Mean, varians, probabilitas | Regresi, klasifikasi, ordinal | Jelaskan skor 1–2 dan skor Isi1–4 |
| 3 | Variabel, fungsi, class, tensor | Linear layer dan GELU | Hitung neuron sederhana dengan tangan |
| 4 | Forward, loss, gradien | Parameter vs hyperparameter | Ceritakan satu langkah pembaruan bobot |

Keluaran: glosarium 20 istilah dengan kalimat sendiri; gambar MLP; contoh forward numerik dari materi. Latihan cukup kertas/CPU. Angka latihan sintetis tidak menjadi hasil penelitian.

Tanda siap: dapat membedakan model memprediksi, loss menilai kesalahan, autograd menghitung gradien dan optimizer memperbarui parameter.

## Hari 4 — 7 Desember: encoder dan alur satu jawaban

Materi: Bab6–7; peta kode kelompokinput/arsitektur; bank kelompokD.

| Putaran | Blok 1 | Blok 2 | Blok 3 dan keluaran |
|---|---|---|---|
| 1 | Token, ID, mask, embedding | Konteks soal+kunci lalu jawaban | Gambar input tanpa label guru |
| 2 | Transformer dan attention | RoBERTa vs BGE frozen | Jelaskan dua encoder tanpa istilah kabur |
| 3 | Window, overlap dan pooling | ScalarMix dan projection | Tulis dimensi 768/1024/256/1024/64 |
| 4 | Fusion dan jalur attention | Head trait dan subtotal | Presentasikan alur satu jawaban selama 3 menit |

Keluaran: flow sistem satu halaman dan daftar bentuk tensor. Gunakan contoh teks buatan atau contoh privat secara lokal; jangan memasukkan teks siswa ke materi publik.

Tanda siap: memahami projection mengubah dimensi fitur, bukan jumlah token; satu RoBERTa memiliki empat jalur ScalarMix, bukan empat encoderRoBERTa terpisah.

## Hari 5 — 8 Desember: training dan menelusuri kode

Materi: Bab8; peta kode training/cache; bank kelompokE.

| Putaran | Blok 1 | Blok 2 | Blok 3 dan keluaran |
|---|---|---|---|
| 1 | train_joint dan minibatch | Bobot kelas dan loss E48 | Hitung normalisasi bobot sederhana |
| 2 | AdamW, LR dan optimizer groups | Warmup, WD, clipping dan AMP | Jelaskan fungsi tiap mekanisme |
| 3 | Epoch, early stopping dan EMA | CV, OOF, refit, test | Gambar urutan eksperimen tanpa leakage |
| 4 | Kontrak, checksum dan cache | KeyboardInterrupt dan resume | Telusuri fungsi dari peta kode memakaiCtrl+F |

Keluaran: kartu fungsi untuk 12 fungsi inti: input, output, yang dikerjakan, pemanggil, alasan keberadaan. Tidak perlu menghafal setiap tanda baca. Daftar seluruh fungsi tersedia sebagai inventaris lanjutan.

Tanda siap: tahu yang benar-benar belajar dan yang hanya menyimpan/menampilkan; dapat menjelaskan 3 konfigurasiE48 dan bahwa eksperimen berikutnya akan satu perubahan per eksperimen sesuai keputusan terbaru penulis.

## Hari 6 — 9 Desember: metrik, hasil dan interpretasi jujur

Materi: Bab9–10; bank kelompokF.

| Putaran | Blok 1 | Blok 2 | Blok 3 dan keluaran |
|---|---|---|---|
| 1 | MAE, MSE dan RMSE | NRMSE dan satuan | Hitung contoh error dua prediksi |
| 2 | Confusion, accuracy dan recall | QWK dan AC2 | Jelaskan accuracy tinggi/QWK rendah |
| 3 | Pearson dan bias sistematis | OOF vs test, macro vs total | Susun tabel hasil yang benar-benar tersedia |
| 4 | E48 dan pembacaan hasil per trait | Klaim gagal/unggul dan keterbatasan | Rekam jawaban saat hasil S3 belum unggul |

Keluaran: satu lembar angka yang boleh dikutip dengan kandidat/stage/data jelas. Jangan menamai tabel E48 yang kandidatnya tidak tercantum sebagai pemenang.

Tanda siap: tidak mengubah QWK menjadi persentase benar; tidak menggunakan QWK total siswa sebagai QWK multi-trait utama; tahu mengapa n2148 berarti OOF dan n540 berarti test pada data baru.

## Hari 7 — 10 Desember: menyatukan naskah, sistem dan jawaban sidang

Materi: Bab11–12; bank kelompokG–H.

| Putaran | Blok 1 | Blok 2 | Blok 3 dan keluaran |
|---|---|---|---|
| 1 | Outline presentasi | Masalah–metode–hasil–batas | Rekam presentasi 8–10 menit |
| 2 | Tanya jawab metodologi | Tanya jawab database/kode | Latihan menjawab singkat lalu menunjukkan bukti |
| 3 | Pertanyaan novelty dan hasil lemah | Kenapa layak lulus dan integritas | Latih jawaban yang tidak defensif |
| 4 | Konsistensi angka naskah/slides | Backup dan demo tanpa internet | Checklist akhir dan tiga kelemahan utama |

Tidak harus menyelesaikan semua pertanyaan sekaligus. Ambil sekitar 10 pertanyaan campuran; jelaskan, tunjukkan bukti, koreksi bila salah. Minta teman membaca bank pertanyaan jika tersedia, bukan berpura-pura sebagai dosen tertentu.

## 11–13 Desember

11Des: ulang hanya topik yang masih merah; satu simulasi presentasi dan pertanyaan lanjutan. 12Des: satu simulasi ringan, cek file presentasi/naskah/tabelhasil/backupbobot yang diperlukan; siapkan bukti offline, istirahat. Hindari mengganti model atau mengklaim hasil baru yang belum selesai diaudit. 13Des: baca kartu identitas dan angka utama, jawab sesuai cakupan penelitian; kelulusan diputuskan penguji menurut ketentuan kampus, bukan dijamin paket belajar.

## Penanda penguasaan tanpa mengejar hafalan

Merah: belum dapat menjelaskan. Kuning: dapat menjelaskan dengan bantuan catatan. Hijau: dapat menjelaskan, memberi contoh dan menunjuk bukti kode/data. Prioritaskan identitas penelitian, data/split, forward/loss, metrik dan hasil sebelum detail fusion yang belum diimplementasikan. Bila hanya sanggup 6 blok/hari, lakukan dua putaran inti dan gunakan hari 11–12 untuk menutup kekurangan; jangan menganggap semua materi sudah dikuasai.
