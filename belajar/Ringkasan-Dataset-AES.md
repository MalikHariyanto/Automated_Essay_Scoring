# Ringkasan dataset AES untuk belajar

Ini ringkasan sumber dan contoh aktual, BUKAN seluruh dataset dan BUKAN hasil prediksi model. Tidak untuk melatih ulang atau menghitung hasil eksperimen lengkap.

## Ukuran dan unit analisis

Sumber2690jawaban dari269siswa,10soal per siswa,4sekolah. Unit prediksi adalah satu jawaban. Kode E47 membuang2jawaban dengan skor0:2688jawaban/269siswa. Dua siswa tinggal9jawaban;267siswa lengkap untuk total100.

## Sekolah

- SMAN 1 Porong: 21 siswa, 210 jawaban.

- SMAN 3 Pamekasan: 103 siswa, 1030 jawaban.

- SMK Krian 1 Sidoarjo: 135 siswa, 1350 jawaban.

- SMKN 55 Jakarta: 10 siswa, 100 jawaban.

## Input dan target

Soal+kunci menjadi satu konteks, diikuti jawaban siswa. Skor guru tidak menjadi fitur input. Empat target: Isi1–4; Organisasi1–2; TataBahasa1–2; Mekanik1–2. Subtotal=sum empattrait, maksimum10. Total siswa=sum sepuluhsubtotal, maksimum100. Target total merupakan penjumlahan, bukan holistic rating independen.

## Distribusi skor setelah pembersihan

- Skor_Isi: 1: 20 jawaban, 2: 233 jawaban, 3: 1063 jawaban, 4: 1372 jawaban

- Skor_Organisasi: 1: 211 jawaban, 2: 2477 jawaban

- Skor_Tata_Bahasa: 1: 301 jawaban, 2: 2387 jawaban

- Skor_Mekanik: 1: 407 jawaban, 2: 2281 jawaban

## Struktur kolom utama

ID_Jawaban; ID_Siswa; Nama Sekolah; No_Soal; Pertanyaan; Kunci_Jawaban; Jawaban; empat kolom Skor_*; Skor_Total. ID siswa berupa kode anonim. Kolom Email Address berisi kode kelompok, bukan alamatemail.

## Evaluasi

Split E47 default:2148development/540test, siswa dan duplikat teks tidak melintasi batas split. Lima fold development; pilih konfigurasi sebelumtest; satu refit per skenario. Hasil E41 lama1340jawaban tidak menjadi hasil dataset baru. Belum ada hasil running E47 yang dilampirkan pada ringkasan ini.

## Empat contoh asli

Contoh sengaja dipilih menurut skor Isi1/2/3/4, bukan sampel acak atau bukti keterwakilan seluruh data. Teks dan skor disalin utuh dari sumber.

### Contoh Isi 1: AES-S0039-Q10

Soal: Soal 10. Ceritakan sebuah kejadian di sekolahmu (misalnya lomba atau kerja bakti) dalam bentuk berita singkat  menggunakan bahasa Indonesia yang baik dan benar. Tuliskan siapa yang terlibat, apa yang terjadi, kapan, dan di mana kejadian itu berlangsung.

Kunci: Pada hari Jumat, 13 November 2026, siswa kelas XI mengadakan kegiatan kerja bakti di lingkungan sekolah. Kegiatan tersebut diikuti oleh para siswa dan guru untuk membersihkan lingkungan sekolah. Para siswa bekerja sama menyapu halaman, membersihkan ruang kelas, merapikan taman, dan mengumpulkan sampah. Kegiatan kerja bakti ini bertujuan menciptakan lingkungan sekolah yang bersih, sehat, dan nyaman. Seluruh peserta mengikuti kegiatan dengan semangat dan penuh tanggung jawab.

Jawaban siswa: Pada hari Jumat pagi, para siswa dan guru melaksanakan kerja bakti di sekolah.

Skor guru: Skor_Isi=1, Skor_Organisasi=1, Skor_Tata_Bahasa=1, Skor_Mekanik=1; subtotal=4.

### Contoh Isi 2: AES-S0039-Q01

Soal: Soal 1. Apa yang dimaksud dengan poster? Jelaskan pengertian poster, lalu sebutkan di mana saja poster biasanya dipasang dan apa tujuannya.

Kunci: Poster adalah media publikasi yang berisi perpaduan gambar dan tulisan untuk menyampaikan informasi, ajakan, atau imbauan kepada masyarakat. Poster biasanya dipasang di tempat yang mudah dilihat banyak orang, seperti sekolah, jalan raya, pusat perbelanjaan, dan tempat umum lainnya. Tujuan poster adalah memberikan informasi, mengajak masyarakat melakukan sesuatu, serta meningkatkan kesadaran terhadap suatu hal.

Jawaban siswa: poster adalah media informasi yg terdiri dari gambar dan tulisan pada media kertas

Skor guru: Skor_Isi=2, Skor_Organisasi=1, Skor_Tata_Bahasa=1, Skor_Mekanik=1; subtotal=5.

### Contoh Isi 3: AES-S0039-Q08

Soal: Soal 8. Apa yang dimaksud dengan judul berita? Jelaskan fungsi judul berita dan bagaimana judul yang baik itu seharusnya dibuat.

Kunci: Judul berita adalah bagian yang menunjukkan pokok informasi atau gambaran utama mengenai peristiwa yang diberitakan. Fungsi judul adalah menarik perhatian pembaca dan membantu pembaca mengetahui isi berita sebelum membaca keseluruhan teks. Judul berita yang baik harus dibuat singkat, jelas, menarik, dan sesuai dengan fakta yang terdapat dalam berita. Selain itu, judul tidak boleh berlebihan atau menyesatkan agar pembaca mendapatkan gambaran informasi yang benar.

Jawaban siswa: Judul berita adalah kalimat singkat yang menggambarkan isi utama sebuah berita.

Skor guru: Skor_Isi=3, Skor_Organisasi=1, Skor_Tata_Bahasa=1, Skor_Mekanik=1; subtotal=6.

### Contoh Isi 4: AES-S0074-Q04

Soal: Soal 4. Mengapa kalimat pada poster dibuat singkat dan mudah dipahami? Jelaskan alasanmu dan berikan contoh kalimat poster yang singkat tetapi jelas.

Kunci: Kalimat pada poster dibuat singkat dan mudah dipahami agar pembaca dapat menangkap informasi dengan cepat. Poster biasanya ditempatkan di tempat umum sehingga orang yang melihatnya belum tentu memiliki banyak waktu untuk membaca. Kalimat yang terlalu panjang dapat membuat pembaca kesulitan memahami pesan. Contoh kalimat poster yang singkat tetapi jelas adalah "Buanglah Sampah pada Tempatnya!". Kalimat tersebut langsung menyampaikan ajakan menjaga kebersihan lingkungan.

Jawaban siswa: agar yg membaca tidak bosan dan lebih mengingat tentang isi poster tersebut contoh: buanglah sampah pada tempatnya

Skor guru: Skor_Isi=4, Skor_Organisasi=2, Skor_Tata_Bahasa=2, Skor_Mekanik=2; subtotal=10.

## Sumber lengkap

https://github.com/MalikHariyanto/Automated_Essay_Scoring/tree/codex/dataset-empat-sekolah/datasets/penelitian

Ringkasan ini cukup untuk mempelajari struktur data; analisis statistik baru tetap memerlukan dataset lengkap.
