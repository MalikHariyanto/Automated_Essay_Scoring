# Paket belajar sidang AES, tujuh hari + dua hari pemantapan

Dibuat untuk Malik berdasarkan kode/data/status penelitian di repo sampai 3Desember 2026. Sidang diasumsikan 13Desember sesuai permintaan; jadwal inti 4–10Desember. Fokus 10 menit, jeda 5 menit, jeda 20–30 menit setelah 3 blok. Empat putaran/hari menghasilkan 2 jam fokus; blok tambahan opsional.

Ini materi belajar, bukan jadwal saja:

1. [Jadwal dan cara belajar](01-Jadwal-dan-Cara-Belajar.md):84 blok utama, keluaran harian, tanda siap dan hari 11–12.
2. [Materi inti](02-Materi-Inti.md):14 bab dari identitas penelitian sampai database, Python/MLP, encoder, training, metrik, interpretasi, penulisan dan jawaban sidang; disertai contoh hitungan.
3. [Bank pertanyaan dan contoh jawaban](03-Bank-Pertanyaan.md):64 pertanyaan, pola jawaban dan bukti yang harus ditunjukkan.
4. [Peta fungsi kode E50](04-Peta-Kode-E50.md):alur, lokasi cell,65 definisi tingkat atas dan 22 metode class yang diperiksa dari source.
5. [Sumber dan batas akses](05-Sumber-dan-Batas.md):pemeriksaan sumber dan batas atribusi.

**Instagram Darmalaksana dan YouTube BuIraMiraOfficial belum berhasil diakses karena 403.** Materi ini tidak mengatasnamakan postingan/video mereka. Tiga sumber resmi scikit-learn/PyTorch di GitHub berhasil dibaca dan sumber proyek dicocokkan.

Mulai hari 1 dari kartu identitas. Prioritas penting: naskah PDF repo masih memuat data lama 1340 jawaban, sedangkan eksperimen terbaru memakai 2690 sumber/2688 setelah eksklusi. Tentukan versi naskah/metode/hasil bersama pembimbing; jangan mencampur angka. ZIP final E50 sudah diaudit: test macroQWK4=0,418662 dan NRMSE4=0,255335; belum menggantikan E48. Materi hasil diselaraskan pada3Desember2026.

Semua contoh sintetis diberi label; tidak ada teks atau identitas individual siswa. Tidak mengubah notebook training. Untuk NotebookLM/Claude, unggah fileMD ini setelah mengekstrak ZIP; ZIP sendiri bukan format sumber yang harus diasumsikan didukung. Tambahkan naskah final dan hasil privat sendiri bila diperlukan, dengan menjaga kerahasiaannya.

Belajar satu perubahan per eksperimen merupakan keputusan terbaru penulis. E50 selesai tiga konfigurasi; paket tidak mengubah training. E51 fusion satu mode per run dan E52 consistency sedang disiapkan atas instruksi terbaru; belum hasil penelitian baru.


## Materi Inti visual · 4 Desember 2026

Buka HTML untuk pengalaman belajar interaktif. Setiap bab memiliki peta tiga
konsep, alur empat langkah, contoh, hal yang sering tertukar, dan kuis dengan
penjelasan. Teori lengkap tetap bisa dibuka per topik; tidak dihapus demi ringkasan.
Terdapat juga ERD ilustratif, peta AI/ML/DL/NLP, diagram dua encoder, simulasi
lima fold, lab RMSE relatif dan roadmap sidang. Diagram bukan run training.
Sumber visual tambahan terstruktur ada di `templates/aes_study/visual-lessons.json`.
Catatan/timer/backup serta materi14bab dan64pertanyaan tetap tersedia offline.
