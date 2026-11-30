# Perbaikan pembacaan teacher E45

Lampiran pengguna memuat notebook versi `f01e61a16a3c8c0912e7a4f1df766caf4b424d79c9a47897a8e7545d0c1da0b4`
dan ringkasan penolakan fold pertama. Seluruh 128 kandidat ditolak.
Jumlah alasan menurut urutan pemeriksaan filter adalah 87 `order_inconsistent`,
41 `low_confidence`, dan 0 `too_long`. Training student belum dimulai.
Tabel tersebut belum membuktikan penyebab tunggal pada bobot Qwen atau pembacaan token.

## Protokol pembacaan v2

Prompt meminta alasan maksimal dua kalimat dan baris akhir `PILIHAN: A/B`.
Model menghasilkan teks secara greedy, maksimal 128 token baru. Parser membaca
satu keputusan akhir yang eksplisit. Peluang A/B dihitung pada posisi token keputusan
yang benar-benar dihasilkan, dengan varian spasi yang sesuai. Output yang tidak
dapat dibaca dicatat sebagai `invalid_decision`.

Peluang A/B pada token pertama prompt baru disimpan sebagai diagnostik posisi.
Prompt baru berbeda dari v1, sehingga diagnostik itu tidak mereplikasi skor v1.
Perubahan ini mencakup prompt dan cara pembacaan keputusan. Manfaatnya terhadap
kualitas teacher pretrained masih perlu diperiksa pada data pengguna.

Dua kandidat per trait, maksimal delapan, diperiksa dalam kedua urutan sebelum
kandidat lain. Jika semuanya ditolak, ringkasan tampil dan audit tersimpan sebelum
proses berhenti. Jika ada pasangan lolos, proses melanjutkan kandidat tersisa.
Kandidat preflight dipakai ulang. Audit preflight yang berhasil dapat dilanjutkan
setelah gangguan, dengan pemeriksaan commit model yang sama.

Ambang 0,75, pemeriksaan pertukaran urutan, model Qwen1.5B, budget 32 kandidat
per trait, serta student/loss/seed/split E41 tetap. Prompt, batas generasi, dan
kode baru masuk fingerprint. Cache v1 tetap tersimpan di folder run lama.
Teks generasi dan pasangan disimpan dalam audit privat. Console dan workbook
ringkasan memuat agregat. Tidak ada perubahan skor guru atau pembukaan test.

## Menjalankan perbaikan

Buka notebook pada branch `codex/e45-teacher-repair`, restart session Colab,
lalu Run all. Progres serta ringkasan preflight tampil pada cell teacher.
Perbaikan memerlukan inference baru karena prompt dan pembacaannya berubah.
Waktu generasi menambah biaya teacher dan belum diukur pada A100.

Akses unduhan Hugging Face ditolak proxy lingkungan pengujian dengan HTTP 403.
Pengujian memakai Qwen acak kecil, fixture keputusan, dan student Transformer
acak. Hasil GPU pretrained serta kemampuan membentuk pasangan pada data asli
belum diverifikasi. Bukti pengujian ada di VERIFIKASI_KODE.md.
