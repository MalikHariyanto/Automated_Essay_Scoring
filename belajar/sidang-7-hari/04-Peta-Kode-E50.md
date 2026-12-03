# Peta kode E50: fungsi, lokasi dan cara mempelajarinya

Notebook: AES_Reset_E50_S3_WeightedMSE_QWK_PerTrait_GPU.ipynb. Peta dibuat dari AST kode aktual; tidak menjalankan training. Nomor cell menghitung semua cell markdown dan kode dari atas, mulai1. Cari nama fungsi atau IDcell dengan pencarian notebook jika nomor tampilan berubah. Fingerprint: `198d0155f7ba17cafc7b971286060e4002b263ad05577bb903f26dfe69b04a5e`.

## Telusuri satu jawaban terlebih dahulu

```mermaid
flowchart TD
 A[Soal dan kunci sebagai konteks + jawaban siswa] --> B[Validasi, tokenisasi, window dan mask]
 B --> C[RoBERTa trainable dan ScalarMix per trait]
 B --> D[BGE frozen]
 C --> E[LayerNorm fitur768]
 D --> F[Projection1024 ke256 dan LayerNorm]
 E --> G[Concat1024 dan jalur perhatian trait]
 F --> G
 G --> H[Empat distribusi kategori dan expected score]
 G --> I[Head subtotal tambahan]
 H --> J[Prediksi mentah dan kategori]
 H --> K[Loss saat training]
 I --> K
 L[Skor guru sebagai target] --> K
 K --> M[Backward, optimizer dan EMA]
```

Urutan fungsi inti: `e50_public_input` → `read_joint_data` → `make_joint_split` → `bge_features/rubric_bge_features` → `e50_run_cv` → `cached_fit` → `train_joint` → `JointEngine.forward` → `FusionJoint.forward/MultiTraitModel.forward` → `joint_loss/backward/step` → `e50_quality` → `e50_seal` → `final_joint_test` → `e50_report` → `predict_joint_new`.

Pada inferensi, tidak ada target guru, loss atau backward. Pada training, label tidak masuk tokenizer/encoder. Pahami dahulu alur ini sebelum membaca seluruh helper penyimpanan.

## Cara membuat kartu fungsi

Untuk setiap fungsi isi enam hal: masukan dan bentuknya; keluaran dan bentuknya; langkah utama; fungsi yang memanggil; alasan keberadaan; akibat jika bagian itu diubah. Contoh `e50_class_weights`: input label TRAINfold[N,4] dan tiga rasio; output array bobot[3,2] dan tabel provenance; perhitungan menormalkan mean training=1; dipanggil training; tidak boleh memakai label validasi/test untuk menentukan bobot.

Contoh `JointEngine.forward`: input indeks beberapa jawaban; mengambil teks/cache BGE, membuat window dan mask, lalu memanggil model; keluaran skor ternormalisasi[N,5]. `JointEngine.predict` mengembalikan skala asli memakai JOINT_MIN/JOINT_SPAN dalam eval/no_grad. Lima keluaran bukan lima target guru independen karena subtotal diturunkan dari empat trait.

## Inventaris seluruh definisi tingkat atas

Definisi yang diwarisi belum tentu aktif. S1/S2, helper pasangan tertentu dan helper bobot Organisasi lama tetap bisa ada; telusuri pemanggil aktual. Alias `joint_optimizer_groups=e50_optimizer_groups` mengarahkan training ke kelompok optimizer E50. Jangan menyimpulkan fitur digunakan hanya dari namanya ada di notebook.

| Cell | IDcell / bagian | Fungsi atau class | Fungsi dalam alur |
|---|---|---|---|
|4|`e50-003` / imports|`configure_text_only_transformers`|Menyiapkan backend teks dan menghindari pemuatan komponen vision yang tidak diperlukan.|
|5|`e50-004` / base_settings|`config`|Menggabungkan nilai bawaan dan pengaturan, lalu memeriksa batas batch, input, LR dan split.|
|9|`e50-008` / e41_architecture_support|`clean`|Membersihkan bentuk teks sesuai aturan pipeline; periksa perubahan yang benar-benar dilakukan.|
|9|`e50-008` / e41_architecture_support|`digest`|Menghitung checksum file, bukan menilai kualitas datanya.|
|9|`e50-008` / e41_architecture_support|`dump`|Menyimpan konfigurasi/metadata sebagai JSON.|
|9|`e50-008` / e41_architecture_support|`Bundle`|Wadah baris teks, label, kelompok, identitas sumber dan ringkasan data.|
|9|`e50-008` / e41_architecture_support|`contexts_from_bundle`|Menyusun konteks soal/referensi dari baris data.|
|9|`e50-008` / e41_architecture_support|`mean_by_essay`|Menggabungkan fitur window menurut jawaban asalnya.|
|9|`e50-008` / e41_architecture_support|`context_token_ids`|Menyusun token konteks dalam anggaran yang ditetapkan.|
|9|`e50-008` / e41_architecture_support|`reference_context_positions`|Menandai posisi bagian referensi/konteks sesuai format token.|
|9|`e50-008` / e41_architecture_support|`pair_content_windows`|Membagi jawaban menjadi window dengan konteks dan overlap.|
|9|`e50-008` / e41_architecture_support|`pair_batch_windows`|Mengemas window beberapa jawaban beserta pemetaan asalnya.|
|9|`e50-008` / e41_architecture_support|`prompt_answer_masks`|Menentukan bagian token soal/konteks dan jawaban untuk komputasi perhatian.|
|9|`e50-008` / e41_architecture_support|`release`|Melepas objek/cache komputasi yang tidak diperlukan, bukan menghapus data sumber.|
|9|`e50-008` / e41_architecture_support|`device_name`|Memilih/memeriksa perangkat komputasi.|
|9|`e50-008` / e41_architecture_support|`ExpectedPoolerNotice`|Mengelola pesan pemuatan model yang sesuai ekspektasi pipeline.|
|9|`e50-008` / e41_architecture_support|`encoder`|Memuat encoder pretrained sesuai checkpoint dan revisi.|
|9|`e50-008` / e41_architecture_support|`tokenizer`|Memuat tokenizer yang cocok dengan encoder.|
|9|`e50-008` / e41_architecture_support|`paired_pretrained_values`|Helper representasi pasangan yang diwarisi; periksa cabang konfigurasi sebelum menyatakan aktif.|
|9|`e50-008` / e41_architecture_support|`bge_features`|Menghasilkan/cache fitur BGE yang dibekukan dari teks.|
|9|`e50-008` / e41_architecture_support|`split_rubric_sections`|Memetakan teks rubrik ke bagian trait.|
|9|`e50-008` / e41_architecture_support|`read_rubric_descriptors`|Memvalidasi deskriptor rubrik dan identitasnya.|
|9|`e50-008` / e41_architecture_support|`rubric_excel_descriptors`|Membaca deskriptor dari sheet rubrik Excel.|
|9|`e50-008` / e41_architecture_support|`rubric_bge_features`|Menghasilkan embedding deskriptor rubrik untuk jalur perhatian.|
|9|`e50-008` / e41_architecture_support|`ScalarMix`|Campuran representasi layer dengan bobot dan faktor skala terlatih.|
|9|`e50-008` / e41_architecture_support|`IndependentTraitHeads`|Mendefinisikan head per trait yang menjadi dasar head berikutnya.|
|9|`e50-008` / e41_architecture_support|`PromptAwareHeads`|Mengolah hidden trait dengan konteks/rubrik dan relasi antartrait.|
|9|`e50-008` / e41_architecture_support|`MultiTraitModel`|Encoder RoBERTa, projection BGE, fusion dan empat jalur trait.|
|9|`e50-008` / e41_architecture_support|`WeightEMA`|Menjaga salinan bobot rata-rata bergerak untuk evaluasi/inferensi.|
|9|`e50-008` / e41_architecture_support|`optimizer_groups`|Membagi parameter ke kelompok LR sesuai komponen model.|
|9|`e50-008` / e41_architecture_support|`organization_loss_weights`|Helper pembobotan Organisasi lama; E50 memakai e50_class_weights untuk tiga trait.|
|9|`e50-008` / e41_architecture_support|`gwet_ac2`|Menghitung koefisien agreement Gwet dengan pembobotan kategori.|
|9|`e50-008` / e41_architecture_support|`excel_value`|Mengubah nilai ke bentuk yang aman/cocok disimpan pada Excel.|
|9|`e50-008` / e41_architecture_support|`write_excel`|Menulis tabel dan metadata ke workbook.|
|9|`e50-008` / e41_architecture_support|`export_excel_zip`|Mengemas workbook04/05 bersama manifest ukuran/checksum.|
|9|`e50-008` / e41_architecture_support|`seed_everything`|Mengatur pengacakan yang didukung; bukan jaminan identik lintashardware.|
|10|`e50-009` / joint_data_helpers|`identity`|Membuat identitas kontrak dari struktur konfigurasi.|
|10|`e50-009` / joint_data_helpers|`read_joint_data`|Memvalidasi workbook, mengecualikan jawaban nol dan membentuk kelompok siswa/duplikat.|
|10|`e50-009` / joint_data_helpers|`raw_joint_targets`|Menyusun empat target guru dan subtotal turunan.|
|10|`e50-009` / joint_data_helpers|`make_joint_split`|Membentuk development/test dan lima fold berdasarkan kelompok.|
|11|`e50-010` / joint_models|`SingleEncoderJoint`|Definisi S1/S2 yang diwarisi, tidak berarti kedua skenario dilatih E50.|
|11|`e50-010` / joint_models|`FusionJoint`|Menambahkan head subtotal pada model gabungan empat trait.|
|11|`e50-010` / joint_models|`make_joint_model`|Memilih/membuat model sesuai skenario konfigurasi; E50 menjalankan S3.|
|11|`e50-010` / joint_models|`JointEngine`|Menghubungkan baris teks dan cache BGE ke forward/predict model.|
|11|`e50-010` / joint_models|`category_values`|Memetakan skor kontinu ke kategori terdekat, tie ke bawah.|
|11|`e50-010` / joint_models|`one_metric`|Menghitung metrik satu keluaran serta diagnosis kelas.|
|11|`e50-010` / joint_models|`metric_table`|Membentuk tabel metrik empat trait dan keluaran tambahan.|
|12|`e50-011` / e50_optimizer|`e50_optimizer_groups`|Memisahkan kelompok LR head subtotal sambil menjaga cakupan parameter.|
|14|`e50-013` / e50_runtime|`e50_recipes`|Membentuk kontrol dan dua paket rasio kelas yang ditetapkan sebelum run.|
|14|`e50-013` / e50_runtime|`e50_class_weights`|Menghitung bobot tiap kelas dari label training saja, dengan mean training satu.|
|14|`e50-013` / e50_runtime|`joint_loss`|Menggabungkan weighted MSE empat trait dan MSE subtotal.|
|14|`e50-013` / e50_runtime|`e50_quality`|Menghitung ringkasan empat trait; tidak menjadikan subtotal/total100 sebagai objective.|
|14|`e50-013` / e50_runtime|`e50_selection_key`|Mengurutkan macro QWK maksimum dan NRMSE4 minimum, dengan kebijakan undefined.|
|14|`e50-013` / e50_runtime|`train_joint`|Menjalankan epoch, minibatch, forward/loss/backward, optimizer, EMA dan validasi.|
|14|`e50-013` / e50_runtime|`fit_contract`|Mengikat kode, konfigurasi, indeks, epoch dan seed untuk cache.|
|14|`e50-013` / e50_runtime|`e50_run_cv`|Menjalankan lima fit fold satu kandidat dan menggabungkan OOF.|
|14|`e50-013` / e50_runtime|`e50_seal`|Memilih kandidat dari OOF dan mengunci konfigurasi/epoch sebelum test.|
|14|`e50-013` / e50_runtime|`e50_verify_seal`|Memeriksa apakah pilihan/kontrak terkunci berubah.|
|14|`e50-013` / e50_runtime|`e50_report`|Menyusun laporan utama per trait dan tabel agregat tambahan.|
|15|`e50-014` / e50_cache|`cached_fit`|Memakai hasil fit lengkap yang lolos kontrak/checksum atau menjalankan fit baru.|
|16|`e50-015` / e50_final_test_helpers|`final_joint_test`|Melakukan refit, memuat EMA final dan memprediksi test setelah seleksi terkunci.|
|17|`e50-016` / joint_reports|`prediction_table`|Memasangkan skor/prediksi dengan identitas jawaban untuk laporan privat.|
|17|`e50-016` / joint_reports|`student_total_table`|Menjumlahkan hasil siswa yang lengkap sepuluh soal sebagai analisis tambahan.|
|17|`e50-016` / joint_reports|`predict_joint_new`|Memprediksi tiga teks/Excel tanpa label guru dengan bobot refit.|
|18|`e50-017` / e50_input_helpers|`e50_public_input`|Mengambil input GitHub terpin atau menggunakan cache yang cocok checksum.|

## Metode class yang perlu dilacak

`__init__` menyusun modul/atribut. `forward` menghitung keluaran. Metode lain harus dibaca dalam konteks class, bukan diasumsikan sama fungsinya dari nama.

|Cell|Metode dan argumen aktual|
|---|---|
|9|`Bundle.texts(self)`|
|9|`ExpectedPoolerNotice.filter(self, record)`|
|9|`ScalarMix.__init__(self, number_of_layers=4, gamma_initial=1.0)`|
|9|`ScalarMix.weights(self)`|
|9|`ScalarMix.forward(self, hidden_states, attention_mask=None)`|
|9|`ScalarMix.report(self, encoder_layers)`|
|9|`IndependentTraitHeads.__init__(self, dropout)`|
|9|`IndependentTraitHeads.forward(self, fusion)`|
|9|`PromptAwareHeads.__init__(self, dropout)`|
|9|`PromptAwareHeads.trait_state(self, fusion, tokens, question_mask, answer_mask, mapping, index, rubric_vector)`|
|9|`PromptAwareHeads.finish(self, states, return_distribution=False)`|
|9|`MultiTraitModel.__init__(self, scenario, roberta, s3_mlp_dropout=0.2, scalar_mix_layers=4, gamma_initial=1.0, rubric_vectors=None)`|
|9|`MultiTraitModel.forward(self, windows, mapping, n_essays, bge, question_mask, answer_mask, return_features=False, return_distribution=False)`|
|9|`WeightEMA.__init__(self, model, maximum_decay, offset)`|
|9|`WeightEMA.update(self, online)`|
|11|`SingleEncoderJoint.__init__(self, scenario, roberta, cfg)`|
|11|`SingleEncoderJoint.forward(self, windows=None, mapping=None, n_essays=None, bge=None, **unused)`|
|11|`FusionJoint.__init__(self, roberta, cfg, rubric_vectors)`|
|11|`FusionJoint.forward(self, windows, mapping, n_essays, bge, question_mask, answer_mask, **unused)`|
|11|`JointEngine.__init__(self, model, bundle, bge, cfg, tok=None)`|
|11|`JointEngine.forward(self, indices)`|
|11|`JointEngine.predict(self, indices)`|

## Lokasi eksekusi, bukan hanya definisi

- Cell20: memperoleh input, memvalidasi data/rubrik/split dan membuat recipes/folderrun.
- Cell22: membuat/cache fitur BGE dan rubrik.
- Cell26/28/30: menjalankan CV kontrol, kandidat1,5 dan kandidat2 pada E50 yang sudah ditetapkan.
- Cell32: mengunci seleksi dan menyimpan cadangan OOF.
- Cell34: satu refit dan test pemenang bila diaktifkan.
- Cell36: ekspor workbook/ZIP.
- Cell38: prediksi baru; kosong hanya menampilkan petunjuk.

## Latihan penelusuran tanpa mengubah hasil penelitian

1. Tandai semua tempat label guru dibaca dan pastikan hanya jalur target/loss/evaluasi/pengelompokan yang sesuai.
2. Ikuti satu indeks jawaban: baris sumber → beberapa window → satu skor per trait. Jelaskan pemetaan window kembali ke jawaban.
3. Tandai parameter frozen/trainable dari kode, bukan dari ukuran model saja.
4. Cari `backward`, `optimizer.step` melalui scaler, `ema.update` dan kondisi update yang dilewati.
5. Cari aturan pemilihan best epoch dan buktikan subtotal tidak masuk QWK4.
6. Cari file completion/cache dan jelaskan mengapa fold terputus belum dapat direuse.
7. Cari export tabel utama dan tambahan; tunjukkan asal skor mentah dan kategori.
8. Jelaskan apa yang terjadi jika hanya mengganti metrik tampilan, jika mengganti seleksi, dan jika mengganti loss.

Latihan ini membaca kode. Jangan mengubah run aktif untuk mencoba-coba angka; gunakan salinan latihan yang jelas terpisah bila perlu.
