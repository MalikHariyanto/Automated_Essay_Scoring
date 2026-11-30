# Audit referensi sebelum menetapkan E45 · 30 November 2026

Pengguna menegaskan: periksa dua Excel acuan dan cari sumber eksternal;
jangan menetapkan teknologi berdasarkan inisiasi tanpa acuan ahli.
Audit membaca Brainstorming_Referensi_AES_MultiTrait.xlsx (Identitas Paper,
Bukti Indeks,Teknologi dan Alur,Hyperparameter,Hasil dan Metrik), sheet Paper dan
indeks pada Register_Bukti_AES_MultiTrait.xlsx, serta dokumen acuan kedua
Acuan_Referensi_2_AES_E17A_E17B_E17C.md. Dokumen terakhir tersedia sebagai MD
pada branch ini dan branch referensi yang diambil; tidak mengklaim ada workbook
kedua bernama sama yang sudah dibaca.

## Temuan yang mengubah keputusan

1. **TRATES2025** sudah tercantum di Excel pertama. Metode yang diterangkan
README penulis adalah membuat pertanyaan sub-trait dari rubrik lalu meminta
LLM menjawab setiap pertanyaan terhadap esai. Fitur tersebut digabung dengan
fitur kualitas tulisan dan prompt untuk regression tiap trait. Ini berbeda
dari attention atas embedding rubricE35 atau18indikator permukaanE43.
Sumber diperiksa: https://github.com/Sohaila-se/TRATES/tree/215fa00c709617d2dd0662b983ef9f4d42fc69ea
Contoh model:Starling7B,Gemma9B,Llama8B. Repository mendistribusikan fitur
terekstrak; tidak boleh menyebutnya kode seluruhpipeline ekstraksi tersedia.
Excel mencatatQWKASAP0,595vsProTACT0,575 danELLIPSE0,530; ini kutipan
angka dari workbook, belum verifikasi ulang tabel full paper pada audit ini.
Status: kuat secara topik/metode, tetapi FindingsACL2025 belum punya bukti
kuartilQ1–Q3. Tidak meminjam Q1 dari TACL atau seriACL lain.

2. **Choi2026** sudah tercantum dalam register: Exploring Zero-Shot Essay
Scoring: From Feature-Based to LLM-Based Approaches, HongseokChoi,
Myeong-CheolKang,JinSeong,Jin-XiaHuang,DMKD40(3),DOI10.1007/s10618-026-01193-z.
README penulis menjelaskanCAnUSe=LLMpairwisecomparison+uncertainty-aware
selftrainingBERT-like;EASY=length,vocabularydiversity,grammarquality.
Prompt kode mencakup trait padaASAP++/ELLIPSE. README diambil ulang langsung
https://raw.githubusercontent.com/hongking9/exploring_zero_shot_aes/main/README.md
pada30Nov2026;metadata/metode bersumber penulis,bukan fulltext yang baru dibaca.
Q1venueSJR2025 tersedia dari snapshot pihak ketiga yang telah dicatat di
register, bukan bukti Q1tahun2026 atau verifikasi indeks artikel langsung.
Prioritasjurnal untuk pendalaman karena relevantrait dan punya bukti venue;
belum ada angkaLR/uncertaintythreshold/loss yang boleh diada-adakan.

3. **ProTACT2023** punya source code lengkap di
https://github.com/doheejin/ProTACT/tree/403814318fe854dd6dc1959dbd005b9ab330e0c9
Promptattention,topiccoherence,intertraitattention,traitsimilarity memang
punya rujukan; sebagian sudah diadaptasi proyek. Teknologi itu tidak baru
hanya karena disebut ulang. VenueFindingsACL masih belum lolosfilterindeks.

4. **WAN2025/TMES2025**: routing/mixtureofexperts relevanlangsung, tetapi
belum lengkap resep ataupun kuartil. ELLIPSE2023 mendukung konstruk6trait;
bukan bukti resep perbaikan model. Sumber prosedural umum bukan pengganti
paperteknologi yang langsungAESmulti-trait.

## Keputusan

Klaim sebelumnya bahwa tidak ada referensi keliru. Ada beberapa kandidat
teknologi kuat dengan status verifikasi berbeda. Prioritas teknis adalah
fitur bukti rubrik alaTRATES, prioritas jurnal adalahCAnUSe/EASYChoi.
Keduanya belum boleh dinyatakan paketE45 yang sudah memenuhi seluruhsyarat.
CheckpointnormalizedMSE danLayerNorm+gain belum ditetapkan sebagaiE45;
angkaadaptasilokal harus terpisah dari angka paper. Tidak ada notebook,
trainingbaru,testbaru atau hasilE45 dalam audit ini. Bukan alasan mengulang
E41 tanpa perubahan model atau menamakan fitur permukaan sebagaiTRATES.

## Akses dan jejak verifikasi

Crossref,OpenAlex,SCImago,api.github.com mengalamiCONNECT403 karena kebijakan
egresslingkungan. Statusruntime mengonfirmasi restricted network; aksesGitHub
web/raw/git tersedia. Tidak mengubah proxy atau melewati pembatasan.
Branch referensi diambil via git; sumberpenulis dan kode dapat diperiksa.
PembacaanREADME bukan pembacaanfullpaper. Audit ini tidak menaikkan status
verifikasi indeks berdasarkan reputasi konferensi.

Workbook audit7kandidat: docs/skripsi/Audit_Referensi_dan_Kandidat_E45.xlsx.
Builder memeriksa ulang workbook tersimpan berisi7barispaper. Excel acuan
asli tidak diubah; setelanE14historis dalam workbook tidak digunakan mengganti
patience5/resepE41/E44. Tidak memperbarui dashboard.
