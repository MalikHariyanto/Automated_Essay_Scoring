"""Pair 25 architecture explanations with verbatim source lines, never outputs."""
import hashlib
import html
import json
from pathlib import Path
import re
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parents[1]
PIN='7287f040fe2fcad48f3d1e5b0e9b757a6822c89d'
SOURCE='skripsi_final/notebook/AES_Kode_2_Residual_LMF_Empat_Head_Linear.ipynb'

def proof(cell,start,end,title,marks=()):
    return dict(cell=cell,start=start,end=end,title=title,marks=list(marks))

TOPICS=[
('Penyusunan tiga teks','S1 · S2 · S3',
 'Soal, kunci jawaban, dan jawaban siswa disusun menjadi satu urutan masukan sebelum tokenisasi.',
 'sections memasangkan nama bagian dengan prefix dan isi teks. pieces mengumpulkan prefix+isi. combined menyambungkan semuanya sesuai urutan soal → kunci → jawaban.',
 'context[0] adalah soal, context[1] adalah kunci, dan text adalah jawaban. Nama trait pada laporan Excel tidak ditambahkan sebagai teks masukan.',
 [proof(9,25,34,'pair_content_windows menetapkan tiga bagian',[30,31,32,33,34]),proof(9,40,48,'Tiga bagian disatukan sebelum tokenisasi',[41,42,45,46,47])]),
('Tokenizer','S1 · S2 · S3',
 'Tokenizer memecah teks menjadi token dan ID angka yang dipahami masing-masing encoder.',
 'tokenizer(cfg, role) memilih checkpoint/revisi berdasarkan role. AutoTokenizer.from_pretrained memuat tokenizer yang sesuai. pair_content_windows kemudian memanggilnya pada combined.',
 'S1 memakai RoBERTa, S2 memakai BGE, dan S3 menjalankan keduanya. Token yang dihasilkan dapat berbeda walaupun teksnya sama.',
 [proof(9,208,223,'Tokenizer sesuai checkpoint',[211,213,218,219]),proof(13,72,85,'JointEngine memilih tokenizer tiap jalur')]),
('Window dan overlap','S1 · S2 · S3',
 'Window membagi teks panjang. Overlap mengulang sebagian token pada window berikutnya untuk menjaga konteks di batas potongan.',
 'Kapasitas dihitung setelah mengurangi token khusus. Posisi awal berikutnya bergeser capacity−overlap. Semua token harus tercakup.',
 'Konfigurasi awal menetapkan RoBERTa512/overlap128 dan BGE1024/overlap128. Batas encoder mencakup token khusus.',
 [proof(3,165,169,'Batas panjang dan overlap',[165,166,167,168]),proof(9,60,70,'Pembentukan posisi awal window',[61,62,63,66])]),
('Attention mask','S1 · S2 · S3',
 'Attention mask menunjukkan posisi token valid. Padding digunakan agar panjang beberapa window dapat disamakan dalam satu batch.',
 'Window awal diberi attention_mask bernilai1 pada token yang ada. tokenizer.pad menambahkan padding dan mask. Batch dipindahkan ke perangkat yang digunakan.',
 'Mask token valid berbeda dari mask soal dan mask jawaban. Mask soal/jawaban membatasi proses perhatian terhadap bagian teks tertentu.',
 [proof(9,81,86,'Mask awal window',[81]),proof(9,117,133,'Padding dan batch tensor',[128])]),
('Encoder RoBERTa','S1 · S3',
 'RoBERTa mengubah token menjadi representasi kontekstual768komponen per token.',
 'encoder memuat checkpoint dan revisi yang tercatat. Hidden size diperiksa768 untuk RoBERTa. requires_grad_(role == "roberta") mengizinkan pembaruan bobot pada jalur ini saat training.',
 'Bobot RoBERTa yang dipakai saat inferensi kemudian mengikuti checkpoint refit masing-masing skenario.',
 [proof(9,190,205,'Pemuat dan status trainable RoBERTa',[196,197,201,204]),proof(13,104,118,'Forward encoder mengembalikan hidden states')]),
('Encoder BGE-M3','S2 · S3',
 'BGE menghasilkan representasi kontekstual1024komponen per token. Backbone BGE dibekukan.',
 'frozen_bge_backbone memuat BGE dalam mode eval dan menonaktifkan gradien. Saat forward BGE, kode memakai torch.no_grad().',
 'ScalarMix dan attention di atas BGE berada dalam model trainable. Membekukan backbone tidak membekukan seluruh modul S2/S3.',
 [proof(13,234,243,'Backbone BGE frozen',[240,241,242]),proof(13,101,110,'Forward BGE tanpa gradien')]),
('ScalarMix per trait','S1 · S2 · S3',
 'ScalarMix mempelajari campuran empat hidden layer terakhir secara terpisah untuk setiap trait.',
 'logits dan gamma adalah parameter yang dipelajari. Softmax menghasilkan bobot campuran. hidden_states[-number_of_layers:] memilih layer akhir, lalu nilainya dijumlahkan dengan bobot tersebut.',
 'ModuleDict membuat ScalarMix tersendiri untuk Isi, Organisasi, Kebahasaan, dan Mekanik. Jadi head terpisah juga menerima campuran representasi per trait.',
 [proof(13,3,25,'Bobot campuran dan gamma',[8,9,13,18,23,24,25]),proof(13,194,203,'ScalarMix dibuat untuk setiap trait',[196,198,199,201])]),
('Token CLS','S1 · S2 · S3',
 'Representasi CLS digunakan sebagai ringkasan satu window.',
 'Setelah ScalarMix, kode mengambil hidden pada posisi token valid pertama. Pada template encoder yang dipakai, posisi ini merupakan token awal khusus CLS/<s>.',
 'CLS dirangkum menjadi fitur per trait. Ini berbeda dari vektor context hasil attention token jawaban.',
 [proof(13,209,217,'Posisi valid pertama',[212,213,214,217]),proof(13,226,232,'Mengambil representasi CLS',[229,230,232])]),
('Pooling','S1 · S2 · S3',
 'Pooling merangkum representasi yang banyak menjadi representasi yang lebih ringkas.',
 'LayerTokenPooling menghasilkan dua keluaran per trait, yaitu CLS dan context attention. JointEngine kemudian merata-ratakan masing-masing keluaran antarwindow.',
 'Bukti pooling perlu membaca kedua fungsi tersebut. Tidak semua token jawaban dirata-ratakan secara langsung menjadi fitur utama.',
 [proof(13,227,232,'Dua keluaran pooling'),proof(13,121,128,'Agregasi setiap trait antarwindow',[124,127])]),
('Attention soal–jawaban','S1 · S2 · S3',
 'Representasi soal membentuk query untuk menghitung bobot perhatian terhadap token jawaban.',
 'prompt adalah rata-rata hidden token soal. Query/key diproyeksikan menjadi64komponen, dot product dibagi8 atau √64, lalu mask dan softmax membentuk bobot. Bobot tersebut merangkum token menjadi context.',
 'Query setiap trait dipelajari sendiri. Bobot attention menjelaskan operasi penggabungan representasi dan tidak otomatis menjadi alasan penilaian manusia.',
 [proof(13,204,207,'Proyeksi query dan key',[205,207]),proof(13,215,228,'Query soal, mask jawaban, dan context',[218,221,222,223,224,227])]),
('Mean antarwindow','S1 · S2 · S3',
 'Rata-rata antarwindow mengubah beberapa ringkasan window menjadi satu ringkasan jawaban.',
 'mean_by_essay menjumlahkan vektor berdasarkan mapping jawaban lalu membaginya dengan jumlah window. JointEngine menjalankannya untuk CLS dan context masing-masing trait.',
 'Contoh tiga window menghasilkan tiga vektor yang dirata-ratakan. Jumlah window berbeda dari jumlah siswa.',
 [proof(9,13,18,'Jumlah dibagi banyak window',[14,15,18]),proof(13,121,128,'Penerapan untuk empat trait')]),
('Normalisasi L2','S2 · S3',
 'Normalisasi L2 mengendalikan panjang atau norma vektor.',
 'S2 menormalisasi CLS BGE sebelum LayerNorm. S3 menormalisasi CLS BGE sebelum proyeksi256.',
 'Pada source ini jalur context BGE diproyeksikan tersendiri. Jangan menganggap setiap tensor BGE melalui operasi normalisasi yang identik.',
 [proof(13,363,371,'Normalisasi fitur BGE',[365,370,371])]),
('LayerNorm','S1 · S2 · S3',
 'LayerNorm mengatur nilai komponen representasi melalui normalisasi, dengan skala dan pergeseran yang dapat dipelajari.',
 'Model membuat LayerNorm768 untuk RoBERTa,1024 untuk S2, dan256 pada proyeksi BGE S3. forward menunjukkan di mana normalisasi dipakai.',
 'LayerNorm merupakan modul yang berbeda dari normalisasi L2. Keduanya punya operasi matematika berbeda.',
 [proof(13,329,338,'Lokasi LayerNorm',[332,336,338]),proof(13,359,370,'Pemakaian dalam forward',[362,365,369,370])]),
('Proyeksi BGE1024→256','S3',
 'Proyeksi mempelajari kombinasi1024komponen BGE menjadi256komponen.',
 'nn.Linear(1024,256) diikuti LayerNorm256. Pada forward, proyeksi dipanggil pada fitur CLS BGE yang sudah dinormalisasi, serta secara terpisah pada context BGE.',
 'Hasil256komponen dipasangkan dengan768komponen RoBERTa untuk membentuk fitur gabungan1024.',
 [proof(13,335,338,'Definisi proyeksi',[337,338]),proof(13,367,374,'Pemakaian proyeksi pada dua jalur',[370,371])]),
('Concat','S3',
 'Concat menyambungkan vektor RoBERTa768 dan hasil proyeksi BGE256 menjadi1024komponen.',
 'Di ResidualLowRankFusion.forward, base = torch.cat([roberta,bge],dim=-1) membentuk jalur dasar. Base ini tetap menjadi bagian hasil akhir.',
 'CommonAttentionModel mempunyai cabang fallback concat. Untuk varian2 S3, modul fusion dibuat dan jalur self.fusion yang dijalankan.',
 [proof(13,303,308,'Concat dasar di dalam Residual LMF',[305]),proof(13,354,357,'Fusion aktif pada varian2 S3',[355,357]),proof(13,372,377,'Pemilihan jalur fusion',[372,373,374])]),
('Low-rank Multimodal Fusion','S3',
 'LMF mempelajari interaksi dua representasi menggunakan faktor ber-rank rendah.',
 'Faktor RoBERTa dan BGE memproyeksikan masing-masing vektor. Hasil fr dan fb dikalikan, dibobot menurut rank, lalu dijumlahkan. Interaksi dinormalisasi sebelum ditambahkan sebagai residual.',
 'Rank4 merupakan konfigurasi model lu. Ini tidak berarti ada empat skor total tambahan atau empat encoder.',
 [proof(13,288,298,'Parameter faktor LMF',[291,292,293,294]),proof(13,303,320,'Perhitungan interaksi',[311,312,313,317,320])]),
('Residual fusion dan alpha','S3',
 'Alpha mengatur skala tambahan interaksi LMF pada concat dan dipelajari selama training.',
 'Alpha dibuat sebagai nn.Parameter bernilai awal0. Return fungsi menambahkan alpha × interaksi pada base concat.',
 'Alpha dapat positif atau negatif. Nilainya tidak langsung menjadi persentase kontribusi encoder atau penjelasan kausal.',
 [proof(13,291,299,'Alpha sebagai parameter trainable',[297]),proof(13,313,320,'Concat ditambah residual',[320])]),
('Empat MLP head','S1 · S2 · S3',
 'Setiap trait mempunyai MLP tersendiri untuk mempelajari hubungan fitur dengan skor guru.',
 'ModuleDict berisi satu nn.Sequential untuk setiap nama pada TRAITS. Width768 untuk S1,1024 untuk S2/S3; hidden256 dan keluaran1 per head.',
 'Empat head berbeda dari satu MLP bersama yang menghasilkan empat skor sekaligus.',
 [proof(3,114,115,'Empat nama trait'),proof(13,329,348,'Empat MLP terpisah',[329,339,341,342,345,347])]),
('Layer linear','S1 · S2 · S3',
 'Linear menghitung kombinasi berbobot dari masukan ditambah bias.',
 'Layer awal head mengubah width menjadi256 nilai hidden. Layer akhir mengubah256 nilai hidden menjadi satu angka prediksi.',
 'Angka representasi berjumlah768/1024 adalah komponen fitur yang diolah, bukan768/1024 kategori skor.',
 [proof(13,339,349,'Linear awal dan akhir head',[342,345]),proof(13,393,399,'Regresor akhir setiap trait',[395,396])]),
('GELU','S1 · S2 · S3',
 'GELU memberi aktivasi nonlinear pada hidden head sehingga hubungan fitur–skor dapat lebih kompleks.',
 'GELU ditempatkan setelah linear awal. Pada forward, activation menerima hasil linear fitur ditambah prompt residual.',
 'GELU berada di hidden head. Keluaran prediksi akhir tetap layer linear.',
 [proof(13,339,349,'GELU di hidden head',[342,343,345]),proof(13,379,387,'Urutan operasi hidden',[380,383,384])]),
('Dropout','S1 · S2 · S3',
 'Dropout menonaktifkan sebagian nilai secara acak saat training untuk mengurangi ketergantungan berlebihan pada pola hidden tertentu.',
 'Head membaca simple_dropout dari konfigurasi. Bagian09 menetapkannya0,30. predict mengaktifkan model.eval(), sehingga dropout dinonaktifkan saat prediksi.',
 'Residual LMF juga mempunyai dropout tersendiri. Jangan menyamakan dropout dengan penghapusan30%baris dataset.',
 [proof(13,339,349,'Dropout head',[344]),proof(19,16,24,'Nilai efektif dropout',[20]),proof(13,139,145,'Mode evaluasi saat prediksi',[140])]),
('Prompt residual','S1 · S2 · S3',
 'Prompt residual membawa vektor context attention ke hidden head.',
 'Linear(width,256,bias=False) memproyeksikan context. Hasilnya ditambahkan ke linear fitur sebelum GELU. Bobot proyeksinya mulai0.',
 'Fitur utama CLS dan context attention bertemu pada hidden head. Nama prompt di sini merujuk ke konteks soal yang dipakai model.',
 [proof(13,350,353,'Proyeksi konteks dan inisialisasi',[350,352]),proof(13,379,387,'Penambahan konteks sebelum aktivasi',[384])]),
('Attention antartrait','S1 · S2 · S3',
 'Setiap hidden trait dapat menerima informasi dari tiga hidden trait lainnya.',
 'Empat hidden256 ditumpuk. Dot product dibagi√256. Diagonal dimask agar trait tidak memperhatikan dirinya sendiri, kemudian softmax membentuk bobot. Konteks diproyeksikan dan ditambahkan secara residual.',
 'Informasi dapat bertukar, tetapi masing-masing trait tetap memakai regresor akhir sendiri. Proyeksi residual antartrait dimulai0.',
 [proof(13,350,353,'Residual antartrait',[351,353]),proof(13,388,399,'Attention empat trait dan empat regresor',[389,390,391,392,395])]),
('Keluaran linear tanpa sigmoid','S1 · S2 · S3',
 'Setiap head menghasilkan angka kontinu yang kemudian dikembalikan ke skala rubrik.',
 'Layer terakhir head adalah Linear(256,1). Forward memanggil regresor itu untuk setiap trait. JointEngine.predict mengalikan keluaran dengan JOINT_SPAN dan menambahkan JOINT_MIN.',
 'JOINT_SPAN adalah[4,2,2,2]. Pembatasan rentang dilakukan pada salinan untuk kategori. Prediksi kontinu yang dinilai RMSE/Pearson tidak dibatasi melalui sigmoid.',
 [proof(13,339,349,'Regresor linear',[345]),proof(13,393,399,'Empat keluaran',[395]),proof(13,150,154,'Kembali ke poin rubrik',[154]),proof(3,116,117,'Skala empat trait',[116,117])]),
('Kategori dan empat skor','S1 · S2 · S3',
 'Kategori adalah skor legal terdekat pada rentang rubrik. Empat skor utama tetap dilaporkan secara terpisah.',
 'category_values membatasi salinan ke low–high, menghitung jarak terhadap kategori, lalu mengambil yang terdekat. Jika seri, argmin memilih kategori lebih rendah karena cats diurut naik.',
 'Notebook ini menghasilkan empat baris prediksi pada predict_answer. Penjumlahan total yang ditampilkan aplikasi merupakan pengolahan presentasi aplikasi dan tidak menjadi head kelima pada notebook ini.',
 [proof(15,86,88,'Kategori legal terdekat',[87,88]),proof(29,17,28,'Empat baris hasil per trait',[18,24,28])]),
]

def build():
    raw=subprocess.check_output(['git','show',PIN+':'+SOURCE],cwd=ROOT)
    nb=json.loads(raw)
    cells={};section='';ordinal=0
    for number,c in enumerate(nb['cells'],1):
        text=''.join(c['source'])
        if c['cell_type']=='markdown' and text.startswith('## '):section=text.splitlines()[0].removeprefix('## ')
        if c['cell_type']=='code':
            ordinal+=1;cells[number]=dict(number=number,code_number=ordinal,section=section,lines=text.splitlines())
    topics=[]
    for i,(title,scenarios,meaning,mechanism,bound,proofs) in enumerate(TOPICS,1):
        def readable(text):
            text=re.sub(r'(?<=\d)(?=[A-Za-z])',' ',text)
            return re.sub(r'(RoBERTa|BGE|rank|hidden|width|LayerNorm)(?=\d)',r'\1 ',text)
        for item in proofs:
            cell=cells[item['cell']]
            assert 1<=item['start']<=item['end']<=len(cell['lines']),item
            item['snippet']='\n'.join(cell['lines'][item['start']-1:item['end']])
            item['section']=cell['section'];item['code_number']=cell['code_number']
        topics.append(dict(id=i,title=readable(title),scenarios=scenarios,meaning=readable(meaning),mechanism=readable(mechanism),bound=readable(bound),proofs=proofs))
    payload=dict(topics=topics,cells=cells,pin=PIN,source=SOURCE,
                 code_cells_sha256=hashlib.sha256(json.dumps([c['source'] for c in nb['cells'] if c['cell_type']=='code'],ensure_ascii=False).encode()).hexdigest())
    data=json.dumps(payload,ensure_ascii=False).replace('<','\\u003c')
    template=(ROOT/'templates/aes_architecture_evidence.html').read_text()
    result=template.replace('__DATA__',data)
    out=ROOT/'docs/Bukti_Arsitektur_Kode2.html';out.write_text(result)
    archive=ROOT/'downloads/embedding/Paket_Bukti_Arsitektur_Kode2.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr(out.name,result)
        z.writestr('Baca_Dulu.txt','Ekstrak ZIP, lalu buka Bukti_Arsitektur_Kode2.html.\nPilih salah satu dari25penjelasan. Penjelasan berada di kiri, bukti kode di kanan.\nNomor cell menghitung seluruh cell notebook dari1. Baris dihitung dari1di dalam cell tersebut.\nGunakan Lihat cell lengkap untuk membaca konteks. Kode hanya ditampilkan, tidak dijalankan.\nOutput siswa dari notebook tidak disertakan. Materi bekerja offline.\n')
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(out);print(archive)
    return payload,out,archive

if __name__=='__main__':build()
