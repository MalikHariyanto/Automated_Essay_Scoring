"""Rebuild the reviewed Spider reader using only final Kode 2 and aggregate audit."""
import sys,json,re,zipfile,hashlib,html,subprocess
from pathlib import Path
import build_linear_aes_learning as base
from lmf_sidang_content import QA
ROOT=Path(__file__).resolve().parents[1]
BOOK='docs/Belajar_Kode_AES_Residual_LMF.html'
STUDY='docs/Belajar_AES_LMF_dan_Sidang.html'
SOURCE='skripsi_final/notebook/AES_Kode_2_Residual_LMF_Empat_Head_Linear.ipynb'
def clean(value):
    if isinstance(value,list):return [clean(x) for x in value]
    if not isinstance(value,str):return value
    if value.startswith('Kode1concat dan'):return 'Kode final Kode 2 memuat S1, S2 dan S3 Residual LMF; tiap skenario dilatih secara terpisah.'
    if value.startswith('Kode1concat;'):
        return 'S3 final memakai concat(R768,B256) + alpha×LMF rank 4/output1024. Alpha awal nol dan dipelajari lewat loss; concat adalah operasi internal arsitektur final.'
    if value.startswith('Kode1dan2'):return 'S1 adalah pembanding encoder RoBERTa pada notebook final.'
    if value.startswith('S2 identik di kedua'):return 'Hasil test S2 tersedia pada laporan run final yang diaudit.'
    edits={
      'Kode1concat dan kode2residualLMF mempunyai S1/S2 yang sama; bentuk modul bersama tidak berarti bobot antarmodel dibagi.':'Kode final Kode 2 memuat S1, S2 dan S3 Residual LMF; tiap skenario dilatih secara terpisah.',
      'Folder Drive kedua notebook terpisah. Jangan mencampur definisi notebook dalam satu kernel.':'Gunakan folder run dan versi notebook yang sesuai dengan checkpoint final.',
      'S1/S2/S3 dan kedua notebook memakai indeks split yang sama.':'S1, S2 dan S3 memakai indeks split yang sama.',
      'Kode1concat; kode2concat + alpha×LMF rank4/output1024.':'S3 final: concat(R768,B256) + alpha×LMF rank4/output1024.',
      'Rancangan ini pengembangan proposal, bukan klaim sudah menjadi model terbaik.':'Rancangan final dievaluasi pada tiga skenario; selisih nominal belum membuktikan keunggulan signifikan.',
      'Kode1dan2 mempunyai S1identik; foldernya tetap terpisah.':'S1 adalah pembanding encoder RoBERTa dalam notebook final.',
      'S2identik di kedua kode, hasil belum tersedia.':'Hasil test S2 tersedia pada laporan run yang diaudit.',
      'Kode1concat; kode2menambahkan residualLMFrank4 denganalpha0awal.':'S3 memakai concat internal ditambah residual LMF rank 4 dengan alpha awal nol.',
      'Head/pooling/loss/data/LR tetap sama antarvarian; LMFmenambahkapasitasparameter.':'S3 memakai empat head linear dengan pooling dan loss empat trait yang sama polanya dengan S1/S2.',
      'Hasilpenelitian tidak diisi diHTML sebelum paket hasilaktual tersedia.':'Ringkasan hasil memakai agregat run final yang sudah diaudit; tidak memuat data siswa.',
      'Tanpa hasilGPU aktual, buku tidak menyimpulkan varian mana lebihbaik.':'Kesimpulan dibatasi pada hasil tiga skenario yang tersedia, satu seed dan holdout historis.',
      'Tidak mengklaim LMF pasti meningkatkanOrganisasi/QWK; perlu hasilrun.':'Organisasi test S3 memiliki QWK 0,260806; tidak diklaim ada peningkatan kausal akibat fusion.',
      'Kode1concat768+256. Kode2concat+alpha×LMF rank4/output1024; bukan encoder ketiga.':'S3 final memakai concat(R768,B256)+alpha×LMF rank4/output1024. Fusion bekerja setelah dua encoder.',
    }
    for a,b in edits.items():value=value.replace(a,b)
    return value
def build():
    base.ROOT=ROOT;base.SOURCE_PATH=SOURCE;base.HTML_PATH=BOOK
    base.READING=clean(base.READING)
    base.GLOSSARY['Fusion']=['penggabungan fitur','S3 final memakai concat internal + alpha×LMF rank 4. LMF mempelajari interaksi dua representasi teks, bukan encoder ketiga.']
    data=base.build_one()
    path=ROOT/BOOK;s=path.read_text()
    data['companion']='Belajar_AES_LMF_dan_Sidang.html'
    data['studySource']['results_status']='Agregat run final diaudit; kode sumber tidak diubah'
    # Runtime code/hash stays byte-identical to the notebook; edits affect explanations only.
    data['sidang']=QA
    data['results']=[['S1',0.3191976,0.5332833,0.44031247,0.97076261],['S2',0.3241048,0.4997452,0.3523557,0.9690964],['S3',0.3199125384,0.5249002814,0.4411568799,0.9706854349]]
    data['resultProvenance']='Ringkasan_Penelitian.xlsx + Excel04/05 run Kode 2 yang diaudit; codeSHA fa7f6245b26e59627a7bd6f0bbf1add77fd4c47fd231709d256f0e4968a88b98; split 3de74b74c7fecbedf4a551ff7fb92559b16bd7b976b9b2ea7d406a24ba3f828d.'
    s=s.replace('Kode2 menambah residualLMF pada concat.','S3 final memakai concat internal dan residual LMF rank 4.')
    s=s.replace("const other=node('a',D.variant===1?'Buka kode2 · Residual LMF':'Buka kode1 · Concat','btn');", "const other=node('a','Buka materi belajar dan sidang','btn');")
    s=s.replace('Hasil penelitian menunggu paket hasil pengguna.','Ringkasan hasil aktual tersedia pada panel keluaran dan materi sidang.')
    s=s.replace('Source publik · hasil menyusul','Source final · agregat diaudit')
    s=s.replace('Hasil penelitian menyusul. Buku bekerja offline dan tidak menjalankan training.','Buku bekerja offline; hasil agregat run final tersedia. Source training tidak berubah.')
    s=s.replace('Hasil akhir S1/S2/S3 menunggu paket run; source dan catatan belajar tidak menggantikan bukti evaluasi.','Hasil akhir berasal dari laporan run final yang diaudit. Tafsir tetap memakai empat trait dan distribusi kategori.')
    s=s.replace('concat atau residual LMF. Hasil penelitian menyusul.','residual LMF final. Hasil agregat run diaudit.')
    # Replace the existing renderer functions in the single application script.
    for name in ['renderOutputs','renderExcel']:
        # isolate each script so a function name in embedded JSON cannot be touched
        blocks=list(re.finditer(r'<script>(.*?)</script>',s,re.S))
        for m in blocks:
            if 'function '+name+'(' in m[1]:
                body=base.remove_js_function(m[1],name)
                replacement=RENDER_OUTPUT if name=='renderOutputs' else RENDER_EXCEL
                body=body.replace('window.MLPStudy=',replacement.rstrip()+'\nwindow.MLPStudy=',1)
                s=s[:m.start(1)]+body+s[m.end(1):];break
    s=re.sub(r'(<script id="studyData"[^>]*>).*?(</script>)',lambda m:m[1]+json.dumps(data,ensure_ascii=False).replace('</','<\\/')+m[2],s,flags=re.S)
    panel=study_panel()
    panel='<details class="reading-card" id="lmfLearningPanel"><summary>Materi data Sistem Informasi & 43 latihan sidang</summary>'+panel+'</details>'
    s=s.replace('<main>','<main>'+panel,1)
    s=s.replace('</body>',SIDANG_JS+'</body>')
    path.write_text(s)
    # Same visual language; the learning entry starts with data/SI and defense content.
    learn=s.replace('<title>Belajar AES Linear · 2 · Spider Field Notes</title>','<title>Belajar Data AES dan Sidang Sistem Informasi · LMF</title>')
    learn=learn.replace('id="lmfLearningPanel"','open id="lmfLearningPanel"',1)
    learn=learn.replace('href="Belajar_AES_LMF_dan_Sidang.html"','href="Belajar_Kode_AES_Residual_LMF.html"')
    learn=learn.replace('Buka materi belajar dan sidang','Buka penjelasan kode lengkap')
    (ROOT/STUDY).write_text(learn)
    names=[(Path(BOOK).name,s.encode()),(Path(STUDY).name,learn.encode()),(Path(SOURCE).name,base.read(base.SOURCE_PIN,SOURCE)),('BUKA_DULU.txt',('Buka Belajar_AES_LMF_dan_Sidang.html untuk materi data Sistem Informasi dan '+str(len(QA))+' pertanyaan sidang. Buka Belajar_Kode_AES_Residual_LMF.html untuk 14 cell, 21 proses dan sticky note. Semua bekerja offline setelah ZIP diekstrak. Source Kode 2 disertakan tanpa output; HTML tidak menjalankan training. MD2 dipakai sebagai pola pertanyaan, bukan sumber klaim ilmiah. Aturan durasi dan administrasi sidang mengikuti kampus. Angka adalah agregat run diaudit; source dan parameter tidak diubah.').encode())]
    for zpath in ['downloads/Paket_Belajar_AES_LMF_Final.zip','downloads/Paket_Belajar_AES_Empat_Trait.zip']:
        with zipfile.ZipFile(ROOT/zpath,'w',zipfile.ZIP_DEFLATED) as z:
            for name,blob in names:z.writestr(name,blob)
    print(json.dumps({'notes':data['coverage'],'qa':len(QA),'codeSHA':data['studySource']['code_sha256']},ensure_ascii=False))
    return data

RENDER_OUTPUT="""function renderOutputs(){const r=$('outputContent');r.replaceChildren(node('h3','Hasil test · run final Kode 2'),node('p',D.resultProvenance),aesTable(['Skenario','RMSE poin','Pearson','QWK','AC2'],D.results),aesCard('Empat trait, empat evaluasi','Macro adalah mean empat metrik trait. S3: 324/560 jawaban benar keempat trait sekaligus; 1914/2240 keputusan trait benar. AC2 0,970685 bukan 97% akurasi.'),aesCard('Batas interpretasi','S3 QWK dekat S1; RMSE S1 sedikit lebih kecil. Satu seed dan holdout yang pernah diamati belum membuktikan keunggulan signifikan atau generalisasi ke sekolah/prompt baru.'),aesTable(['Berkas','Isi'],D.outputFiles));r.append(aesSourceButton('Lihat fungsi evaluasi','four_metrics'));} """
RENDER_EXCEL="""function renderExcel(){const r=$('pane-excel');r.replaceChildren(node('h3','Arsitektur dan hyperparameter final'),aesTable(['Skenario','Arsitektur','Yang dilatih'],D.scenarios),aesTable(['Kelompok','Key','Dasar','S1','S2','S3','Fungsi'],D.hyperparameters.map(h=>[h.group,h.key,h.base,h.S1,h.S2,h.S3,h.meaning])),node('h3','Lima fold dan refit'),aesTable(['Tahap','Train','Validation','Test terpisah','Epoch'],D.foldPlan),aesCard('Epoch refit aktual','S1 5 epoch; S2 10 epoch; S3 4 epoch. CV memilih dengan minimum RMSE normalisasi empat trait; subtotal tidak memilih epoch.'),node('h3','Ringkasan test'),aesTable(['Skenario','RMSE poin','Pearson','QWK','AC2'],D.results));} """

def study_panel():
    cards=[('Data → informasi → keputusan','Jawaban, soal, kunci dan label diperiksa, dikelompokkan, ditokenisasi lalu dipelajari model. Empat skor dan diagnostik error menjadi informasi untuk peninjauan guru. Penggunaan keputusan akhir memerlukan tata kelola; hasil model tidak otomatis membuktikan mutu keputusan pengguna.'),('Pahami satu contoh','Contoh ilustratif, bukan data siswa: label guru [3,2,1,2] berarti target normalisasi [0,75;1;0,5;1]. Model menghasilkan empat angka; mean error kuadrat dipakai untuk backward. Pada inferensi, label guru tidak diperlukan.'),('Arsitektur tanpa lompat','Soal→kunci→jawaban → tokenizer per jalur → empat layer terakhir → ScalarMix per trait → mean CLS dan konteks prompt antarwindow. S1 fitur768; S2 fitur1024; S3 fitur768 dan BGEproyeksi256 → residual LMF1024 → empat hidden256/GELU → intertrait residual → empat Linear1.'),('Skema input dan label','Fitur bukan identitas siswa atau skor guru. Isi 0–4; Organisasi, Kebahasaan dan Mekanik 0–2. Nol sah, sedangkan missing/nonfinite atau kategori di luar domain harus diperiksa. Checksum memeriksa identitas versi, bukan kebenaran penilaian.'),('Parameter dan hyperparameter','Bobot MLP, attention, ScalarMix dan alpha belajar melalui gradien; RoBERTa di-fine-tune, BGE frozen. Seed42, LRencoder5e−6/modul1e−4, hidden256, dropout0,30, rank4, warmup0,10, AdamWwd0,03 dan patience5 ditetapkan sebelum fit.'),('Latih → validasi → refit → uji','Development2130, test560. CV1–3 train1700/valid430; CV4–5 train1710/valid420. OOF adalah gabungan prediksi validasi, bukan train final. Refit memakai semua development dengan jumlah epoch terkunci; test tidak memilih epoch.'),('Metrik dan distribusi','RMSE mengukur error kontinu dalam poin rubrik; Pearson mengukur hubungan linear. QWK/AC2 memakai salinan kategori terdekat, bukan prediksi kontinu yang diubah untuk menekan RMSE. Macro mean4trait berbeda dari metrik atas jumlah skor.'),('Provenance hasil','Agregat menggunakan run Kode2 yang telah diaudit dari Ringkasan serta Excel04/05; identitas kode tercantum pada panel konfigurasi. Tidak ada nilai individu atau teks siswa di HTML ini.'),('Keterbatasan ilmiah','Satu seed, label acuan tanpa uji antar-guru, dua nol tanpa dukungan development, dan test historis yang pernah diamati membatasi klaim. UI yang lulus uji bukan bukti checkpoint privat, parity atau deployment telah berhasil.'),('Menghubungkan teori ke temuan','Relasi trait menjelaskan alasan attention; LMF menjelaskan operasi faktor; keduanya tidak membuktikan penyebab peningkatan. QWK Organisasi0,260806 perlu dibaca bersama distribusi, error dan dukungan kategori; tidak mengarang diagnosis kausal.'),('Menyiapkan sidang','Gunakan pola jawaban inti → bukti → kaitan rumusan. Tandai bagian data, arsitektur, metrik dan keterbatasan pada naskah terakhir milikmu. Struktur presentasi latihan: masalah1menit, data/metode3menit, hasil4menit, simpulan/batas2menit; durasi resmi mengikuti kampus.'),('Sesudah sidang','Catat pertanyaan dan revisi per bagian, tulis perubahan dan bukti pendukungnya, lalu tinjau dengan pembimbing. Jangan menjawab kritik dengan klaim eksperimen atau referensi yang belum diperiksa.')]
    h='<section id="lmfStudy" class="reading-card" style="margin:24px auto;max-width:1240px;padding:24px"><h2>Belajar LMF · Data dalam Sistem Informasi</h2><p>Materi final 10 Desember 2026 · <a href="Belajar_Kode_AES_Residual_LMF.html">Kode + sticky note</a> · <a href="#lmfSidang">Latihan sidang</a></p>'
    for title,body in cards:h+='<details class="reading-card"><summary>'+html.escape(title)+'</summary><p>'+html.escape(body)+'</p></details>'
    h+='<h2 id="lmfSidang">Latihan sidang berdasarkan penelitianmu</h2><p>Diadaptasi dari pola pertanyaan MD2 yang diunggah pengguna. Jawaban disusun dari kode dan audit penelitian; atribusi postingan Instagram pada MD belum diverifikasi. Tidak semua pertanyaan mengharuskan jawaban hafalan yang sama.</p><label for="qaSearch">Cari pertanyaan atau topik</label><input id="qaSearch" type="search" placeholder="Contoh: label, SI, QWK, alpha" style="width:100%;padding:12px"><p id="qaCount" aria-live="polite"></p><button class="btn" id="qaRandom">Latihan satu pertanyaan</button><div id="qaList">'
    for i,(cat,q,a,evidence) in enumerate(QA,1):
        h+='<details class="reading-card qa-item"><summary>'+str(i)+'. '+html.escape(q)+' · '+cat+'</summary><p>'+html.escape(a)+'</p><p><b>Bukti yang dibuka:</b> '+html.escape(evidence)+'</p></details>'
    return h+'</div></section>'
SIDANG_JS="""<script>(()=>{const input=document.getElementById('qaSearch'),rows=[...document.querySelectorAll('.qa-item')],count=document.getElementById('qaCount');function filter(){let n=0;rows.forEach(r=>{r.hidden=!r.textContent.toLowerCase().includes(input.value.toLowerCase());if(!r.hidden)n++});count.textContent=n+' pertanyaan tersedia';}input.addEventListener('input',filter);document.getElementById('qaRandom').addEventListener('click',()=>{const active=rows.filter(r=>!r.hidden);if(!active.length)return;rows.forEach(r=>r.open=false);const r=active[Math.floor(Math.random()*active.length)];r.open=true;r.scrollIntoView({block:'center'});r.querySelector('summary').focus();});filter();})();</script>"""
if __name__=='__main__':build()
