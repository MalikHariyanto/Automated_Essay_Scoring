"""Migrate content inside the existing Ruang Belajar; retain its interface/state schema."""
from pathlib import Path
import json,re,sys,subprocess
from lmf_sidang_questions import QA
R=Path(__file__).resolve().parents[1];T=R/'templates/aes_study';S=R/'belajar/sidang-7-hari'
def original(p):return subprocess.check_output(['git','show','86450878517f3a3bb418915094bfa60b19133830:'+str(p.relative_to(R))],cwd=R).decode()
URL='https://github.com/MalikHariyanto/Automated_Essay_Scoring/blob/7287f040fe2fcad48f3d1e5b0e9b757a6822c89d/skripsi_final/notebook/AES_Kode_2_Residual_LMF_Empat_Head_Linear.ipynb'
# Each triple maps the existing concept's definition to the final implementation.
context=[
['Fokus SI adalah kualitas informasi penilaian yang dihasilkan dari data jawaban dan skor acuan; subjektivitas guru belum diukur langsung.', 'Pendekatan kuantitatif membandingkan S1, S2 dan S3 pada split yang sama. CRISP-DM menata pemahaman masalah, data, persiapan, modeling, evaluasi dan penyajian.', 'Kontribusi lokal adalah evaluasi empat trait dengan error, hubungan dan agreement yang dapat ditelusuri. Keberhasilan UI tidak menggantikan validitas prediksi.'],
['X adalah tiga teks: soal→kunci→jawaban siswa. ID dan sekolah dipakai untuk pengelolaan, bukan fitur encoder.', 'Y terdiri atas Isi0–4 dan Organisasi/Kebahasaan/Mekanik0–2. Semua2690 jawaban termasuk dua nol sah dipertahankan; nol bukan missing.', '269 siswa menyumbang2690 jawaban.264kelompok terhubung dari siswa+duplikat menjaga jawaban terkait di partisi yang sama. Development2130, test560.'],
['Satu baris adalah jawaban terhadap soal; ID siswa saja tidak cukup menjadi kunci jawaban. Skema database adalah ilustrasi untuk integritas, bukan DBMS yang diimplementasikan.', 'Relasi jawaban–siswa–soal membantu penelusuran asal label dan teks. Kelompok split dapat menyambungkan siswa melalui duplikat; kelompok bukan fitur.', 'Cek rentang/integer/finite label dan versi berkas. Constraint dan checksum tidak membuktikan semua skor guru benar atau reliabilitas antar-guru.'],
['Bobot Linear, attention, ScalarMix/gamma dan alpha LMF merupakan parameter trainable. Backbone BGE frozen, RoBERTa S1/S3 fine-tuned.', 'Seed42, rank4, hidden256, dropout0,30, LRencoder5e−6/modul1e−4 dan aturan epoch adalah hyperparameter sebelum fit; ini bukan tensor bobot.', 'Generalisasi dinilai pada data yang tidak dipakai melatih contoh terkait. Test historis pernah diamati, satu seed, dan belum ada validasi sekolah/prompt baru.'],
['Target/prediksi berbentuk[N,4]. FiturS1[N,4,768], S2[N,4,1024], S3[N,4,1024]; dimensi4 adalah trait, bukan empat siswa.', 'Setiap trait mempunyai MLP: fitur→Linear256→GELU→dropout0,30→Linear1. Bobot empat MLP berbeda; pola hidden/output sama, lebar input mengikuti fitur.', 'GELU dipakai pada hidden; output regresi linear tanpa sigmoid. Loss memakai skor normalisasi, lalu inferensi dikembalikan ke skala rubrik.'],
['S1tokenizer RoBERTa saja; S2BGE saja; S3kedua jalur masing-masing. Window512/1024 termasuk specialtoken, overlap128; tiga teks dibaca sebagai satu urutan.', 'attention_mask membuang padding dari komputasi yang relevan; mask soal untuk query dan mask jawaban untuk key/value berbeda dari label guru.', 'RoBERTa menghasilkan768 fitur/token; BGE1024. BGEbackbone frozen, tetapi ScalarMix dan attention di atas hidden states BGE tetap dilatih; teks rubrik tidak dienkode.'],
['ScalarMix per trait mempelajari empat bobot layer terakhir dan gamma:20parameter per encoder,40pada S3. Promptattention query/key64 aktif pada semua trait termasuk Organisasi.', 'S3: concat(R768,Bprojection256)+alpha×LMF(rank4). Interaksi1024 dinormalisasiL2×32. Alphaawal0 trainable tanpa batas sigmoid; concat adalah operasi internal model final.', 'Mean CLS dan konteks antarwindow → empat hidden256/GELU → residual prompt dan intertrait attention tiga trait lain → empat Linear1. Tidak ada head/loss subtotal.'],
['Loss adalah mean squared error empat target normalisasi0–1: Isi/4, trait lain/2. Skor guru dipakai sesudah forward; tidak masuk input encoder.', 'AdamW: RoBERTa5e−6, modul1e−4, weightdecay0,03 (alpha0), batch8/micro1, warmup0,10, clip1; max25/patience5.', 'Online diupdate optimizer; EMA max0,99/offset10 pada update berhasil untuk validasi/inferensi. Bestepoch minimum RMSE normalisasi pooled4trait. Refit ceil median: aktualS1=5,S2=10,S3=4.'],
['RMSE poin rubrik dan NRMSE=RMSE/rentang adalah ukuran error kontinu. RentangIsi4 dan lainnya2. RMSE gabungan normalisasi untuk pemilihan epoch berbeda dari mean empat RMSE.', 'Pearson memakai prediksi kontinu tanpa clip dan mengukur hubungan linear, bukan persentase benar. Korelasi tinggi dapat tetap disertai bias skala.', 'QWK/AC2 memakai kategori terdekat setelahclip salinan, tieskebawah. Macro adalah mean empat koefisien pertrait. AC2 model–guru tidak membuktikan reliabilitas antar-guru.'],
['OOF2130 adalah prediksi validasi gabungan dari lima model yang tidak melatih contoh terkait. TRAINfinal insample tidak setara dengan OOF/test560.', 'TestS3: macroRMSE0,319913/Pearson0,524900/QWK0,441157/AC2 0,970685. S1QWK0,440312,S2QWK0,352356. Satu seed tidak membuktikan keunggulan signifikan.', 'S3semua4traitbenar324/560=57,86%; keputusantraitbenar1914/2240=85,45%. QWKOrg0,260806,Isi0,519753,Bahasa0,334008,Mekanik0,650061; dukungan kelas perlu diperiksa.'],
['Mulai jawaban dari klaim yang memang dapat dibuktikan: unit analisis, split, arsitektur atau temuan numerik. Hindari klaim otomatisasi menghilangkan subjektivitas.', 'Berikan alasan sesuai objek: data skor numerik memerlukan evaluasi kuantitatif; representasi teks dan LMF adalah pilihan model yang harus diuji.', 'Buka tabel metrik/manifest/fungsi yang relevan, lalu nyatakan batas. Bila bukti belum ada, sampaikan belum dievaluasi; jangan mengarang jawaban.'],
['Cerita presentasi: kebutuhan informasi penilaian→data/label→split→S1/S2/S3→metrik→temuan/batas. Streamlit hanya penyajian pendukung.', 'Utamakan560test dan hasil empattrait. Perlihatkan confusion dan baseline agar accuracy85,45% tidak dibaca terlepas dari ketimpangan kategori.', 'Siapkan rumus, checksum, riwayatCV/refit, kamusdata dan sumber referensi. Naskah terbaru direvisi pengguna sendiri; jangan merujuk nomorhalaman versiAI lama.'],
['Teori dipilih menurut fungsi: NLP/encoder untuk fitur; LMF untuk interaksi; evaluasi untuk error/agreement. Adaptasi dua encoder teks bukan bukti resep multimodal asli disalin utuh.', 'ProTACT dan TRATES relevan pada multi-trait tetapi loss/protokol/rubrik mereka tidak otomatis dipakai. Tidak menyajikan varian S3Concat sebagai eksperimen tambahan.', 'Paperutama ditargetkan2022–2026/SINTA1–2 atau ScopusQ1–Q3; teori≤20tahun, minimal5buku termasukSugiyono. Kuartil belum semua terverifikasi; modelcard/prosiding/preprint diberi jenis sebenarnya.'],
['Audit dimulai dari identitasversi, pasanganfitur–label dan kategori nol yang sah. Teks/identitas siswa tetap privat.', 'Cocokkan tokenizer/revision/forward, sourceSHA dan checkpoint. Sourcefinalfa7f6245… adalah Kode2, bukan E48lama.', 'Tautkan simpulan ke metrikpertrait, unit dan batas. Integrasi modelprivat/parity/deployment aplikasi belum terbukti dari QA UI; hindari klaimoperasional.']]
def spaced(s):
    # Common mixed letter/number compounds are made readable without altering identifiers.
    return re.sub(r'(?<=[a-zA-Z])(?=\d)', ' ', re.sub(r'(?<=\d)(?=[a-zA-Z])',' ',s))
lessons=json.loads(original(T/'visual-lessons.json'))
groups=[[0,1,2],[4,5,6,7,8,9],[4,8,9],[5,39],[5,21,25],[16,23],[17,18,19,20,21,22,24],[14,15,25,26],[29,30,31,32,34],[27,28,32,33,35,36],[12,13,35,37,38,41],[1,2,27,28,42],[12,13,37],[38,39,40,42]]
md=['# Materi inti — Ruang Belajar AES · LMF final','Materi ini memperbarui isi ruang belajar yang sama. Data dan hasil mengacu run Kode2; sidebar, timer, catatan dan mode baca tetap.']
for i,l in enumerate(lessons):
    l.pop('research_chain',None)
    for j,c in enumerate(l['concepts']):
        c['research']=[spaced(context[i][j])]
    if i==6:
        l['concepts'][1]['meaning']='Penggabungan fitur melalui concat internal ditambah residual low-rank LMF.'
        l['concepts'][2]['meaning']='Empat MLP beroutput linear, masing-masing untuk satu trait.'
    l['steps']=[{'title':t,'explanation':spaced(x)} for t,x in zip(['Kenali objek','Ikuti mekanisme','Baca hasil dan batas','Tunjukkan bukti'],context[i]+['Buka fungsi, tabel atau manifest sesuai topik. Jelaskan dengan kata sendiri dan nyatakan bagian yang belum diverifikasi.'])]
    l['example']=spaced(context[i][1]);l['trap']='Jangan menyamakan fitur dengan label, error dengan persentase salah, atau QA antarmuka dengan validasi model. '+spaced(context[i][2])
    if i in [1,4,6,7,8,9]:
        opts={1:['Nol sah dibaca sebagai label','Semua nol dibuang','Nol diubah menjadi satu'],4:['Empat skor linear','Lima skor dengan subtotal','Empat sigmoid'],6:['Concat internal + alpha × LMF','Encoder ketiga','Voting skor guru'],7:['MSE empat target normalisasi','Loss subtotal memilih epoch','Test memilih epoch'],8:['Isi 4 dan lainnya 2','Isi 3 dan lainnya 1','Semua dibagi 100'],9:['0,441157 adalah macro QWK','0,970685 adalah accuracy97%','85,45% berarti semua trait benar']}
        l['quiz']={'question':'Pernyataan mana yang sesuai kode/hasil final?', 'options':opts[i],'answer':0,'explanation':spaced(context[i][1 if i!=8 else 0])}
    l['sources']=[{'label':'Kode 2 LMF final','url':URL},{'label':'Serah terima dan hasil audit','url':'https://github.com/MalikHariyanto/Automated_Essay_Scoring/blob/codex/aes-learning/SERAH_TERIMA_AI.md'}]
    l['defense']=[{'question':QA[k][1],'answer':QA[k][2],'evidence':QA[k][3]} for k in groups[i]]
    md+=['\n## Bab '+str(i+1)+' — '+l['title'],l['definition']]
    for c in l['concepts']:md+=['\n### '+c['term'],c['meaning'],'Dalam penelitianmu: '+c['research'][0]]
    md+=['\n### Hubungkan ke sidang']
    for q in l['defense']:md+=['**'+q['question']+'**',q['answer'],'Bukti: '+q['evidence']]
(T/'visual-lessons.json').write_text(json.dumps(lessons,ensure_ascii=False,indent=2)+'\n')
(S/'02-Materi-Inti.md').write_text('\n\n'.join(md)+'\n')
# Preserve sound foundational/database questions; replace obsolete recipe-specific answers.
old=original(S/'03-Bank-Pertanyaan.md');keep={6,10,11,13,14,16,17,19,20,21,22,23,24,26,27,29,31,33,34,35,37,41,43,44,45,46,47,48,50,51,52,53,54,55,56}
qs=[]
for m in re.finditer(r'^(\d+)\. \*\*(.*?)\*\*\s*(.*)$',old,re.M):
    if int(m[1]) in keep:qs.append(('Fondasi dan integritas',m[2],m[3],''))
qs+=QA
lines=['# Pertanyaan sidang — LMF dan data Sistem Informasi','Gabungan pertanyaan fundamental ruang belajar dan adaptasi pola MD2 pengguna. Jawaban adalah penjelasan proyek, bukan kutipan Instagram. Gunakan naskah terbaru dan durasi resmi kampus.'];group=None
for i,(g,q,a,e) in enumerate(qs,1):
    if g!=group:lines+=['\n## '+g];group=g
    lines+=[str(i)+'. **'+q+'** '+a+(' Bukti: '+e if e else '')]
(S/'03-Bank-Pertanyaan.md').write_text('\n\n'.join(lines)+'\n')
code='# Peta kode LMF final\n\nSource terpin: '+URL+'\n\n| Fungsi | Peran |\n|---|---|\n'
for name,role in [('read_joint_data','Validasi2690label dan kelompok siswa+duplikat.'),('pair_content_windows','Urutan3teks dan window/tokenizer perjalur.'),('LayerTokenPooling','ScalarMix4layer dan promptattention pertrait.'),('ResidualLowRankFusion','Concat internal ditambah alpha×LMFrank4.'),('CommonAttentionModel','4MLPhidden256/GELU/outputlinear dan intertraitattention.'),('joint_loss','MeanMSE empat target normalisasi.'),('train_joint','Backward, AdamW, EMA, validation dan earlystop.'),('cached_training','Reuse fit yang sudah complete; fit terputus diulang.'),('run_cross_validation','LimaCV, prediksiOOF dan epochrefit terkunci.'),('four_metrics','RMSE/Pearsonkontinu,QWK/AC2kategori pertrait.'),('export_report','EksporExcel04/05 dan kontrakhasil.'),('predict_answer','Empat skor baru dari3teks tanpa labelguru.')]:code+='| `'+name+'` | '+spaced(role)+' |\n'
(S/'04-Peta-Kode-E50.md').write_text(code)
sources='''# Sumber dan batas materi LMF

Diperbarui10Desember2026. Source Kode2 pada commit7287f040fe2fcad48f3d1e5b0e9b757a6822c89d, runtimeSHAfa7f6245b26e59627a7bd6f0bbf1add77fd4c47fd231709d256f0e4968a88b98. Data2690/269siswa,2130development/560test,seed42. Ringkasan angka berasal dari audit run yang sama pada repo penelitian; bukan run browser.

MD2-Prosesi-Sidang-Skripsi-Pertanyaan-Darmalaksana.md yang diunggah pengguna dipakai sebagai pola pertanyaan, bukan bukti ilmiah AES. Atribusi seluruh postingan Instagram di MD belum diverifikasi. Tidak ada aturan10menit/jadwal13Desember yang ditetapkan sebagai aturan kampus dari materi ini.

Referensi utama harus relevan multi-trait/dataSI dan memenuhi tahun/indeks dengan bukti yang dapat diperiksa. Status audit kuartil belum seluruhnya terverifikasi. Minimal5buku teori≤20tahun termasukSugiyono mengikuti arahan pengguna; jangan mengubah tahun asli sumber untuk memenuhi syarat.

Arsitektur/hasil tidak mengklaim LMF unggul signifikan. Tidak ada analisis varian S3Concat. Concat internal adalah bagian rumus residual LMF. Streamlit media pendukung; modelprivat/parity/deployment belum terverifikasi. Catatan tersimpan di perangkat pengguna; HTML tidak melatih model atau mengakses data siswa.
'''
(S/'05-Sumber-dan-Batas.md').write_text(sources)
schedule=original(S/'01-Jadwal-dan-Cara-Belajar.md')
schedule=re.sub(r'Penting: PDF naskah repo.*?\n','Versi belajar: Kode2 LMF final,2690jawaban/269siswa. Gunakan DOCX terbaru hasil revisi mandiri pengguna; jadwal di sini adalah contoh latihan.\n',schedule)
for a,b in [('E48','LMF final'),('n2148','n2130'),('n540','n560'),('skor 1–2','skor 0–2'),('Isi1–4','Isi0–4'),('Head trait dan subtotal','Empat head linear'),('Bobot kelas dan loss LMF final','Mean MSE empat trait'),('3 konfigurasiLMF final','tiga skenario LMF final')]:schedule=schedule.replace(a,b)
(S/'01-Jadwal-dan-Cara-Belajar.md').write_text(schedule)
print('Updated14lessons/42contexts and',len(qs),'integrated questions')

app=original(T/'app.js').replace("'Tanya jawab','64'","'Tanya jawab',String(DATA.questions.length)").replace('<strong>64</strong>','<strong>${DATA.questions.length}</strong>').replace("'Semua · 64'","'Semua · '+DATA.questions.length")
app=re.sub(r'Naskah repo masih memuat data lama.*?sudah diaudit\.', 'Acuan materi adalah Kode2 Residual LMF:2690 jawaban termasuk skor nol,2130 development dan560 test. Gunakan naskah terbaru hasil revisi mandiri pengguna. Angka hasil mengikuti audit run final; satu seed belum membuktikan keunggulan signifikan.',app)
app=app.replace('head tiap trait · head subtotal tambahan','4 MLP256/GELU · output linear').replace('Keluaran subtotal bersifat tambahan.','Empat trait merupakan keluaran utama; total hanya penjumlahan informasi.').replace('Fusion1024 + jalur perhatian','Residual LMF1024 + perhatian')
app=app.replace('PETA KODE E48','PETA KODE LMF').replace('pada E48.','pada Kode2 LMF.').replace('Buku kode E48','Buku kode LMF').replace('kode E48 ↗','kode LMF ↗').replace('codex/study-visual-lessons/downloads/Belajar_Kode_E48_MultiTrait.html','f7cbeb5b01f6d224ecee5ff9a570aaf237098747/docs/Belajar_Kode_AES_Residual_LMF.html').replace("'e48_seal','final_joint_test'","'cached_training','run_cross_validation'")
(T/'app.js').write_text(app)
js=original(T/'lessons.js').replace('Dalam penelitianmu · E48','Dalam penelitianmu · LMF final').replace('Acuan model E48','Acuan model LMF final').replace('asal hyperparameter E48','konfigurasi LMF final')
js=js.replace('empat skor dan subtotal tambahan','empat skor linear').replace('Head subtotal tambahan membaca fitur gabungan.','Empat MLP256/GELU/outputlinear membaca fitur dan hubungan antardimensi.').replace('↓ Concat 768 + 256 = 1.024 ↓','↓ concat(R768,B256) + alpha × LMF rank4 ↓')
js=js.replace('<option value="3">Isi · skor 1–4 · rentang 3</option><option value="1">Trait biner · skor 1–2 · rentang 1</option>','<option value="4">Isi · skor 0–4 · rentang 4</option><option value="2">Trait lain · skor 0–2 · rentang 2</option>').replace('id="span-value">3','id="span-value">4').replace('id="relative-value">0,20','id="relative-value">0,15')
# Q&A is mixed into each relevant lesson using existing theory accordion styling.
js=js.replace('<div class="chapter-controls">','<section class="lesson-surface"><h2>Hubungkan materi ini ke pertanyaan penguji</h2>${(l.defense||[]).map(q=>`<details class="theory-unit"><summary>${esc(q.question)}</summary><div class="article"><p>${esc(q.answer)}</p><p><strong>Bukti yang dibuka:</strong> ${esc(q.evidence)}</p></div></details>`).join(\'\')}</section><div class="chapter-controls">')
(T/'lessons.js').write_text(js)
builder=(R/'scripts/build_aes_study_site.py').read_text().replace('len(questions)==64','len(questions)>=43').replace("'bytes;14chapters/7days/64questions'","'bytes;14chapters/7days;',len(questions),'questions'")
(R/'scripts/build_aes_study_site.py').write_text(builder)
lit=json.loads(original(T/'literature.json'))
for p in lit['papers']:
    for key in ['use','limit','finding']:
        if isinstance(p.get(key),str):
            p[key]=p[key].replace('E48','Kode2 LMF').replace('empat classifier expected-score Kode2 LMF','empat MLP output linear Kode2 LMF').replace('implementasi Kode2 LMF memakai embedding rubrik dan attention dengan mekanisme yang berbeda','kode final tidak mengenkode deskriptor rubrik; rubrik hanya acuan kategori').replace('1–4/1–2','0–4/0–2')
lit['selected_recipe']={'candidate':'Kode2 Residual LMF','refit_epochs':4,'criterion':'Minimum RMSE normalisasi validasi empat trait; ceil median bestepoch5CV'}
lit['hyperparameters']=[{'key':k,'value':v,'group':g,'meaning':m,'paper':'HPO','origin':'Konfigurasi aktual Kode2, bukan klaim optimum universal dari paper.','usage':'Sesuai forward/optimizer kode final'} for k,v,g,m in [('seed',42,'Reproduksi','Split dan inisialisasi'),('folds',5,'Evaluasi','CV development saja'),('encoder_lr',5e-6,'Training','RoBERTa saja'),('head_lr',1e-4,'Training','Modul trainable selain backboneRoBERTa'),('trait_hidden',256,'Arsitektur','Empat MLP masing-masing'),('dropout',0.3,'Training','Dropout MLP'),('lmf_rank',4,'Arsitektur','Faktor residualS3'),('lmf_alpha_initial',0,'Arsitektur','Alpha trainable tanpa batas sigmoid'),('weight_decay',0.03,'Training','Alpha memakai0'),('warmup_ratio',0.1,'Training','Proporsi warmup'),('effective_batch',8,'Training','Microbatch1'),('max_epochs',25,'Training','Patience5'),('ema_maximum_decay',0.99,'Training','Offset10/updateberhasil')]]
lit['metrics']=[x for x in lit['metrics'] if x['paper']!='E48']
lit['metrics'] += [{'paper':'LMF','variant':s,'dataset':'Bahasa Indonesia · empat sekolah','protocol':'560jawaban test; seed42; kelompok siswa+duplikat','trait':'Macro empat trait','scale':'Isi0–4/lain0–2; RMSEmeanpoin','RMSE':r,'Pearson':p,'QWK':q,'AC2':a,'evidence':'Audit Ringkasan_Penelitian.xlsx Kode2 dan Excel04/05','status':'project'} for s,r,p,q,a in [('S1',.3191976,.5332833,.44031247,.97076261),('S2',.3241048,.4997452,.3523557,.9690964),('S3',.3199125384,.5249002814,.4411568799,.9706854349)]]
(T/'literature.json').write_text(json.dumps(lit,ensure_ascii=False,indent=2)+'\n')
lj=original(T/'literature.js').replace("r.paper==='E48'","r.paper==='LMF'").replace("r.paper!=='E48'","r.paper!=='LMF'")
lj=re.sub(r'Resep E48_00_control dipilih.*?Konstanta literal ditandai terpisah\.', 'Kode2 final memakai empatheadlinear dan residualLMFrank4. Tidak ada HPO baru; refitS1=5,S2=10,S3=4epoch. Angka di bawah berasal dari konfigurasi final; paper mendasari mekanisme, bukan membuktikan angka hyperparameter optimum.',lj)
lj=lj.replace('Run E48 mencatat nilainya','Run Kode2 mencatat nilainya').replace('parameter E48','hyperparameter LMF').replace('Acuan implementasi tetap E48','Acuan implementasi LMF final').replace('implementasi dengan E48','implementasi dengan LMF final')
(T/'literature.js').write_text(lj)
from align_room_with_aes_thesis import align
align()
