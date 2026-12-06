"""Build native ST4 S3-only CORAL notebook; historical notebooks remain untouched."""
import ast,hashlib,json,re
from pathlib import Path
from build_st1_single_rubric_notebook import SETUP
ROOT=Path(__file__).resolve().parents[1]
NAME='AES_ST4_S3_CORAL_Ordinal_GPU.ipynb'
INTRO='''# ST4 · S3 saja · CORAL ordinal · Error utama0–1

**Satu resep S3, lima CV baru → satu refit → satu TEST.** Tidak menjalankan S1/S2 atau sweep. Fondasi representasi mengikuti S3 ST2: RoBERTa fine-tuned768, ScalarMix4+gamma, BiGRU64/arah, co-attention, dukungan rubrik, BGE-M3 frozen1024→proyeksi256, concat1024→MLP256. **Perubahan metode hanya scoring head dan loss menjadi ordinal CORAL.** Tidak menambahkan MSE, EMA, gate, class weighting, atau perubahan scheduler ST3.

**Target tetap SATU subtotal guru per jawaban,0–10**, jumlah empat aspek. CORAL mempelajari10probabilitas internal P(skor>0),...,P(skor>9); bukan sepuluh target penelitian baru. Prediksi kontinu=sum probabilitas tersebut, lalu pembulatan kategori memakai kontrak lama. Hipotesisnya: supervisi batas skor membantu membedakan9vs10 serta menjaga skor rendah. Peningkatan hasil belum terbukti.

| Ukuran | Pelaporan utama |
|---|---|
| RMSE | Normalized0–1: RMSE raw dibagi rentang penuh10 |
| MAE | Normalized0–1: MAE raw dibagi10 |
| Pearson/QWK/GwetAC2 | Koefisien asli; tidak dibagi10, tidak dipetakan atau dipotong. Nilai negatif sah |
| Prediksi dan skor guru | Tetap0–10 agar sesuai rubrik; versi normalized/10 ikut disimpan |
| Loss CORAL BCE | Loss optimisasi, bukan metrik RMSE dan tidak dibatasi0–1 |

Contoh: error raw1poin menjadi error normalized0,1. QWK0,5 tetap0,5, bukan0,05. Kesamaan rentang angka tidak membuat arti metrik sama. Kolom raw0–10 disimpan pada sheet diagnostik terpisah; **tabel dan log utama memakai RMSE/MAE0–1**.

**Data otomatis GitHub:** dataset/rubrik terpin commit8f1fd236 dan checksum,2690sumber→2688aktif/269siswa;2148development/540TEST, split siswa+duplikat sama ST2/E48. Dua nol pending tetap dipisahkan tanpa prediksi/relabel. Rubrik penuh0–10; data aktif4–10, kemampuan0–3 belum diuji. Pertanyaan sama, bukan cross-prompt; TEST historis sudah pernah dibaca sehingga hasil berikutnya eksploratif.

**Protokol dan hyperparameter ST2 tetap:** max25epoch/patience5, minimum validationRMSE0–1, seed42+offsetfold, encoderLR5e−6/lain1e−4, AdamW/wd0,01/warmup10%/clip1, dropout0,1, batch efektif8/micro1. Refit=ceilmedian bestepochCV baru; scheduler refit mengikuti durasi tersebut seperti ST2. Tidak memakai horizon tetap25 dari ST3. TEST tidak memilih epoch, threshold, decoder atau hyperparameter.

**Head ordinal:** shared rank256→1 ditambah10bias; total hanya+9parameter dibanding regresi lama. Bobot fitur dan urutan RNG awal tetap; output/loss memang berbeda. Bias awal1..0,1 seperti kode penulis. Jarak positif melalui softplus menjaga urutan bias selama training. Reparameterisasi ini dan expected-score decoder adalah adaptasi lokal yang dijelaskan, bukan klaim replikasi paper penuh.

**Run all di runtime baru/terpisah.** Dataset/rubrik otomatis; tidak ada upload input wajib, Drive, atau prompt/cell inisiasi CPU/GPU. Pilih GPU di menu Colab; kode mendeteksi perangkat otomatis. Encoder/tokenizerHF dikunci revisi; fast BGE tokenizerJSON menghindari converterProtobuf/SentencePiece. BGE frozen di-encode sekali/cache untuk semua fold, bukan dilatih sebagai S2.

**Output privat lengkap:** Excel metrik0–1/CVmeanSD/OOF/TEST/TRAIN, prediksi dan probabilitas ordinal, analisis per skor termasuk9/10, historyCV/refit/LR, threshold tiap checkpoint, sumber/split/kontrak, BGE actual dan bobot refit. Kesalahan kategori diboldmerah, jumlah tepat dan toleransi dipisahkan. ZIP besar dipartisi merata≤30MB; **simpan dan unggah SEMUA bagian bernomor**. Jangan unggah hasil privat ke GitHub publik. Baseline S1/S2 yang ada di repo hanya agregat historis.

Completedfold/refit/TEST direuse jika hash cocok; fit terputus diulang, tanpa checkpoint tiapepoch. Cell unduh aman diulang tanpa training. Optional prediksi jawaban baru di bagian terakhir boleh kosong.
'''
NOTES={
'01':'Konfigurasi S3 dan identitas data/versi. Tidak ada pencarian hyperparameter baru.',
'02':'Dataset/rubrik otomatis dari GitHub dengan verifikasiSHA256 dan penulisan atomik.',
'03':'Token/window/mask, ScalarMix, BiGRU/co-attention dan rumus koefisien warisan ST2.',
'04':'Skor_Total diperiksa sebagai jumlah empat skor guru dan hanya menjadi target; bukan fitur input.',
'05':'Partisi siswa/duplikat sama; fold akan dilatih baru karena head/loss berubah.',
'06':'Preflight tokenizer/mask/cakupan sebelum encoding dan training berat.',
'07':'BGE frozen untuk tiga teks/rubrik satu kali/cache; tidak ada training S2.',
'08':'S3 ST2 dengan final head ordinal. Shared rank+bias berurutan menghasilkan10logit untuk satu skor.',
'09':'RMSE/MAE normalized0–1, koefisien asli, probabilitas dan decoder yang ditetapkan sebelum TEST.',
'10':'CORAL BCE adalah sum loss10threshold dan mean jawaban. RMSE online dihitung dari expected score, bukan sqrt(BCE).',
'11':'Satu siklus S3:5CV baru→kunci median epoch→1refit→1TEST. Cache lama ST2/ST3 tidak direuse sebagai CV baru.',
'12':'Gate memeriksa ID/label/split, urutan probabilitas, expectedscore, normalisasi, metrik/count, pemilihan epoch dan hashbobot.',
'13':'CVmean±SD dari metrik tiapfold, bukan pooledOOF atau jumlah tepat. Nilai undefined tidak diganti0.',
'14':'Output utama error0–1. Raw diagnostic, baseline historis, probabilitas, skor9/10, history dan metadata tetap terpisah.',
'15':'Prediksi baru tanpa skor guru memakai bobot refit final. Tidak menjalankan CV/refit/TEST lagi.',
'16':'Partisi ZIP≤30MB berimbang dan dilengkapi manifestSHA serta script penggabung. Semua bagian diperlukan.'}

def build():
    path=ROOT/'scripts/single_rubric_st4.py';src=re.sub(r"CODE_SHA256 = '[a-f0-9]{64}'","CODE_SHA256 = '__CODE_SHA256__'",path.read_text());cells=[]
    def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(True)})
    def code(s):
        ast.parse(s);cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.rstrip().splitlines(True)})
    md(INTRO);md('## Setup text-only\n\nPertahankan Torch/CUDA bawaan runtime. Tidak memasang atau mengubah Protobuf/SentencePiece.');code(SETUP.replace('/tmp/st1_core_constraints.txt','/tmp/st4_core_constraints.txt'))
    for chunk in re.split(r'^# %% ',src,flags=re.M)[1:]:
        title,body=chunk.split('\n',1);number=title[:2];md('## '+title+'\n\n'+NOTES[number]);lines=body.splitlines(True);buffer=[]
        for node in ast.parse(body).body:
            start=min([node.lineno]+[d.lineno for d in getattr(node,'decorator_list',[])])-1;segment=''.join(lines[start:node.end_lineno])
            if isinstance(node,(ast.FunctionDef,ast.ClassDef)):
                if buffer:code('\n'.join(buffer));buffer=[]
                md('### `'+node.name+'`\n\nDefinisi untuk tahap ini. Menjalankan cell definisi belum menjalankan training.');code(segment)
            else:buffer.append(segment)
        if buffer:code('\n'.join(buffer))
    md('## 17 · Data otomatis dan split terkunci')
    code("""ROOT=(Path('/content') if Path('/content').is_dir() else Path.cwd())/EXPERIMENT
ROOT.mkdir(parents=True,exist_ok=True)
paths=download_inputs(ROOT)
bundle=read_data(paths['dataset'])
rubric_records,rubric_text=read_rubric(paths['rubric'])
scenario_cfg={**CFG,'scenario':'S3'}
split=make_split(bundle,scenario_cfg)
if split['split_sha256']!=HISTORICAL_S3_ST2['split_sha256']:
    raise ValueError('Split berubah dari ST2; audit sebelum training.')
print('DATA:',len(bundle.rows),'aktif | development:',len(split['development']),'| TEST:',len(split['test']))
print('S3 saja; lima CV BARU. Target satu subtotal0–10; RMSE/MAE utama0–1.')
""")
    md('## 18 · Preflight dan fitur BGE frozen')
    code("""tokens={role:tokenizer(scenario_cfg,role) for role in ['roberta','bge']}
coverage_preflight=preflight(bundle,scenario_cfg,tokens)
dump(ROOT/'preflight_coverage.json',coverage_preflight)
bge,rubric_bge,bge_coverage=prepare_features(bundle,rubric_text,scenario_cfg,ROOT,tokens['bge'])
RUN_DIR=ROOT/('S3_'+identity(make_contract(bundle,bge,rubric_bge,scenario_cfg,split))[:16])
print('Fitur BGE:',tuple(bge.shape),'| Rubrik:',tuple(rubric_bge.shape),'| Run:',RUN_DIR)
""")
    md('## 19 · Jalankan S3 CORAL: lima CV→refit→TEST\n\nLog membedakan lossBCE dan RMSEnormalized0–1. Maksimal25epoch/patience5 perCV; refit dari median bestepoch. TEST hanya setelah selection terkunci.')
    code("""report=run_training(bundle,bge,rubric_bge,scenario_cfg,tokens['roberta'],split,RUN_DIR)
print_cv_summary(report)
summary=[]
for stage,key in [('POOLED_OOF','oof'),('TEST','test'),('TRAIN_REFIT_IN_SAMPLE','train_refit')]:
    values=report[key]['metrics']
    summary.append({'stage':stage,'n':values['n'],**{k:values[k] for k in MAIN_METRICS}})
display(pd.DataFrame(summary))
""")
    md('## 20 · Excel, bukti ordinal dan paket hasil\n\nCV/OOF di sini berasal dari CORAL baru. Baseline lama diberi label historis dan error dibagi10 dengan basis yang sama. Hasil runtime tetap privat.')
    code("""archive=export_results(report,bundle,split,scenario_cfg,rubric_records,bge_coverage,bge,rubric_bge,RUN_DIR)
upload_paths=split_st4_upload(archive)
print('Output siap:',len(upload_paths),'file. Simpan SEMUA bagian ZIP bernomor.')
""")
    md('## 21 · Unduh / unduh ulang\n\nCell ini tidak memanggil training atau TEST. Jika browser membatasi multiple downloads, izinkan atau unduh semua bagian dari panel Files Colab.')
    code('download_st4_result(upload_paths)')
    md('## 22 · Opsional: prediksi satu jawaban baru\n\nBoleh kosong. Evaluasi dan hasil unduhan sudah selesai. Isi soal+kunci sebagai konteks, lalu jawaban siswa; skor guru tidak diperlukan.')
    code("""NEW_QUESTION=''
NEW_REFERENCE=''
NEW_ANSWER=''
if all(x.strip() for x in [NEW_QUESTION,NEW_REFERENCE,NEW_ANSWER]):
    new_prediction=predict_new_answer(NEW_QUESTION,NEW_REFERENCE,NEW_ANSWER,scenario_cfg,RUN_DIR,tokens,rubric_text)
    display(pd.DataFrame([new_prediction]))
else:
    print('Opsional dilewati: hasil evaluasi sudah selesai. Isi tiga teks lalu ulang hanya cell ini jika ingin prediksi baru.')
""")
    md('''## Rujukan dan batas adaptasi

**Cao, W., Mirjalili, V., & Raschka, S. (2020).** *Rank Consistent Ordinal Regression for Neural Networks with Application to Age Estimation*. Pattern Recognition Letters140,325–331. [DOI10.1016/j.patrec.2020.11.008](https://doi.org/10.1016/j.patrec.2020.11.008). [Kode resmi yang ditelaah](https://github.com/Raschka-research-group/coral-pytorch/tree/9129c609d25de5bfcaf2ee10eec934049abee596): layers,losses,dataset. Formula BCE di sini setara loss penulis tanpa importance weights. Bias awal mengikuti penulis; positive-gap parameterization dan expected-score decoding merupakan adaptasi lokal. Helper asli penulis memakai count(prob>.5); notebook ini menetapkan expectedscore untuk prediksi kontinu dan tidak mengganti decoder setelah TEST.

Paper asal tentang estimasi usia, bukan bukti langsung gain AES. FullPDF belum dibaca pada telaah ini; jangan menyebut replikasi penuh atau menjamin QWK tertentu. MirrorSJR2020 mencatat venuePRL bestquartileQ1, bukan verifikasi artikelScopus langsung. Keluargaordinal pernah dicoba di multi-trait E32; ST4 bukan klaim kebaruan global. Fondasi Transformer/RoBERTa/ScalarMix/BGE/AdamW tetap sumber dan resep ST2; hyperparameter bukan optimum universal paper.

Normalisasi error menggunakan spanrubrikpenuh10 agar perbandingan konsisten. RMSE0,1 berarti error relatif rentang, bukan akurasi90%. Koefisien QWK/Pearson/AC2 tidak dipetakan ulang ke0–1 atau dipotong bila negatif. Empat metrik mengukur aspek berbeda. Hasil trainingpretrainedST4 belum tersedia saat kode terbit; pengujian teknis dengan encoderacak bukan performa penelitian.
''')
    canonical='\n\n'.join(''.join(c['source']).rstrip() for c in cells if c['cell_type']=='code');fingerprint=hashlib.sha256(canonical.encode()).hexdigest()
    for i,c in enumerate(cells):
        c['id']=f'st4-{i:03d}'
        if c['cell_type']=='code':c['source']=[x.replace('__CODE_SHA256__',fingerprint) for x in c['source']]
    path.write_text(src.replace('__CODE_SHA256__',fingerprint))
    nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python3','language':'python','name':'python3'},'language_info':{'name':'python'},'colab':{'name':NAME},
        'aes':{'experiment':'ST4_S3_CORAL_Ordinal','code_sha256':fingerprint,'scenarios':['S3'],'cv_fits':5,'refit_fits':1,'test_evaluations':1,
               'primary_error_scale':'normalized_full_rubric_0_1','coefficients':'original_signed','decoder':'expected_score','new_parameters':9}},'nbformat':4,'nbformat_minor':5}
    blob=json.dumps(nb,ensure_ascii=False,indent=1)+'\n'
    for parent in ['notebooks/single_trait_latest','eksperimen/02_tiga_input_single_trait/notebooks']:
        p=ROOT/parent/NAME;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(blob)
    print('Built',len(cells),'native cells; codeSHA',fingerprint)

if __name__=='__main__':build()
