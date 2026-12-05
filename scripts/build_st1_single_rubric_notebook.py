"""Build the standalone ST1 notebook; keep source and grouped copy byte identical."""
import ast, hashlib, json, re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SETUP='''# Setup text-only: pertahankan Torch/CUDA dan pustaka numerik bawaan Colab.
import os, sys, subprocess
from importlib import metadata
from packaging.requirements import Requirement
os.environ['USE_TF']='0'
os.environ['USE_FLAX']='0'
os.environ['USE_TORCH']='1'
core={'torch':'torch>=2.6','numpy':'numpy>=1.26,<3','pandas':'pandas>=2,<3',
      'scipy':'scipy>=1.10,<2','scikit-learn':'scikit-learn>=1.2,<2'}
for name,requirement in core.items():
    try: current=metadata.version(name)
    except metadata.PackageNotFoundError as e:
        raise RuntimeError('Pustaka dasar '+name+' belum tersedia. Gunakan runtime Colab baru.') from e
    if not Requirement(requirement).specifier.contains(current):
        raise RuntimeError(name+' '+current+' tidak didukung. Gunakan runtime Colab baru.')
requirements=['transformers==4.48.3','openpyxl>=3.1,<4']
needed=[]
for requirement in requirements:
    req=Requirement(requirement)
    try: current=metadata.version(req.name)
    except metadata.PackageNotFoundError: current=None
    if current is None or not req.specifier.contains(current):
        if req.name in sys.modules:
            raise RuntimeError(req.name+' sudah dimuat dengan versi berbeda; Restart session lalu Run all notebook ini.')
        needed.append(requirement)
if needed:
    from pathlib import Path
    constraint=Path('/tmp/st1_core_constraints.txt')
    constraint.write_text(''.join(k+'=='+metadata.version(k)+'\\n' for k in core))
    subprocess.check_call([sys.executable,'-m','pip','install','--quiet','--constraint',str(constraint),*needed])
if 'transformers' in sys.modules:
    from transformers.utils import import_utils as old_import_utils
    if getattr(old_import_utils,'_tf_available',False) or getattr(old_import_utils,'_flax_available',False):
        raise RuntimeError('Backend lama masih aktif; Restart session lalu Run all notebook ini.')
print('Setup selesai; hanya PyTorch text encoder. Protobuf/SentencePiece tidak dipasang atau dikonversi.')
'''
INTRO='''# ST1 · Tiga input, satu subtotal · Fondasi E43 + rubrik existing

Notebook cadangan terpisah dari seri multi-trait. Target yang disetujui: **Skor_Total guru per jawaban, 0–10**, yaitu jumlah empat aspek. Ini bukan nilai per siswa atau label holistik yang dinilai secara terpisah.

**Input utama:** Pertanyaan, Kunci_Jawaban, dan Jawaban. Rubrik existing menjadi informasi pendukung tetap; skor guru hanya digunakan sebagai target loss dan evaluasi.

**Satu resep S3:** RoBERTa yang di-fine-tune → ScalarMix empat layer + gamma → BiGRU 64 per arah → co-attention respons–referensi → masked mean → 768 fitur. BGE-M3 frozen menghasilkan 1024 fitur tiga teks, lalu diproyeksikan menjadi 256. Concat 1024 → MLP 256 → satu skor.

**Dukungan rubrik:** semua 14 deskriptor existing digabung menjadi satu embedding BGE. Embedding itu menjadi query attention pada token jawaban, lalu masuk melalui residual ke fitur RoBERTa. Bobot residual dimulai dari nol dan dipelajari melalui loss subtotal. Tidak ada head empat trait, sweep, atau kontrol S3 kedua.

**Hipotesis cadangan:** supervisi satu subtotal dengan dukungan rubrik dapat mempelajari penilaian agregat pada dataset empat sekolah. Manfaat tambahan rubrik belum diuji terhadap kontrol sepadan. Keberhasilan subtotal tidak membuktikan QWK Organisasi/Kebahasaan mencapai 0,50. Ini bukan treatment E59 multi-trait.

**Protokol:** lima fold development → satu refit → satu TEST. Epoch refit = ceil median epoch terbaik CV, dipilih dari minimum RMSE validasi. Split siswa dan duplikat sama seperti E48. Pertanyaan tetap sama sehingga ini bukan evaluasi cross-prompt; holdout historis bersifat eksploratif.

**Hyperparameter E43:** maksimal 25 epoch, patience 5, seed 42; LR RoBERTa 5e-6 dan komponen lain 1e-4; AdamW, weight decay 0,01, warmup 10%; MSE target 0–1; dropout MLP 0,1; batch efektif 8 dan microbatch 1. Angka ini resep proyek, bukan optimum universal dari paper.

**Data otomatis dari GitHub:** dataset terbaru pada branch data yang diverifikasi saat pembuatan, commit 8f1fd236. Sebanyak 2.690 jawaban sumber menjadi 2.688 jawaban aktif; dua jawaban nol pending tetap dipisahkan. Sumber dan rubrik tidak diubah. Skala target penuh 0–10; data aktif 4–10, kategori nol belum diuji. NRMSE/NMAE utama memakai span 10; diagnostic span aktif 6 disajikan terpisah. QWK, Pearson, dan AC2 tidak dibagi rentang.

**Cara menjalankan:** Run all. Perangkat digunakan otomatis, tanpa cell atau prompt inisiasi CPU/GPU. Untuk paralel, jalankan notebook ini dan audit multi-trait dalam **runtime terpisah**. Model pretrained dari Hugging Face dikunci ke revisi; dataset dan rubrik dari GitHub dikunci ke commit dan checksum. BGE membaca fast tokenizer JSON langsung, tanpa converter Protobuf/SentencePiece.

**Output satu ZIP privat:** Excel history training/validation/refit, metrik OOF dan TEST, prediksi per jawaban, jumlah tepat, confusion dan toleransi; grafik SVG; JSON audit/split/sumber; serta **bobot refit final** untuk audit lanjutan. Ukuran ZIP sekitar ratusan MB. Bobot BGE pretrained dan bobot lima fold tidak disertakan.

Hasil fold/refit/TEST yang selesai dapat dipakai ulang dengan kontrak hash dalam runtime yang sama. Tidak ada penyimpanan progres setiap epoch: fit yang terputus diulang, fold yang selesai dipakai ulang. Reset runtime menghapus cache lokal. Simpan ZIP sebelum menutup sesi; cell unduh terakhir dapat diulang tanpa training.

**Peta proses:** setup → input GitHub → helper E43 → data/rubrik → split → preflight token → cache BGE → satu S3 → metrik → fit → CV/refit/TEST → verifikasi hasil → Excel/ZIP → unduh.
'''

DETAILS={
'01':'Parameter model dan target terlihat di sini. Tidak ada DEVICE yang harus dipilih. `CFG` tidak memuat skor per siswa.',
'02':'Unduh dua sumber terpin, cek SHA256, tulis atomik. Cache rusak diunduh ulang; hash salah tidak diterima.',
'03':'Window, mask jawaban/referensi, ScalarMix, BiGRU/co-attention dan metrik disalin dari E43 single trait. Definisi ini belum melatih model.',
'04':'Skor_Total diverifikasi terhadap empat skor sumber, lalu menjadi satu target. Dua nol pending dipisahkan sesuai cakupan E48. Keempat skor tidak dimasukkan fitur.',
'05':'Split siswa/duplikat hanya memakai kelompok, bukan skor/model. Lima fold mencakup seluruh development dan terpisah dari TEST.',
'06':'Uji encode/offset/mask serta cakupan semua jawaban sebelum encoder berat/training. BGE memakai tokenizer JSON langsung; tidak mengimpor converter SentencePiece.',
'07':'BGE tidak dilatih. Semua jawaban diproses sekali, plus satu teks gabungan seluruh deskriptor rubrik. Cache mencakup hash teks, model, rubrik, dan resep token.',
'08':'SATU head memprediksi subtotal. Query dari rubrik menyorot token jawaban; residual nol saat awal lalu belajar melalui loss skor total. Bukan empat prediksi trait.',
'09':'RMSE/MAE raw disimpan; NRMSE/NMAE utama memakai rentang penuh 0–10. Jumlah tepat kategori bulat, exact raw dan toleransi ditampilkan terpisah. Tie .5 ke bawah.',
'10':'Satu fit fold/refit. MSE target0–1, AdamW, AMP otomatis, clipping; best checkpoint dipilih minimum RMSE VALIDATION. History train online bukan prediksi final TRAIN.',
'11':'Lima fold resep yang sama → lock epoch refit → satu refit → satu TEST. Hasil selesai dapat direuse dalam runtime yang sama; TEST tersimpan tidak dievaluasi ulang untuk laporan.',
'12':'Panggilan training baru berjalan setelah fungsi verifikasi tersedia. Pemeriksaan ID, label, hitungan tepat, epoch CV, metrik dan hash bobot wajib lolos sebelum ekspor.',
'13':'Workbook, grafik history, split/sumber/kontrak dan bobot refit dikemas satu ZIP. TRAIN refit in-sample, OOF dan TEST dilaporkan terpisah. Tidak mengunggah hasil ke GitHub.',
'14':'Auto-download dipanggil sesudah ZIP diperiksa. Cell panggilan terakhir bisa diulang tanpa training atau TEST ulang.'}
RUNTIME={
'02':"""ROOT=(Path('/content') if Path('/content').is_dir() else Path.cwd())/EXPERIMENT
ROOT.mkdir(parents=True,exist_ok=True)
paths=download_inputs(ROOT)
print('Workspace:',ROOT)
""",
'04':"""bundle=read_data(paths['dataset'])
rubric_records,rubric_text=read_rubric(paths['rubric'])
print('Dataset:',bundle.summary)
print('Target:',CFG['target_column'],'| output model: 1 | rentang rubrik: 0–10')
""",
'05':"""split=make_split(bundle,CFG)
if split['split_sha256']!='180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc':
    raise ValueError('Split berbeda dari acuan E48. Audit dahulu sebelum training.')
dump(ROOT/'split.json',split)
print('Development:',len(split['development']),'| TEST:',len(split['test']))
print('Fold validation:',[len(f['validation']) for f in split['folds']])
""",
'06':"""tokens={role:tokenizer(CFG,role) for role in ['roberta','bge']}
coverage_preflight=preflight(bundle,CFG,tokens)
dump(ROOT/'preflight_coverage.json',coverage_preflight)
""",
'07':"""bge,rubric_vector,bge_coverage=prepare_features(bundle,rubric_text,CFG,ROOT,tokens['bge'])
print('Fitur BGE:',tuple(bge.shape),'| rubrik:',tuple(rubric_vector.shape))
""",
'12':"""RUN_DIR=ROOT/('run_'+identity({'cfg':CFG,'code':CODE_SHA256,'split':split['split_sha256']})[:16])
report=run_training(bundle,bge,rubric_vector,CFG,tokens['roberta'],split,RUN_DIR)
validate_report(report,bundle,split,CFG,RUN_DIR)
print(pd.DataFrame([{'stage':name,**{k:v for k,v in report[key]['metrics'].items() if k!='undefined_reasons'}}
                    for name,key in [('TRAIN_REFIT_IN_SAMPLE','train_refit'),('VALIDATION_OOF','oof'),('TEST','test')]]).to_string(index=False))
""",
'13':"""archive=export_results(report,bundle,split,CFG,rubric_records,bge_coverage,RUN_DIR)
""",
'14':"""auto_download(archive)
"""}

def build():
    path=ROOT/'scripts/single_rubric_st1.py';src=path.read_text()
    src=re.sub(r"CODE_SHA256 = '[a-f0-9]{64}'","CODE_SHA256 = '__CODE_SHA256__'",src)
    chunks=re.split(r'^# %% ',src,flags=re.M)[1:]
    cells=[]
    def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(True)})
    def code(s):
        ast.parse(s)
        cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.rstrip().splitlines(True)})
    md(INTRO);md('## 00 · Setup pustaka\n\nJalankan dari runtime bersih. Pustaka numerik/CUDA dipertahankan.');code(SETUP)
    for chunk in chunks:
        title,body=chunk.split('\n',1);number=title[:2]
        md('## '+title+'\n\n'+DETAILS[number])
        if number=='03':
            # Keep inherited functions in readable native cells, not one large worker.
            tree=ast.parse(body);lines=body.splitlines(True)
            for node in tree.body:
                start=min([node.lineno]+[x.lineno for x in getattr(node,'decorator_list',[])])-1
                md('### `'+node.name+'`')
                code(''.join(lines[start:node.end_lineno]))
        else:code(body)
        if number in RUNTIME:code(RUNTIME[number])
    md('''## Rujukan dan batas\n\nStruktur mengikuti **E43 single-trait proyek**, bukan E48 multi-trait. Dukungan komponen: Transformer (Vaswani dkk.,2017), RoBERTa (Liu dkk.,2019), ScalarMix/ELMo (Peters dkk.,2018), BGE-M3 (Chen dkk.,2024). Ini rujukan fondasi, bukan klaim kuartil/optimum hyperparameter.\n\nTambahan rubric-query attention adalah adaptasi proyek dari mekanisme dukungan rubrik yang sudah ada; belum dibuktikan lebih baik melalui kontrol sepadan pada dataset ini. Tidak menyusun rubrik holistik baru dan tidak mengganti label guru. Tidak membandingkan langsung skor E43 data300 dengan ST1 data2688, atau QWK subtotal dengan macroQWKempatdimensi.\n''')
    normalized='\n\n'.join(''.join(c['source']).rstrip() for c in cells if c['cell_type']=='code')
    seal=hashlib.sha256(normalized.encode()).hexdigest()
    for c in cells:
        if c['cell_type']=='code':c['source']=[line.replace('__CODE_SHA256__',seal) for line in c['source']]
    path.write_text(src.replace('__CODE_SHA256__',seal))
    for i,c in enumerate(cells):c['id']=f'st1-{i:03d}'
    nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
         'language_info':{'name':'python'},'colab':{'name':'AES_ST1_Tiga_Input_Subtotal_Rubrik.ipynb'},
         'aes':{'experiment':'ST1_E43_S3_Subtotal_Rubrik','code_sha256':seal,'data_commit':'8f1fd236b9b53dd08e0547914dc39bb1ab312e79'}},
         'nbformat':4,'nbformat_minor':5}
    blob=json.dumps(nb,ensure_ascii=False,indent=1)+'\n'
    for rel in ['notebooks/single_trait_latest/AES_ST1_Tiga_Input_Subtotal_Rubrik.ipynb',
                'eksperimen/02_tiga_input_single_trait/notebooks/AES_ST1_Tiga_Input_Subtotal_Rubrik.ipynb']:
        dest=ROOT/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(blob)
    print('Built',len(cells),'cells; code SHA256',seal)
if __name__=='__main__':build()
