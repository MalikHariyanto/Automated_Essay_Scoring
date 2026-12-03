"""Build standalone E50 Colab with native cells and a locked E48 architecture."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUP = ROOT/'eksperimen/03_tiga_input_multi_trait'
NAME = 'AES_Reset_E50_S3_WeightedMSE_QWK_PerTrait_GPU.ipynb'
MARKER = '__E50_CODE_SHA256__'


def functions(source, names):
    nodes = {n.name:n for n in ast.parse(source).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    return '\n\n'.join(ast.get_source_segment(source,nodes[name]) for name in names)


def build():
    base = json.loads((ROOT/'notebooks/multitrait_reset/AES_Reset_E48_S3_Bayesian_MultiTrait_Total_GPU.ipynb').read_text())
    parent_hash = base['metadata']['aes_standalone']['code_sha256']
    assert parent_hash == 'e50dae604f9ba1226f0f8acbfaf7aa87ed8d405c8f4b73258e86a8bfc06b7e26'
    sources = {c['metadata']['aes_multitrait_role']:''.join(c['source']) for c in base['cells'] if c['cell_type']=='code'}
    checkpoint_path=GROUP/'output/checkpoints/E48.json'
    checkpoint=json.loads(checkpoint_path.read_text())
    parent_cfg=next(c['config'] for c in checkpoint['candidate_configurations'] if c['candidate']=='E48_00_control')
    parent_cfg={k:v for k,v in parent_cfg.items() if k!='optuna_version'}
    runtime=(ROOT/'scripts/reset_e50_weighted.py').read_text()
    cells=[]
    def md(text):cells.append({'cell_type':'markdown','metadata':{},'source':text.splitlines(keepends=True)})
    def code(text,role):
        compile(text,role,'exec')
        cells.append({'cell_type':'code','metadata':{'aes_multitrait_role':role},'source':text.splitlines(keepends=True),'outputs':[],'execution_count':None})
    md('''# E50 · S3 weighted MSE · evaluasi utama empat trait per jawaban

Lanjutan diagnosis E49. Tiga resep ditetapkan sebelum running: kontrol E48
(rasio penalti skor1:2 Organisasi1,2; Kebahasaan/Mekanik1), lalu kandidat
rasio1,5 dan2 pada ketiga trait biner. Ini pilot lokal, bukan angka optimum paper.
Tidak menambah CE, LLM teacher, fusion atau normalisasi fitur baru.

**Evaluasi utama** membandingkan skor guru dan prediksi model pada setiap
jawaban, terpisah untuk Isi, Organisasi, Kebahasaan, dan Mekanik. RMSE/Pearson
memakai skor mentah; QWK/AC2 memakai kategori terdekat (tie ke skor lebih rendah).
Rata-rata QWK dihitung dari empat koefisien tersebut, bukan total nilai siswa.
Head subtotal tetap ikut training dengan lambda0,50. Subtotal dan total100
sepuluh jawaban hanya analisis tambahan, terpisah dari tabel utama/seleksi.

Dataset/rubrik **otomatis dari GitHub terpin + checksum**; tidak perlu ZIP E48
atau upload kode. Dua jawaban berskor0 dikecualikan di memori:2688 jawaban,
2148development/540test, dengan kelompok siswa dan teks identik dipisahkan.
Soal+kunci satu konteks, kemudian jawaban; skor guru hanya target loss/metrik.

Default **15 fit CV baru + satu refit model terpilih + test**. Kontrol dilatih
ulang karena early stopping kini maksimum QWK empat trait, tie NRMSE4, sama
untuk ketiga kandidat. Cache E48/E49 tidak dipakai sebagai fit E50. Fold E50
yang sudah lengkap bisa direuse; fold terputus diulang dari awal. Satu runtime
per folder run. Bobot, hasil dan workbook siswa tetap privat di Drive.

OOF dipakai memilih model, sehingga hasilnya post-selection. Holdout lama
sudah dilihat pada E47/E48/E49; evaluasi berikutnya eksploratif. Tidak ada
jaminan QWK0,9/RMSE0,1 atau seluruh metrik meningkat.
''')
    md('## 1 · Setup GPU\nPilih runtime GPU T4/L4 atau lebih besar. Jalankan dari atas pada sesi Colab baru.')
    code(sources['dependency_setup'],'dependency_setup')
    imports=sources['imports'].replace(repr(parent_hash),repr(MARKER))
    imports='\n'.join(line for line in imports.splitlines() if not line.startswith(('E47_CODE_SHA256 =','E48_CODE_SHA256 =')))
    imports += '\nE50_CODE_SHA256 = NOTEBOOK_CODE_SHA256\n'
    imports += "E48_PARENT_CODE = 'b5a26666ba7cdb11c190ee832f556e74be3ec06ccb7fe8043b48c6c9c5f66be0'\n"
    imports += 'E48_CHECKPOINT_SHA256 = '+repr(hashlib.sha256(checkpoint_path.read_bytes()).hexdigest())+'\n'
    code(imports,'imports')
    code(sources['base_settings'].replace('berhenti bila RMSE validasi tidak membaik selama patience.',
        'E50 memilih macro QWK empat trait, tie NRMSE4; patience untuk kriteria tersebut.'),'base_settings')
    md('## 2 · Folder, input, dan durasi\nMaksimum25epoch/patience5 per fold. Batch efektif8/micro1, LR dan arsitektur mengikuti kontrol E48. Tidak ada Bayesian search baru.')
    code('''from google.colab import drive, files
drive.mount('/content/drive')
ROOT_DRIVE = Path('/content/drive/MyDrive/AES/E50')
INPUT_DIR = ROOT_DRIVE/'inputs'
INPUT_DIR.mkdir(parents=True, exist_ok=True)
DATASET_PATH = ''  # kosong = GitHub otomatis, lalu reuse Drive dengan checksum sama
RUBRIC_PATH = ''
DEVICE = 'cuda'
MAX_EPOCHS = 25
PATIENCE = 5
RUN_FINAL_REFIT_TEST = True
''','e50_settings')
    md('## Arsitektur dan input teks\nDefinisi native: dua encoder, ScalarMix, attention, normalisasi, dan EMA tetap dari E48/E47. Belum memulai training.')
    code(sources['e41_architecture_support'],'e41_architecture_support')
    data=sources['joint_data_helpers']
    for node in ast.parse(data).body:
        if getattr(node,'name','')=='joint_recipes':data=data.replace(ast.get_source_segment(data,node),'')
    code(data,'joint_data_helpers')
    models=sources['joint_models']
    for name in ['joint_optimizer_groups','joint_loss','selection_score']:
        models=models.replace(functions(models,[name]),'')
    code(models,'joint_models')
    optimizer=functions(sources['e48_optimizer'],['e48_optimizer_groups']).replace('def e48_optimizer_groups(','def e50_optimizer_groups(')
    code(optimizer+'\n\njoint_optimizer_groups = e50_optimizer_groups\n','e50_optimizer')
    md('## Loss, evaluasi dan seleksi empat trait\nBobot kelas hanya dari training fold. Rata-rata bobot tiap trait pada training=1; bobot tidak dinormalisasi ulang per microbatch. QWK yang undefined tidak diisi0 atau dibuang diam-diam: checkpoint fold memakai fallback NRMSE4 yang ditandai; seleksi akhir menuntut empat QWK OOF terdefinisi.')
    code(runtime,'e50_runtime')
    code(functions(sources['joint_training'],['cached_fit']),'e50_cache')
    final=functions(sources['joint_training'],['final_joint_test'])
    final=final.replace("    cfg = result['cfg']; folder", "    e50_verify_seal(seal, output, split, result)\n    cfg = result['cfg']; folder")
    code(final,'e50_final_test_helpers')
    reports=functions(sources['joint_reports'],['prediction_table','student_total_table','predict_joint_new'])
    reports=reports.replace('Prediksi_Baru_E47.xlsx','Prediksi_Baru_E50.xlsx')
    code(reports,'joint_reports')
    public_function=functions((ROOT/'scripts/e48_inputs.py').read_text(),['e48_public_input'])
    code(public_function.replace('def e48_public_input(','def e50_public_input('),'e50_input_helpers')
    md('## 3 · Ambil dataset/rubrik dan verifikasi split\nSumber penuh sama dengan E48; salinan ringkas untuk penyajian tidak mengganti identitas eksperimen. Tidak ada upload wajib. File yang berbeda checksum ditolak.')
    code("PUBLIC_INPUT_ROOT = 'https://raw.githubusercontent.com/MalikHariyanto/Automated_Essay_Scoring/8f1fd236b9b53dd08e0547914dc39bb1ab312e79/'\n"
        "DATASET_SHA256 = '9889f3e4046a87af89a2477648016fbf1ccb41051054cde45e55b152d4b341ad'\n"
        "RUBRIC_SHA256 = '5e36066dfa31d8b158bd54a14211046099ea752ef6f1156866f4c6a34ecf87e3'\n"
        +'''dataset_path = e50_public_input(DATASET_PATH, 'Dataset_AES_4Sekolah.xlsx',
    PUBLIC_INPUT_ROOT+'datasets/penelitian/Dataset_AES_4Sekolah.xlsx', DATASET_SHA256)
rubric_path = e50_public_input(RUBRIC_PATH, 'Rubrik_AES_Guru_E35.xlsx',
    PUBLIC_INPUT_ROOT+'eksperimen/03_tiga_input_multi_trait/rubrik/Rubrik_AES_Guru_E35.xlsx', RUBRIC_SHA256)
bundle = read_joint_data(dataset_path, DATASET_SHA256)
rubric_texts = rubric_excel_descriptors(rubric_path.read_bytes())
rubric_texts, rubric_hash = read_rubric_descriptors(None,
    'Rubrik guru unggahan; SHA256:' + digest(rubric_path), rubric_texts)
'''+f'BASE_CFG = config({parent_cfg!r})\n'+'''
if rubric_hash != BASE_CFG['rubric_descriptors_sha256']:
    raise ValueError('Deskriptor rubrik berubah dari kontrol E48.')
BASE_CFG.update(dataset=str(dataset_path),dataset_sha256=DATASET_SHA256,
    output=str(ROOT_DRIVE/'shared_cache'),device=DEVICE,epochs=MAX_EPOCHS,
    early_stopping_patience=PATIENCE,scenario='S3',input_format='single_sequence',
    rubric_descriptors_sha256=rubric_hash,
    runtime_versions={k:version(k) for k in ['torch','transformers','peft','numpy','pandas']},
    python_version=platform.python_version(),
    accelerator_name=torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU',
    bf16_supported=bool(torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else False)
BASE_CFG = config(BASE_CFG)
if device_name(BASE_CFG) != 'cuda':
    raise RuntimeError('Pilih runtime GPU sebelum menjalankan training penelitian E50.')
split = make_joint_split(bundle)
if split['split_sha256'] != '180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc':
    raise ValueError('Split tidak cocok dengan acuan E47/E48.')
recipes = e50_recipes(BASE_CFG)
run_contract = {'code':E50_CODE_SHA256,'split':split['split_sha256'],'recipes':recipes}
output = ROOT_DRIVE/'runs'/identity(run_contract)[:20]
output.mkdir(parents=True,exist_ok=True)
dump(output/'split.json',split)
dump(output/'recipes.json',recipes)
dump(output/'cleaning.json',bundle.summary)
print('Valid:',len(bundle.rows),'jawaban;',bundle.summary['students_retained'],'siswa')
print('Development:',len(split['development']),'Test:',len(split['test']))
print('15 fit CV baru + 1 refit terpilih; kontrol memakai kriteria E50 yang sama.')
print('Folder resume:',output)
display(pd.DataFrame(recipes)[['candidate','class_loss_ratios','total_loss_weight','epochs','early_stopping_patience']])
''','prepare_e50')
    md('## 4 · BGE frozen dan fitur rubrik\nDihitung sekali dan dicache, tanpa memasukkan skor guru ke fitur.')
    code("bge = bge_features(bundle,BASE_CFG,output)\nrubric_vectors = rubric_bge_features(rubric_texts,BASE_CFG,output)\n",'frozen_features')
    md('## 5 · Lima fold per kandidat\nProgres menampilkan loss training, macro QWK4 validasi, dan NRMSE4. Dua metrik validasi itu berasal dari empat trait per jawaban. Fit selesai direuse saat rerun dari atas; fit terputus diulang, bukan CV E48 yang direuse.')
    code('cv_results = []\n','cv_start')
    for name in ['E50_00_control','E50_01_ratio_150','E50_02_ratio_200']:
        md('### '+name)
        code(f'''recipe = next(r for r in recipes if r['candidate']=={name!r})
result = e50_run_cv(bundle,split,bge,recipe,rubric_vectors,output)
cv_results = [r for r in cv_results if r['cfg']['candidate']!=recipe['candidate']]+[result]
display(metric_table(raw_joint_targets(bundle,result['indices']),result['prediction']).iloc[:4].round(6))
display(pd.DataFrame([result['quality']]))
''','cv_'+name)
    md('## 6 · Kunci kandidat dari development\nMaksimum macro QWK pooled OOF empat trait; tie minimum NRMSE4. Subtotal/total100 tidak masuk kriteria. Refit=ceil median best epoch lima fold. OOF ini dipakai seleksi, bukan validasi independen.')
    code('''winner,seal,summary = e50_seal(cv_results,bundle,split,output)
display(summary)
print('Terpilih:',winner['cfg']['candidate'],'epoch refit:',winner['refit_epochs'])
cv_zip,_,_ = e50_report(bundle,split,cv_results,winner,seal,output)
print('Cadangan CV selesai:',cv_zip)
''','selection')
    md('## 7 · Satu refit dan test model terpilih\nDilakukan setelah seleksi terkunci. Test540 jawaban tidak memilih kandidat/epoch. Tabel utama hanya empat trait; test lama yang pernah ditinjau tetap eksploratif.')
    code('''test_prediction = None
if RUN_FINAL_REFIT_TEST:
    test_prediction = final_joint_test(bundle,split,bge,winner,rubric_vectors,output,seal)
    actual_test = raw_joint_targets(bundle,split['test'])
    display(metric_table(actual_test,test_prediction).iloc[:4].round(6))
    display(pd.DataFrame([e50_quality(actual_test,test_prediction)]))
    print('TEST selesai; hasil utama empat trait per jawaban. S1/S2 tidak dilatih ulang.')
else:
    print('Refit/test dilewati; laporan hanya OOF CV.')
''','final_refit_test')
    md('## 8 · Ekspor hasil\nExcel04 dimulai dari Metrik Utama per Trait dan Ringkasan Utama. Recall/confusion menjelaskan kategori1/2. Subtotal dan total100 berada pada sheet tambahan. Excel05 berisi rasio/bobot aktual training per fold, konfigurasi, sejarah, dan seleksi. Semua file hasil privat di Drive.')
    code('''result_zip,tables04,tables05 = e50_report(bundle,split,cv_results,winner,seal,output,test_prediction)
print('Hasil:',result_zip)
files.download(str(result_zip))
''','export')
    md('## 9 · Prediksi baru tanpa nilai guru\nGunakan model refit yang tersimpan. Isi soal, kunci, dan jawaban atau path Excel dengan kolom Pertanyaan, Kunci_Jawaban, Jawaban. Soal+kunci tetap satu konteks. Cell kosong hanya menampilkan petunjuk; tidak menjalankan training ulang.')
    code('''NEW_QUESTION = ''
NEW_REFERENCE = ''
NEW_ANSWER = ''
NEW_EXCEL_PATH = ''
if NEW_EXCEL_PATH:
    new_frame = pd.read_excel(NEW_EXCEL_PATH)
elif all(v.strip() for v in [NEW_QUESTION,NEW_REFERENCE,NEW_ANSWER]):
    new_frame = pd.DataFrame([{'Pertanyaan':NEW_QUESTION,'Kunci_Jawaban':NEW_REFERENCE,'Jawaban':NEW_ANSWER}])
else:
    new_frame = None
    print('Isi tiga teks/path Excel, lalu jalankan ulang hanya cell prediksi ini.')
if new_frame is not None:
    e50_verify_seal(seal,output,split,winner)
    predictions,prediction_path = predict_joint_new(new_frame,{'S3':winner},rubric_vectors,output)
    display(predictions)
    files.download(str(prediction_path))
''','new_prediction')
    md('''## Provenance dan interpretasi

- Arsitektur dan hyperparameter dasar mengikuti kontrol E48: encoderLR5e-6,
  head/proyeksi1e-4, MLPdropout0,2, WD0,01, warmup0,10, batch8/micro1,
  EMA dan ScalarMix yang sama. E50 hanya S3 dan tidak memakai hasil S1/S2 baru.
- Weighted MSE Organisasi sudah ada sejak E19. E50 memperluas eksperimen
  pembobotan pada tiga trait biner. Rasio1,5/2, normalisasi mean training=1,
  pilihan objective QWK4/tieNRMSE4 dan budget15fit adalah keputusan lokal.
- ProTACT (Do, Kim, dan Lee,2023), *Prompt- and Trait Relation-aware
  Cross-prompt Essay Trait Scoring*, https://aclanthology.org/2023.findings-acl.98/:
  konteks AES multi-trait dan MSE; bukan sumber rasio kelas E50. Implementasi
  penulis https://github.com/doheejin/ProTACT . Kuartil Findings belum terverifikasi.
- Cui dkk.(2019), *Class-Balanced Loss Based on Effective Number of Samples*,
  https://arxiv.org/abs/1901.05555: fondasi pembobotan kelas klasifikasi, di luar
  lima tahun dan bukan AES. Rumus effective-number mereka tidak direplikasi
  oleh rasio tetap E50; tidak disebut bukti resep E50 memenuhi filter paper inti.
- Jangan menyamakan kenaikan recall1 dengan peningkatan menyeluruh. Periksa
  kesalahan skor2, QWK dan AC2, serta RMSE/Pearson yang memakai skor mentah.
  Ringkasan akurasi rata-rata empat trait berbeda dari empat trait benar sekaligus.
- Tiga konfigurasi memakai protokol seleksi E50 yang sama. Perbandingan dengan
  angka E48 historis mencampur perubahan pemilihan epoch dan loss; kontrol E50
  yang dilatih ulang diperlukan untuk membedakan pengaruh pembobotan.
- Formula QWK tidak diganti. Perbaikan pelaporan adalah pemisahan evaluasi
  per jawaban/trait sebagai utama dan agregasi nilai siswa sebagai tambahan.
''')
    fingerprint=hashlib.sha256('\n'.join(''.join(c['source']) for c in cells if c['cell_type']=='code').encode()).hexdigest()
    for i,c in enumerate(cells):
        c['id']=f'e50-{i:03d}';c['source']=[s.replace(MARKER,fingerprint) for s in c['source']]
    notebook={'nbformat':4,'nbformat_minor':5,'cells':cells,'metadata':{
        'colab':{'name':NAME,'provenance':[]},'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'accelerator':'GPU','aes_standalone':{'experiment':'Reset_E50_WeightedMSE_FourTraitQWK',
            'code_sha256':fingerprint,'parent_e48_notebook_sha256':parent_hash}}}
    content=json.dumps(notebook,ensure_ascii=False,indent=1)+'\n'
    for folder in [ROOT/'notebooks/multitrait_reset',GROUP/'notebooks']:(folder/NAME).write_text(content)
    (GROUP/'src/reset_e50_weighted.py').write_text(runtime)
    (GROUP/'src'/Path(__file__).name).write_text(Path(__file__).read_text())
    evidence=ROOT/'docs/skripsi/bukti/e50'
    evidence.mkdir(parents=True,exist_ok=True)
    summary={'status':'code available; no pretrained GPU E50 research results',
        'code_sha256':fingerprint,'parent_E48_checkpoint_sha256':hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        'baseline_config':parent_cfg,'selection_criterion':'maximum macro QWK4; tie minimum normalized RMSE4',
        'ratios_provenance':'local controlled pilot, not values claimed optimal by a paper',
        'candidates':[{'candidate':name,'class_loss_ratios':ratios} for name,ratios in zip(
            ['E50_00_control','E50_01_ratio_150','E50_02_ratio_200'],[[1.2,1.,1.],[1.5]*3,[2.]*3])],
        'new_CV_fits':15,'selected_model_refits':1,'test_scope':'exploratory reused holdout'}
    (evidence/'recipe_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(NAME,len(cells),'cells',fingerprint)


if __name__=='__main__':build()
