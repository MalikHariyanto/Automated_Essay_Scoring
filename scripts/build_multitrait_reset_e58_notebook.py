"""Build one standalone E58 S3 notebook; never starts model training."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = 'AES_Reset_E58_S3_E48_Anchored_LRO_Org_Lang.ipynb'
MARKER = '__E58_NOTEBOOK_CODE_SHA256__'


def build():
    parent_path = ROOT/'notebooks/multitrait_reset/AES_Reset_E48_S3_Bayesian_MultiTrait_Total_GPU.ipynb'
    parent = json.loads(parent_path.read_text())
    template = json.loads((ROOT/'notebooks/multitrait_reset/AES_Reset_E57_S3_E48_SIL_Org_Lang.ipynb').read_text())
    roles = {c['metadata'].get('aes_multitrait_role'): ''.join(c['source'])
             for c in template['cells'] if c['cell_type'] == 'code'}
    source = (ROOT/'scripts/reset_e58_lro.py').read_text()
    runtime = {n.name: ast.get_source_segment(source, n) for n in ast.parse(source).body
               if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    checkpoint = json.loads((ROOT/'eksperimen/03_tiga_input_multi_trait/output/checkpoints/E48.json').read_text())
    cfg = next(r['config'] for r in checkpoint['candidate_configurations'] if r['candidate']=='E48_00_control').copy()
    cfg.pop('optuna_version', None)
    cells = []

    def md(text):
        cells.append({'cell_type':'markdown','metadata':{},'source':text.splitlines(keepends=True)})

    def code(role, text):
        text = text.rstrip()+'\n'
        ast.parse(text)
        cells.append({'cell_type':'code','metadata':{'aes_multitrait_role':role},
                      'source':text.splitlines(keepends=True),'outputs':[],'execution_count':None})

    def section(i, title, text):
        md(f'<a id="proses-{i:02}"></a>\n## {i:02} · {title}\n\n{text}\n')

    def helpers(role, names):
        code(role, '\n\n'.join(runtime[n] for n in names))

    md('''# E58 · Satu S3 E48 + Anchored LRO Organisasi dan Kebahasaan

**Input GitHub otomatis → Run all → satu ZIP laporan otomatis diunduh.**
Perangkat dipilih otomatis; untuk akselerasi pilih GPU lewat menu runtime Colab.
Tidak ada isian atau pilihan GPU/CPU di konfigurasi pengguna.

**Hipotesis treatment:** regularisasi pemisahan informasi bersama dan informasi
khusus Organisasi/Kebahasaan dapat memperbaiki diskriminasi skor dua trait tersebut.
E48 sudah memiliki head dan fitur per trait; yang diuji adalah kendala ortogonalnya.
Target QWK kedua trait ≥0,50 adalah sasaran, bukan hasil yang dijamin.

**Satu resep S3:** E48_00_control + satu mekanisme anchored LRO; 5CV +1refit +1TEST.
Lima fold bukan lima skenario. Tidak ada pelatihan kontrol, S1/S2, sweep atau teacher LLM.
Fondasi tetap concat RoBERTa+BGE-M3, ScalarMix per trait, rubrik asli, EMA,
weighted MSE Organisasi1,2, subtotalλ0,50 dan checkpoint minimum NRMSE5 E48.

**Dasar:** Wang, Wu & Yu2026, DPRES, Tabel4 halaman12985. Tanpa LRO/CSPD:
Org0,675/Language0,679; LRO dipertahankan tanpa CSPD:0,701/0,693.
Ini hasil arsitektur DPRES pada esai Inggris, bukan perkiraan hasil lokal.
[Paper](https://aclanthology.org/2026.findings-emnlp.617/).

**Adaptasi lokal, bukan replikasi penuh:** mean empat fitur concat1024 E48
→ proyeksi DCT-II tetap1024→64 → unit norm → stop-gradient menjadi shared anchor.
Fitur khusus adalah keluaran linear64 Org/Lang yang benar-benar dipakai head E48.
Residual=fitur khusus−anchor; LRO=mean squared cosine(anchor,residual).
Loss akhir=loss E48+**0,10×LRO**. Koefisien ini pilihan satu eksperimen lokal,
bukan angka optimum yang terbukti untuk normalisasi ini.

Anchor tidak punya parameter belajar terpisah dan normanya harus1; residual nol
ditolak, norm/RMS/residual dicatat. Ini menutup jalur bebas shared-only→0 yang
ditemukan pada audit. Monitoring tersebut tidak menjamin pemisahan semantik atau
mencegah semua bentuk collapse. Proyeksi tetap dan stop-gradient adalah keputusan
adaptasi yang dilaporkan, bukan komponen yang diklaim persis dari paper.

Tidak ada encoder/view kedua atau parameter trainable baru. Inferensi tetap jalur
E48; satu forward per microbatch, backward langsung membebaskan graph. LRO tidak
memerlukan statistik lintas batch atau recompute aktivasi encoder.

ZIP memuat Excel04 prediksi/evaluasi/hitungan tepat per jawaban dan trait,
Excel05 history training/validation/refit/testing serta diagnostik LRO, grafik,
konfigurasi, seal OOF dan manifest checksum. RMSE/MAE utama dibagi rentang skor;
raw disimpan terpisah. Training metrics berlabel online sebelum tiap update,
bukan evaluasi satu checkpoint pada seluruh TRAIN. TEST hanya sekali setelah
refit dikunci. Holdout lama sudah eksploratif. Bobot EMA refit disimpan lokal
terpisah agar ZIP laporan ringan. Hasil privat siswa tidak diunggah ke GitHub.
''')
    titles=['Dependensi','Import','Resep E48 dan LRO','Unduh input GitHub','Baca data dan rubrik',
            'Split kelompok dan identitas run','Tokenisasi tiga input','Encoder dan cache',
            'Hitung BGE frozen','Embedding rubrik','ScalarMix E48','Head dan backbone E48',
            'Shared anchor dan fitur target','Engine, EMA dan optimizer','Metrik normalisasi',
            'Objective anchored LRO','Training dan validasi','Cache fit lengkap',
            'Lima fold satu resep','Kunci epoch refit','Satu refit dan TEST',
            'Susun tabel laporan','Buat dan verifikasi ZIP','Unduh otomatis']
    md('### Peta proses\n\n'+'\n'.join(f'- [{i:02} · {t}](#proses-{i:02})' for i,t in enumerate(titles,1)))
    section(1,titles[0],'Pertahankan Torch/CUDA runtime. Setup hanya dependensi teks/laporan; tidak memasang Optuna.')
    code('dependency_setup',roles['dependency_setup'].replace('aes57_native','aes58_native'))
    section(2,titles[1],'Seluruh definisi dan training berjalan di kernel notebook, bukan worker atau script remote.')
    imports='\n'.join(x for x in roles['imports'].splitlines()
                      if not x.startswith(('NOTEBOOK_CODE_SHA256 =','from torch.utils.checkpoint import')))
    code('imports',imports+f"\nNOTEBOOK_CODE_SHA256 = '{MARKER}'\n")
    section(3,titles[2],'Satu nilai koefisien LRO terkunci. Tidak perlu upload ZIP hasil lama atau mengisi perangkat.')
    code('base_settings',roles['base_settings'].replace('reset_e57_s3_sil_org_lang','reset_e58_s3_lro_org_lang'))
    code('e58_settings',"""ROOT_RUNS = Path('/content/AES/E58') if Path('/content').exists() else Path.cwd()/'AES_E58'
INPUT_DIR = ROOT_RUNS/'inputs'
INPUT_DIR.mkdir(parents=True,exist_ok=True)
DATASET_PATH = ''
RUBRIC_PATH = ''
LRO_WEIGHT = 0.10
LRO_EPSILON = 1e-6
E58_CRITERION = 'minimum pooled normalized RMSE five outputs; E48 checkpoint rule'
""")
    # Digest helper is copied from the already validated template serialization cell.
    serial=roles['serialization']; tree=ast.parse(serial)
    digest=next(ast.get_source_segment(serial,n) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='digest')
    code('serialization','\n\n'.join([runtime['json_ready'],runtime['dump'],digest]))
    section(4,titles[3],'Dataset dan rubrik memakai commit serta SHA256 E48. Reuse file lokal hanya jika checksum cocok.')
    code('input_helper',roles['input_helper'].replace('e57_public_input','e58_public_input'))
    code('download_inputs',roles['download_inputs'].replace('e57_public_input','e58_public_input'))
    section(5,titles[4],'Skor guru hanya target. Dua jawaban nol dikecualikan seperti E48, bukan seluruh siswa.')
    for r in ['data_definitions','rubric_definitions','read_inputs']:code(r,roles[r])
    section(6,titles[5],'Kelompok siswa/duplikat tidak menyeberang partisi. Split/fold wajib identik E48; TEST tidak untuk memilih treatment.')
    code('split_definitions',roles['split_definitions'])
    code('prepare','E48_CONTROL_CFG = '+repr(cfg)+'\n'+'''if rubric_hash != E48_CONTROL_CFG['rubric_descriptors_sha256']:
    raise ValueError('Rubrik berbeda dari E48_00_control.')
BASE_CFG = config({**E48_CONTROL_CFG,'device':'auto','scenario':'S3',
    'candidate':'E58_S3_Anchored_LRO_Org_Lang','dataset':str(dataset_path),'dataset_sha256':DATASET_SHA256,
    'output':str(ROOT_RUNS/'shared_cache'),'input_format':'single_sequence',
    'lro_weight':LRO_WEIGHT,'lro_epsilon':LRO_EPSILON,
    'lro_targets':['organisasi','kebahasaan'],'lro_anchor':'fixed_dct_1024_64_unit_stop_gradient_v1',
    'lro_representation':'actual_scoring_pre_residual_linear64',
    'lro_penalty':'mean_squared_cosine_anchor_residual','selection_criterion':E58_CRITERION,
    'runtime_versions':{k:version(k) for k in ['torch','transformers','numpy','pandas']},
    'python_version':platform.python_version(),
    'accelerator_name':torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'})
if (BASE_CFG['micro_batch'] != 1 or not math.isfinite(BASE_CFG['lro_weight']) or BASE_CFG['lro_weight'] <= 0
    or not math.isfinite(BASE_CFG['lro_epsilon']) or BASE_CFG['lro_epsilon'] <= 0):
    raise ValueError('Konfigurasi LRO tidak sah.')
split = make_joint_split(bundle)
if split['split_sha256'] != '180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc':
    raise ValueError('Split/fold berbeda dari E48.')
BASE_CFG['development_indices'] = list(map(int,split['development']))
output = ROOT_RUNS/'runs'/identity({'code':NOTEBOOK_CODE_SHA256,'cfg':BASE_CFG,'split':split['split_sha256']})[:20]
output.mkdir(parents=True,exist_ok=True)
dump(output/'split.json',split)
dump(output/'configuration.json',BASE_CFG)
dump(output/'cleaning.json',bundle.summary)
print('Perangkat otomatis:',device_name(BASE_CFG),'|',BASE_CFG['accelerator_name'])
print('SATU RESEP S3 | 5 CV + 1 refit + 1 TEST')
print('Development:',len(split['development']),'| TEST:',len(split['test']))
print('Folder hasil/resume:',output)
display(pd.DataFrame([{'candidate':BASE_CFG['candidate'],'LRO':LRO_WEIGHT,
    'target':'Organisasi dan Kebahasaan','epoch_max':BASE_CFG['epochs'],
    'batch_efektif':BASE_CFG['effective_batch'],'micro_batch':BASE_CFG['micro_batch']}]))
''')
    section(7,titles[6],'Soal+referensi+jawaban seperti E48, mencakup seluruh jawaban melalui window.')
    code('paired_tokenization',roles['paired_tokenization'])
    section(8,titles[7],'RoBERTa fine-tuning, BGE frozen. Tidak ada encoder jawaban-only tambahan.')
    code('encoder_helpers',roles['encoder_helpers'])
    section(9,titles[8],'Satu cache BGE tiga input; label tidak dibaca saat embedding.')
    code('frozen_features',"bge = bge_features(bundle,BASE_CFG,output)\nprint('BGE:',tuple(bge.shape))\n")
    section(10,titles[9],'Embedding empat deskriptor rubrik guru sama dengan E48.')
    for r in ['rubric_embedding_helper','rubric_features']:code(r,roles[r])
    section(11,titles[10],'ScalarMix empat layer per trait tetap pada konfigurasi E48.')
    code('scalar_mix',roles['scalar_mix'])
    section(12,titles[11],'Head, residual rubrik/prompt, parameterisasi kategori dan subtotal tetap E48.')
    for r in ['trait_heads','base_model','fusion_e48']:code(r,roles[r])
    section(13,titles[12],'DCT tetap tidak memakai RNG/data/label. Unit anchor tanpa gradien; dua fitur khusus adalah peta linear head aktual.')
    helpers('lro_model',['fixed_lro_projection','LROFusionJoint','make_joint_model'])
    section(14,titles[13],'Satu view saat training maupun inferensi. EMA/kelompok LR persis E48. LRO tidak dihitung pada TEST.')
    helpers('engine',['JointEngine'])
    for r in ['ema_and_optimizer','e48_optimizer']:code(r,roles[r])
    section(15,titles[14],'Rentang Isi3, Organisasi/Kebahasaan/Mekanik1, subtotal6, Total10060. QWK/Pearson/AC2 tidak dibagi rentang.')
    code('base_metrics',roles['base_metrics'])
    helpers('normalized_metrics',['report_metric','metric_table','e58_quality'])
    section(16,titles[15],'Mean cosine² anchor/residual, hanya Org/Lang; lossakhir=lossE48+0,10LRO. Anchor/residual nol ditolak; norm/RMS dicatat sebagai diagnostik numerik.')
    helpers('lro_objective',['lro_objective'])
    section(17,titles[16],'Backward langsung tiap microbatch, dibobot jumlah contoh/batch efektif. Tidak ada forward tambahan TRAIN atau TEST per epoch.')
    helpers('training_batch',['e58_training_batch'])
    helpers('training_loop',['train_joint'])
    section(18,titles[17],'Fold lengkap direuse jika kontrak/hash cocok. Fit terputus di tengah diulang; tidak mengulang fold yang lengkap.')
    helpers('fit_cache',['fit_contract','cached_fit'])
    section(19,titles[18],'Satu pemanggilan CV, lima partisi satu resep. Tidak ada kontrol/sweep/multi-seed.')
    helpers('cv_function',['run_e58_cv'])
    code('run_cv',"result = run_e58_cv(bundle,split,bge,BASE_CFG,rubric_vectors,output)\ndisplay(pd.DataFrame([result['quality']]))\n")
    section(20,titles[19],'Epoch refit=ceil median best epoch. Kunci OOF, konfigurasi dan epoch sebelum TEST.')
    helpers('selection_lock_helpers',['lock_e58','verify_e58_seal'])
    code('lock_selection',"seal = lock_e58(result,split,output)\nprint('Epoch refit terkunci:',result['refit_epochs'])\nprint('QWK Org/Lang OOF:',result['quality']['QWK_organisasi'],result['quality']['QWK_kebahasaan'])\n")
    section(21,titles[20],'Refit seluruh development lalu satu evaluasi TEST, jalur prediksi E48 tanpa menghitung penalti LRO.')
    helpers('final_test_helper',['final_e58_test'])
    code('final_refit_test',"test_prediction = final_e58_test(bundle,split,bge,result,rubric_vectors,output,seal)\ndisplay(pd.DataFrame([e58_quality(raw_joint_targets(bundle,split['test']),test_prediction)]))\n")
    section(22,titles[21],'History TRAIN online/VALIDATION EMA/REFIT/TEST, seluruh metrik, prediksi per jawaban, benar per trait dan keempat trait sekaligus, confusion, recall/precision serta Total100.')
    for r in ['excel_helpers','prediction_helpers']:code(r,roles[r])
    helpers('evaluation_tables',['enriched_predictions','recall_confusion','e58_report'])
    code('build_reports',"tables04,tables05,report_metadata = e58_report(bundle,split,result,seal,output,test_prediction)\ndisplay(tables04['Ringkasan Utama'])\ndisplay(tables04['Jumlah Prediksi Benar'])\ndisplay(tables04['Metrik OOF dan Test'])\n")
    section(23,titles[22],'Baca ulang Excel, cek hitungan prediksi, hash anggota dan CRC ZIP sebelum download. Grafik tidak menjalankan model lagi.')
    helpers('zip_helper',['package_e58_results'])
    code('package_results',"result_zip = package_e58_results(tables04,tables05,report_metadata,result,output)\nprint('ZIP terverifikasi:',result_zip)\n")
    section(24,titles[23],'Download otomatis di Colab. Jika browser menahan download, jalankan ulang hanya cell ini, tanpa training lagi.')
    helpers('download_helper',['download_e58_result'])
    code('automatic_download',"download_e58_result(result_zip)\n")
    fingerprint=hashlib.sha256('\n'.join(''.join(c['source']) for c in cells if c['cell_type']=='code').encode()).hexdigest()
    for i,c in enumerate(cells):
        c['source']=[line.replace(MARKER,fingerprint) for line in c['source']]
        c['id']=f'e58-{i:03d}'
    nb={'nbformat':4,'nbformat_minor':5,'cells':cells,'metadata':{
        'colab':{'name':NAME,'provenance':[]},'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'aes_standalone':{'experiment':'E58','code_sha256':fingerprint,
            'parent_E48_code_sha256':parent['metadata']['aes_standalone']['code_sha256'],
            'parent_notebook_sha256':hashlib.sha256(parent_path.read_bytes()).hexdigest(),
            'recipes_count':1,'training_schedule':'5CV+1refit+1TEST','device':'auto',
            'treatment':'anchored LRO Org/Lang','lro_weight':.1,'new_trainable_parameters':0,
            'anchor':'fixed DCT64, unit norm, stop-gradient','paper_exact_replication':False}}}
    text=json.dumps(nb,ensure_ascii=False,indent=1)+'\n'
    for folder in ['notebooks/multitrait_reset','eksperimen/03_tiga_input_multi_trait/notebooks']:
        (ROOT/folder/NAME).write_text(text)
    print(json.dumps({'notebook':NAME,'sections':24,'cells':len(cells),'recipes':1,'code_sha256':fingerprint}))
    return nb


if __name__=='__main__':
    build()
