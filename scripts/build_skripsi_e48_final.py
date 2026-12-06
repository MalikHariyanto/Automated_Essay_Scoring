"""Build a native thesis notebook from the exact E48 parent and readable sections."""
import ast,hashlib,json,re,subprocess,pprint
import black
from pathlib import Path
from build_st1_single_rubric_notebook import SETUP
ROOT=Path(__file__).resolve().parents[1]
PARENT='c09ccd3d0b588d9bece6ac0d664b231618bff4bd'
INPUT_COMMIT='c52626e674486bf8503bd6486774cd79a6dffd5c'
CFG={
 'scenario':'S3','candidate':'E48_00_control','seed':44,'epochs':25,'early_stopping_patience':5,
 'effective_batch':8,'micro_batch':1,'s3_encoder_lr':5e-6,'encoder_lr':5e-6,
 'projection_lr':1e-4,'head_lr':1e-4,'s3_mlp_lr':1e-4,'s3_layers_lr':1e-4,
 'rubric_lr':3e-5,'total_head_lr':1e-4,'weight_decay':.01,'warmup_ratio':.10,'gradient_clip':1.,
 'dropout':.1,'s3_mlp_dropout':.2,'organization_loss_ratio':1.2,'total_loss_weight':.5,
 'ema_maximum_decay':.99,'ema_offset':10,'inference_weights':'ema',
 'roberta':{'checkpoint':'flax-community/indonesian-roberta-base','revision':'cc5ecee7de8532880ad08d802292a6f42865bc83'},
 'bge':{'checkpoint':'BAAI/bge-m3','revision':'5617a9f61b028005a4858fdac845db406aefb181'},
 'roberta_max_length':512,'roberta_overlap':128,'bge_max_length':1024,'bge_overlap':128,'bge_batch':4,
 'context_max_tokens':192,'question_max_tokens':64,'input_format':'single_sequence',
 'input_policy':'three_texts_all_scenarios_v1','device':'auto','scalar_mix_layers':4,'scalar_mix_gamma_initial':1.,
 'fusion_layer_norm':True,'s3_fusion':'concat','trait_hidden':64,'rubric_attention':True,
 'rubric_query_dim':64,'rubric_heads':1,'rubric_dropout':.1,
 'output_parameterization':'categorical_expected_score'}
SECTIONS={
 2:('e41_architecture_support',['clean','digest','dump','Bundle']),
 3:('joint_data_helpers',['identity','read_joint_data','make_joint_split']),
 4:('e41_architecture_support',['contexts_from_bundle','mean_by_essay','context_token_ids','reference_context_positions','pair_content_windows','pair_batch_windows','prompt_answer_masks','release','device_name','ExpectedPoolerNotice','encoder','tokenizer']),
 5:('e41_architecture_support',['paired_pretrained_values','bge_features','split_rubric_sections','read_rubric_descriptors','rubric_excel_descriptors','rubric_bge_features']),
 6:('e41_architecture_support',['ScalarMix','IndependentTraitHeads','PromptAwareHeads','MultiTraitModel']),
 7:('joint_models',['FusionJoint','make_joint_model','JointEngine','joint_loss','selection_score','category_values']),
}
BASELINE=[
 ('S1','Isi',.1762522260348002,.5683842039145156,.5049531387679902,.9141175183843634),
 ('S1','Organisasi',.2397660464048386,.3060990587778565,.2152275627392599,.9159493190338347),
 ('S1','Kebahasaan',.2803245782852173,.406795453097454,.3540669856459331,.879123092983645),
 ('S1','Mekanik',.3160910308361053,.3979577257937217,.2905507832238504,.8187045900623257),
 ('S2','Isi',.19714581966400146,.3942136142757831,.2931260176878132,.8960696207318316),
 ('S2','Organisasi',.232672318816185,.1892715107714721,0.,.9392025510231876),
 ('S2','Kebahasaan',.2871190309524536,.308839042282213,0.,.8917485707369381),
 ('S2','Mekanik',.3238116502761841,.3096574285914065,0.,.8548616101947448)]
COMMENTS={
 'clean':'Rapikan karakter dan baris baru; tanda baca jawaban tetap dipertahankan.',
 'digest':'Hitung identitas file agar versi data dan hasil tidak tertukar.',
 'dump':'Simpan catatan proses ke JSON; file ditulis utuh sebelum dipakai.',
 'identity':'Buat identitas konfigurasi untuk memeriksa kecocokan cache.',
 'Bundle':'Simpan jawaban, skor guru dan kelompok siswa.',
 'read_joint_data':'Periksa data sumber dan bentuk kelompok siswa serta jawaban duplikat.',
 'validate_dataset':'Pertahankan dataset asli dan catat label nol yang dipisahkan dari analisis.',
 'make_joint_split':'Pisahkan kelompok siswa dan duplikat supaya tidak bocor antarbagian data.',
 'context_token_ids':'Susun token soal dan kunci sesuai anggaran konteks E48.',
 'pair_content_windows':'Bagi jawaban panjang menjadi window bertumpang tindih.',
 'pair_batch_windows':'Gabungkan konteks dan window jawaban menjadi masukan encoder.',
 'prompt_answer_masks':'Tandai posisi token konteks dan jawaban untuk attention.',
 'encoder':'Muat encoder asli; RoBERTa dilatih, BGE dibekukan.',
 'tokenizer':'Muat tokenizer yang sesuai dengan checkpoint dan revisi encoder.',
 'bge_features':'Hitung fitur BGE jawaban atau gunakan cache yang sudah cocok.',
 'rubric_bge_features':'Ubah deskriptor empat rubrik menjadi fitur BGE frozen.',
 'rubric_excel_descriptors':'Baca deskriptor pada sheet Rubrik, bukan nilai jawaban siswa.',
 'ScalarMix':'Pelajari gabungan empat layer terakhir RoBERTa untuk setiap trait.',
 'IndependentTraitHeads':'Buat head penilaian yang terpisah untuk setiap trait.',
 'PromptAwareHeads':'Gunakan fitur gabungan, konteks dan rubrik untuk penilaian per trait.',
 'MultiTraitModel':'Gabungkan fitur RoBERTa dan proyeksi BGE untuk empat trait.',
 'FusionJoint':'Tambahkan head subtotal pada model empat trait.',
 'JointEngine':'Siapkan masukan tiga teks dan ubah keluaran model menjadi skor rubrik.',
 'WeightEMA':'Simpan rata-rata bergerak bobot model untuk evaluasi.',
 'optimizer_groups':'Kelompokkan parameter agar learning rate tiap komponen sesuai resep.',
 'e48_optimizer_groups':'Pisahkan learning rate head subtotal seperti E48 asli.',
 'organization_loss_weights':'Hitung bobot loss Organisasi menggunakan TRAIN saja.',
 'joint_loss':'Hitung weighted MSE empat trait dan MSE subtotal.',
 'selection_score':'Hitung RMSE gabungan lima keluaran untuk memilih checkpoint.',
 'raw_joint_targets':'Ambil empat skor guru dan jumlahnya sebagai target.',
 'gwet_ac2':'Hitung kesepakatan kategori model dan guru dengan bobot kuadratik.',
 'train_joint':'Jalankan training, evaluasi EMA dan early stopping dengan operasi E48.',
 'cached_training':'Pakai ulang fit yang lengkap atau latih fit yang belum selesai.',
 'run_cross_validation':'Latih satu resep S3 pada lima fold dan gabungkan prediksi validation.',
 'evaluate_saved_model':'Evaluasi model final sekali per tahap, lalu simpan prediksinya.',
 'four_metrics':'Hitung empat metrik; hanya skala skor untuk RMSE yang disetarakan.',
 'export_report':'Susun laporan dari hasil aktual yang sudah diverifikasi.',
 'write_workbook':'Tulis tabel Excel dan tandai prediksi yang salah.',
 'predict_answer':'Prediksi jawaban baru tanpa memerlukan skor guru.'}

def build():
 nb=json.loads(subprocess.check_output(['git','show',PARENT+':notebooks/multitrait_reset/AES_Reset_E48_S3_Bayesian_MultiTrait_Total_GPU.ipynb'],cwd=ROOT))
 roles={c['metadata']['aes_multitrait_role']:''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'}
 def get(role,names):
  values=[]
  for name in names:
   node=next(n for n in ast.parse(roles[role]).body if getattr(n,'name','')==name)
   # Unparse removes obsolete experiment comments and splits compact semicolon statements.
   if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Constant) and isinstance(node.body[0].value.value,str):node.body=node.body[1:]
   if name=='FusionJoint':
    init=next(m for m in node.body if getattr(m,'name','')=='__init__')
    init.body=[m for m in init.body if not isinstance(m,ast.If) or ast.unparse(m.test) not in ["cfg['lora']","not cfg['fusion_layer_norm']"]]
   values.append('# '+{'Bundle':'Simpan data, target dan kelompok siswa.','MultiTraitModel':'Ekstraksi fitur per trait dan gabungan dua encoder.','FusionJoint':'Tambahkan satu head subtotal pada empat head trait.'}.get(name,'Proses '+name.replace('_',' ')+'.')+'\n'+ast.unparse(node))
  return '\n\n'.join(values)+'\n'
 custom=(ROOT/'scripts/skripsi_e48_sections.py').read_text()
 custom={int(title[:2]):body for title,body in (part.split('\n',1) for part in re.split(r'^# %% ',custom,flags=re.M)[1:])}
 blocks={}
 imports=roles['imports'];imports=re.sub(r'^(?:NOTEBOOK_CODE_SHA256|E47_CODE_SHA256|E48_CODE_SHA256)=?\s*=?.*$', '',imports,flags=re.M)
 imports=imports.replace('RoBERTa/BGE/LoRA','RoBERTa/BGE')
 imports+='\nimport shutil\nfrom huggingface_hub import hf_hub_download\n'
 settings="""CODE_SHA256='__CODE_SHA256__'
TRAITS=(('isi','Skor_Isi',1,4),('organisasi','Skor_Organisasi',1,2),('kebahasaan','Skor_Tata_Bahasa',1,2),('mekanik','Skor_Mekanik',1,2))
OUTPUT_NAMES=['isi','organisasi','kebahasaan','mekanik','subtotal']
JOINT_MIN=np.array([1,1,1,1,4],dtype=np.float32)
JOINT_SPAN=np.array([3,1,1,1,6],dtype=np.float32)
SCORE_MIN=JOINT_MIN[:4];SCORE_SPAN=JOINT_SPAN[:4]
RUBRIC={'traits':[{'name':name,'min':lo,'max':hi,'categories':list(range(lo,hi+1))} for name,_,lo,hi in TRAITS]}
METRICS=['RMSE','Pearson','QWK','Gwet AC2']
"""
 settings+='INPUT_COMMIT='+repr(INPUT_COMMIT)+'\nINPUT_FILES='+pprint.pformat({
 'dataset':{'file':'Dataset_AES.xlsx','sha256':'9889f3e4046a87af89a2477648016fbf1ccb41051054cde45e55b152d4b341ad'},
 'rubric':{'file':'Rubrik_AES.xlsx','sha256':'5e36066dfa31d8b158bd54a14211046099ea752ef6f1156866f4c6a34ecf87e3'}},sort_dicts=False)+'\n'
 settings+='BASE_CONFIG='+pprint.pformat(CFG,sort_dicts=False)+'\n'
 settings+='BASELINE_HISTORY='+repr([dict(zip(['Skenario','Dimensi',*['RMSE','Pearson','QWK','Gwet AC2']],row),Tahap='TEST historis E47') for row in BASELINE])+'\n'
 blocks[1]=imports+settings
 blocks[2]=get(*SECTIONS[2])+get('joint_data_helpers',['identity','read_joint_data'])+custom[2]
 blocks[2]=blocks[2].replace('workbook acuan E47','workbook acuan penelitian').replace('sebelum melanjutkan E47','sebelum melanjutkan training')
 blocks[3]=get('joint_data_helpers',['make_joint_split'])
 blocks[4]=get(*SECTIONS[4])
 # Read fast BGE JSON directly; no slow-tokenizer Protobuf conversion.
 blocks[4]=blocks[4].replace("use_fast=fast if role == 'roberta' else True)","use_fast=fast if role == 'roberta' else True, **({'tokenizer_file':hf_hub_download(cfg[role]['checkpoint'],'tokenizer.json',revision=cfg[role]['revision']),'from_slow':False} if role=='bge' else {}))")
 blocks[4]=blocks[4].replace('Pilih format input E21 atau E22 sebelum tokenisasi.','Format input harus single_sequence atau context_pair.')
 blocks[4]+=custom[4]
 blocks[5]=get(*SECTIONS[5])
 blocks[6]=get(*SECTIONS[6])+get('joint_models',['FusionJoint','JointEngine'])+"\ndef make_joint_model(cfg,rubric_vectors):\n    return FusionJoint(encoder(cfg,'roberta'),cfg,rubric_vectors)\n"
 blocks[7]=get('e41_architecture_support',['WeightEMA','optimizer_groups','organization_loss_weights','gwet_ac2','seed_everything'])+get('joint_models',['joint_loss','selection_score','category_values'])
 blocks[7]+=get('e48_optimizer',['e48_optimizer_groups'])+'\njoint_optimizer_groups=e48_optimizer_groups\n'+custom[7]
 training=get('joint_training',['train_joint'])
 training=training.replace('history, stale, active_updates = ([], 0, 0)','history, stale, active_updates = ([], 0, 0)')
 training=training.replace('model.train()\n        sums = np.zeros(3, dtype=float)','model.train()\n        online_parts,online_ids=[],[]\n        updates_epoch,amp_skips=0,0\n        sums = np.zeros(3, dtype=float)')
 training=training.replace('scaler.scale(loss * len(micro) / len(ids)).backward()',"online_parts.append(pred.detach().float().cpu().numpy()*JOINT_SPAN+JOINT_MIN)\n                online_ids.extend(micro)\n                scaler.scale(loss * len(micro) / len(ids)).backward()")
 training=training.replace('if not skipped:\n                if active:', 'amp_skips+=int(skipped)\n            updates_epoch+=int(not skipped)\n            if not skipped:\n                if active:')
 training=training.replace('if not active_updates:',"online_indices=np.asarray(online_ids,dtype=np.int64)\n        online_prediction=np.concatenate(online_parts)\n        online_actual=raw_joint_targets(bundle,online_indices)\n        row['train_metrics']=metric_records(evaluation_table(online_actual,online_prediction))\n        row['train_RMSE_log']=selection_score(online_actual,online_prediction)\n        row['optimizer_updates']=updates_epoch\n        row['AMP_skips']=amp_skips\n        row['elapsed_seconds']=time.monotonic()-started\n        if not active_updates:")
 training=training.replace("row['validation_normalized_RMSE_5outputs'] = objective", "row['validation_normalized_RMSE_5outputs'] = objective\n            row['validation_RMSE_log']=objective\n            row['validation_metrics']=metric_records(evaluation_table(raw_joint_targets(bundle,validation),prediction))")
 start=training.index('        history.append(row)');end=training.index("        if validation is not None and stale >= cfg['early_stopping_patience']:",start)
 training=training[:start]+'''        row['best_epoch_so_far']=best_epoch;row['early_stopping_counter']=stale
        history.append(row)
        if validation is not None:
            print(f"Epoch {epoch}/{epochs} | Loss: {row['loss']:.5f} | RMSE TRAIN: {row['train_RMSE_log']:.5f} | RMSE VALIDATION: {objective:.5f} | Early stopping: {stale}/{cfg['early_stopping_patience']}",flush=True)
        else:
            print(f"Epoch {epoch}/{epochs} | Loss: {row['loss']:.5f} | RMSE TRAIN: {row['train_RMSE_log']:.5f}",flush=True)
'''+training[end:]
 training=training.replace("info = {'best_epoch':", "info = {'online_last':{'indices':online_indices,'prediction':online_prediction},'organization_weights':organization,'scheduler_horizon_epochs':epochs,'best_epoch':")
 # Exact E48 DataLoader iteration, loss, gradient accumulation, optimizer/EMA and schedule remain intact.
 blocks[7]+=get('joint_data_helpers',['raw_joint_targets'])+training
 blocks[8]=custom[8];blocks[9]='';blocks[10]=custom[10];blocks[12]=custom[12]
 # Reuse the tested tensor packaging implementation as visible source, with final naming.
 packsource=subprocess.check_output(['git','show','598acd28845301ce8ca7a1558c0d20aa546ad972:scripts/single_rubric_st5.py'],cwd=ROOT,text=True)
 wanted=[]
 for node in ast.parse(packsource).body:
  if getattr(node,'name','') in ['package_st5_results','download_st5_result'] or isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='RECONSTRUCT_ST5' for t in node.targets):wanted.append(ast.get_source_segment(packsource,node))
 blocks[11]='\n\n'.join(wanted).replace('ST5','AES_Final').replace('st5','final')
 calls={
 1:"""ROOT=(Path('/content') if Path('/content').is_dir() else Path.cwd())/'AES_Skripsi_Final'
ROOT.mkdir(parents=True,exist_ok=True)
cfg={**BASE_CONFIG,'output':str(ROOT/'cache')}
print('S3 — RoBERTa + BGE-M3 | Resep final E48')
""",
 2:"""input_paths=download_inputs(ROOT/'input')
bundle=validate_dataset(input_paths['dataset'])
display(pd.DataFrame([{'Data sumber':bundle.summary['before_cleaning'],'Data dianalisis':len(bundle.rows),'Jawaban dipisahkan':len(bundle.summary['excluded_records']),'Siswa':bundle.summary['students_retained']}]))
""",
 3:"""split=make_joint_split(bundle)
if split['split_sha256']!='180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc':raise ValueError('Pembagian data berubah dari acuan E48.')
print('Development:',len(split['development']),'| TEST:',len(split['test']),'| CV:',len(split['folds']),'fold')
""",
 4:"""roberta_tokenizer=tokenizer(cfg,'roberta')
show_input_example(bundle,cfg,roberta_tokenizer)
""",
 5:"""rubric_texts=rubric_excel_descriptors(input_paths['rubric'].read_bytes())
rubric_texts,rubric_hash=read_rubric_descriptors(None,'Rubrik guru unggahan; SHA256:'+digest(input_paths['rubric']),rubric_texts)
cfg.update(rubric_texts=rubric_texts,rubric_descriptors_sha256=rubric_hash)
bge=bge_features(bundle,cfg,ROOT)
rubric_vectors=rubric_bge_features(rubric_texts,cfg,ROOT)
print('Fitur BGE:',tuple(bge.shape),'| Fitur rubrik:',tuple(rubric_vectors.shape))
""",
 6:"""display(pd.DataFrame([{'Komponen':'RoBERTa','Dimensi':768,'Status':'Dilatih'},
 {'Komponen':'BGE-M3','Dimensi':1024,'Status':'Frozen'},
 {'Komponen':'Proyeksi BGE','Dimensi':256,'Status':'Dilatih'},
 {'Komponen':'Concat','Dimensi':1024,'Status':'Fitur gabungan'}]))
""",
 7:"""cfg.update(runtime_versions={k:version(k) for k in ['torch','transformers','numpy','pandas']},dataset_sha256=bundle.source_sha256)
RUN_DIR=ROOT/('hasil_'+identity({'code':CODE_SHA256,'cfg':cfg,'split':split['split_sha256']})[:16])
RUN_DIR.mkdir(parents=True,exist_ok=True)
result=run_cross_validation(bundle,split,bge,cfg,rubric_vectors,RUN_DIR)
show_result(raw_joint_targets(bundle,result['indices']),result['prediction'],'Hasil OOF — gabungan validation lima fold')
""",
 8:"""print('S3 — REFIT | TRAIN:',len(split['development']),'| Epoch:',result['refit_epochs'])
_,refit_info=cached_training(RUN_DIR/'refit',bundle,split['development'],None,bge,{**cfg,'stage':'REFIT'},rubric_vectors,result['refit_epochs'],cfg['seed'])
train_prediction=evaluate_saved_model('TRAIN_MODEL_FINAL',split['development'],bundle,bge,cfg,rubric_vectors,RUN_DIR)
show_result(raw_joint_targets(bundle,split['development']),train_prediction,'Refit selesai — hasil TRAIN model final (in-sample)')
""",
 9:"""test_prediction=evaluate_saved_model('TEST',split['test'],bundle,bge,cfg,rubric_vectors,RUN_DIR)
show_result(raw_joint_targets(bundle,split['test']),test_prediction,'Hasil TEST final')
""",
 10:"""archive=export_report(bundle,split,bge,rubric_vectors,cfg,result,refit_info,train_prediction,test_prediction,RUN_DIR)
""",
 11:"""download_paths=package_final_results(archive)
download_final_result(download_paths)
""",
 12:"""SOAL=''
KUNCI_JAWABAN=''
JAWABAN_SISWA=''
if all(x.strip() for x in [SOAL,KUNCI_JAWABAN,JAWABAN_SISWA]):
    display(predict_answer(SOAL,KUNCI_JAWABAN,JAWABAN_SISWA,cfg,rubric_vectors,RUN_DIR))
else:print('Prediksi baru opsional. Isi tiga teks dan jalankan ulang section ini bila diperlukan.')
"""}
 titles={1:'Setup dan pengaturan',2:'Dataset dan validasi label',3:'Pembagian data',4:'Penyusunan input',5:'Ekstraksi fitur BGE dan rubrik',6:'Model gabungan',7:'Training dan lima fold CV',8:'Refit model final',9:'Evaluasi TEST',10:'Laporan penelitian',11:'Download laporan dan bobot',12:'Prediksi jawaban baru'}
 notes={2:'Dataset asli tetap utuh. Record nol dipisahkan oleh kode dan dicatat pada laporan.',
 4:'Soal dan kunci menjadi konteks, lalu jawaban siswa. Skor guru hanya target.',
 5:'BGE frozen; fitur jawaban dipakai ulang untuk semua fold. File rubrik arsip E48 tetap memuat deskriptor0, sedangkan kategori aktif model1–4/1–2.',
 6:'S3: fitur RoBERTa768 + proyeksi BGE256 → concat1024 → empat head trait dan satu head subtotal.',
 7:'RMSE log memakai gabungan lima keluaran pada skala0–1, sama dengan kriteria pemilihan E48. Tabel utama menampilkan empat trait. Loss tetap weighted MSE E48; bukan RMSE. TRAIN online dikumpulkan sebelum update. Refit nanti memakai horizon sesuai durasi, seperti E48 asli.',
 8:'Seluruh development digunakan untuk refit; tidak ada VALIDATION atau early stopping refit. TRAIN model final adalah in-sample.',
 9:'TEST dievaluasi setelah pemilihan model selesai. Hasil tersimpan dipakai ulang bila section diulang.',
 10:'Empat metrik: RMSE (skor rubrik0–1), Pearson, QWK, Gwet AC2. Angka negatif koefisien tetap sah. Tidak ada recall/precision/MAE. Subtotal dan total siswa hanya tambahan.',
 11:'Satu laporan auto-download. Gunakan tombol untuk satu file per klik atau panel Files. Laporan dapat dibaca tanpa bobot. Hasil siswa tetap privat.'}
 cells=[]
 def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(True)})
 def code(s):
  s=black.format_str(s,mode=black.Mode(line_length=100));ast.parse(s)
  cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.rstrip().splitlines(True)})
 md('''# Penilaian Esai Otomatis — Kode Final Skripsi

| Skenario | Model | Keterangan |
|---|---|---|
| S1 | `flax-community/indonesian-roberta-base` + MLP | Pembanding historis E47 |
| S2 | `BAAI/bge-m3` frozen + MLP | Pembanding historis E47 |
| S3 | RoBERTa + BGE-M3 | Dijalankan pada notebook ini, resep E48 |

**S3:** soal+kunci sebagai konteks, kemudian jawaban siswa → dua encoder → proyeksi dan concat → empat skor trait serta satu subtotal. Skor guru menjadi target. Lima CV → refit → TEST. Dataset dan rubrik otomatis dari folder `skripsi_final/input` GitHub.

RMSE dihitung pada skala rubrik0–1 (Isi1–4, traitlain1–2); koefisien lain tetap asli. Hasil running baru dicatat apa adanya. Pemilihan resep sudah melalui pengembangan historis; holdout yang sama bukan pengujian independen baru.
''')
 for number in range(1,13):
  md(f'## {number}. {titles[number]}\n\n'+notes.get(number,''))
  if number==1:
   code(SETUP.replace('st1_core','skripsi_final_core').replace(r'\\n',r'\n'))
   code("import importlib.util\nif importlib.util.find_spec('ipywidgets') is None:\n    __import__('subprocess').check_call([__import__('sys').executable,'-m','pip','install','--quiet','ipywidgets>=8,<9'])")
  source=blocks[number];lines=source.splitlines(True);buffer=[]
  for node in ast.parse(source).body:
   start=min([node.lineno]+[d.lineno for d in getattr(node,'decorator_list',[])])-1;segment=''.join(lines[start:node.end_lineno])
   if isinstance(node,(ast.FunctionDef,ast.ClassDef)):
    if buffer:code('\n'.join(buffer));buffer=[]
    comment=COMMENTS.get(node.name,'Siapkan '+node.name.replace('_',' ')+'.')
    code('# '+comment+'\n'+segment)
   else:buffer.append(segment)
  if buffer:code('\n'.join(buffer))
  code(calls[number])
 md('''## Catatan metode
RoBERTa: Liu dkk.(2019), arXiv:1907.11692. BGE-M3: Chen dkk.(2024), arXiv:2402.03216. ScalarMix: Peters dkk.(2018), NAACL/ELMo. AdamW: Loshchilov & Hutter(2019), ICLR. Landasan Gwet AC2: Gwet(2014), *Handbook of Inter-Rater Reliability*. QWK: Cohen(1968), *Weighted kappa: Nominal scale agreement with provision for scaled disagreement or partial credit*. Implementasi/rentang hyperparameter adalah konfigurasi proyek, bukan optimum universal dari paper. Head prompt/rubrik/relasi dan EMA adalah resep E48 lokal; bukan penambahan metode baru pada notebook final.

S1/S2 memakai transfer konfigurasi Trial60 dari HPO S3 E17E(Optuna TPE), bukan HPO independen masing-masing baseline. S3 menggunakan kontrol yang terpilih di pencarian E48. Kedua siswa yang masing-masing memiliki satu label nol tetap menyerahkan10jawaban; hanya9jawaban per siswa yang dianalisis. Total10soal mereka tidak dihitung dari9jawaban. File rubrik arsip yang digunakan model tetap sama dengan E48; kategori aktif penelitian dan kebijakan pengecualian label didokumentasikan terpisah.
''')
 canonical='\n\n'.join(''.join(c['source']).rstrip() for c in cells if c['cell_type']=='code');fingerprint=hashlib.sha256(canonical.encode()).hexdigest()
 for i,c in enumerate(cells):
  c['id']=f'final-{i:03d}'
  if c['cell_type']=='code':c['source']=[line.replace('__CODE_SHA256__',fingerprint) for line in c['source']]
 result={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python3','language':'python','name':'python3'},'language_info':{'name':'python'},'colab':{'name':'AES_Final.ipynb'},'aes_final':{'code_sha256':fingerprint,'parent':PARENT,'scenarios_trained':['S3'],'cv_fits':5,'refit_fits':1,'test_evaluations':1}},'nbformat':4,'nbformat_minor':5}
 target=ROOT/'skripsi_final/notebook/AES_Final.ipynb';target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(result,ensure_ascii=False,indent=1)+'\n')
 runtime=black.format_str('\n\n'.join(blocks[n] for n in range(1,13)),mode=black.Mode(line_length=100)).replace('__CODE_SHA256__',fingerprint)
 (ROOT/'scripts/skripsi_e48_final.py').write_text(runtime)
 print('Built',len(cells),'cells;',sum(c['cell_type']=='code' for c in cells),'code cells;',fingerprint)

if __name__=='__main__':build()
