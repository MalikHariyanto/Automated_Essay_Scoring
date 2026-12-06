"""Build S1/S2/S3 notebook with independent branches and explicit rubric concat in S3."""
import ast,hashlib,json,subprocess
from pathlib import Path
import black
from process_notebook_layout import multi_process_layout
ROOT=Path(__file__).resolve().parents[1];PARENT='12b59cf90471f17dc0f1a32d5aa89ed3fabc2c76'
NAME='AES_Dual_Rubrik_S1S2S3.ipynb'
class Update(ast.NodeTransformer):
 def visit_Assign(self,node):
  if any(isinstance(t,ast.Name) and t.id=='SCENARIOS' for t in node.targets):node.value=ast.parse("('S1','S2','S3')",mode='eval').body
  return node
 def visit_ClassDef(self,node):
  if node.name=='PromptAwareHeads':
   init=next(n for n in node.body if getattr(n,'name','')=='__init__')
   init.body=[n for n in init.body if 'self.roberta_rubric_query' not in ast.unparse(n)]
   init.body+=ast.parse('''with torch.random.fork_rng(devices=[]):
    old_queries=self.rubric_queries
    self.rubric_queries=nn.ModuleList()
    for old in old_queries:
        layer=nn.Linear(1792,64)
        with torch.no_grad():
            layer.weight[:,:1024].copy_(old.weight)
            layer.weight[:,1024:].zero_()
            layer.bias.copy_(old.bias)
        self.rubric_queries.append(layer)
''').body
   method=next(n for n in node.body if getattr(n,'name','')=='trait_state')
   for n in method.body:
    if isinstance(n,ast.Assign) and 'rubric_queries' in ast.unparse(n):
     n.value=ast.parse('self.rubric_queries[index](torch.cat([rubric_vector,roberta_rubric_vector],dim=-1)).reshape(1,1,64)',mode='eval').body
  return node
 def visit_FunctionDef(self,node):
  if node.name=='write_workbook':
   source=ast.parse((ROOT/'scripts/skripsi_e48_sections.py').read_text())
   return next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='write_workbook')
  if node.name=='export_report':
   for n in ast.walk(node):
    if isinstance(n,ast.Dict) and any(isinstance(k,ast.Constant) and k.value=='Skenario' and isinstance(v,ast.Constant) and v.value=='S3' for k,v in zip(n.keys,n.values)):
     for value in n.values:
      for sub in ast.walk(value):
       if isinstance(sub,ast.Subscript) and isinstance(sub.value,ast.Name) and sub.value.id=='cfg':sub.value.id='BASE_CONFIG'
   for i,n in enumerate(node.body):
    if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='save_dual_rubric_vectors':
     node.body[i]=ast.If(test=ast.parse("cfg['scenario']=='S3'",mode='eval').body,body=[n],orelse=[])
   at=next(i for i,n in enumerate(node.body) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and getattr(n.value.func,'id','')=='write_workbook')
   node.body[at:at]=ast.parse("tables04.pop('Baseline Historis',None)").body
  return node

def build():
 original=json.loads(subprocess.check_output(['git','show',PARENT+':skripsi_final/notebook/AES_Dual_Rubrik.ipynb'],cwd=ROOT))
 oldsha=original['metadata']['aes_final']['code_sha256'];cells=[];definitions=[]
 extras=ast.parse((ROOT/'scripts/dual_three_sections.py').read_text());extra={n.name:n for n in extras.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
 def md(text):cells.append({'cell_type':'markdown','metadata':{},'source':text.splitlines(True)})
 def code(text):
  text=black.format_str(text,mode=black.Mode(line_length=100));ast.parse(text)
  cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':text.rstrip().splitlines(True)})
 md('''# AES — S1, S2, S3 — Perbandingan Lengkap

| Skenario | Model | Jalur |
|---|---|---|
| S1 | RoBERTa fine-tuned | vektor768 → MLP256 → empat trait + subtotal |
| S2 | BGE-M3 frozen | vektor1024 → MLP256 → empat trait + subtotal |
| S3 | RoBERTa + BGE-M3 | vektor768 dan proyeksi256 → concat1024 → penilaian |

**Semua skenario dilatih baru**, masing-masing5CV→refit→TEST. Split siswa sama. S1/S2 memakai baselineE47/transferTrial60; S3 memakai E48+dualrubrik denganconcat. Tidak mencarihyperparameterulang.

Khusus S3, rubrik yang sama di-encode BGE1024 dan RoBERTa768 pada jalur terpisah → **concat1792→query64**. RoBERTa rubrik ikutdilatih, BGEfrozen. Tidak membuat teksrubrik/gurubaru. Perlakuandualrubrik tidakditambahkanpadaS1/S2agarbaselineaslinyatetapjelas. Ini perbandingan konfigurasi sistem, bukan isolasi efekfusion saja.

Dua input GitHub otomatis; sumber2690termasuk2nol tetaputuh dan validasi kode memisahkan2pending. Empatmetrik:RMSEskalarubrik0–1/Pearson/QWK/GwetAC2. Total15CV+3refit; waktulebihpanjangdarinotebookS3saja. PilihGPUbaru,Runallberurutan.
''')
 for c in original['cells']:
  s=''.join(c['source'])
  if c['cell_type']=='markdown':
   if s.startswith('## ') and not s.startswith('## Catatan'):
    # Preserve preparatory sections; later sections are shared function definitions.
    title=s.splitlines()[0]
    md(title if title.startswith(tuple(f'## {n}.' for n in range(7,13))) else s)
   continue
  tree=ast.parse(s.replace(oldsha,'__CODE_SHA256__'));first=tree.body[0]
  action=any(isinstance(n,(ast.Assign,ast.Expr,ast.If)) and any(isinstance(x,ast.Call) and getattr(x.func,'id','') in ['run_cross_validation','cached_training','evaluate_saved_model','export_report','package_final_results','predict_answer'] for x in ast.walk(n)) for n in tree.body)
  if action:continue
  names=[n.name for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
  for i,n in enumerate(tree.body):
   if getattr(n,'name','') in extra:tree.body[i]=extra[n.name]
  tree=Update().visit(tree);ast.fix_missing_locations(tree)
  text=ast.unparse(tree)
  if names==['run_cross_validation']:
   text=text.replace("print(f'\\nS3 — RoBERTa + BGE-M3 | CV fold {number}/5')","print(f'\\n{cfg[\"scenario\"]} | CV fold {number}/5')")
  text=text.replace('AES_Skripsi_Dual_Rubrik','AES_Dual_Rubrik_S1S2S3')
  text=text.replace('S3 — RoBERTa + BGE-M3 | Dua representasi rubrik','S1/S2/S3 — konfigurasi bersama')
  text=text.replace("'parent': 'E48_00_control'","'parent': cfg['parent_recipe']")
  if names==['package_final_results']:
   parsed=ast.parse(text);fn=parsed.body[0];fn.args.args.append(ast.arg(arg='scenario'));fn.args.defaults.append(ast.Constant('S3'));text=ast.unparse(parsed)
   text=text.replace("folder / 'AES_Dual_Rubrik_Weights_Index.zip'","folder / f'{scenario}_Weights_Index.zip'")
   text=text.replace('AES_Dual_Rubrik_Report_','{scenario}_Report_').replace('AES_Dual_Rubrik_Weights_','{scenario}_Weights_')
  if names==['download_final_result']:text=text.replace("p.name.startswith('AES_Dual_Rubrik_Report_')","'_Report_' in p.name")
  if 'BASE_CONFIG.update' in text:text=text.replace('new_parameters=49152','new_parameters=196608').replace("rubric_query_combination='sum'","rubric_query_combination='concat_1792_to_64'")
  if 'scenario_settings = pd.DataFrame' in text:text=text.replace("'Dilatih notebook ini': False","'Dilatih notebook ini': True")
  # This alias must point to the new dispatcher, rather than overwrite it with the S3 optimizer.
  text=text.replace('joint_optimizer_groups = e48_optimizer_groups','')
  definitions.append(text)
  code(('# '+names[0].replace('_',' ')+'\n' if names else '')+text)
  if names==['JointEngine']:
   t=ast.unparse(extra['SingleEncoderJoint']);definitions.append(t);code('# Baseline satu encoder, sesuai E47.\n'+t)
 for name in ['joint_optimizer_groups','configure_scenario','comparison_reports']:
  t=ast.unparse(extra[name]);definitions.append(t);code(t)
 md('## 13. Siapkan hasil tiga skenario')
 code("cfg.update(runtime_versions={k:version(k) for k in ['torch','transformers','numpy','pandas']},dataset_sha256=bundle.source_sha256)\nSHARED_CONFIG=dict(cfg)\nRESULTS={}\nARCHIVES={}")
 for scenario,label in [('S1','RoBERTa'),('S2','BGE-M3 frozen'),('S3','Gabungan encoder — dual rubrik concat')]:
  md(f'## {14+len([x for x in ["S1","S2","S3"] if x<scenario])}. {scenario} — {label}\n\nLima CV baru, kemudian refit dan evaluasi. Data TEST tidak memilih epoch.')
  code(f'''cfg_{scenario}=configure_scenario(SHARED_CONFIG,'{scenario}')
DIR_{scenario}=ROOT/('{scenario}_'+identity({{'code':CODE_SHA256,'cfg':cfg_{scenario},'split':split['split_sha256']}})[:16])
DIR_{scenario}.mkdir(parents=True,exist_ok=True)
print('{scenario} — {label}')
result_{scenario}=run_cross_validation(bundle,split,bge,cfg_{scenario},rubric_vectors,DIR_{scenario})
show_result(raw_joint_targets(bundle,result_{scenario}['indices']),result_{scenario}['prediction'],'{scenario} — Hasil OOF')
''')
  md(f'### {scenario} — Refit dan TEST')
  code(f'''print('{scenario} — REFIT | epoch:',result_{scenario}['refit_epochs'])
_,refit_{scenario}=cached_training(DIR_{scenario}/'refit',bundle,split['development'],None,bge,{{**cfg_{scenario},'stage':'REFIT'}},rubric_vectors,result_{scenario}['refit_epochs'],cfg_{scenario}['seed'])
train_{scenario}=evaluate_saved_model('TRAIN_MODEL_FINAL',split['development'],bundle,bge,cfg_{scenario},rubric_vectors,DIR_{scenario})
show_result(raw_joint_targets(bundle,split['development']),train_{scenario},'{scenario} — TRAIN model final (in-sample)')
test_{scenario}=evaluate_saved_model('TEST',split['test'],bundle,bge,cfg_{scenario},rubric_vectors,DIR_{scenario})
show_result(raw_joint_targets(bundle,split['test']),test_{scenario},'{scenario} — TEST final')
ARCHIVES['{scenario}']=export_report(bundle,split,bge,rubric_vectors,cfg_{scenario},result_{scenario},refit_{scenario},train_{scenario},test_{scenario},DIR_{scenario})
RESULTS['{scenario}']={{'cfg':cfg_{scenario},'folder':DIR_{scenario}}}
''')
 md('## 17. Perbandingan dan download\n\nSetiap skenario memiliki Excel04/05 sendiri. Perbandingan hanya dari hasil running baru, bukan tabel historis.')
 code("comparison=comparison_reports(ARCHIVES,ROOT/'perbandingan')\ndownload_paths=[]\nfor scenario,archive in ARCHIVES.items():\n    download_paths.extend(package_final_results(archive,scenario=scenario))\ndownload_paths.append(comparison)\ndownload_final_result(download_paths)")
 md('## 18. Prediksi baru — tiga skenario')
 code("SOAL=''\nKUNCI_JAWABAN=''\nJAWABAN_SISWA=''\nif all(t.strip() for t in [SOAL,KUNCI_JAWABAN,JAWABAN_SISWA]):\n    for scenario,record in RESULTS.items():\n        print(scenario)\n        display(predict_answer(SOAL,KUNCI_JAWABAN,JAWABAN_SISWA,record['cfg'],rubric_vectors,record['folder']))\nelse:print('Opsional: isi tiga teks dan ulang section ini untuk prediksi baru.')")
 md('''## 19. Referensi metode
RoBERTa: Liu dkk.(2019), arXiv:1907.11692. BGE-M3: Chen dkk.(2024), arXiv:2402.03216. Attention: Vaswani dkk.(2017), arXiv:1706.03762. ScalarMix: Peters dkk.(2018), ELMo. AdamW: Loshchilov dan Hutter(2019), ICLR. QWK: Cohen(1968); Gwet AC2: Gwet(2014). TransferTrial60 berasal dari HPO S3 E17E menggunakan OptunaTPE, bukan HPO independen S1/S2. Fusionrubrikconcat1792→64 adalah adaptasi lokal, bukan klaim replikasi penuh atau keunggulanterbukti dari paper. Holdout sudahdigunakanhistoris; hasilbaru eksploratif.\n''')
 cells=multi_process_layout(cells)
 canonical='\n\n'.join(''.join(c['source']).rstrip() for c in cells if c['cell_type']=='code');fingerprint=hashlib.sha256(canonical.encode()).hexdigest()
 for i,c in enumerate(cells):
  c['id']=f'three-{i:03d}'
  if c['cell_type']=='code':c['source']=[s.replace('__CODE_SHA256__',fingerprint) for s in c['source']]
 original['cells']=cells;original['metadata']['colab']['name']=NAME
 original['metadata']['aes_final'].update(code_sha256=fingerprint,parent=PARENT,scenarios_trained=['S1','S2','S3'],cv_fits=15,refit_fits=3,test_evaluations=3,new_parameters=196608,variant='S1S2S3_S3_rubric_concat')
 (ROOT/'skripsi_final/notebook'/NAME).write_text(json.dumps(original,ensure_ascii=False,indent=1)+'\n')
 # Only definitions/settings, excluding preparatory execution cells, form the importable runtime.
 base=[]
 for text in definitions:
  tree=ast.parse(text)
  for n in tree.body:
   if isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef,ast.ClassDef)):base.append(ast.unparse(n))
   elif isinstance(n,ast.Assign) and not any(isinstance(x,ast.Call) and getattr(x.func,'id','') in ['download_inputs','validate_dataset','make_joint_split','tokenizer','rubric_excel_descriptors','read_rubric_descriptors','bge_features','rubric_bge_features'] for x in ast.walk(n)):
    if not any(isinstance(t,ast.Name) and t.id in ['ROOT','cfg','roberta_tokenizer','rubric_texts','rubric_hash','bge','rubric_vectors'] for t in n.targets):base.append(ast.unparse(n))
   elif isinstance(n,ast.Expr) and 'configure_text_only_transformers()'==ast.unparse(n):base.append(ast.unparse(n))
   elif isinstance(n,ast.Expr) and ast.unparse(n).startswith('BASE_CONFIG.update'):base.append(ast.unparse(n))
 runtime='\n\n'.join(base).replace('__CODE_SHA256__',fingerprint)
 (ROOT/'scripts/dual_three.py').write_text(black.format_str(runtime,mode=black.Mode(line_length=100)))
 print('Built',len(cells),'cells;',sum(c['cell_type']=='code' for c in cells),'code;',fingerprint)

if __name__=='__main__':build()
