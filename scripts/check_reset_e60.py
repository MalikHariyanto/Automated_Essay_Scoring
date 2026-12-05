"""Meaningful E60 checks: synthetic encoders, real input contracts, isolation, reconstruction. No research run."""
import ast,builtins,hashlib,io,json,os,re,subprocess,symtable,sys,tempfile,zipfile
from pathlib import Path
from types import ModuleType,SimpleNamespace
from copy import deepcopy
os.environ.update(USE_TF='0',USE_FLAX='0',USE_TORCH='1',HF_HOME='/tmp/e60-test-hf')
import nbformat,numpy as np,torch
from openpyxl import load_workbook
from check_reset_e59 import TinyEncoder,Tok,tiny_encoder,raises
ROOT=Path(__file__).resolve().parents[1]
NAME='AES_Reset_E60_S3_E48_Learned_Exemplar_Matching_Org_Lang.ipynb'

def main():
 nb=json.loads((ROOT/'notebooks/multitrait_reset'/NAME).read_text());nbformat.validate(nbformat.from_dict(nb))
 assert (ROOT/'notebooks/multitrait_reset'/NAME).read_bytes()==(ROOT/'eksperimen/03_tiga_input_multi_trait/notebooks'/NAME).read_bytes()
 fp=nb['metadata']['aes_standalone']['code_sha256'];roles={}
 for c in nb['cells']:
  if c['cell_type']!='code':continue
  assert c['outputs']==[] and c['execution_count'] is None
  role=c['metadata']['aes_multitrait_role'];assert role not in roles
  roles[role]=''.join(c['source']);ast.parse(roles[role])
 combined='\n'.join(roles.values())
 assert hashlib.sha256(combined.replace(fp,'__E60_NOTEBOOK_CODE_SHA256__').encode()).hexdigest()==fp
 assert not any(t in combined for t in ['drive.mount','files.upload','DEVICE =','level_residuals','LevelContrast','level_vectors'])
 assert roles['run_cv'].count('run_e60_cv(')==1 and roles['final_refit_test'].count('final_e60_test(')==1
 symbols=symtable.symtable(combined,'E60','exec');defined=set(symbols.get_identifiers())|set(dir(builtins));missing=set()
 def visit(table):
  for s in table.get_symbols():
   if s.is_referenced() and s.is_global() and s.get_name() not in defined:missing.add(s.get_name())
  for c in table.get_children():visit(c)
 visit(symbols);assert not missing,missing
 skip={'dependency_setup','e60_settings','download_inputs','read_inputs','prepare','frozen_features','rubric_features','run_cv','lock_selection','final_refit_test','build_reports','package_results','automatic_download'}
 ns={'__name__':'e60_check'}
 for role,src in roles.items():
  if role not in skip:exec(compile(src,role,'exec'),ns)
 torch.set_num_threads(2)
 node=next(n for n in ast.parse(roles['prepare']).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='E48_CONTROL_CFG')
 base=ast.literal_eval(node.value)
 e48=json.loads((ROOT/'eksperimen/03_tiga_input_multi_trait/output/checkpoints/E48.json').read_text())
 expected=next(r['config'] for r in e48['candidate_configurations'] if r['candidate']=='E48_00_control').copy();expected.pop('optuna_version',None);assert base==expected
 print('PASS notebook schema/native globals/fingerprint, one S3, exact E48 recipe, no E59 treatment or manual device')
 with tempfile.TemporaryDirectory(prefix='e60-check-') as tmp:
  root=Path(tmp);ns['INPUT_DIR']=root/'inputs';ns['INPUT_DIR'].mkdir();ns['DATASET_PATH']=ns['RUBRIC_PATH']=''
  exec(roles['download_inputs'],ns)
  actual=ns['read_joint_data'](ns['dataset_path'],ns['DATASET_SHA256']);actualsplit=ns['make_joint_split'](actual)
  assert actualsplit['split_sha256']=='180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc'
  texts=ns['rubric_excel_descriptors'](ns['rubric_path'].read_bytes())
  _,rh=ns['read_rubric_descriptors'](None,'Rubrik guru unggahan; SHA256:'+ns['digest'](ns['rubric_path']),texts);assert rh==base['rubric_descriptors_sha256']
  ns['encoder']=tiny_encoder;ns['tokenizer']=lambda *a,**kw:Tok()
  cfg=ns['config']({**base,'device':'auto','scenario':'S3','candidate':'E60_S3_Learned_Exemplar_Matching','output':str(root/'cache'),
   'epochs':1,'effective_batch':8,'micro_batch':1,'roberta_max_length':64,'bge_max_length':128,'roberta_overlap':4,'bge_overlap':4,
   'context_max_tokens':16,'question_max_tokens':8,'selection_criterion':'minimum pooled NRMSE5 active E48','exemplar_per_level':3,
   'rubric_texts':texts,'development_indices':actualsplit['development']})
  # Actual data: changing ALL non-TRAIN labels must not alter reference selection/forward inputs.
  torch.manual_seed(43);real_features=torch.nn.functional.normalize(torch.randn(len(actual.rows),1024),dim=1)
  part=actualsplit['folds'][0];bank=ns['ExemplarBank'](actual,real_features,part['train'],cfg)
  ids=part['train'][:3]+part['validation'][:5]
  before=bank.lookup(ids)
  changed=deepcopy(actual);not_train=sorted(set(range(len(actual.rows)))-set(part['train']));changed.y[not_train]=99
  other=ns['ExemplarBank'](changed,real_features,part['train'],cfg);after=other.lookup(ids)
  assert all(torch.equal(a,b) for a,b in zip(before,after))
  memory=bank.audit_arrays();np.savez_compressed(root/'memory.npz',**memory)
  audit=ns['exemplar_audit_table'](root/'memory.npz',actual,'DIAGNOSTIC');assert audit and all(r['different_connected_group'] for r in audit)
  raises(lambda:ns['ExemplarBank'](actual,real_features,actualsplit['test'],cfg))
  print('PASS real GitHub SHA/rubric/split; TRAIN-only labels; poison validation/TEST labels invariance; group/self/question isolation')
  rows=[];labels=[]
  for student in range(8):
   for question in range(1,11):
    rows.append({'row_id':f'fixture-{student}-{question}','student':f's{student}','school':'fixture','response_number':str(question),
      'question':f'Pertanyaan tema {question}','reference':f'Referensi pokok {question}',
      'text':f'Jawaban murid {student} kalimat {question}','raw_text':f'Jawaban murid {student} kalimat {question}'})
    labels.append([1+(student+question)%4,1+(student+question)%2,1+(student+question//2)%2,1+(student+question//3)%2])
  bundle=ns['Bundle'](rows,np.array(labels,np.float32),np.repeat(np.arange(8),10),'fixture_only',{'excluded_zero_answers':[],'students_retained':8})
  split=ns['make_joint_split'](bundle);cfg['development_indices']=split['development']
  ns['seed_everything'](12);bge=torch.nn.functional.normalize(torch.randn(len(rows),1024),dim=1);rubric=torch.nn.functional.normalize(torch.randn(4,1024),dim=1)
  bank=ns['ExemplarBank'](bundle,bge,split['folds'][0]['train'],cfg)
  ns['seed_everything'](44);original=ns['FusionJoint'](tiny_encoder(cfg,'roberta'),cfg,rubric);rng=torch.random.get_rng_state().clone()
  ns['seed_everything'](44);model=ns['make_joint_model'](cfg,rubric);assert torch.equal(rng,torch.random.get_rng_state())
  for name,value in original.state_dict().items():assert torch.equal(value,model.state_dict()[name]),name
  extras=set(dict(model.named_parameters()))-set(dict(original.named_parameters()));assert all(n.startswith('head.exemplar_matchers.') for n in extras)
  assert sum(dict(model.named_parameters())[n].numel() for n in extras)==319872
  ids=split['folds'][0]['train'][:3];a=ns['JointEngine'](original,bundle,bge,cfg,Tok());e=ns['ExemplarEngine'](model,bundle,bge,cfg,Tok(),bank)
  ns['seed_everything'](55);p=a.forward(ids);rng=torch.random.get_rng_state().clone()
  ns['seed_everything'](55);q=e.forward(ids);assert torch.equal(p,q) and torch.equal(rng,torch.random.get_rng_state())
  def rates(m):return {id(p):(g['name'],g['lr']) for g in ns['joint_optimizer_groups'](m,cfg) for p in g['params']}
  om,nm=rates(original),rates(model)
  for name,p in original.named_parameters():assert om[id(p)]==nm[id(dict(model.named_parameters())[name])]
  assert all(nm[id(dict(model.named_parameters())[n])]==('head',cfg['s3_mlp_lr']) for n in extras)
  # Both levels are not always available in the tiny fixture; check explicit complete references for gradient coverage.
  matcher=model.head.exemplar_matchers['organisasi'];fusion=torch.randn(2,1024);refs=torch.randn(2,2,3,1024);mask=torch.ones(2,2,3,dtype=torch.bool)
  matcher(fusion,refs,mask).sum().backward();assert matcher.residual.weight.grad.abs().sum()>0
  torch.nn.init.normal_(matcher.residual.weight,std=.01);matcher.zero_grad();matcher(fusion,refs,mask).square().sum().backward()
  assert all(p.grad is not None and p.grad.abs().sum()>0 for p in matcher.parameters())
  missing=mask.clone();missing[:,0]=False;assert torch.equal(matcher(fusion,refs,missing),torch.zeros(2,64))
  assert not torch.allclose(matcher(fusion,refs,mask),matcher(fusion,refs.flip(1),mask))
  del original,model,a,e,p,q;ns['release']()
  print('PASS E48 init/RNG/forward identity; old LR groups unchanged; 319872 new parameters; all comparator gradients; missing-level neutral residual')
  r=ns['report_metric'](np.array([1.,4.]),np.array([1.3,3.7]),1,4)
  assert abs(r['RMSE_raw']-.3)<1e-12 and abs(r['NRMSE']-.075)<1e-12 and abs(r['NRMSE_active']-.1)<1e-12
  output=root/'run';output.mkdir();ns['dump'](output/'split.json',split);ns['persist_bge_for_audit'](bge,bundle,output)
  cfg['frozen_bge_sha256']=ns['digest'](output/'frozen_bge_for_audit.npz')
  calls={'fit':0,'test':0};fit=ns['train_joint'];predict=ns['ExemplarEngine'].predict
  def countedfit(*args,**kw):calls['fit']+=1;return fit(*args,**kw)
  def countedpredict(self,indices):
   if list(indices)==split['test']:calls['test']+=1
   return predict(self,indices)
  ns['train_joint']=countedfit;ns['ExemplarEngine'].predict=countedpredict
  result=ns['run_e60_cv'](bundle,split,bge,cfg,rubric,output);seal=ns['lock_e60'](result,split,output)
  values=ns['final_e60_test'](bundle,split,bge,result,rubric,output,seal);assert calls=={'fit':6,'test':1},calls
  assert np.array_equal(values,ns['final_e60_test'](bundle,split,bge,result,rubric,output,seal));ns['run_e60_cv'](bundle,split,bge,cfg,rubric,output);assert calls=={'fit':6,'test':1}
  assert all(v>0 for v in json.loads((output/cfg['candidate']/'refit'/'complete.json').read_text())['info']['exemplar_residual_weight_norms'].values())
  t4,t5,meta=ns['e60_report'](bundle,split,result,seal,output,values)
  assert len(t5['CV Mean SD'])==32 and len(t5['Audit Referensi TRAIN'])>0
  # Mean/SD must be reconstructed independently from per-fold metrics.
  for row in t5['CV Mean SD'].to_dict('records'):
   vals=[ns['metric_table'](ns['raw_joint_targets'](bundle,f['indices']),f['prediction']).set_index('output').loc[row['trait'],row['metric']] for f in result['folds']]
   vals=np.array(vals,dtype=float);vals=vals[np.isfinite(vals)]
   if len(vals):assert np.isclose(row['mean'],vals.mean()) and np.isclose(row['SD'],vals.std(ddof=1))
  archive=ns['package_e60_results'](t4,t5,meta,result,output)
  with zipfile.ZipFile(archive) as z:
   assert z.testzip() is None
   assert all(any(n.endswith('/'+file) for n in z.namelist()) for file in ['model_final_ema.pt','test_exemplar_audit.npz','cv_fold_1_exemplar_audit.npz','frozen_bge_for_audit.npz'])
   book=load_workbook(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith('04_Prediksi_dan_Evaluasi.xlsx')))),data_only=True)
   ws=book['Prediksi per Jawaban'];headers={c.value:c.column for c in ws[1]};checked=0
   for row in ws.iter_rows(min_row=2):
    for name in ('isi','organisasi','kebahasaan','mekanik'):
     if row[headers[name+'_benar_kategori']-1].value is False:
      assert row[headers[name+'_prediksi']-1].font.bold and row[headers['jawaban_siswa']-1].font.bold;checked+=1
   assert checked>0;book.close()
  old=result['prediction'][0,0];result['prediction'][0,0]+=.01;raises(lambda:ns['verify_e60_seal'](result,split,output,seal));result['prediction'][0,0]=old
  print('PASS 5CV + one refit/TEST, trained EMA reload, sealed reuse, independent fold mean/SD, normalized metrics, bold errors, private audit ZIP')
  # A real >30MB archive verifies the exact decimal upload cap, balancing, CRC, reassembly and corruption rejection.
  big=root/'large'/'fixture.zip';big.parent.mkdir()
  with zipfile.ZipFile(big,'w',compression=zipfile.ZIP_STORED) as z:z.writestr('fixture.bin',b'x'*61_000_000)
  parts=ns['split_e60_upload'](big);assert len(parts)==3 and all(p.stat().st_size<=30_000_000 for p in parts)
  sizes=[p.stat().st_size for p in parts];assert max(sizes)-min(sizes)<=1,sizes
  assert parts==ns['split_e60_upload'](big)
  script=parts[0].parent/'gabungkan_hasil_e60.py';subprocess.run([sys.executable,str(script)],check=True,capture_output=True)
  reconstructed=parts[0].parent/big.name;assert ns['digest'](reconstructed)==ns['digest'](big)
  reconstructed.unlink();missing=parts[-1];renamed=missing.with_suffix('.hidden');missing.rename(renamed)
  assert subprocess.run([sys.executable,str(script)],capture_output=True).returncode!=0;renamed.rename(missing)
  with zipfile.ZipFile(parts[-1],'a') as z:z.writestr('REASSEMBLY_MANIFEST.json','{}')
  assert subprocess.run([sys.executable,str(script)],capture_output=True).returncode!=0
  print('PASS >30MB balanced independent ZIPs, exact byte reconstruction, reusable partitions, missing/mixed-run rejection')
  # Run every notebook code cell in order, substituting ONLY explicitly synthetic data/encoders, not production logic.
  ns['ExemplarEngine'].predict=predict;ns2={'__name__':'e60_native_check'};downloads=[];saved_google=sys.modules.get('google.colab')
  fake=ModuleType('google.colab');fake.files=SimpleNamespace(download=lambda p:downloads.append(p));sys.modules['google.colab']=fake
  cwd=Path.cwd();os.chdir(root)
  try:
   for c in nb['cells']:
    if c['cell_type']!='code':continue
    role=c['metadata']['aes_multitrait_role'];src=''.join(c['source'])
    if role=='read_inputs':ns2['read_joint_data']=lambda *a:bundle
    if role=='prepare':
     src=src.replace("if split['split_sha256'] != '180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc':","if False:")
     src+=f"\nBASE_CFG.update({{k:v for k,v in {cfg!r}.items() if k not in ('output','development_indices','frozen_bge_sha256')}})\nBASE_CFG['development_indices']=split['development']\n"
    if role=='frozen_features':ns2['bge_features']=lambda *a:bge
    if role=='rubric_features':ns2['rubric_bge_features']=lambda *a:rubric
    exec(compile(src,role,'exec'),ns2)
    if role=='encoder_helpers':ns2['encoder']=tiny_encoder;ns2['tokenizer']=lambda *a,**kw:Tok()
   assert len(downloads)==len(ns2['upload_paths']) and all(Path(p).is_file() and Path(p).stat().st_size<=30_000_000 for p in downloads)
  finally:
   os.chdir(cwd)
   if saved_google is None:sys.modules.pop('google.colab',None)
   else:sys.modules['google.colab']=saved_google
  print('PASS ALL native code cells Run all through real report/export/partition logic and simulated Colab downloads')
 print('ALL E60 CHECKS PASSED; fixture encoders only, no pretrained research performance claimed.')
if __name__=='__main__':main()
