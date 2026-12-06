"""E61 protocol parity checks: real source contracts, synthetic encoders, complete native notebook."""
import ast,builtins,hashlib,io,json,os,re,subprocess,symtable,sys,tempfile,zipfile
from pathlib import Path
from types import ModuleType,SimpleNamespace
os.environ.update(USE_TF='0',USE_FLAX='0',USE_TORCH='1',HF_HOME='/tmp/e61-test-hf')
import nbformat,numpy as np,torch
from openpyxl import load_workbook
from check_reset_e59 import TinyEncoder,Tok,tiny_encoder,raises
ROOT=Path(__file__).resolve().parents[1]
NAME='AES_Reset_E61_S3_E48_Refit_Horizon_Parity.ipynb'

def main():
 nb=json.loads((ROOT/'notebooks/multitrait_reset'/NAME).read_text());nbformat.validate(nbformat.from_dict(nb))
 assert (ROOT/'notebooks/multitrait_reset'/NAME).read_bytes()==(ROOT/'eksperimen/03_tiga_input_multi_trait/notebooks'/NAME).read_bytes()
 roles={}
 for c in nb['cells']:
  if c['cell_type']!='code':continue
  assert c['outputs']==[] and c['execution_count'] is None
  role=c['metadata']['aes_multitrait_role'];assert role not in roles
  roles[role]=''.join(c['source']);ast.parse(roles[role])
 code='\n'.join(roles.values());fp=nb['metadata']['aes_standalone']['code_sha256']
 assert hashlib.sha256(code.replace(fp,'__E61_NOTEBOOK_CODE_SHA256__').encode()).hexdigest()==fp
 assert not any(t in code for t in ['Exemplar','level_residuals','LRO_WEIGHT','SIL_WEIGHT','DEVICE =','files.upload','drive.mount'])
 assert roles['run_cv'].count('run_e61_cv(')==1 and roles['final_refit_test'].count('final_e61_test(')==1
 symbols=symtable.symtable(code,'E61','exec');defined=set(symbols.get_identifiers())|set(dir(builtins));missing=set()
 def visit(t):
  for s in t.get_symbols():
   if s.is_referenced() and s.is_global() and s.get_name() not in defined:missing.add(s.get_name())
  for c in t.get_children():visit(c)
 visit(symbols);assert not missing,missing
 skip={'dependency_setup','e61_settings','download_inputs','read_inputs','prepare','frozen_features','rubric_features','run_cv','lock_selection','final_refit_test','build_reports','package_results','automatic_download'}
 ns={'__name__':'e61_check'}
 for role,s in roles.items():
  if role not in skip:exec(compile(s,role,'exec'),ns)
 torch.set_num_threads(2)
 n=next(n for n in ast.parse(roles['prepare']).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='E48_CONTROL_CFG');base=ast.literal_eval(n.value)
 ctrl=json.loads((ROOT/'eksperimen/03_tiga_input_multi_trait/output/checkpoints/E48.json').read_text());expected=next(r['config'] for r in ctrl['candidate_configurations'] if r['candidate']=='E48_00_control').copy();expected.pop('optuna_version',None);assert base==expected
 print('PASS schema/fingerprint/native globals/one S3/no manual device/exact E48 original recipe')
 with tempfile.TemporaryDirectory(prefix='e61-check-') as tmp:
  root=Path(tmp);ns['INPUT_DIR']=root/'inputs';ns['INPUT_DIR'].mkdir();ns['DATASET_PATH']=ns['RUBRIC_PATH']=''
  exec(roles['download_inputs'],ns);actual=ns['read_joint_data'](ns['dataset_path'],ns['DATASET_SHA256']);s=ns['make_joint_split'](actual)
  assert s['split_sha256']=='180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc'
  texts=ns['rubric_excel_descriptors'](ns['rubric_path'].read_bytes());_,rh=ns['read_rubric_descriptors'](None,'Rubrik guru unggahan; SHA256:'+ns['digest'](ns['rubric_path']),texts);assert rh==base['rubric_descriptors_sha256']
  ns['encoder']=tiny_encoder;ns['tokenizer']=lambda *a,**kw:Tok()
  cfg=ns['config']({**base,'device':'auto','scenario':'S3','candidate':'E61_S3_E48_Refit_Horizon_Parity','output':str(root/'cache'),
    'epochs':1,'effective_batch':8,'micro_batch':1,'roberta_max_length':64,'bge_max_length':128,'roberta_overlap':4,'bge_overlap':4,
    'context_max_tokens':16,'question_max_tokens':8,'rubric_texts':texts,'selection_criterion':'minimum pooled NRMSE5 active E48'})
  rows=[];labels=[]
  for student in range(8):
   for question in range(1,11):
    rows.append({'row_id':f'fixture-{student}-{question}','student':f's{student}','school':'fixture','response_number':str(question),'question':f'Pertanyaan tema {question}','reference':f'Referensi pokok {question}','text':f'Jawaban murid {student} kalimat {question}','raw_text':f'Jawaban murid {student} kalimat {question}'})
    labels.append([1+(student+question)%4,1+(student+question)%2,1+(student+question//2)%2,1+(student+question//3)%2])
  bundle=ns['Bundle'](rows,np.array(labels,np.float32),np.repeat(np.arange(8),10),'fixture_only',{'excluded_zero_answers':[],'students_retained':8});split=ns['make_joint_split'](bundle);cfg['development_indices']=split['development']
  ns['seed_everything'](12);bge=torch.nn.functional.normalize(torch.randn(80,1024),dim=1);rubric=torch.nn.functional.normalize(torch.randn(4,1024),dim=1)
  ns['seed_everything'](44);a=ns['FusionJoint'](tiny_encoder(cfg,'roberta'),cfg,rubric);rng=torch.random.get_rng_state().clone();ns['seed_everything'](44);b=ns['make_joint_model'](cfg,rubric);assert torch.equal(rng,torch.random.get_rng_state())
  assert set(a.state_dict())==set(b.state_dict()) and all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
  ea=ns['JointEngine'](a,bundle,bge,cfg,Tok());eb=ns['JointEngine'](b,bundle,bge,cfg,Tok());ids=split['folds'][0]['train'][:3]
  ns['seed_everything'](55);p=ea.forward(ids);rng=torch.random.get_rng_state().clone();ns['seed_everything'](55);q=eb.forward(ids);assert torch.equal(p,q) and torch.equal(rng,torch.random.get_rng_state())
  del a,b,ea,eb,p,q;ns['release']()
  # Execute E48 original train_joint against the SAME synthetic encoder/data to prove CV-update parity.
  original=json.loads((ROOT/'notebooks/multitrait_reset/AES_Reset_E48_S3_Bayesian_MultiTrait_Total_GPU.ipynb').read_text());src='\n'.join(''.join(c['source']) for c in original['cells'] if c['cell_type']=='code');old=next(n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name=='train_joint')
  original_defs={n.name:n for n in ast.parse(src).body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
  current_defs={n.name:n for n in ast.parse(code).body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
  for name in ['ScalarMix','PromptAwareHeads','MultiTraitModel','JointEngine','WeightEMA','optimizer_groups','organization_loss_weights','joint_loss','e48_optimizer_groups']:
   assert ast.dump(original_defs[name],include_attributes=False)==ast.dump(current_defs[name],include_attributes=False),name
  # E48's optional LoRA branch is inactive for the selected control (lora=False).
  assert base['lora'] is False
  class ActiveControl(ast.NodeTransformer):
   def visit_If(self,node):
    test=node.test
    if isinstance(test,ast.Subscript) and isinstance(test.value,ast.Name) and test.value.id=='cfg' and isinstance(test.slice,ast.Constant) and test.slice.value=='lora':return []
    return self.generic_visit(node)
  control_model=ActiveControl().visit(original_defs['FusionJoint'])
  assert ast.dump(control_model,include_attributes=False)==ast.dump(current_defs['FusionJoint'],include_attributes=False)
  oldns=dict(ns);exec(ast.get_source_segment(src,old),oldns)
  train,val=split['folds'][0]['train'],split['folds'][0]['validation']
  state,p,info,_=ns['train_joint'](bundle,train,val,bge,cfg,rubric,1,44);oldstate,oldp,oldinfo=oldns['train_joint'](bundle,train,val,bge,cfg,rubric,1,44)
  assert np.array_equal(p,oldp) and all(torch.equal(v,oldstate[k]) for k,v in state.items())
  assert info['history'][0]['learning_rates_end']==oldinfo['history'][0]['learning_rates_end']
  # Same epoch count, but E61 refit uses the configured CV maximum rather than restarting a short decay.
  longer={**cfg,'epochs':3};newstate,_,newinfo,_=ns['train_joint'](bundle,split['development'],None,bge,longer,rubric,1,44);oldstate,_,oldinfo=oldns['train_joint'](bundle,split['development'],None,bge,longer,rubric,1,44)
  assert newinfo['scheduler_horizon_epochs']==3 and newinfo['actual_fit_budget_epochs']==1
  assert newinfo['history'][-1]['learning_rates_end']['roberta']>0 and oldinfo['history'][-1]['learning_rates_end']['roberta']==0
  assert any(not torch.equal(v,oldstate[k]) for k,v in newstate.items())
  raises(lambda:ns['train_joint'](bundle,split['development'],None,bge,cfg,rubric,2,44))
  print('PASS real GitHub contracts, exact E48 init/forward/CV final weights+predictions+LR; refit horizon changes ONLY intended schedule')
  output=root/'run';output.mkdir();ns['dump'](output/'split.json',split);ns['persist_bge_for_audit'](bge,bundle,output);cfg['frozen_bge_sha256']=ns['digest'](output/'frozen_bge_for_audit.npz')
  calls={'fit':0,'test':0};fit=ns['train_joint'];predict=ns['JointEngine'].predict
  def countedfit(*a,**kw):calls['fit']+=1;return fit(*a,**kw)
  def countedpredict(self,ix):
   if list(ix)==split['test']:calls['test']+=1
   return predict(self,ix)
  ns['train_joint']=countedfit;ns['JointEngine'].predict=countedpredict
  result=ns['run_e61_cv'](bundle,split,bge,cfg,rubric,output);seal=ns['lock_e61'](result,split,output);values=ns['final_e61_test'](bundle,split,bge,result,rubric,output,seal);assert calls=={'fit':6,'test':1}
  assert np.array_equal(values,ns['final_e61_test'](bundle,split,bge,result,rubric,output,seal));ns['run_e61_cv'](bundle,split,bge,cfg,rubric,output);assert calls=={'fit':6,'test':1}
  t4,t5,meta=ns['e61_report'](bundle,split,result,seal,output,values);assert len(t5['CV Mean SD'])==32 and len(t5['Scheduler Refit vs CV'])==6
  archive=ns['package_e61_results'](t4,t5,meta,result,output)
  with zipfile.ZipFile(archive) as z:
   assert z.testzip() is None
   assert any(p.endswith('model_final_ema.pt') for p in z.namelist())
   book=load_workbook(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith('04_Prediksi_dan_Evaluasi.xlsx')))),data_only=True)
   ws=book['Prediksi per Jawaban'];h={c.value:c.column for c in ws[1]};checked=0
   for row in ws.iter_rows(min_row=2):
    for name in ['isi','organisasi','kebahasaan','mekanik']:
     if row[h[name+'_benar_kategori']-1].value is False:assert row[h[name+'_prediksi']-1].font.bold and row[h['jawaban_siswa']-1].font.bold;checked+=1
   assert checked;book.close()
  r=ns['report_metric'](np.array([1.,4.]),np.array([1.3,3.7]),1,4);assert np.isclose(r['NRMSE'],.075) and np.isclose(r['RMSE_raw'],.3)
  old=result['prediction'][0,0];result['prediction'][0,0]+=.01;raises(lambda:ns['verify_e61_seal'](result,split,output,seal));result['prediction'][0,0]=old
  big=root/'large'/'fixture.zip';big.parent.mkdir()
  with zipfile.ZipFile(big,'w',compression=zipfile.ZIP_STORED) as z:z.writestr('fixture.bin',b'x'*61_000_000)
  parts=ns['split_e61_upload'](big);assert len(parts)==3 and max(p.stat().st_size for p in parts)<=30_000_000
  assert max(p.stat().st_size for p in parts)-min(p.stat().st_size for p in parts)<=1
  subprocess.run([sys.executable,str(parts[0].parent/'gabungkan_hasil_e61.py')],check=True,capture_output=True)
  assert ns['digest'](parts[0].parent/big.name)==ns['digest'](big)
  print('PASS six fits/one TEST, sealed cache, metrics/CV meanSD, bold/readback ZIP, balanced61MB packaging and exact reconstruction')
  ns['JointEngine'].predict=predict;ns2={'__name__':'e61_native'};downloads=[];saved=sys.modules.get('google.colab');fake=ModuleType('google.colab');fake.files=SimpleNamespace(download=lambda p:downloads.append(p));sys.modules['google.colab']=fake;cwd=Path.cwd();os.chdir(root)
  try:
   for c in nb['cells']:
    if c['cell_type']!='code':continue
    role=c['metadata']['aes_multitrait_role'];s=''.join(c['source'])
    if role=='read_inputs':ns2['read_joint_data']=lambda *a:bundle
    if role=='prepare':
     s=s.replace("if split['split_sha256'] != '180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc':","if False:")
     s+=f"\nBASE_CFG.update({{k:v for k,v in {cfg!r}.items() if k not in ('output','development_indices','frozen_bge_sha256')}})\nBASE_CFG['development_indices']=split['development']\n"
    if role=='frozen_features':ns2['bge_features']=lambda *a:bge
    if role=='rubric_features':ns2['rubric_bge_features']=lambda *a:rubric
    exec(compile(s,role,'exec'),ns2)
    if role=='encoder_helpers':ns2['encoder']=tiny_encoder;ns2['tokenizer']=lambda *a,**kw:Tok()
   assert len(downloads)==len(ns2['upload_paths']) and all(Path(p).is_file() and Path(p).stat().st_size<=30_000_000 for p in downloads)
  finally:
   os.chdir(cwd)
   if saved is None:sys.modules.pop('google.colab',None)
   else:sys.modules['google.colab']=saved
  print('PASS all native notebook cells Run all through export, split and simulated Colab downloads')
 print('ALL E61 CHECKS PASSED; synthetic encoders only, no research score improvement claimed.')
if __name__=='__main__':main()
