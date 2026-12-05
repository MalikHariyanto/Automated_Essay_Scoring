"""Meaningful technical checks; random encoder/fixture results are not AES research results."""
import ast,builtins,hashlib,io,json,os,re,subprocess,symtable,sys,tempfile,zipfile
from pathlib import Path
from types import ModuleType,SimpleNamespace
from copy import deepcopy
os.environ.update(USE_TF='0',USE_FLAX='0',USE_TORCH='1',HF_HOME='/tmp/orglang-b-tests-hf')
import nbformat,numpy as np,torch
from openpyxl import load_workbook
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from check_reset_e59 import TinyEncoder,Tok,tiny_encoder,raises
NAME='AES_Research_B_S3_E48_Trait_GAT_Org_Lang.ipynb'

def main():
 nb=json.loads((HERE/NAME).read_text());nbformat.validate(nbformat.from_dict(nb));fp=nb['metadata']['aes_standalone']['code_sha256']
 roles={c['metadata']['aes_multitrait_role']:''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'}
 combined='\n'.join(roles.values())
 assert hashlib.sha256(combined.replace(fp,'__RESEARCH_B_GRAPH_CODE_SHA256__').encode()).hexdigest()==fp
 assert not any(x in combined for x in ['files.upload','drive.mount','DEVICE =','LevelContrast','level_vectors','ExemplarBank'])
 assert roles['run_cv'].count('run_bgraph_cv(')==1 and roles['final_refit_test'].count('final_bgraph_test(')==1
 symbols=symtable.symtable(combined,'native','exec');defined={s.get_name() for s in symbols.get_symbols() if s.is_assigned() or s.is_imported()}|set(dir(builtins));missing=set()
 def visit(t):
  for s in t.get_symbols():
   if s.is_referenced() and s.is_global() and s.get_name() not in defined:missing.add(s.get_name())
  for c in t.get_children():visit(c)
 visit(symbols);assert not missing,missing
 skip={'dependency_setup','research_b_settings','download_inputs','read_inputs','prepare','frozen_features','rubric_features','run_cv','lock_selection','final_refit_test','build_reports','package_results','automatic_download'}
 ns={'__name__':'research_b_check'}
 for role,source in roles.items():
  if role not in skip:exec(compile(source,role,'exec'),ns)
 torch.set_num_threads(2)
 node=next(n for n in ast.parse(roles['prepare']).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='E48_CONTROL_CFG')
 base=ast.literal_eval(node.value)
 control=json.loads((ROOT/'eksperimen/03_tiga_input_multi_trait/output/checkpoints/E48.json').read_text())
 expected=next(r['config'] for r in control['candidate_configurations'] if r['candidate']=='E48_00_control').copy();expected.pop('optuna_version',None);assert base==expected
 # Dense layer agrees with an explicit per-target/per-source loop and is node-permutation equivariant.
 layer=ns['DenseTraitGAT']();nodes=torch.randn(2,4,64);got=layer(nodes)
 z=layer.weight(nodes).reshape(2,4,4,16);manual=torch.zeros_like(z)
 for b in range(2):
  for i in range(4):
   for h in range(4):
    logits=torch.stack([torch.nn.functional.leaky_relu((z[b,i,h]*layer.target[h]).sum()+(z[b,j,h]*layer.source[h]).sum(),.2) for j in range(4)])
    manual[b,i,h]=sum(a*z[b,j,h] for j,a in enumerate(logits.softmax(0)))
 assert torch.allclose(got,manual.reshape(2,4,64)+layer.bias,atol=3e-7)
 perm=torch.tensor([2,0,3,1]);assert torch.allclose(layer(nodes[:,perm]),got[:,perm],atol=3e-7)
 print('PASS schema/fingerprint/native globals, one S3, exact E48 controls, additive incoming GAT reference and permutation')
 with tempfile.TemporaryDirectory(prefix='research-b-test-') as temp:
  root=Path(temp);ns['INPUT_DIR']=root/'inputs';ns['INPUT_DIR'].mkdir();ns['DATASET_PATH']=ns['RUBRIC_PATH']=''
  exec(roles['download_inputs'],ns)
  actual=ns['read_joint_data'](ns['dataset_path'],ns['DATASET_SHA256']);real_split=ns['make_joint_split'](actual)
  assert len(actual.rows)==2688 and real_split['split_sha256']=='180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc'
  texts=ns['rubric_excel_descriptors'](ns['rubric_path'].read_bytes())
  _,rh=ns['read_rubric_descriptors'](None,'Rubrik guru unggahan; SHA256:'+ns['digest'](ns['rubric_path']),texts);assert rh==base['rubric_descriptors_sha256']
  ns['encoder']=tiny_encoder;ns['tokenizer']=lambda *a,**k:Tok()
  records=[{'parameter':'fixture','value':'graph'}];gh=ns['identity'](records)
  cfg=ns['config']({**base,'device':'auto','scenario':'S3','candidate':'RESEARCH_B_S3_Trait_GAT','output':str(root/'cache'),
   'epochs':1,'effective_batch':8,'micro_batch':1,'roberta_max_length':64,'bge_max_length':128,
   'roberta_overlap':4,'bge_overlap':4,'context_max_tokens':16,'question_max_tokens':8,
   'selection_criterion':'minimum pooled NRMSE5 ACTIVE ranges; unchanged E48 checkpoint rule',
   'graph_recipe_records':records,'graph_recipe_sha256':gh})
  rows=[];labels=[]
  for student in range(7):
   for question in range(1,11):
    text=f'Jawaban murid {student} kalimat {question}'
    rows.append({'row_id':f'fixture-{student}-{question}','student':f's{student}','school':'fixture','response_number':str(question),
     'question':f'Pertanyaan tema {question}','reference':f'Referensi pokok {question}','text':text,'raw_text':text})
    labels.append([1+(student+question)%4,1+(student+question)%2,1+(student+question//2)%2,1+(student+question//3)%2])
  bundle=ns['Bundle'](rows,np.array(labels,np.float32),np.repeat(np.arange(7),10),'fixture_only',{'excluded_zero_answers':[],'students_retained':7})
  split=ns['make_joint_split'](bundle);cfg['development_indices']=split['development']
  ns['seed_everything'](12);bge=torch.nn.functional.normalize(torch.randn(70,1024),dim=1);rubric=torch.nn.functional.normalize(torch.randn(4,1024),dim=1)
  ns['seed_everything'](44);old=ns['FusionJoint'](tiny_encoder(cfg,'roberta'),cfg,rubric);rng=torch.random.get_rng_state().clone()
  ns['seed_everything'](44);model=ns['make_joint_model'](cfg,rubric);assert torch.equal(rng,torch.random.get_rng_state())
  for k,v in old.state_dict().items():assert torch.equal(v,model.state_dict()[k]),k
  extras=set(dict(model.named_parameters()))-set(dict(old.named_parameters()));assert sum(dict(model.named_parameters())[k].numel() for k in extras)==16768
  e0=ns['JointEngine'](old,bundle,bge,cfg,Tok());engine=ns['JointEngine'](model,bundle,bge,cfg,Tok());ids=split['folds'][0]['train'][:3]
  ns['seed_everything'](55);a=e0.forward(ids);after=torch.random.get_rng_state().clone()
  ns['seed_everything'](55);b=engine.forward(ids);assert torch.equal(a,b) and torch.equal(after,torch.random.get_rng_state())
  def rates(model):return {name:(g['name'],g['lr']) for g in ns['joint_optimizer_groups'](model,cfg) for name,p in model.named_parameters() if any(p is q for q in g['params'])}
  oldrates,newrates=rates(old),rates(model)
  assert all(oldrates[k]==newrates[k] for k in oldrates)
  assert all(newrates[k]==('head',cfg['s3_mlp_lr']) for k in extras)
  opt=torch.optim.AdamW(ns['joint_optimizer_groups'](model,cfg),weight_decay=cfg['weight_decay'])
  for step in range(3):
   opt.zero_grad();p=engine.forward(ids);loss=((p[:,1:3]-.1)**2).mean();loss.backward()
   if step==0:assert all(model.head.graph_residuals[k].weight.grad.abs().sum()>0 for k in ('organisasi','kebahasaan'))
   if step==2:assert all(dict(model.named_parameters())[k].grad.abs().sum()>0 for k in extras)
   opt.step()
  # Learned graph readouts directly affect target logits; without refitting, other heads remain untouched at finish.
  model.eval();states=[torch.randn(3,64) for _ in range(4)]
  changed=model.head.finish(states);original=ns['PromptAwareHeads'].finish(model.head,states)
  assert torch.equal(changed[:,0],original[:,0]) and torch.equal(changed[:,3],original[:,3])
  assert (changed[:,1:3]-original[:,1:3]).abs().max()>0
  del old,model,engine,e0;ns['release']()
  print('PASS real GitHub SHA/rubric/split, original parameter/RNG/dropout prediction parity, old LR groups, 16768 new head parameters, two-stage graph gradient flow and target-only readout')
  r=ns['report_metric'](np.array([1.,4.]),np.array([1.3,3.7]),1,4)
  assert abs(r['NRMSE']-.075)<1e-12 and abs(r['NRMSE_active']-.1)<1e-12
  output=root/'run';output.mkdir();ns['dump'](output/'split.json',split);ns['persist_bge_for_audit'](bge,bundle,output)
  calls={'fit':0,'test':0};fit=ns['train_joint'];predict=ns['JointEngine'].predict
  def countedfit(*a,**k):calls['fit']+=1;return fit(*a,**k)
  def countedpredict(self,indices):
   if list(indices)==split['test']:calls['test']+=1
   return predict(self,indices)
  ns['train_joint']=countedfit;ns['JointEngine'].predict=countedpredict
  result=ns['run_bgraph_cv'](bundle,split,bge,cfg,rubric,output);seal=ns['lock_bgraph'](result,split,output)
  values=ns['final_bgraph_test'](bundle,split,bge,result,rubric,output,seal)
  assert calls=={'fit':6,'test':1},calls
  assert np.array_equal(values,ns['final_bgraph_test'](bundle,split,bge,result,rubric,output,seal))
  ns['run_bgraph_cv'](bundle,split,bge,cfg,rubric,output);assert calls=={'fit':6,'test':1}
  t4,t5,meta=ns['bgraph_report'](bundle,split,result,seal,output,values)
  assert len(t5['CV Mean SD'])==32 and meta['new_trainable_parameters']==16768
  archive=ns['package_bgraph_results'](t4,t5,meta,result,output)
  with zipfile.ZipFile(archive) as z:
   assert z.testzip() is None
   for name in ['model_final_ema.pt','frozen_bge_for_audit.npz','oof_predictions.npz','split.json','selection_locked.json']:
    assert any(p.endswith('/'+name) for p in z.namelist())
   wb=load_workbook(io.BytesIO(z.read(next(p for p in z.namelist() if p.endswith('04_Prediksi_dan_Evaluasi.xlsx')))),data_only=True)
   ws=wb['Prediksi per Jawaban'];headers={c.value:c.column for c in ws[1]};wrong=0
   for row in ws.iter_rows(min_row=2):
    for name in ('isi','organisasi','kebahasaan','mekanik'):
     if row[headers[name+'_benar_kategori']-1].value is False:
      assert row[headers[name+'_prediksi']-1].font.bold and row[headers['jawaban_siswa']-1].font.bold;wrong+=1
   assert wrong>0;wb.close()
  before=result['prediction'][0,0];result['prediction'][0,0]+=.1
  raises(lambda:ns['verify_bgraph_seal'](result,split,output,seal));result['prediction'][0,0]=before
  parts=ns['split_bgraph_upload'](archive,payload_limit=1_000_000,file_limit=1_100_000)
  assert all(p.stat().st_size<=1_100_000 for p in parts)
  if len(parts)>1:
   script=parts[0].parent/'gabungkan_hasil_bgraph.py'
   # Reassembly refuses overwrite; copy containers into separate folder first.
   dest=root/'reassembled';dest.mkdir()
   import shutil
   for p in parts:shutil.copyfile(p,dest/p.name)
   shutil.copyfile(script,dest/script.name)
   subprocess.check_call([sys.executable,str(dest/script.name)],cwd=dest)
   assert ns['digest'](dest/archive.name)==ns['digest'](archive)
  print('PASS 5CV+one refit+one TEST, sealed cache reuse, normalization, CV statistics, styled XLSX/ZIP, exact output partition/reassembly')
  ns['JointEngine'].predict=predict
  ns2={'__name__':'research_b_native_cell_check'};downloads=[];saved=sys.modules.get('google.colab')
  fake=ModuleType('google.colab');fake.files=SimpleNamespace(download=lambda p:downloads.append(p));sys.modules['google.colab']=fake
  cwd=Path.cwd();os.chdir(root)
  try:
   for c in nb['cells']:
    if c['cell_type']!='code':continue
    role=c['metadata']['aes_multitrait_role'];source=''.join(c['source'])
    if role=='read_inputs':ns2['read_joint_data']=lambda *a:bundle
    if role=='prepare':
     source=source.replace("if split['split_sha256'] != '180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc':","if False:")
     source+=f"\nBASE_CFG.update({{k:v for k,v in {cfg!r}.items() if k not in ('output','development_indices')}})\nBASE_CFG['development_indices']=split['development']\n"
    if role=='frozen_features':ns2['bge_features']=lambda *a:bge
    if role=='rubric_features':ns2['rubric_bge_features']=lambda *a:rubric
    exec(compile(source,role,'exec'),ns2)
    if role=='encoder_helpers':ns2['encoder']=tiny_encoder;ns2['tokenizer']=lambda *a,**k:Tok()
   assert downloads and all(Path(p).is_file() for p in downloads)
  finally:
   os.chdir(cwd)
   if saved is None:sys.modules.pop('google.colab',None)
   else:sys.modules['google.colab']=saved
  print('PASS all native code cells in sequence through simulated Colab download; only fixture inputs/encoders/epochs replace pretrained research work')
 print('ALL RESEARCH-B CHECKS PASSED. No pretrained research model trained; no QWK improvement claimed.')
if __name__=='__main__':main()
