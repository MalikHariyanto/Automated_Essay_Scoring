"""Meaningful E62 checks: real contracts, graph math/parity, full native flow, independent ZIP/tensor identity."""
import ast,builtins,hashlib,io,json,os,subprocess,symtable,sys,tempfile,zipfile
from pathlib import Path
from types import ModuleType,SimpleNamespace
os.environ.update(USE_TF='0',USE_FLAX='0',USE_TORCH='1',HF_HOME='/tmp/e62-test-hf')
import nbformat,numpy as np,torch
from openpyxl import load_workbook
from check_reset_e59 import TinyEncoder,Tok,tiny_encoder,raises
ROOT=Path(__file__).resolve().parents[1];NAME='AES_Reset_E62_S3_E61_Trait_GAT_Org_Lang.ipynb'

def main():
 nb=json.loads((ROOT/'notebooks/multitrait_reset'/NAME).read_text());nbformat.validate(nbformat.from_dict(nb));assert (ROOT/'notebooks/multitrait_reset'/NAME).read_bytes()==(ROOT/'eksperimen/03_tiga_input_multi_trait/notebooks'/NAME).read_bytes()
 roles={c['metadata']['aes_multitrait_role']:''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'};code='\n'.join(roles.values());fp=nb['metadata']['aes_standalone']['code_sha256'];assert hashlib.sha256(code.replace(fp,'__E62_NOTEBOOK_CODE_SHA256__').encode()).hexdigest()==fp
 assert len(roles)==46 and roles['run_cv'].count('run_e62_cv(')==1 and roles['final_refit_test'].count('final_e62_test(')==1
 assert not any(x in code for x in ['files.upload','drive.mount','DEVICE =','def split_e62_upload','payload_001.bin'])
 symbols=symtable.symtable(code,'E62','exec');defined=set(symbols.get_identifiers())|set(dir(builtins));missing=set()
 def visit(t):
  for s in t.get_symbols():
   if s.is_referenced() and s.is_global() and s.get_name() not in defined:missing.add(s.get_name())
  for c in t.get_children():visit(c)
 visit(symbols);assert not missing,missing
 skip={'dependency_setup','e62_settings','download_inputs','read_inputs','prepare','frozen_features','rubric_features','run_cv','lock_selection','final_refit_test','build_reports','package_results','automatic_download'}
 ns={'__name__':'e62_check'}
 for role,s in roles.items():
  if role not in skip:exec(compile(s,role,'exec'),ns)
 torch.set_num_threads(2)
 parent=json.loads((ROOT/'notebooks/multitrait_reset/AES_Reset_E61_S3_E48_Refit_Horizon_Parity.ipynb').read_text());pcode={c['metadata']['aes_multitrait_role']:''.join(c['source']) for c in parent['cells'] if c['cell_type']=='code'}
 for role in ['scalar_mix','trait_heads','base_model','fusion_e48','engine','ema_and_optimizer','e48_optimizer','base_metrics']:
  assert ast.dump(ast.parse(roles[role]),include_attributes=False)==ast.dump(ast.parse(pcode[role]),include_attributes=False),role
 parsecfg=lambda s:ast.literal_eval(next(n.value for n in ast.parse(s).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='E48_CONTROL_CFG'))
 base=parsecfg(roles['prepare']);assert base==parsecfg(pcode['prepare'])
 print('PASS notebook schema/fingerprint/native globals; one S3; exact E61 base architecture/objective/optimizer/config')
 with tempfile.TemporaryDirectory(prefix='e62-check-') as tmp:
  root=Path(tmp);ns['INPUT_DIR']=root/'inputs';ns['INPUT_DIR'].mkdir();ns['DATASET_PATH']=ns['RUBRIC_PATH']=''
  exec(roles['download_inputs'],ns);actual=ns['read_joint_data'](ns['dataset_path'],ns['DATASET_SHA256']);split_real=ns['make_joint_split'](actual);assert split_real['split_sha256']=='180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc'
  texts=ns['rubric_excel_descriptors'](ns['rubric_path'].read_bytes());_,rh=ns['read_rubric_descriptors'](None,'Rubrik guru unggahan; SHA256:'+ns['digest'](ns['rubric_path']),texts);assert rh==base['rubric_descriptors_sha256']
  cfg=ns['config']({**base,'device':'auto','scenario':'S3','candidate':'E62_S3_E61_Trait_GAT_Org_Lang','output':str(root/'cache'),'epochs':1,'effective_batch':8,'micro_batch':1,'roberta_max_length':64,'bge_max_length':128,'roberta_overlap':4,'bge_overlap':4,'context_max_tokens':16,'question_max_tokens':8,'rubric_texts':texts,'selection_criterion':'minimum pooled NRMSE5 ACTIVE ranges; unchanged E48 checkpoint rule'})
  ns['encoder']=tiny_encoder;ns['tokenizer']=lambda *a,**kw:Tok()
  rows=[];labels=[]
  for student in range(8):
   for question in range(1,11):
    rows.append({'row_id':f'fixture-{student}-{question}','student':f's{student}','school':'fixture','response_number':str(question),'question':f'Pertanyaan {question}','reference':f'Referensi {question}','text':f'Jawaban {student} {question}','raw_text':f'Jawaban {student} {question}'})
    labels.append([1+(student+question)%4,1+(student+question)%2,1+(student+question//2)%2,1+(student+question//3)%2])
  bundle=ns['Bundle'](rows,np.array(labels,np.float32),np.repeat(np.arange(8),10),'fixture_only',{'excluded_zero_answers':[],'students_retained':8});split=ns['make_joint_split'](bundle);cfg['development_indices']=split['development'];ns['seed_everything'](12);bge=torch.nn.functional.normalize(torch.randn(80,1024),dim=1);rubric=torch.nn.functional.normalize(torch.randn(4,1024),dim=1)
  ns['seed_everything'](44);a=ns['FusionJoint'](tiny_encoder(cfg,'roberta'),cfg,rubric);rng=torch.random.get_rng_state().clone();ns['seed_everything'](44);b=ns['make_joint_model'](cfg,rubric);assert torch.equal(rng,torch.random.get_rng_state())
  old=a.state_dict();new=b.state_dict();assert all(torch.equal(t,new[k]) for k,t in old.items());extras={n:p for n,p in b.named_parameters() if n.startswith(('head.graph_layers.','head.graph_residuals.'))};assert sum(p.numel() for p in extras.values())==16768
  ga=ns['e48_optimizer_groups'](a,cfg);gb=ns['e48_optimizer_groups'](b,cfg);rates_a={n:g['lr'] for g in ga for n,p in a.named_parameters() if any(p is v for v in g['params'])};rates_b={n:g['lr'] for g in gb for n,p in b.named_parameters() if any(p is v for v in g['params'])};assert all(rates_a[n]==rates_b[n] for n in rates_a);assert all(rates_b[n]==cfg['s3_mlp_lr'] for n in extras)
  ea=ns['JointEngine'](a,bundle,bge,cfg,Tok());eb=ns['JointEngine'](b,bundle,bge,cfg,Tok());ids=split['development'][:3];ns['seed_everything'](55);pa=ea.forward(ids);rng=torch.random.get_rng_state().clone();ns['seed_everything'](55);pb=eb.forward(ids);assert torch.equal(pa,pb) and torch.equal(rng,torch.random.get_rng_state())
  # Nonzero graph readouts affect exactly Org/Lang at fixed upstream weights.
  b.eval();pa=eb.forward(ids).detach()
  with torch.no_grad():
   for layer in b.head.graph_residuals.values():layer.weight.normal_(0,.02)
  pb=eb.forward(ids).detach();assert torch.equal(pa[:,[0,3,4]],pb[:,[0,3,4]]) and not torch.equal(pa[:,1:3],pb[:,1:3])
  layer=ns['DenseTraitGAT']();nodes=torch.randn(2,4,64);perm=[2,0,3,1];out=layer(nodes);assert torch.allclose(layer(nodes[:,perm]),out[:,perm],atol=1e-6)
  z=layer.weight(nodes).reshape(2,4,4,16);ref=torch.zeros_like(z)
  for batch in range(2):
   for dest in range(4):
    for h in range(4):
     scores=torch.stack([torch.nn.functional.leaky_relu((z[batch,src,h]*layer.source[h]).sum()+(z[batch,dest,h]*layer.target[h]).sum(),.2) for src in range(4)]);weights=scores.softmax(0);ref[batch,dest,h]=sum(weights[src]*z[batch,src,h] for src in range(4))
  assert torch.allclose(out,ref.reshape(2,4,64)+layer.bias,atol=1e-6)
  del a,b,ea,eb,pa,pb;ns['release']()
  print('PASS real GitHub dataset/rubric/split; exact old weights/RNG/init outputs; 16768params/head LR; target-only graph readout; incoming graph math/permutation')
  output=root/'run';output.mkdir();ns['dump'](output/'split.json',split);ns['persist_bge_for_audit'](bge,bundle,output);cfg['frozen_bge_sha256']=ns['digest'](output/'frozen_bge_for_audit.npz');calls={'fit':0,'test':0};fit=ns['train_joint'];predict=ns['JointEngine'].predict
  def countedfit(*a,**kw):calls['fit']+=1;return fit(*a,**kw)
  def countedpredict(self,ix):
   if list(ix)==split['test']:calls['test']+=1
   return predict(self,ix)
  ns['train_joint']=countedfit;ns['JointEngine'].predict=countedpredict
  result=ns['run_e62_cv'](bundle,split,bge,cfg,rubric,output);seal=ns['lock_e62'](result,split,output);values=ns['final_e62_test'](bundle,split,bge,result,rubric,output,seal);assert calls=={'fit':6,'test':1}
  assert any(v>0 for n,v in result['folds'][0]['info']['graph_ema_parameter_norms'].items() if 'graph_residuals' in n)
  assert np.array_equal(values,ns['final_e62_test'](bundle,split,bge,result,rubric,output,seal));ns['run_e62_cv'](bundle,split,bge,cfg,rubric,output);assert calls=={'fit':6,'test':1}
  t4,t5,meta=ns['e62_report'](bundle,split,result,seal,output,values);assert len(t5['CV Mean SD'])==32 and len(t5['Graph Online History'])==6 and len(t5['Graph EMA Norms'])==60;assert meta['new_trainable_parameters']==16768
  archive=ns['package_e62_results'](t4,t5,meta,result,output);deliver=ns['prepare_e62_deliverables'](archive);assert len(deliver['reports'])==1
  with zipfile.ZipFile(deliver['reports'][0]) as z:
   assert z.testzip() is None and '04_Prediksi_dan_Evaluasi.xlsx' in z.namelist() and not any(n.endswith('.pt') for n in z.namelist()) and not any(n.endswith('.bin') for n in z.namelist())
   book=load_workbook(io.BytesIO(z.read('04_Prediksi_dan_Evaluasi.xlsx')),data_only=True);ws=book['Prediksi per Jawaban'];h={c.value:c.column for c in ws[1]};checked=0
   for row in ws.iter_rows(min_row=2):
    for name in ['isi','organisasi','kebahasaan','mekanik']:
     if row[h[name+'_benar_kategori']-1].value is False:assert row[h[name+'_prediksi']-1].font.bold and row[h['jawaban_siswa']-1].font.bold;checked+=1
   assert checked
  reconstructed=ns['reconstruct_e62_weights'](Path(deliver['weights'][0]).parent);state=torch.load(reconstructed,map_location='cpu',weights_only=True);original=torch.load(output/'laporan/model_final_ema.pt',map_location='cpu',weights_only=True);assert state.keys()==original.keys() and all(torch.equal(v,state[k]) for k,v in original.items())
  old=result['prediction'][0,0];result['prediction'][0,0]+=.01;raises(lambda:ns['verify_e62_seal'](result,split,output,seal));result['prediction'][0,0]=old
  # A tensor larger than30MB must be sliced and cloned before save; otherwise Torch saves its entire storage.
  big=root/'large.pt';large={'big':torch.arange(16_000_000,dtype=torch.float32).reshape(4000,4000),'small':torch.arange(13,dtype=torch.int64),'scalar':torch.tensor(2.),'empty':torch.empty(0,3)};torch.save(large,big)
  parts,index=ns['package_e62_weights'](big,root/'large_parts');assert len(parts)==3 and max(p.stat().st_size for p in parts)<=30_000_000
  assert max(p.stat().st_size for p in parts)-min(p.stat().st_size for p in parts)<50_000
  for p in parts:
   with zipfile.ZipFile(p) as z:assert z.testzip() is None and any(n.endswith('.pt') for n in z.namelist()) and not any(n.endswith('.bin') for n in z.namelist())
  source=ns['e62_weights_script']();standalone={};exec(source,standalone);restored=standalone['reconstruct_e62_weights'](root/'large_parts');restored_state=torch.load(restored,weights_only=True);assert all(torch.equal(v,restored_state[k]) for k,v in large.items())
  missing=parts[-1];temporary=missing.with_suffix('.hidden');missing.rename(temporary);raises(lambda:ns['reconstruct_e62_weights'](root/'large_parts',root/'bad.pt'));temporary.rename(missing)
  print('PASS six fits/one TEST/cache/seals, graph gradients/history/norms, metrics/bold Excel, standalone report, balanced64MBtensorZIPs<=30MB, exact tensors incl scalar/int/empty, missing-part rejection')
  # Refit horizon must remain maximumCV even when actual epoch budget is shorter.
  ns['JointEngine'].predict=predict;short={**cfg,'epochs':3};_,_,info,_=fit(bundle,split['development'],None,bge,short,rubric,1,44);assert info['scheduler_horizon_epochs']==3 and info['history'][-1]['learning_rates_end']['roberta']>0
  ns2={'__name__':'e62_native'};downloads=[];saved=sys.modules.get('google.colab');fake=ModuleType('google.colab');fake.files=SimpleNamespace(download=lambda p:downloads.append(p));sys.modules['google.colab']=fake;cwd=Path.cwd();os.chdir(root)
  widgets_saved=sys.modules.get('ipywidgets');widget_instances={}
  class Choice:
   def __init__(self,options,**kw):self.value=options[0][1];self.options=options;widget_instances['choice']=self
  class Button:
   def __init__(self,**kw):widget_instances['button']=self
   def on_click(self,callback):self.callback=callback
  class Output:
   def __enter__(self):return self
   def __exit__(self,*args):return False
   def clear_output(self):pass
  fakewidgets=ModuleType('ipywidgets');fakewidgets.Dropdown=Choice;fakewidgets.Button=Button;fakewidgets.Output=Output;fakewidgets.Layout=lambda **kw:kw;sys.modules['ipywidgets']=fakewidgets
  try:
   for c in nb['cells']:
    if c['cell_type']!='code':continue
    role=c['metadata']['aes_multitrait_role'];s=''.join(c['source'])
    if role=='read_inputs':ns2['read_joint_data']=lambda *a:bundle
    if role=='prepare':
     s=s.replace("if split['split_sha256'] != '180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc':","if False:");s+=f"\nBASE_CFG.update({{k:v for k,v in {cfg!r}.items() if k not in ('output','development_indices','frozen_bge_sha256')}})\nBASE_CFG['development_indices']=split['development']\n"
    if role=='frozen_features':ns2['bge_features']=lambda *a:bge
    if role=='rubric_features':ns2['rubric_bge_features']=lambda *a:rubric
    exec(compile(s,role,'exec'),ns2)
    if role=='encoder_helpers':ns2['encoder']=tiny_encoder;ns2['tokenizer']=lambda *a,**kw:Tok()
   assert len(downloads)==1 and Path(downloads[0]).name=='E62_Report_Lengkap.zip' and Path(downloads[0]).is_file()
   assert ns2['report_metadata']['recipes_count']==1
   widget_instances['choice'].value=ns2['download_packages']['weights'][-1];widget_instances['button'].callback(None)
   assert len(downloads)==2 and downloads[-1]==ns2['download_packages']['weights'][-1]
  finally:
   os.chdir(cwd)
   if saved is None:sys.modules.pop('google.colab',None)
   else:sys.modules['google.colab']=saved
   if widgets_saved is None:sys.modules.pop('ipywidgets',None)
   else:sys.modules['ipywidgets']=widgets_saved
  print('PASS all73 native cells Run all through one automatic report ZIP, separate weight buttons; no pretrained training performed')
 print('ALL E62 CHECKS PASSED; synthetic encoders only, no QWK improvement claimed.')
if __name__=='__main__':main()
