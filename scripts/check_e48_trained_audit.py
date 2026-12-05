"""Actual E48 architecture with random encoder/technical fixtures, not research results."""
import os
os.environ.update(USE_TF='0',USE_FLAX='0',USE_TORCH='1',HF_HOME='/tmp/e48-path-audit-tests')
import ast,hashlib,json,tempfile,subprocess,io,symtable,builtins
from pathlib import Path
from dataclasses import dataclass
from collections import Counter,defaultdict
from copy import deepcopy
import math,warnings,gc
import numpy as np,pandas as pd,torch
from torch import nn
from openpyxl import load_workbook
from sklearn.metrics import cohen_kappa_score
import nbformat
from transformers.utils import import_utils
import_utils._torchvision_available=False
from transformers import RobertaConfig,RobertaModel
from build_e48_trained_audit_notebook import ROOT,MARKER

def main():
 n=json.loads((ROOT/'notebooks/audits/Audit_E48_Representasi_Checkpoint.ipynb').read_text());nbformat.validate(nbformat.from_dict(n))
 fingerprint=n['metadata']['aes_audit']['code_sha256']
 assert n['metadata']['aes_audit']['inputs']=='github_only'
 roles=[c.get('metadata',{}).get('aes_audit_role') for c in n['cells'] if c['cell_type']=='code']
 assert roles.index('github_preflight')<roles.index('setup')
 code=[''.join(c['source']).replace(fingerprint,MARKER) for c in n['cells'] if c['cell_type']=='code']
 assert hashlib.sha256('\n'.join(code).encode()).hexdigest()==fingerprint
 combined='\n'.join(code)
 assert 'drive.mount(' not in combined and 'files.upload(' not in combined and 'E48_RUN_DIR' not in combined and '/content/drive' not in combined
 symbols=symtable.symtable(combined,'notebook','exec');defined=set(symbols.get_identifiers())|set(dir(builtins));missing=set()
 def check_globals(table):
  for symbol in table.get_symbols():
   if symbol.is_referenced() and symbol.is_global() and symbol.get_name() not in defined:missing.add(symbol.get_name())
  for child in table.get_children():check_globals(child)
 check_globals(symbols)
 # Historical Engine has an unused tokenizer() fallback; notebook always passes tok explicitly.
 assert missing=={'tokenizer'},missing
 for s in code:
  compile(s,'native cell','exec')
  tree=ast.parse(s)
  assert not any(isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id in ['exec','eval','train_joint','cached_fit','final_joint_test'] for x in ast.walk(tree))
 assert 'training' not in {x.name for s in code for x in ast.parse(s).body if isinstance(x,ast.FunctionDef)}
 ns={'__name__':'e48_test','dataclass':dataclass,'Counter':Counter,'defaultdict':defaultdict,'deepcopy':deepcopy,'math':math,'warnings':warnings,'gc':gc,'np':np,'pd':pd,'torch':torch,'nn':nn,'load_workbook':load_workbook,'cohen_kappa_score':cohen_kappa_score,'Path':Path,'hashlib':hashlib,'json':json,'unicodedata':__import__('unicodedata'),
     'TRAITS':(('isi','Skor_Isi',1,4),('organisasi','Skor_Organisasi',1,2),('kebahasaan','Skor_Tata_Bahasa',1,2),('mekanik','Skor_Mekanik',1,2)),
     'OUTPUT_NAMES':['isi','organisasi','kebahasaan','mekanik','subtotal'],'JOINT_MIN':np.array([1,1,1,1,4],np.float32),'JOINT_SPAN':np.array([3,1,1,1,6],np.float32),
     'E47_CODE_SHA256':'ddf55072f29a203481004c6d176e061a1841ae810f74c82f8137e3176cd5d750','E48_CODE_SHA256':'b5a26666ba7cdb11c190ee832f556e74be3ec06ccb7fe8043b48c6c9c5f66be0'}
 for c in n['cells']:
  if c.get('metadata',{}).get('aes_audit_role') in ['source_data','source_model','audit_core']:exec(''.join(c['source']),ns)
 torch.set_num_threads(2);torch.manual_seed(42)
 class Tok:
  padding_side='right'
  def encode(self,text,add_special_tokens=False):return [ord(c)+5 for c in text]
  def __call__(self,text,**kwargs):return {'input_ids':self.encode(text),'offset_mapping':[(i,i+1) for i in range(len(text))]}
  def num_special_tokens_to_add(self,pair=False):return 4 if pair else 2
  def build_inputs_with_special_tokens(self,a,b=None):return [0]+list(a)+([2,2]+list(b) if b is not None else [])+[2]
  def pad(self,rows,padding=True,return_tensors='pt'):
   w=max(len(r['input_ids']) for r in rows)
   return {k:torch.tensor([r[k]+([1] if k=='input_ids' else [0])*(w-len(r[k])) for r in rows]) for k in ['input_ids','attention_mask']}
 cfg={'s3_mlp_dropout':.2,'scalar_mix_layers':4,'scalar_mix_gamma_initial':1.,'fusion_layer_norm':True,'lora':False,'scenario':'S3','roberta_max_length':512,'roberta_overlap':128,'context_max_tokens':192,'question_max_tokens':64,'input_format':'single_sequence','micro_batch':1}
 encoder=RobertaModel(RobertaConfig(vocab_size=256,hidden_size=768,num_hidden_layers=4,num_attention_heads=12,intermediate_size=32,max_position_embeddings=514,pad_token_id=1),add_pooling_layer=False)
 rv=torch.nn.functional.normalize(torch.randn(4,1024),dim=1)
 model=ns['FusionJoint'](encoder,cfg,rv)
 with torch.no_grad():
  for m in [model.head.prompt_residual,model.head.trait_residual,*model.head.rubric_residuals]:nn.init.normal_(m.weight,std=.01)
 model.requires_grad_(False).eval()
 rows=[{'row_id':f'fixture_{i}','question':'q?','reference':'short reference','text':t} for i,t in enumerate(['short answer','long answer '*60,'another answer'])]
 bundle=ns['Bundle'](rows,np.array([[2,1,2,1],[3,2,1,2],[4,2,2,2]],np.float32),np.arange(3),'fixture',{})
 bge=torch.nn.functional.normalize(torch.randn(3,1024),dim=1)
 engine=ns['JointEngine'](model,bundle,bge,cfg,Tok())
 before={k:v.clone() for k,v in model.state_dict().items()}
 with tempfile.TemporaryDirectory() as tmp:
  tmp=Path(tmp);features=ns['collect_development'](model,engine,[0,1,2],tmp/'features','fixture',chunk_size=2)
  baseline=ns['replay_head'](model,features,'baseline');error=ns['verify_reconstruction'](features,baseline)
  for variant in ns['VARIANTS'][1:]:
   values=ns['replay_head'](model,features,variant)
   assert values.shape==(3,4) and np.isfinite(values).all()
   assert np.max(abs(values-baseline))>1e-8,variant
  # Cached complete chunks must not run inference again.
  old_forward=engine.forward;engine.forward=lambda ids:(_ for _ in ()).throw(AssertionError('Unexpected second forward'))
  cached=ns['collect_development'](model,engine,[0,1,2],tmp/'features','fixture',chunk_size=2)
  assert np.array_equal(cached['prediction'],features['prediction']);engine.forward=old_forward
  split={'development':[0,1,2]}
  tables,z=ns['diagnostic_report'](bundle,split,features,model,np.array([0,1,2]),baseline,{'fixture_only':True},tmp/'report')
  assert len(tables['Metrik Refit Diagnostik'])==24 and len(tables['Metrik OOF Arsip'])==4
  assert set(tables['Metrik Refit Diagnostik'].stage)=={ns['DIAGNOSTIC_STAGE']}
  fresh=ns['PathCapture'](model);assert fresh.data=={};fresh.close()
  altered={**features,'prediction':features['prediction'].copy()};altered['prediction'][0,0]+=.1
  try:ns['verify_reconstruction'](altered,baseline)
  except ValueError:pass
  else:raise AssertionError('Incorrect baseline reconstruction accepted')
  path=tmp/'features/part_00000.npz';path.write_bytes(path.read_bytes()+b'changed')
  try:ns['collect_development'](model,engine,[0,1,2],tmp/'features','fixture',chunk_size=2)
  except ValueError:pass
  else:raise AssertionError('Corrupt cached features accepted')
 assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items())
 assert all(p.grad is None and not p.requires_grad for p in model.parameters())
 # Actual source dataset is only read and schema/grouping checked; no research model inference.
 raw=subprocess.check_output(['git','show','8f1fd236b9b53dd08e0547914dc39bb1ab312e79:datasets/penelitian/Dataset_AES_4Sekolah.xlsx'],cwd=ROOT)
 with tempfile.TemporaryDirectory() as tmp:
  path=Path(tmp)/'source.xlsx';path.write_bytes(raw);actual=ns['read_joint_data'](path,ns['DATA_SHA']);assert len(actual.rows)==2688
  # Synthetic sidecars exercise integrity checks; these are not E48 research artifacts.
  root=Path(tmp)/'E48';run=root/'runs/fixture';refit=run/'E48_00_control/refit';refit.mkdir(parents=True)
  development=list(range(2148));test=list(range(2148,2688));folds=[]
  for f in range(5):
   validation=development[f::5];folds.append({'validation':validation,'train':[i for i in development if i not in set(validation)]})
  split={'development':development,'test':test,'folds':folds,'row_ids':[r['row_id'] for r in actual.rows],'groups':actual.groups.tolist()}
  split['split_sha256']=ns['identity'](split);ns['EXPECTED_SPLIT']=split['split_sha256']
  cfg={'candidate':'E48_00_control','scenario':'S3','lora':False,'dataset_sha256':ns['DATA_SHA'],'epochs':25,'seed':44,
       'output':str(root/'shared_cache'),'bge':{'checkpoint':'fixture','revision':'fixture'},'bge_max_length':1024,'bge_overlap':128,'context_max_tokens':192,'question_max_tokens':64,'input_format':'single_sequence'}
  seal={'split':split['split_sha256'],'selected_candidate':'E48_00_control','selected_trial':0,'epochs':4,'candidates':[{'cfg':cfg}]}
  seal['sha256']=ns['identity'](seal);ns['EXPECTED_SEAL']=seal['sha256']
  ns['dump'](run/'selection_locked.json',seal);ns['dump'](run/'split.json',split)
  checkpoint=refit/'model_final_ema.pt';torch.save({'fixture':torch.zeros(1)},checkpoint)
  info={'training_indices':development,'inference_weights':'ema','best_epoch':4}
  complete={'contract':ns['identity'](ns['fit_contract'](cfg,development,None,4,44)),'artifact_sha256':ns['digest'](checkpoint),'info':info}
  ns['dump'](refit/'complete.json',complete)
  assert ns['find_e48_run'](root)==run
  verified=ns['verify_run'](run);ns['verify_bundle'](actual,split)
  assert verified[3]['historical_test_hash_verified_without_inference'] is False
  for f,partition in enumerate(folds,1):
   folder=run/'E48_00_control'/f'fold_{f}';folder.mkdir()
   y=actual.y[partition['validation']];np.savez_compressed(folder/'validation.npz',prediction=np.column_stack([y,y.sum(1)]))
   ns['dump'](folder/'complete.json',{'contract':ns['identity'](ns['fit_contract'](cfg,partition['train'],partition['validation'],25,44+f)),'artifact_sha256':ns['digest'](folder/'validation.npz')})
  archived_ids,archived=ns['stored_oof'](run,cfg,split);assert len(archived_ids)==len(archived)==2148
  testfile=refit/'test.npz';np.savez_compressed(testfile,prediction=np.zeros((540,5)))
  ns['dump'](refit/'test_complete.json',{'contract':ns['identity']({'seal':seal['sha256'],'model':ns['digest'](checkpoint),'test':test}),'sha256':ns['digest'](testfile)})
  assert ns['verify_run'](run)[3]['historical_test_hash_verified_without_inference']
  # Prove the new cache lookup matches the original E48 cache branch.
  contract={'model':cfg['bge'],'texts':actual.texts,'contexts':ns['contexts_from_bundle'](actual),
            'maximum':1024,'overlap':128,'context_max_tokens':192,'question_max_tokens':64,
            'policy':'three_inputs_mean_CLS_then_L2_v2','input_format':'single_sequence'}
  key=hashlib.sha256(json.dumps(contract,sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:20]
  cached=Path(cfg['output'])/'cache'/f'bge_three_inputs_{key}.npz';cached.parent.mkdir(parents=True)
  values=np.zeros((2688,1024),np.float32);values[:,0]=1
  np.savez_compressed(cached,features=values)
  ns['dump'](cached.with_suffix('.json'),{'file_sha256':ns['digest'](cached),'shape':[2688,1024],'frozen':True})
  loaded,_=ns['load_frozen_bge'](actual,cfg,root);assert np.array_equal(loaded.numpy(),values)
  source_notebook=json.loads(subprocess.check_output(['git','show','c09ccd3d0b588d9bece6ac0d664b231618bff4bd:notebooks/multitrait_reset/AES_Reset_E48_S3_Bayesian_MultiTrait_Total_GPU.ipynb'],cwd=ROOT,text=True))
  for cell in source_notebook['cells']:
   if cell['cell_type']!='code':continue
   code=''.join(cell['source'])
   try:tree=ast.parse(code)
   except SyntaxError:continue
   for node in tree.body:
    if isinstance(node,ast.FunctionDef) and node.name=='bge_features':exec(ast.get_source_segment(code,node),ns)
  original_values=ns['bge_features'](actual,cfg,run)
  assert torch.equal(original_values,loaded)
  cached.write_bytes(cached.read_bytes()+b'changed')
  try:ns['load_frozen_bge'](actual,cfg,root)
  except ValueError:pass
  else:raise AssertionError('Changed BGE cache accepted')
  checkpoint.write_bytes(checkpoint.read_bytes()+b'changed')
  try:ns['verify_run'](run)
  except ValueError:pass
  else:raise AssertionError('Changed model file accepted')
 print('PASS schema/native/source classes; actual random RoBERTa4x768 forward; compact hooks; all five interventions; baseline reconstruction; resume without second forward; rejected corrupt cache/reconstruction; frozen parameters; Excel/ZIP/labelled stages; actual data schema; synthetic seal/refit/OOF/test-sidecar integrity, original BGE cache lookup parity, changed-cache/weight rejection. Synthetic model only, no pretrained research run. Max reconstruction error:',error)

if __name__=='__main__':main()
