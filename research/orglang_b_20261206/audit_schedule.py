"""Read-only GitHub E48 scheduler audit. No training, model, Drive, or uploads."""
import ast,hashlib,json,math
from pathlib import Path
from urllib.request import urlopen
REV='c09ccd3d0b588d9bece6ac0d664b231618bff4bd'
BASE='https://raw.githubusercontent.com/MalikHariyanto/Automated_Essay_Scoring/'+REV+'/'
FILES={
 'summary':('eksperimen/03_tiga_input_multi_trait/output/checkpoints/E48.json','fdeb11ed2c0d70b9a323cdf4612f447c29f2a514766ac872a221025dc0d923b3'),
 'notebook':('notebooks/multitrait_reset/AES_Reset_E48_S3_Bayesian_MultiTrait_Total_GPU.ipynb','9b9a343c8067296310fc72f9dea7e5779950f3b2004568c50f7ae720646995be')}

def audit():
 sources={};raw={}
 for name,(path,expected) in FILES.items():
  b=urlopen(BASE+path,timeout=60).read();actual=hashlib.sha256(b).hexdigest()
  if actual!=expected:raise ValueError('GitHub source checksum differs: '+name)
  raw[name]=json.loads(b);sources[name]={'commit':REV,'sha256':actual,'url':BASE+path}
 definitions={}
 for c in raw['notebook']['cells']:
  if c['cell_type']!='code':continue
  text=''.join(c['source'])
  try:tree=ast.parse(text)
  except SyntaxError:continue
  for n in tree.body:
   if isinstance(n,ast.FunctionDef):definitions[n.name]=ast.get_source_segment(text,n)
 train=definitions['train_joint']
 if 'len(loader) * epochs' not in train and 'len(loader)*epochs' not in train:
  raise ValueError('Source scheduler changed; inspect rather than assume the contract.')
 hist=[r for r in raw['summary']['tables']['Riwayat CV'] if r['candidate']=='E48_00_control']
 epochs=[]
 for f in sorted({r['fold'] for r in hist}):
  rows=[r for r in hist if r['fold']==f]
  epochs.append(min(rows,key=lambda r:r['validation_normalized_RMSE_5outputs'])['epoch'])
 refit=math.ceil(sorted(epochs)[len(epochs)//2])
 cfg=next(x['config'] for x in raw['summary']['candidate_configurations'] if x['candidate']=='E48_00_control')
 dev=next(x['n'] for x in raw['summary']['tables']['Metrik OOF dan Test'] if x['candidate']=='E48_00_control' and x['stage']=='OOF' and x['output']=='isi')
 traces=[]
 for label,n,horizon in [('CV_fold1',1718,cfg['epochs']),('original_refit',dev,refit),('fixed_horizon_counterfactual',dev,cfg['epochs'])]:
  per=math.ceil(n/cfg['effective_batch']);steps=per*horizon;warm=min(int(steps*cfg['warmup_ratio']),steps-1)
  for epoch in range(refit+1):
   k=per*epoch;factor=k/max(1,warm) if k<warm else max(0,(steps-k)/max(1,steps-warm))
   traces.append({'recipe':label,'epoch':epoch,'total_steps':steps,'warmup_steps':warm,'LR_multiplier':factor,'encoder_lr':cfg['s3_encoder_lr']*factor})
 return {'source':sources,'best_CV_epochs':epochs,'refit_epochs':refit,'trace':traces,
  'finding':'CV/refit use different scheduler horizons. Fixed horizon is a counterfactual, not measured improvement; E17D/E17E already used this mechanism historically.',
  'new_training':False,'new_inference':False,'test_used_to_select_parameters':False,
  'limitation':'1718 is verified historical fold1 training size. No AMP skipped updates assumed. Do not combine schedule modification silently with graph treatment.'}

if __name__=='__main__':
 result=audit();path=Path('Audit_Research_B_Schedule.json');path.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
 print('Best CV epochs:',result['best_CV_epochs'],'| refit:',result['refit_epochs'])
 for r in result['trace']:
  if r['epoch'] in [1,result['refit_epochs']]:print(r)
 print('Saved:',path.resolve())
