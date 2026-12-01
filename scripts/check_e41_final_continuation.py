import json,ast,hashlib,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
import argparse
parser=argparse.ArgumentParser(description='Check E41 continuation with a private CV ZIP and technical fixtures; no research training.')
parser.add_argument('--cv-zip',required=True)
args=parser.parse_args()
nb=json.loads((root/'notebooks/multitrait_reset/AES_Reset_E41_Lanjut_Refit_Test_Prediksi_GPU.ipynb').read_text())
base=json.loads((root/'notebooks/multitrait_reset/AES_Reset_E41_S3_Distribusi_MSE_T4.ipynb').read_text())
ns={'__name__':'__main__'}
skip={'dependency_setup','input_paths','prepare_from_cv','rubric_check','refit_execute','test_execute','final_export','new_prediction'}
for c in nb['cells']:
 if c['cell_type']=='code':
  role=c['metadata']['aes_multitrait_role'];source=''.join(c['source']);compile(source,role,'exec')
  if role in skip or role.startswith('upload_'):continue
  exec(compile(source,role,'exec'),ns)
export=root/'outputs/e41_final_verification/E41_export_fixture.py'
export.parent.mkdir(parents=True,exist_ok=True)
export.write_text('\n\n'.join(''.join(c['source']) for c in base['cells'] if c['cell_type']=='code'))
zip_path=args.cv_zip
cv=ns['load_cv_archive'](zip_path,ns['BASE_CV_CODE_SHA256'],ns['REFERENCE_CONFIG'].get('source_sha256','dfbd97128b09a4eb488dd890ccc3efd9b9fe232e74fcc00ee5504a03acc58226'))
ns['verify_config'](cv['config'],ns['REFERENCE_CONFIG'])
exec(ns['verified_export_definitions'](export,ns['EXPECTED_DEFINITIONS'],ns['BASE_CV_CODE_SHA256'],ns['EXPECTED_ASSIGNMENTS']),ns)
plan=ns['final_training_plan'](cv,'B');assert plan['refit_epochs']==7 and plan['cv_fits_repeated']==0
assert ns['final_training_plan'](cv,'A')['refit_epochs']==7
texts,proof=ns['read_matching_rubric'](root/'eksperimen/03_tiga_input_multi_trait/rubrik/Rubrik_AES_Guru_E35.xlsx',ns['EXPECTED_RUBRIC_SOURCE'],cv['config']['rubric_descriptors_sha256'])
assert proof['descriptor_sha256']==cv['config']['rubric_descriptors_sha256']
# A technical fixture for split restoration. No original student texts are reconstructed.
frame=cv['tables']['Prediksi OOF A B'].query('pilihan=="A"')
rows=[{'row_id':f'row_{i+1:04d}','source_row':i+2,'text':'fixture only','question':'fixture question','reference':'fixture reference','response_number':'fixture'} for i in range(1340)]
y=np.ones((1340,4),dtype=np.float32);groups=np.full(1340,-1,dtype=int)
for record in frame.to_dict('records'):
 i=int(record['id_jawaban'].split('_')[1])-1
 rows[i]['response_number']=str(record['no_soal']);groups[i]=int(record['kelompok'])
 y[i]=[record[t[0]+'_label'] for t in ns['TRAITS']]
missing=[i for i,x in enumerate(groups) if x==-1]
unused=sorted(set(range(134))-set(groups[groups>=0]));assert len(unused)==27
for j,i in enumerate(missing):groups[i]=unused[j//10]
bundle=ns['Bundle'](rows,y,groups,cv['info']['source_sha256'],{})
manifest=ns['recover_cv_split'](bundle,cv)
assert manifest['split_sha256']==cv['info']['split_sha256']
print('PASS: uploaded CV manifest checksums/code/config, .py AST validation, both median epochs7, rubric identity, exact split restoration from OOF.')
# An added top-level side effect must never execute during definition extraction.
trap=export.with_name('trap.py');trap.write_text(export.read_text()+"\nraise RuntimeError('TOP LEVEL MUST NOT RUN')\n")
exec(ns['verified_export_definitions'](trap,ns['EXPECTED_DEFINITIONS'],ns['BASE_CV_CODE_SHA256'],ns['EXPECTED_ASSIGNMENTS']),ns)
changed=export.with_name('changed.py');changed.write_text(export.read_text().replace('TRAIN_SEED = 44','TRAIN_SEED = 45'))
try:ns['verified_export_definitions'](changed,ns['EXPECTED_DEFINITIONS'],ns['BASE_CV_CODE_SHA256'],ns['EXPECTED_ASSIGNMENTS'])
except ValueError:pass
else:raise AssertionError('Changed recipe accepted')
print('PASS: ignored top-level CV/export code and rejected changed hyperparameter.')
# Preserve reusable globals for a second, actual optimizer/EMA fixture.
ns['cv_fixture']=cv;ns['plan_fixture']=plan;ns['manifest_fixture']=manifest


# The following transparent fixture uses synthetic rows and random/tiny encoders only.
TECHNICAL_FIXTURE_SOURCE = r'''
import tempfile
from copy import deepcopy
from unittest.mock import patch
import torch

torch.set_num_threads(1)
real_make=make_model;real_engine=Engine;real_loader=load_final_model;real_bge=bge_features
class TinyFinalModel(torch.nn.Module):
 def __init__(self):
  super().__init__();self.scenario='S3';self.roberta=torch.nn.Linear(1,8);self.projection=torch.nn.Linear(1024,8)
  self.head=torch.nn.ModuleList([torch.nn.Linear(8,k) for k in [4,2,2,2]])
 def forward(self,features):
  h=torch.nn.functional.gelu(self.projection(features)+self.roberta(torch.ones((len(features),1))))
  logits=tuple(layer(h) for layer in self.head)
  scaled=torch.stack([(x.softmax(-1)*torch.linspace(0,1,x.shape[1])).sum(-1) for x in logits],dim=1)
  return scaled,logits
class TinyEngine:
 def __init__(self,model,texts,bge,cfg,device,roberta_tokenizer=None,contexts=None):
  self.model=model;self.bge=bge;self.texts=texts;self.tokenizer=None;self.contexts=contexts
 def forward(self,indices,return_distribution=False,**kwargs):
  p,logits=self.model(self.bge[indices]);return (p,logits) if return_distribution else p
 def predict(self,indices):
  self.model.eval()
  with torch.no_grad():return self.forward(indices).numpy()*SCORE_SPAN+SCORE_MIN
make_model=lambda scenario,cfg:TinyFinalModel()
Engine=TinyEngine
calls={'fit':0,'encode':[],'test_predictions':0}
base_fit=fit_final
def count_fit(*args,**kwargs):calls['fit']+=1;return base_fit(*args,**kwargs)
fit_final=count_fit
rows=[{'row_id':f'fixture_{i}','source_row':i+2,'response_number':str(i%2),'text':'technical fixture','question':'fixture question','reference':'fixture reference'} for i in range(12)]
y=np.array([[1+(i%4),1+(i%2),1+((i//2)%2),1+((i//3)%2)] for i in range(12)],np.float32)
bundle=Bundle(rows,y,np.arange(12),'technical-fixture',{})
manifest={'development':list(range(8)),'test':list(range(8,12)),'split_sha256':'technical-fixture'}
cfg=config({**cv_fixture['config'],'device':'cpu','output':'/tmp/e41-fixture-cache'})
plan=deepcopy(plan_fixture);plan['refit_epochs']=2;plan['split_sha256']='technical-fixture';plan['plan_sha256']='technical-fixture-plan'
def features(local,cfg,out):
 calls['encode'].append([r['row_id'] for r in local.rows])
 return torch.nn.functional.normalize(torch.arange(len(local.rows)*1024).reshape(len(local.rows),1024).float()+1,dim=1)
bge_features=features
with tempfile.TemporaryDirectory(prefix='e41_final_smoke_',dir='/tmp') as directory:
 first=refit_once(directory,plan,bundle,manifest,cfg,features)
 second=refit_once(directory,plan,bundle,manifest,cfg,features)
 assert calls['fit']==1 and first==second
 assert first['training_rows']==8 and first['training']['epochs_completed']==2 and first['training']['ema_updates_final']==2
 assert len(calls['encode'])==1 and calls['encode'][0]==[f'fixture_{i}' for i in range(8)]
 def load_tiny(directory,cfg,device):
  model=TinyFinalModel();model.load_state_dict(torch.load(Path(directory)/'model_final_ema.pt',weights_only=True));return model.eval()
 load_final_model=load_tiny
 before=calls['fit'];result=evaluate_test_once(directory,plan,bundle,manifest,cfg)
 again=evaluate_test_once(directory,plan,bundle,manifest,cfg)
 assert result==again and calls['fit']==before and len(calls['encode'])==2
 assert calls['encode'][1]==[f'fixture_{i}' for i in range(8,12)]
 tables=final_result_tables(bundle,manifest,result)
 assert tables['Prediksi Test'].shape[0]==4 and tables['Test per Trait'].shape[0]==4
 inventory=export_excel_zip(Path(directory)/'fixture_output.zip',{'04_Prediksi_dan_Evaluasi':tables,'05_Riwayat_Pelatihan':{'History':pd.DataFrame(first['training']['history'])}},{'scope':'TECHNICAL_FIXTURE_ONLY'})
 assert len(inventory)==2
 # Inference uses only three texts and never requires input teacher labels.
 def new_features(local,cfg,role):
  return np.ones((len(local.rows),1024),np.float32)/32,None,None,None
 paired_pretrained_values=new_features
 new=predict_new_answers(pd.DataFrame([{'Pertanyaan':'question','Kunci_Jawaban':'reference','Jawaban':'new answer'}]),directory,cfg)
 assert len(new)==1 and len(new.columns)==9 and calls['fit']==before
 # A modified test cache cannot silently be accepted.
 cache=Path(directory)/'test_result.json';saved=json.loads(cache.read_text());saved['prediction'][0][0]+=0.01;cache.write_text(json.dumps(saved))
 try:evaluate_test_once(directory,plan,bundle,manifest,cfg)
 except ValueError:pass
 else:raise AssertionError('Tampered prediction cache accepted')
print('PASS: real optimizer/EMA technical fixture; exactly1refit, noCVfit, holdout excluded from training, saved model reuse, test cache integrity, report ZIP, label-free new inference.')

from transformers import RobertaConfig,RobertaModel
# The real E41 scoring architecture, with a small random RoBERTa encoder.
# This validates tensor wiring and reload only; it is not pretrained AES training.
config_encoder=RobertaConfig(vocab_size=32,hidden_size=768,num_hidden_layers=4,
                            num_attention_heads=12,intermediate_size=32,
                            max_position_embeddings=514,type_vocab_size=1,
                            hidden_dropout_prob=0.0,attention_probs_dropout_prob=0.0)
def random_encoder(config,role):
 assert role=='roberta'
 return RobertaModel(config_encoder,add_pooling_layer=False)
encoder=random_encoder
vectors=torch.nn.functional.normalize(torch.randn(4,1024),dim=1)
actual=MultiTraitModel('S3',random_encoder(cfg,'roberta'),s3_mlp_dropout=cfg['s3_mlp_dropout'],
                      scalar_mix_layers=4,gamma_initial=1.0,rubric_vectors=vectors).eval()
args={'windows':{'input_ids':torch.tensor([[0,5,6,7,2]]),'attention_mask':torch.ones(1,5,dtype=torch.long)},
      'mapping':torch.tensor([0]),'n_essays':1,'bge':torch.nn.functional.normalize(torch.randn(1,1024),dim=1),
      'question_mask':torch.tensor([[1,1,0,0,0]],dtype=torch.bool),
      'answer_mask':torch.tensor([[0,0,1,1,0]],dtype=torch.bool),'return_distribution':True}
with torch.no_grad():prediction,logits=actual(**args)
assert prediction.shape==(1,4) and [x.shape[1] for x in logits]==[4,2,2,2]
with tempfile.TemporaryDirectory(prefix='e41_real_architecture_',dir='/tmp') as directory:
 torch.save(actual.state_dict(),Path(directory)/'model_final_ema.pt')
 (Path(directory)/'model_final.json').write_text(json.dumps({'model_config':{k:v for k,v in cfg.items() if k not in ('dataset','output','device','runtime')}}))
 loaded=real_loader(directory,cfg,'cpu')
 with torch.no_grad():again,_=loaded(**args)
 assert torch.allclose(prediction,again,rtol=0,atol=1e-7)
print('PASS: real E41 scorer + random4-layerRoBERTa forward, categorical dimensions4/2/2/2, safe state-dict reload and identical prediction.')

'''
exec(compile(TECHNICAL_FIXTURE_SOURCE, __file__ + ':technical_fixture', 'exec'), ns)
