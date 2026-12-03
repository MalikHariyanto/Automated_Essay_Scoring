"""CPU fixture checks, never research performance evidence."""
import ast,json,hashlib,tempfile
from pathlib import Path
import torch,numpy as np
from transformers import RobertaConfig,RobertaModel
ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(2)
for number in (53,):
 run=f'E{number}';low=run.lower();name=next((ROOT/'notebooks/multitrait_reset').glob(f'AES_Reset_{run}_S3_*.ipynb'))
 n=json.loads(name.read_text());fp=n['metadata']['aes_standalone']['code_sha256']
 assert hashlib.sha256('\n'.join(''.join(c['source']).replace(fp,f'__{run}_CODE_SHA256__') for c in n['cells'] if c['cell_type']=='code').encode()).hexdigest()==fp
 assert name.read_bytes()==(ROOT/'eksperimen/03_tiga_input_multi_trait/notebooks'/name.name).read_bytes()
 sources={c['metadata']['aes_multitrait_role']:''.join(c['source']) for c in n['cells'] if c['cell_type']=='code'}
 assert sum(r.startswith('cv_E50') for r in sources)==1
 ns={'__name__':'technical_check'}
 for role in ('imports','base_settings','e41_architecture_support','joint_data_helpers','joint_models','e50_optimizer','e50_runtime','e50_cache','e50_final_test_helpers','joint_reports','e50_input_helpers'):
  exec(sources[role],ns)
 prep=ast.parse(sources['prepare_e50'])
 base=next(ast.literal_eval(x.value.args[0]) for x in prep.body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='BASE_CFG' for t in x.targets) and isinstance(x.value,ast.Call))
 ns.update(FUSION_MODE='gated')
 cfg=ns['config']({**base,'device':'cpu','epochs':2,'scenario':'S3','effective_batch':4,'micro_batch':1})
 rows=[{'row_id':f'fixture_{i}','student':f'student_{i//10}','school':'fixture','response_number':str(i%10+1),'question':'fixture question','reference':'fixture key','text':'fixture answer','raw_text':'fixture answer'} for i in range(60)]
 y=np.array([[1+i%4,1+i%2,1+(i//2)%2,1+(i//3)%2] for i in range(60)],np.float32)
 tiny=ns['Bundle'](rows,y,np.arange(60)//10,'fixture',{'excluded_zero_answers':[]})
 split={'development':list(range(50)),'test':list(range(50,60)),'split_sha256':'fixture','folds':[{'train':[i for i in range(50) if i//10!=f],'validation':list(range(f*10,f*10+10))} for f in range(5)]}
 ns['encoder']=lambda *a:RobertaModel(RobertaConfig(vocab_size=64,hidden_size=768,intermediate_size=16,num_hidden_layers=4,num_attention_heads=12,max_position_embeddings=64,hidden_dropout_prob=0,attention_probs_dropout_prob=0),add_pooling_layer=False)
 class Engine:
  def __init__(self,model,bundle,bge,cfg,tok=None):self.model,self.bge=model,bge;self.tok=None
  def forward(self,ids):
   k=len(ids)
   return self.model(windows={'input_ids':torch.tensor([[0,5+i%10,6,7,8,2] for i in ids]),'attention_mask':torch.ones(k,6,dtype=torch.long)},mapping=torch.arange(k),n_essays=k,bge=self.bge[ids],question_mask=torch.tensor([[0,1,0,0,0,0]]*k,dtype=torch.bool),answer_mask=torch.tensor([[0,0,1,1,1,0]]*k,dtype=torch.bool))
  def predict(self,ids):
   self.model.eval()
   with torch.no_grad():return self.forward(ids).float().numpy()*ns['JOINT_SPAN']+ns['JOINT_MIN']
 ns['JointEngine']=Engine
 bge=torch.randn(60,1024);rubric=torch.nn.functional.normalize(torch.randn(4,1024),dim=1)
 for mode in ('gated',):
  ns['FUSION_MODE']=mode;recipe=ns[f'{low}_recipes'](cfg)[0]
  assert len(ns[f'{low}_recipes'](cfg))==1 and recipe['class_loss_ratios']==[1.2,1.,1.]
  if number==53:
   module=ns['EncoderConcat'](mode);r=torch.randn(4,768);b=torch.randn(4,256)
   assert sum(p.numel() for p in module.parameters())==8200
   for index in range(4):
    assert torch.equal(module(r,b,index),torch.cat([r,b],1))
   module(r,b,2).square().sum().backward()
   assert module.routers[2].weight.grad.abs().sum()>0
   assert all(p.grad is None for i, router in enumerate(module.routers) if i!=2 for p in router.parameters())
   with torch.no_grad(): module.routers[2].weight[0,0]=1
   assert not torch.equal(module(r,b,2),module(r,b,1))
  if number==52:
   pred=torch.rand(8,5,requires_grad=True);raw=torch.tensor(ns['raw_joint_targets'](tiny,list(range(8))));target=(raw-torch.tensor(ns['JOINT_MIN']))/torch.tensor(ns['JOINT_SPAN']);weights,_=ns[f'{low}_class_weights'](y[:8],recipe['class_loss_ratios'])
   loss,*_=ns['joint_loss'](pred,target,raw,recipe,torch.tensor(weights));zero,*_=ns['joint_loss'](pred,target,raw,{**recipe,'consistency_weight':0},torch.tensor(weights))
   expected=.1*(pred[:,4]-(pred[:,:4]*torch.tensor([3.,1.,1.,1.])).sum(1)/6).square().mean()
   torch.testing.assert_close(loss-zero,expected);expected.backward();assert pred.grad[:,:4].abs().sum()>0 and pred.grad[:,4].abs().sum()>0
  state,pred,info=ns['train_joint'](tiny,list(range(8)),[8,9,10,11],bge,recipe,rubric,2,44)
  assert pred.shape==(4,5) and info['ema_updates']>0
  if number==53:
   assert info['fusion_audit']['n_trait_vectors']==16
   assert 'mekanik_alpha_R_std' in info['fusion_audit']
  real=ns['cached_fit']
  def fixture(folder,bundle,training,validation,bge,cfg,rubric,epochs,seed):
   assert not set(training)&set(validation) and not set(validation)&set(split['test'])
   _,wr=ns[f'{low}_class_weights'](bundle.y[training],cfg['class_loss_ratios'])
   return ns['raw_joint_targets'](bundle,validation)+.1,{'best_epoch':1,'class_weights_training_only':wr,'history':[], 'fusion_audit':info['fusion_audit']}
  ns['cached_fit']=fixture
  with tempfile.TemporaryDirectory() as tmp:
   result=ns[f'{low}_run_cv'](tiny,split,bge,recipe,rubric,tmp)
   winner,seal,summary=ns[f'{low}_seal']([result],tiny,split,tmp)
   z,t4,t5=ns[f'{low}_report'](tiny,split,[result],winner,seal,tmp,ns['raw_joint_targets'](tiny,split['test'])+.1)
   assert z.exists() and len(t4['Metrik Utama per Trait'])==8
   if number==53:assert len(t5['Audit Fusion'])==5
  ns['cached_fit']=real
  print('PASS',run,mode,'actual CPU fit/EMA/gradient + five-fold selection/seal/ZIP fixture')
print('All checks passed; pretrained GPU not run.')
