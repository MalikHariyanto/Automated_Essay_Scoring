import sys,json,importlib.util
from pathlib import Path
import numpy as np,torch
from transformers import RobertaConfig,RobertaModel
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from audit_e61_trained_gradients import measure_gradient_terms
n=json.load(open(ROOT/'notebooks/multitrait_reset/AES_Reset_E61_S3_E48_Refit_Horizon_Parity.ipynb'));roles={c['metadata'].get('aes_multitrait_role'):''.join(c['source']) for c in n['cells'] if c['cell_type']=='code'}
ns={'__name__':'gradient_fixture'}
for role in ['imports','base_settings','serialization','data_definitions','paired_tokenization','scalar_mix','trait_heads','base_model','fusion_e48','base_metrics','e48_optimizer','ema_and_optimizer']:
 exec(compile(roles[role],role,'exec'),ns)
torch.set_num_threads(2);torch.manual_seed(17)
from types import SimpleNamespace
cfg={'s3_mlp_dropout':.2,'scalar_mix_layers':1,'scalar_mix_gamma_initial':1.,'fusion_layer_norm':True,'development_indices':[0,1],'organization_loss_ratio':1.2}
enc=RobertaModel(RobertaConfig(vocab_size=100,hidden_size=768,intermediate_size=64,num_hidden_layers=1,num_attention_heads=12,max_position_embeddings=64),add_pooling_layer=False)
m=ns['FusionJoint'](enc,cfg,torch.randn(4,1024));m.eval()
with torch.no_grad():m.head.trait_residual.weight.normal_(0,.01)
bundle=SimpleNamespace(y=np.array([[3,1,2,2],[4,2,1,1]],dtype=np.float32))
ns['raw_joint_targets']=lambda b,ids:np.column_stack([b.y[ids],b.y[ids].sum(1)])
bge=torch.randn(2,1024);tok=torch.randint(3,99,(2,12));mask=torch.ones_like(tok);qm=torch.zeros_like(tok,dtype=torch.bool);qm[:,:4]=True;am=~qm
class Engine:
 def forward(self,ids):
  return m({'input_ids':tok[ids],'attention_mask':mask[ids]},torch.arange(len(ids)),len(ids),bge[ids],qm[ids],am[ids])
e=Engine();before={k:v.clone() for k,v in m.state_dict().items()};original=m.head.finish
r=measure_gradient_terms(m,e,bundle,[0,1],ns,cfg)
assert all(torch.equal(v,before[k]) for k,v in m.state_dict().items())
assert r['sample_N']==2 and len(r['pairwise'])==10 and all(x['defined_cosines']==2 for x in r['pairwise'])
assert all(-1.00001<=x['mean_cosine']<=1.00001 for x in r['pairwise'])
assert any(x>0 for x in r['relation_bypass_mean_abs_raw_change'].values())
assert m.head.finish==original
print('PASS real architecture random fixture: five pointwise loss gradients / ten pairs / finite cosines / relation bypass / no state mutation / restored method. NOT trained-data gradients.')
