"""Real E61 architecture with random fixture weights; not a trained-model result."""
from pathlib import Path
import json,sys
import numpy as np,torch
from transformers import RobertaConfig,RobertaModel
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from audit_e61_batch_relation import measure_batches,bypass_relation,summarize_gram
nb=json.loads((ROOT/'notebooks/multitrait_reset/AES_Reset_E61_S3_E48_Refit_Horizon_Parity.ipynb').read_text());roles={c['metadata'].get('aes_multitrait_role'):''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'}
ns={'__name__':'e61_batch_fixture'}
for role in ['imports','base_settings','serialization','data_definitions','paired_tokenization','scalar_mix','trait_heads','base_model','fusion_e48','base_metrics','e48_optimizer','ema_and_optimizer']:
    exec(compile(roles[role],role,'exec'),ns)
torch.set_num_threads(2);torch.manual_seed(17)
cfg={'s3_mlp_dropout':.2,'scalar_mix_layers':1,'scalar_mix_gamma_initial':1.,'fusion_layer_norm':True,'development_indices':[0,1,2,3],'organization_loss_ratio':1.2,'total_loss_weight':.5}
encoder=RobertaModel(RobertaConfig(vocab_size=100,hidden_size=768,intermediate_size=64,num_hidden_layers=1,num_attention_heads=12,max_position_embeddings=64),add_pooling_layer=False)
model=ns['FusionJoint'](encoder,cfg,torch.randn(4,1024));model.eval()
with torch.no_grad():model.head.trait_residual.weight.normal_(0,.01)
bundle=SimpleNamespace(y=np.array([[3,1,1,2],[4,2,1,1],[2,1,2,1],[4,2,2,2]],dtype=np.float32))
ns['raw_joint_targets']=lambda b,ix:np.column_stack([b.y[ix],b.y[ix].sum(1)])
bge=torch.randn(4,1024);tokens=torch.randint(3,99,(4,12));mask=torch.ones_like(tokens);qm=torch.zeros_like(tokens,dtype=torch.bool);qm[:,:4]=True;am=~qm
class Engine:
    def forward(self,ids):return model({'input_ids':tokens[ids],'attention_mask':mask[ids]},torch.arange(len(ids)),len(ids),bge[ids],qm[ids],am[ids])
engine=Engine();before={k:v.clone() for k,v in model.state_dict().items()};original=model.head.finish
result=measure_batches(model,engine,bundle,[0,1,2,3],ns,cfg,batch_size=2)
assert result['N']==4 and len(result['pairwise_batches'])==20 and len(result['joint_alignment_batches'])==10
assert model.head.finish==original and all(torch.equal(v,before[k]) for k,v in model.state_dict().items())
for r in result['relation_signed_ablation']:
    assert r['bypass_error_lower']+r['bypass_error_higher']+r['bypass_error_equal']==r['N']
    assert r['bypass_correct']-r['normal_correct']==r['normal_errors_fixed']-r['new_errors_from_bypass']
# Verify reported batch gradient norm against a directly differentiated mean loss on the same batch.
parameters=[p for p in model.parameters() if p.requires_grad];raw=ns['raw_joint_targets'](bundle,[0,1]);pred=engine.forward([0,1]);target=torch.tensor((raw-ns['JOINT_MIN'])/ns['JOINT_SPAN']);loss=(pred[:,0]-target[:,0]).square().mean()/6
grad=torch.autograd.grad(loss,parameters,allow_unused=True);direct=torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for p,g in zip(parameters,grad)]);reported=next(r for r in result['pairwise_batches'] if r['batch']==1 and r['loss_a']=='isi')['norm_a'];assert abs(float(direct.norm())-reported)<1e-6
# Signed bypass must match direct zero-residual forward, not a recomputed encoder or magnitude-only statistic.
states=[torch.randn(2,64) for _ in range(4)]
with torch.no_grad():
    baseline=bypass_relation(model,states,ns['TRAITS']);saved=model.head.trait_residual.weight.clone();model.head.trait_residual.weight.zero_();zeroed=model.head.finish(states);model.head.trait_residual.weight.copy_(saved)
assert torch.equal(baseline,zeroed)
# Joint-gradient first-order geometry equals an explicit vector sum.
g=[torch.tensor([1.,2.]),torch.tensor([-2.,0.]),torch.tensor([0.,3.]),torch.tensor([1.,1.]),torch.tensor([.5,-.2])];norms=[float(x.norm()) for x in g]
_,alignment=summarize_gram(g,norms,list(__import__('itertools').combinations(range(5),2)));total=sum(g)
for v,r in zip(g,alignment):assert abs(r['dot_with_joint']-float(torch.dot(v,total)))<1e-5
assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items())
print('PASS batch-mean gradients versus direct differentiation; ten pairs; signed error/count consistency; exact relation bypass versus zero residual; joint geometry; no state mutation/method leak. Synthetic fixture only.')
