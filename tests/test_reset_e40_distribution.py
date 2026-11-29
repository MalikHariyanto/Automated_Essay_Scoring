"""Distributional head fixtures; not pretrained GPU research results."""
import ast
import hashlib
import json
import math
import pytest
import torch
from torch import nn
from test_reset_e33_trait_gate import ROOT,FOLDER,cells,namespace,run_five_fold_fixture

E37=FOLDER/'AES_Reset_E37_S3_Rubric_LR3e5_T4.ipynb'
E40=FOLDER/'AES_Reset_E40_S3_Distribusi_Kategori_T4.ipynb'


def test_shared_weights_probability_expected_score_and_gradients():
    torch.set_num_threads(1)
    a,b=namespace(E37),namespace(E40)
    rubric=torch.nn.functional.normalize(torch.randn(4,1024),dim=1)
    torch.manual_seed(44);old=a['MultiTraitModel']('S3',nn.Embedding(24,768),rubric_vectors=rubric)
    rng=torch.random.get_rng_state()
    torch.manual_seed(44);new=b['MultiTraitModel']('S3',nn.Embedding(24,768),rubric_vectors=rubric)
    assert torch.equal(rng,torch.random.get_rng_state())
    for key,value in old.state_dict().items():
        if '.3.' not in key:torch.testing.assert_close(new.state_dict()[key],value,rtol=0,atol=0)
    assert sum(p.numel() for p in new.parameters())-sum(p.numel() for p in old.parameters())==390
    states=[torch.randn(6,64,requires_grad=True) for _ in range(4)]
    pred,logits=new.head.finish(states,return_distribution=True)
    assert [v.shape[1] for v in logits]==[4,2,2,2]
    assert pred.shape==(6,4) and ((pred>=0)&(pred<=1)).all()
    for i,v in enumerate(logits):
        probs=v.softmax(-1)
        torch.testing.assert_close(probs.sum(-1),torch.ones(6))
        torch.testing.assert_close(pred[:,i],(probs*torch.linspace(0,1,v.shape[-1])).sum(-1))
    ns=b;exec(cells(E40)['definition:fit'],ns)
    y=torch.tensor([[1,1,1,1],[4,2,2,2],[2,1,2,1],[3,2,1,2],[1,2,2,1],[4,1,1,2]],dtype=torch.float32)
    ce=ns['categorical_loss'](logits,y)
    expected=sum(torch.nn.functional.cross_entropy(v,y[:,i].long()-1)/math.log(v.shape[1]) for i,v in enumerate(logits))/4
    torch.testing.assert_close(ce,expected)
    ((pred-(y-1)/torch.tensor([3,1,1,1])).square().mean()+.02*ce).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for name in new.head.heads for p in new.head.heads[name][3].parameters())
    assert all(s.grad.abs().sum()>0 for s in states)
    with pytest.raises(ValueError):ns['categorical_loss'](logits,y+.2)
    with pytest.raises(ValueError):ns['categorical_loss'](logits,y*10)
    extreme=tuple(torch.full_like(v,-10000).scatter(1,torch.zeros(6,1,dtype=torch.long),10000) for v in logits)
    assert torch.isfinite(ns['categorical_loss'](extreme,y))
    restored=b['MultiTraitModel']('S3',nn.Embedding(24,768),rubric_vectors=rubric)
    restored.load_state_dict(new.state_dict())
    torch.testing.assert_close(restored.head.finish(states),new.head.finish(states))
    groups=b['optimizer_groups'](new,dict(s3_encoder_lr=5e-6,projection_lr=1e-4,s3_mlp_lr=1e-4,s3_layers_lr=1e-4,rubric_lr=3e-5))
    ids=[id(p) for g in groups for p in g['params']];assert len(ids)==len(set(ids))==sum(p.requires_grad for p in new.parameters())


def test_standalone_fingerprint_and_preserved_protocol():
    a,b=cells(E37),cells(E40)
    for role in ['definition:make_split','metrics','rubric_settings','rubric_validation','bge_execute','rubric_bge_execute','definition:make_model','definition:optimizer_groups']:
        assert a[role]==b[role]
    n=json.loads(E40.read_text());fp=n['metadata']['aes_standalone']['code_sha256'];source=[]
    for c in n['cells']:
        if c['cell_type']=='code':
            ast.parse(c['source']);assert c['outputs']==[] and c['execution_count'] is None
            source.append(c['source'].replace(fp,'__RESET_E40_CODE_SHA256__'))
    assert hashlib.sha256('\n'.join(source).encode()).hexdigest()==fp
    assert E40.read_bytes()==(ROOT/'eksperimen/03_tiga_input_multi_trait/notebooks'/E40.name).read_bytes()
    assert 'rubric_context_queries' not in b['definition:SingleScoreModel']
    assert list(b).index('fold_1')<list(b).index('fold_5')<list(b).index('final_report')


def test_real_engine_five_fold_ema_cache_export(tmp_path):
    run_five_fold_fixture(tmp_path,E40,real_engine=True)
