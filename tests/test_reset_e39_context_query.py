"""Test input-adaptive rubric attention; synthetic fixtures, not AES results."""
import ast
import json
import hashlib
import torch
from torch import nn
from test_reset_e33_trait_gate import ROOT,FOLDER,cells,namespace,run_five_fold_fixture

E37=FOLDER/'AES_Reset_E37_S3_Rubric_LR3e5_T4.ipynb'
E39=FOLDER/'AES_Reset_E39_S3_Rubric_Context_Query_T4.ipynb'


def test_initial_control_equivalence_query_adaptation_and_gradients():
    torch.set_num_threads(1)
    a,b=namespace(E37),namespace(E39)
    rubric=torch.nn.functional.normalize(torch.randn(4,1024),dim=1)
    torch.manual_seed(44);old=a['MultiTraitModel']('S3',nn.Embedding(24,768),rubric_vectors=rubric).eval()
    rng=torch.random.get_rng_state()
    torch.manual_seed(44);new=b['MultiTraitModel']('S3',nn.Embedding(24,768),rubric_vectors=rubric).eval()
    assert torch.equal(rng,torch.random.get_rng_state())
    for key,value in old.state_dict().items():torch.testing.assert_close(new.state_dict()[key],value,rtol=0,atol=0)
    assert sum(p.numel() for p in new.parameters())-sum(p.numel() for p in old.parameters())==262144
    fusion=torch.randn(2,1024);tokens=torch.randn(3,7,768);mapping=torch.tensor([0,0,1])
    question=torch.tensor([[1,0,0,0,0,0,0]]*3,dtype=torch.bool)
    answer=torch.tensor([[0,0,1,1,1,0,0]]*3,dtype=torch.bool)
    for i in range(4):
        torch.testing.assert_close(new.head.trait_state(fusion,tokens,question,answer,mapping,i,rubric[i]),
            old.head.trait_state(fusion,tokens,question,answer,mapping,i,rubric[i]),rtol=0,atol=0)
    with torch.no_grad():
        for layer in new.head.rubric_context_queries:layer.weight.normal_(0,.01)
        for layer in new.head.rubric_residuals:layer.weight.normal_(0,.01)
        # Isolate new organisation context path from the old fusion MLP.
        new.head.heads['organisasi'][0].weight.zero_();new.head.heads['organisasi'][0].bias.zero_()
    call=lambda f,t: new.head.trait_state(f,t,question,answer,mapping,1,rubric[1])
    original=call(fusion,tokens)
    assert not torch.allclose(original,call(fusion+torch.randn_like(fusion),tokens))
    changed=tokens.clone();changed[~answer]+=1000
    torch.testing.assert_close(original,call(fusion,changed),rtol=0,atol=0)
    sum(new.head.trait_state(fusion,tokens,question,answer,mapping,i,rubric[i]).square().mean() for i in range(4)).backward()
    assert all(p.grad is not None and p.grad.abs().sum()>0 for p in new.head.rubric_context_queries.parameters())
    groups=b['optimizer_groups'](new,dict(s3_encoder_lr=5e-6,projection_lr=1e-4,s3_mlp_lr=1e-4,s3_layers_lr=1e-4,rubric_lr=3e-5))
    ids=[id(p) for g in groups for p in g['params']]
    assert len(ids)==len(set(ids))==sum(p.requires_grad for p in new.parameters())
    assert sum(p.numel() for g in groups if g['name']=='rubric' for p in g['params'])==770304


def test_recipe_and_standalone_fingerprint():
    a,b=cells(E37),cells(E39)
    for role in ['definition:Engine','definition:make_model','definition:make_split','metrics',
                 'rubric_settings','rubric_validation','bge_execute','rubric_bge_execute']:
        assert a[role]==b[role]
    assert ast.dump(ast.parse(a['hyperparameters']))==ast.dump(ast.parse(b['hyperparameters']))
    n=json.loads(E39.read_text());fp=n['metadata']['aes_standalone']['code_sha256'];source=[]
    for c in n['cells']:
        if c['cell_type']=='code':
            ast.parse(c['source']);assert c['outputs']==[] and c['execution_count'] is None
            source.append(c['source'].replace(fp,'__RESET_E39_CODE_SHA256__'))
    assert hashlib.sha256('\n'.join(source).encode()).hexdigest()==fp
    assert E39.read_bytes()==(ROOT/'eksperimen/03_tiga_input_multi_trait/notebooks'/E39.name).read_bytes()


def test_real_engine_five_folds_gradients_cache_and_export(tmp_path):
    run_five_fold_fixture(tmp_path,E39,real_engine=True)
