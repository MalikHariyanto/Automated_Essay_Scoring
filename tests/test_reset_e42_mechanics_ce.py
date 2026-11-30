"""Mechanics-only CE correctness and real Engine fixture, not AES outcomes."""
import ast
import hashlib
import json
import torch
from test_reset_e33_trait_gate import ROOT,FOLDER,cells,namespace,run_five_fold_fixture
E41=FOLDER/'AES_Reset_E41_S3_Distribusi_MSE_T4.ipynb'
E42=FOLDER/'AES_Reset_E42_S3_CE_Khusus_Mekanik_T4.ipynb'


def test_preserved_model_protocol_and_fingerprint():
    a,b=cells(E41),cells(E42)
    for role in ['definition:SingleScoreModel','definition:Engine','definition:make_model','definition:optimizer_groups','definition:make_split','metrics','rubric_settings','rubric_validation','rubric_bge_execute','bge_execute']:
        assert a[role].replace('E41','E42').replace('e41','e42')==b[role]
    ns={};exec(b['hyperparameters'],ns)
    assert ns['DISTRIBUTION_CE_WEIGHT']==.02 and ns['DISTRIBUTION_CE_TRAITS']==[0,0,0,1]
    n=json.loads(E42.read_text());fp=n['metadata']['aes_standalone']['code_sha256'];code=[]
    for c in n['cells']:
        if c['cell_type']=='code':
            ast.parse(c['source']);assert c['outputs']==[] and c['execution_count'] is None
            code.append(c['source'].replace(fp,'__RESET_E42_CODE_SHA256__'))
    assert hashlib.sha256('\n'.join(code).encode()).hexdigest()==fp
    assert E42.read_bytes()==(ROOT/'eksperimen/03_tiga_input_multi_trait/notebooks'/E42.name).read_bytes()


def test_only_mechanics_receives_direct_ce_gradient_at_e40_strength():
    torch.set_num_threads(1)
    ns=namespace(E42);exec(cells(E42)['definition:fit'],ns)
    logits=[torch.randn(8,k,requires_grad=True) for k in [4,2,2,2]]
    y=torch.tensor([[1+i%4,1+i%2,1+(i//2)%2,1+(i//3)%2] for i in range(8)],dtype=torch.float32)
    terms=ns['categorical_loss'](logits,y,return_per_trait=True)
    contribution=.02*(terms*torch.tensor([0,0,0,1])).mean()
    torch.testing.assert_close(contribution,.005*terms[3])
    gradient=torch.autograd.grad(contribution,logits,retain_graph=True)
    assert all(g.eq(0).all() for g in gradient[:3]) and gradient[3].abs().sum()>0
    reference=torch.autograd.grad(.02*terms.mean(),logits,retain_graph=True)
    torch.testing.assert_close(gradient[3],reference[3],rtol=0,atol=0)
    prediction=torch.stack([(v.softmax(-1)*torch.linspace(0,1,v.shape[-1])).sum(-1) for v in logits],dim=1)
    mse=(prediction-(y-1)/torch.tensor([3,1,1,1])).square().mean()
    gradients=torch.autograd.grad(mse+contribution,logits)
    assert all(g.abs().sum()>0 and torch.isfinite(g).all() for g in gradients)


def test_real_engine_five_folds_ema_cache_export(tmp_path):
    run_five_fold_fixture(tmp_path,E42,real_engine=True)
