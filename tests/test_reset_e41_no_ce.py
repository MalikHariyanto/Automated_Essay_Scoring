"""Controlled E41 objective ablation, synthetic CPU evidence only."""
import ast
import hashlib
import json
import torch
from test_reset_e33_trait_gate import ROOT,FOLDER,cells,namespace,run_five_fold_fixture

E40=FOLDER/'AES_Reset_E40_S3_Distribusi_Kategori_T4.ipynb'
E41=FOLDER/'AES_Reset_E41_S3_Distribusi_MSE_T4.ipynb'


def test_only_coefficient_changes_and_fingerprint():
    a,b=cells(E40),cells(E41)
    for role in ['definition:SingleScoreModel','definition:Engine','definition:fit','definition:make_model','definition:optimizer_groups','definition:make_split','metrics','rubric_settings','rubric_validation','rubric_bge_execute','bge_execute']:
        assert a[role].replace('E40','E41').replace('e40','e41')==b[role]
    ns={};exec(b['hyperparameters'],ns);assert ns['DISTRIBUTION_CE_WEIGHT']==0
    n=json.loads(E41.read_text());fp=n['metadata']['aes_standalone']['code_sha256']
    code=[]
    for c in n['cells']:
        if c['cell_type']=='code':
            ast.parse(c['source']);assert c['outputs']==[] and c['execution_count'] is None
            code.append(c['source'].replace(fp,'__RESET_E41_CODE_SHA256__'))
    assert hashlib.sha256('\n'.join(code).encode()).hexdigest()==fp
    assert E41.read_bytes()==(ROOT/'eksperimen/03_tiga_input_multi_trait/notebooks'/E41.name).read_bytes()


def test_zero_ce_gradients_and_same_initial_function():
    torch.set_num_threads(1)
    a,b=namespace(E40),namespace(E41)
    torch.manual_seed(45);old=a['PromptAwareHeads'](0.)
    torch.manual_seed(45);new=b['PromptAwareHeads'](0.)
    for k,v in old.state_dict().items():torch.testing.assert_close(v,new.state_dict()[k],rtol=0,atol=0)
    exec(b['definition:fit'] if 'definition:fit' in b else cells(E41)['definition:fit'],b)
    logits=[torch.randn(8,k,requires_grad=True) for k in [4,2,2,2]]
    y=torch.tensor([[1+i%4,1+i%2,1+(i//2)%2,1+(i//3)%2] for i in range(8)],dtype=torch.float32)
    prediction=torch.stack([(v.softmax(-1)*torch.linspace(0,1,v.shape[-1])).sum(-1) for v in logits],dim=1)
    mse=(prediction-(y-1)/torch.tensor([3,1,1,1])).square().mean()
    loss=mse+0.*b['categorical_loss'](logits,y)
    first=torch.autograd.grad(loss,logits,retain_graph=True)
    second=torch.autograd.grad(mse,logits)
    for x,z in zip(first,second):torch.testing.assert_close(x,z,rtol=0,atol=0)
    assert all(x.abs().sum()>0 for x in first)


def test_real_engine_five_folds_ema_cache_export(tmp_path):
    run_five_fold_fixture(tmp_path,E41,real_engine=True)
