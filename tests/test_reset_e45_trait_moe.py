"""E45 supervised MoE regression checks. Technical fixtures do not establish AES improvement."""
import ast
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from test_reset_e33_trait_gate import ROOT, FOLDER, cells, namespace, run_five_fold_fixture

E41 = FOLDER / 'AES_Reset_E41_S3_Distribusi_MSE_T4.ipynb'
E45 = FOLDER / 'AES_Reset_E45_S3_Trait_MoE_GPU.ipynb'


class Encoder(nn.Embedding):
    config = SimpleNamespace(num_hidden_layers=4)

    def forward(self, input_ids, **kwargs):
        hidden = super().forward(input_ids)
        return SimpleNamespace(hidden_states=tuple(hidden * (1 + i * .01) for i in range(5)))


def test_model_starts_exactly_as_e41_and_preserves_rng():
    before, after = namespace(E41), namespace(E45)
    rubrics = torch.randn(4, 1024)
    torch.manual_seed(45)
    a = before['MultiTraitModel']('S3', Encoder(32, 768), rubric_vectors=rubrics).eval()
    rng = torch.random.get_rng_state()
    torch.manual_seed(45)
    b = after['MultiTraitModel']('S3', Encoder(32, 768), rubric_vectors=rubrics).eval()
    assert torch.equal(rng, torch.random.get_rng_state())
    for name, value in a.state_dict().items():
        torch.testing.assert_close(value, b.state_dict()[name], rtol=0, atol=0)
    assert sum(p.numel() for p in b.parameters()) - sum(p.numel() for p in a.parameters()) == 42124
    tokens = torch.tensor([[3,4,5,6],[7,8,9,10]])
    question = torch.tensor([[True,False,False,False]]*2)
    kwargs = dict(windows={'input_ids':tokens,'attention_mask':torch.ones_like(tokens)},
        mapping=torch.arange(2), n_essays=2, bge=torch.randn(2,1024),
        question_mask=question, answer_mask=~question)
    torch.testing.assert_close(a(**kwargs), b(**kwargs), rtol=0, atol=0)


def test_shared_private_paths_learn_and_router_diagnostics_roundtrip():
    cls = namespace(E45)['TraitMixtureOfExperts']
    torch.manual_seed(456)
    model = cls()
    states = [torch.randn(9,64,requires_grad=True) for _ in range(4)]
    names = ['isi','organisasi','kebahasaan','mekanik']
    model.begin_capture()
    prediction = model(states)
    rows = model.end_capture(names)
    for x,y in zip(states,prediction):torch.testing.assert_close(x,y,rtol=0,atol=0)
    assert all(abs(r['weight_mean']-1/3)<1e-6 and r['residual_l2_mean']==0 for r in rows)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.01)
    targets = [torch.randn_like(state) for state in states]
    for step in range(4):
        optimizer.zero_grad()
        outputs = model(states)
        loss = sum((p-t).square().mean() for p,t in zip(outputs,targets))
        loss.backward()
        if step==0:
            assert all(r.weight.grad.abs().sum()>0 for r in model.residuals)
            assert all(r.weight.grad.count_nonzero()==0 for r in model.routers)
        optimizer.step()
    assert all(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())
    assert all(layer[0].weight.grad.abs().sum()>0 for layer in model.private_experts)
    model.eval()
    expected = model(states)
    model.begin_capture()
    model([s[:3] for s in states]); model([s[3:] for s in states])
    report = model.end_capture(names)
    assert len(report)==12 and all(r['n']==9 and r['residual_l2_mean']>0 for r in report)
    for name in names:
        assert np.isclose(sum(r['weight_mean'] for r in report if r['trait']==name),1.)
    assert any(r['weight_std']>0 for r in report)
    restored = cls()
    restored.load_state_dict(model.state_dict())
    for x,y in zip(expected,restored(states)):torch.testing.assert_close(x,y,rtol=0,atol=0)


def test_optimizer_routes_every_parameter_once_and_only_adds_moe_group():
    ns=namespace(E45)
    model=ns['MultiTraitModel']('S3',Encoder(24,768),rubric_vectors=torch.randn(4,1024))
    cfg=dict(s3_encoder_lr=5e-6,projection_lr=1e-4,s3_mlp_lr=1e-4,s3_layers_lr=1e-4,rubric_lr=3e-5,moe_lr=1e-4)
    groups=ns['optimizer_groups'](model,cfg)
    assert len(groups)==6
    group=next(g for g in groups if g['name']=='moe')
    assert group['lr']==1e-4 and sum(p.numel() for p in group['params'])==42124
    ids=[id(p) for g in groups for p in g['params']]
    assert len(ids)==len(set(ids))==sum(1 for p in model.parameters() if p.requires_grad)


def test_mixed_precision_forward_backward_is_finite():
    cls=namespace(E45)['TraitMixtureOfExperts']
    model=cls()
    states=[torch.randn(3,64) for _ in range(4)]
    with torch.autocast('cpu',dtype=torch.bfloat16):
        result=model(states)
        loss=sum(x.float().square().mean() for x in result)
    loss.backward()
    assert all(torch.isfinite(x).all() for x in result)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_normal_model_factory_uses_declared_expert_configuration():
    ns=namespace(E45)
    ns.update(encoder=lambda *a:Encoder(24,768),rubric_embeddings=torch.randn(4,1024))
    exec(cells(E45)['definition:make_model'],ns)
    cfg=dict(s3_mlp_dropout=.2,scalar_mix_layers=4,scalar_mix_gamma_initial=1.,
             moe_shared_experts=2,moe_width=64)
    model=ns['make_model']('S3',cfg)
    assert len(model.head.trait_moe.shared_experts)==2
    with pytest.raises(ValueError,match='hidden64'):
        ns['make_model']('S3',{**cfg,'moe_width':32})


@pytest.mark.parametrize('gpu',['Tesla T4','NVIDIA L4','NVIDIA A100-SXM4-40GB'])
def test_cuda_guard_accepts_supported_gpus(gpu):
    tree=ast.parse(cells(E45)['prepare'])
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='require_cuda_for_e45_moe')
    ns={'torch':SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:True,get_device_name=lambda *a:gpu))}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'guard','exec'),ns)
    assert ns[node.name]()==gpu
    ns['torch'].cuda.is_available=lambda:False
    with pytest.raises(RuntimeError):ns[node.name]()


@pytest.mark.parametrize('width,shared',[(0,2),(64,0),(64,2.5)])
def test_moe_rejects_unsupported_dimensions(width,shared):
    with pytest.raises(ValueError):
        namespace(E45)['TraitMixtureOfExperts'](width,shared)


def test_notebook_clean_fingerprint_protocol_and_no_teacher():
    base,new=cells(E41),cells(E45)
    for role in ['definition:fit','definition:Engine','definition:make_split','metrics',
                 'rubric_settings','rubric_validation','rubric_bge_execute','bge_execute']:
        expected=base[role] if role.startswith('rubric') else base[role].replace('E41','E45').replace('e41','e45')
        assert new[role]==expected
    assert 'teacher_execute' not in new and 'pairwise_helpers' not in new
    code='\n'.join(new.values())
    for forbidden in ['Qwen','AutoModelForCausalLM','pairwise_backward','cosine_similarity(']:
        assert forbidden not in code
    notebook=json.loads(E45.read_text())
    fp=notebook['metadata']['aes_standalone']['code_sha256']
    source='\n'.join(c['source'].replace(fp,'__RESET_E45_MOE_CODE_SHA256__')
                     for c in notebook['cells'] if c['cell_type']=='code')
    assert hashlib.sha256(source.encode()).hexdigest()==fp
    for c in notebook['cells']:
        if c['cell_type']=='code':
            ast.parse(c['source'])
            assert not c['outputs'] and c['execution_count'] is None
    assert E45.read_bytes()==(ROOT/'eksperimen/03_tiga_input_multi_trait/notebooks'/E45.name).read_bytes()


def test_real_engine_five_fold_ema_resume_and_final_export(tmp_path):
    ns=run_five_fold_fixture(tmp_path,E45,real_engine=True)
    ns.update(model_stage_ready=lambda *a:True,display=lambda *a:None)
    exec(cells(E45)['final_report'],ns)
    assert (tmp_path/'Hasil_AES_Reset_E45_MoE_Validasi_04_05.zip').is_file()
    for result in ns['fold_results'].values():
        assert result['training']['optimizer_group_counts']['moe']==42124
        assert all(row['residual_weight_norm']>0 for row in result['training']['moe_B'])
    ns['cfg']['moe_lr']=3e-5
    with pytest.raises(ValueError,match='Cache fold'):
        ns['run_validation_fold'](1)
