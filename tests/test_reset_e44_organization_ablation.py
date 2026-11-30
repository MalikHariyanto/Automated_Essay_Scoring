"""E44 technical checks; synthetic CPU training is not AES performance evidence."""
import hashlib
import json
import torch
from test_reset_e33_trait_gate import ROOT,FOLDER,cells,namespace,run_five_fold_fixture
from test_reset_e43_trait_paths import tiny_layout
E43=FOLDER/'AES_Reset_E43_S3_Empat_Jalur_Trait_T4.ipynb'
E44=FOLDER/'AES_Reset_E44_S3_Tanpa_Jalur_Organisasi_GPU.ipynb'


def test_organization_disabled_preserves_initialization_and_dropout_rng():
    torch.set_num_threads(1)
    a,b=namespace(E43),namespace(E44)
    torch.manual_seed(45);old=a['TraitSpecificResiduals']()
    torch.manual_seed(45);new=b['TraitSpecificResiduals']()
    for k,v in old.state_dict().items():torch.testing.assert_close(v,new.state_dict()[k],rtol=0,atol=0)
    assert sum(p.numel() for p in new.parameters())==126016
    assert sum(p.numel() for p in new.parameters() if p.requires_grad)==53888
    assert all(not p.requires_grad for m in (new.org_input,new.org_gru,new.org_output) for p in m.parameters())
    h=torch.randn(2,6,768);layout=tiny_layout(b);surface=torch.randn(1,18)
    torch.manual_seed(123);old('organisasi',h,layout,surface,1);state=torch.random.get_rng_state()
    with torch.no_grad():new.org_output.weight.fill_(10)
    torch.manual_seed(123);out=new('organisasi',h,layout,surface,1)
    assert torch.equal(state,torch.random.get_rng_state()) and out.count_nonzero()==0
    assert not next(r for r in new.report() if r['trait']=='organisasi')['active']


def test_protocol_fingerprint_and_mirrors():
    a,b=cells(E43),cells(E44)
    for role in ('definition:make_split','definition:make_model','metrics','rubric_settings','rubric_validation','rubric_bge_execute','bge_execute','definition:optimizer_groups'):
        expected=a[role] if role.startswith('rubric') else a[role].replace('E43','E44').replace('e43','e44')
        assert b[role]==expected
    n=json.loads(E44.read_text());fp=n['metadata']['aes_standalone']['code_sha256']
    code='\n'.join(c['source'].replace(fp,'__RESET_E44_CODE_SHA256__') for c in n['cells'] if c['cell_type']=='code')
    assert hashlib.sha256(code.encode()).hexdigest()==fp
    assert E44.read_bytes()==(ROOT/'eksperimen/03_tiga_input_multi_trait/notebooks'/E44.name).read_bytes()
    assert all(c['execution_count'] is None and not c['outputs'] for c in n['cells'] if c['cell_type']=='code')


def test_real_engine_five_fold_ema_cache_and_zip(tmp_path):
    run_five_fold_fixture(tmp_path,E44,real_engine=True)


def test_real_slow_tokenizer_five_fold_and_zip(tmp_path):
    run_five_fold_fixture(tmp_path,E44,real_engine=True,slow_tokenizer=True)


def test_capture_is_observational_and_handles_zero_denominator():
    ns=namespace(E44)
    # Exercise the exact audit methods with synthetic activations, without a model download.
    head_cls=next(v for v in ns.values() if isinstance(v,type) and 'begin_residual_capture' in v.__dict__)
    head=object.__new__(head_cls);torch.nn.Module.__init__(head)
    head.begin_residual_capture()
    head._residual_capture={i:[(torch.tensor([0.,2.]),torch.tensor([0.,1.]) if i!=1 else torch.zeros(2))] for i in range(4)}
    state=torch.random.get_rng_state();rows=head.end_residual_capture()
    assert torch.equal(state,torch.random.get_rng_state()) and head._residual_capture is None
    assert all(r['zero_hidden_n']==1 and r['ratio_valid_n']==1 for r in rows)
    assert rows[0]['ratio_l2_mean']==.5 and rows[1]['ratio_l2_mean']==0
    head.begin_residual_capture();head._residual_capture={i:[(torch.zeros(1),torch.ones(1))] for i in range(4)}
    assert all(r['ratio_l2_mean'] is None and r['ratio_l2_max'] is None for r in head.end_residual_capture())


def test_original_organization_head_trainable_and_capture_preserves_predictions():
    from types import SimpleNamespace
    ns=namespace(E44)
    class Encoder(torch.nn.Embedding):
        config=SimpleNamespace(num_hidden_layers=4)
        def forward(self,input_ids,**kwargs):
            h=super().forward(input_ids)
            return SimpleNamespace(hidden_states=tuple(h*(1+i*.01) for i in range(5)))
    model=ns['MultiTraitModel']('S3',Encoder(24,768),rubric_vectors=torch.randn(4,1024)).eval()
    cfg=dict(s3_encoder_lr=5e-6,projection_lr=1e-4,s3_mlp_lr=1e-4,s3_layers_lr=1e-4,rubric_lr=3e-5,trait_module_lr=3e-5)
    groups=ns['optimizer_groups'](model,cfg)
    active=next(g for g in groups if g['name']=='trait_modules')
    assert sum(p.numel() for p in active['params'])==53888
    ids={id(p) for g in groups for p in g['params']}
    assert all(id(p) not in ids for m in (model.trait_modules.org_input,model.trait_modules.org_gru,model.trait_modules.org_output) for p in m.parameters())
    windows={'input_ids':torch.arange(8)[None,:],'attention_mask':torch.ones(1,8,dtype=torch.long)}
    q=torch.tensor([[1,0,0,0,0,0,0,0]],dtype=torch.bool);ans=~q;ans[:,7]=False
    detail={'content_tokens':6,'starts':[0],'answer_positions':[[1,2,3,4,5,6]],'segments':[['q']+['a']*6+['s']]}
    layout=ns['answer_structure']([detail],[([3]*6,[0,0,1,1,2,2],3)],8,'right','cpu')
    args=dict(windows=windows,mapping=torch.tensor([0]),n_essays=1,bge=torch.randn(1,1024),question_mask=q,answer_mask=ans,structure=layout,surface=torch.randn(1,18))
    first=model(**args);state=torch.random.get_rng_state();model.head.begin_residual_capture();second=model(**args);rows=model.head.end_residual_capture()
    torch.testing.assert_close(first,second,rtol=0,atol=0)
    assert torch.equal(state,torch.random.get_rng_state()) and all(r['n']==1 for r in rows)
    second[:,1].sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for name,p in model.named_parameters() if name.startswith('head.') and 'organisasi' in name)
    assert all(p.grad is None for p in model.trait_modules.org_gru.parameters())
