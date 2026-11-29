"""Local LR ablation fixtures; not research/GPU outcomes."""
import ast
import hashlib
import json
import torch
from torch import nn
from test_reset_e33_trait_gate import ROOT,FOLDER,cells,namespace,run_five_fold_fixture

E37=FOLDER/'AES_Reset_E37_S3_Rubric_LR3e5_T4.ipynb'
E38=FOLDER/'AES_Reset_E38_S3_Rubric_LR_PerTrait_T4.ipynb'


def test_exact_language_parameters_lr_and_preserved_architecture():
    before,after=cells(E37),cells(E38)
    for role in ['definition:SingleScoreModel','definition:Engine','definition:make_model',
                 'definition:make_split','metrics','rubric_settings',
                 'rubric_validation','bge_execute','rubric_bge_execute']:
        assert before[role]==after[role]
    # Run labels in historical comments may change; numerical settings must not.
    assert ast.dump(ast.parse(before['hyperparameters']))==ast.dump(ast.parse(after['hyperparameters']))
    ns=namespace(E38)
    model=ns['MultiTraitModel']('S3',nn.Embedding(24,768),
        rubric_vectors=torch.nn.functional.normalize(torch.randn(4,1024),dim=1))
    cfg=dict(s3_encoder_lr=5e-6,projection_lr=1e-4,s3_mlp_lr=1e-4,s3_layers_lr=1e-4,
             rubric_lr=3e-5,rubric_language_lr=1e-4)
    groups=ns['optimizer_groups'](model,cfg)
    rates={id(p):g['lr'] for g in groups for p in g['params']}
    assert len(rates)==sum(len(g['params']) for g in groups)==sum(p.requires_grad for p in model.parameters())
    fast=slow=0
    for name,p in model.named_parameters():
        language=name.startswith(('head.rubric_queries.2.','head.rubric_residuals.2.'))
        rubric=name.startswith(('head.rubric_queries.','head.rubric_key.','head.rubric_residuals.'))
        expected=1e-4 if language else 3e-5 if rubric else 5e-6 if name.startswith('roberta.') else 1e-4
        assert rates[id(p)]==expected,name
        if language:fast+=p.numel()
        elif rubric:slow+=p.numel()
    assert fast==114752 and slow==393408
    n=json.loads(E38.read_text());fp=n['metadata']['aes_standalone']['code_sha256'];code=[]
    for c in n['cells']:
        if c['cell_type']=='code':
            ast.parse(c['source']);assert c['outputs']==[] and c['execution_count'] is None
            code.append(c['source'].replace(fp,'__RESET_E38_CODE_SHA256__'))
    assert hashlib.sha256('\n'.join(code).encode()).hexdigest()==fp
    assert E38.read_bytes()==(ROOT/'eksperimen/03_tiga_input_multi_trait/notebooks'/E38.name).read_bytes()


def test_real_engine_five_fold_ema_lr_audit_and_zip(tmp_path):
    run_five_fold_fixture(tmp_path,E38,real_engine=True)
