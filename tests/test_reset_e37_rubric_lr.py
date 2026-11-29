"""E37 controlled LR assignment and synthetic integration; not GPU AES results."""
import ast
import hashlib
import json
import torch
from torch import nn
from test_reset_e33_trait_gate import ROOT,FOLDER,cells,namespace,run_five_fold_fixture

E35=FOLDER/'AES_Reset_E35_S3_PerTrait_EMA_RubricAttention.ipynb'
E37=FOLDER/'AES_Reset_E37_S3_Rubric_LR3e5_T4.ipynb'


def test_only_rubric_lr_changes_model_and_data_recipe_preserved():
    before,after=cells(E35),cells(E37)
    for role in ['definition:SingleScoreModel','definition:Engine','definition:make_model',
                 'hyperparameters','definition:make_split','metrics','rubric_validation',
                 'rubric_settings','bge_execute','rubric_bge_execute']:
        assert before[role]==after[role]
    ns=namespace(E37)
    model=ns['MultiTraitModel']('S3',nn.Embedding(24,768),
        rubric_vectors=torch.nn.functional.normalize(torch.randn(4,1024),dim=1))
    cfg=dict(s3_encoder_lr=5e-6,projection_lr=1e-4,s3_mlp_lr=1e-4,s3_layers_lr=1e-4,rubric_lr=3e-5)
    groups=ns['optimizer_groups'](model,cfg)
    byid={id(p):g['lr'] for g in groups for p in g['params']}
    assert len(byid)==sum(len(g['params']) for g in groups)==sum(p.requires_grad for p in model.parameters())
    count=0
    for name,p in model.named_parameters():
        isrubric=name.startswith(('head.rubric_queries.','head.rubric_key.','head.rubric_residuals.'))
        assert byid[id(p)]==(3e-5 if isrubric else 5e-6 if name.startswith('roberta.') else 1e-4)
        if isrubric:count+=p.numel()
    assert count==508160
    n=json.loads(E37.read_text());fp=n['metadata']['aes_standalone']['code_sha256'];code=[]
    for c in n['cells']:
        if c['cell_type']=='code':
            ast.parse(c['source']);assert c['outputs']==[] and c['execution_count'] is None
            code.append(c['source'].replace(fp,'__RESET_E37_CODE_SHA256__'))
    assert hashlib.sha256('\n'.join(code).encode()).hexdigest()==fp
    assert E37.read_bytes()==(ROOT/'eksperimen/03_tiga_input_multi_trait/notebooks'/E37.name).read_bytes()


def test_real_engine_five_folds_ema_runtime_accuracy_and_zip(tmp_path):
    run_five_fold_fixture(tmp_path,E37,real_engine=True)
