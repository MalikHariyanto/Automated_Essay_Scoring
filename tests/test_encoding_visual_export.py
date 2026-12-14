"""Technical CPU fixture. No research checkpoint or student data is used."""
import importlib.util
import json
from pathlib import Path
import sys
import types
import zipfile

import numpy as np
import pytest
import torch
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import extract_kode2_embedding_readonly as core
import visualisasi_encoding_kode2 as visual


class ToyTokenizer:
    padding_side = 'right'
    def __call__(self, text, **kwargs):
        # Character offsets keep segment masks testable across short windows.
        return {'input_ids':[2+ord(c)%60 for c in text], 'offset_mapping':[(i,i+1) for i in range(len(text))]}
    def build_inputs_with_special_tokens(self, ids):return [0,*ids,1]
    def pad(self, chunks, **kwargs):
        width=max(len(c['input_ids']) for c in chunks)
        return {key:torch.tensor([c[key]+[0]*(width-len(c[key])) for c in chunks]) for key in ['input_ids','attention_mask']}
    def convert_ids_to_tokens(self, ids):return ['t'+str(i) for i in ids]


class ToyEncoder(torch.nn.Module):
    def __init__(self,width):
        super().__init__();self.embedding=torch.nn.Embedding(64,width)
    def get_input_embeddings(self):return self.embedding
    def forward(self,input_ids,attention_mask,**kwargs):
        x=self.embedding(input_ids)
        # Masked context makes the last layer distinguishable from lookup values.
        context=(x*attention_mask[...,None]).sum(1,keepdim=True)/attention_mask.sum(1)[:,None,None]
        return types.SimpleNamespace(hidden_states=tuple(x*(1+k*.1)+context*.02 for k in range(5)))


def config(scenario):
    return dict(scenario=scenario,architecture_variant=2,scalar_mix_layers=4,scalar_mix_gamma_initial=1.,
                simple_dropout=.3,lmf_rank=4,lmf_dropout=.3,device='cpu',input_format='single_sequence',
                roberta_max_length=32,bge_max_length=40,roberta_overlap=8,bge_overlap=8,bge_batch=2,
                roberta={'checkpoint':'FIXTURE_ROBERTA','revision':'fixture'},
                bge={'checkpoint':'FIXTURE_BGE','revision':'fixture'})


@pytest.fixture
def setup_models(monkeypatch):
    torch.set_num_threads(2);torch.manual_seed(42)
    monkeypatch.setattr(core,'tokenizer',lambda *args:ToyTokenizer())
    monkeypatch.setattr(core,'frozen_bge_backbone',lambda cfg,device:ToyEncoder(1024).to(device).eval().requires_grad_(False))
    def factory(record):
        scenario=record['cfg']['scenario']
        model=core.CommonAttentionModel(None if scenario=='S2' else ToyEncoder(768),record['cfg'])
        if scenario=='S3':
            with torch.no_grad():model.fusion.alpha.fill_(-.07)
        return model
    monkeypatch.setattr(core,'load_extraction_model',factory)
    return factory


def bundle():
    rows=[dict(student='fixture_student',response_number=str(i),row_id='fixture_'+str(i),
               question='q?',reference='ref',text='a short answer',raw_text='a short answer') for i in range(1,11)]
    return core.Bundle(rows,np.tile([3,1,2,1],(10,1)),np.arange(10),'FIXTURE_ONLY',{})


def test_capture_matches_plain_and_ignores_teacher(setup_models,tmp_path):
    b=bundle()
    for scenario in core.SCENARIOS:
        record={'folder':tmp_path,'cfg':config(scenario),'model_sha256':'FIXTURE_ONLY','config_sha256':'FIXTURE_ONLY'}
        model=setup_models(record).eval().requires_grad_(False)
        engine=core.JointEngine(model,b,None,record['cfg'])
        before={k:v.clone() for k,v in model.state_dict().items()}
        first=visual.capture_one(model,engine,scenario,record,b,0,verify_plain=True)
        b.y[:]=0
        second=visual.capture_one(model,engine,scenario,record,b,0,verify_plain=True)
        assert np.array_equal(first['points'],second['points'])
        assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items())
        assert not model._forward_hooks
        stage={'S1':'roberta_norm','S2':'bge_norm','S3':'S3_fusion_features'}[scenario]
        assert first['vectors'][stage].shape==(1,4,768 if scenario=='S1' else 1024)
        for data in first['tokens'].values():assert len(data['input_ids'])>1
        if scenario=='S3':
            v=first['vectors']
            assert np.any(v['S3_residual_added']!=0)
            assert np.allclose(v['S3_concat_base']+v['S3_residual_added'],v['S3_fusion_features'])


def test_full_private_package_with_fixture(setup_models,monkeypatch,tmp_path):
    b=bundle()
    split={'test':list(range(10)),'development':[],'row_ids':[r['row_id'] for r in b.rows]}
    records={s:{'folder':tmp_path/s,'cfg':config(s),'split':split,
                'model_sha256':'TECHNICAL_FIXTURE_ONLY','config_sha256':'TECHNICAL_FIXTURE_ONLY'} for s in core.SCENARIOS}
    monkeypatch.setattr(core,'discover_artifacts',lambda *args:records)
    monkeypatch.setattr(core,'read_joint_data',lambda *args:b)
    monkeypatch.setattr(visual,'github_inputs',lambda *args:tmp_path/'FIXTURE_ONLY.xlsx')
    archive=visual.run_visual_export(tmp_path,tmp_path/'fixture_output')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert len([n for n in z.namelist() if n.endswith('.npz')])==30
        assert len([n for n in z.namelist() if n.endswith('.png')])==9
        assert len([n for n in z.namelist() if n.endswith('.svg')])==9
        assert not any(n.endswith('.pt') for n in z.namelist())
        meta=json.loads(z.read('Metadata.json'))
        assert meta['training_performed'] is False and meta['number_of_answers']==10
    book=load_workbook(archive.parent/'Hasil_Encoding.xlsx',read_only=True,data_only=False)
    assert len(book.sheetnames)==10 and sum(1 for _ in book['Prediksi'].values)==121
    assert book.sheetnames[0]=='Teks dan Embedding'
    main=list(book['Teks dan Embedding'].values)
    assert len(main)==41 and len(main[0])==4
    for question in range(1,11):
        for trait in range(4):
            row=main[1+(question-1)*4+trait]
            assert all(label in row[0] for label in ['SOAL','KUNCI JAWABAN','JAWABAN SISWA'])
            for column,scenario in enumerate(core.SCENARIOS,1):
                stage={'S1':'roberta_norm','S2':'bge_norm','S3':'S3_fusion_features'}[scenario]
                parsed=np.asarray(json.loads(row[column].split('\n',1)[1]),dtype=np.float32)
                with np.load(archive.parent/'Vektor_Lengkap'/f'{scenario}_Soal_{question:02d}.npz',allow_pickle=False) as npz:
                    assert np.array_equal(parsed,npz[stage][0,trait])
    # Every string, including user text, is a literal Excel value.
    assert all(c.data_type!='f' for sh in book for row in sh for c in row)
    book.close()


def test_cached_reference_tamper_rejected(tmp_path):
    np.savez(tmp_path/'test.npz',indices=np.array([0]),prediction=np.zeros((1,4)))
    (tmp_path/'test.json').write_text(json.dumps({'sha256':'WRONG'}))
    (tmp_path/'selection_locked.json').write_text('{}')
    with pytest.raises(ValueError,match='Checksum'):
        visual.cached_reference({'folder':tmp_path},0,np.zeros(4))
