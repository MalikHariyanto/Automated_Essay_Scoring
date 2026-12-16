"""CPU technical fixtures for the new notebook, never research evaluation."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import types
import zipfile

import numpy as np
import pytest
import torch
from torch import nn
from openpyxl import load_workbook

ROOT=Path(__file__).resolve().parents[1]


def load_native():
    source=(ROOT/'scripts/revisi_baseline256_native.py').read_text()
    keep=[]
    constants={'SCENARIOS','CODE_SHA256','TRAITS','OUTPUT_NAMES','JOINT_MIN','JOINT_SPAN','SCORE_MIN',
               'SCORE_SPAN','RUBRIC','METRICS','INPUT_COMMIT','INPUT_FILES','BASE_CONFIG','BASELINE_HISTORY'}
    for node in ast.parse(source).body:
        if isinstance(node,(ast.Import,ast.ImportFrom,ast.FunctionDef,ast.ClassDef)):
            keep.append(node)
        elif isinstance(node,ast.Assign) and all(isinstance(x,ast.Name) and x.id in constants for x in node.targets):
            keep.append(node)
        elif isinstance(node,ast.Expr) and isinstance(node.value,ast.Call):
            f=node.value.func
            if isinstance(f,ast.Name) and f.id=='configure_text_only_transformers':keep.append(node)
            if isinstance(f,ast.Attribute) and isinstance(f.value,ast.Name) and f.value.id=='matplotlib' and f.attr=='use':keep.append(node)
    module=types.ModuleType('revision_fixture_runtime');sys.modules[module.__name__]=module
    exec(compile(ast.Module(body=keep,type_ignores=[]),'native notebook definitions','exec'),module.__dict__)
    return module


class ToyTokenizer:
    padding_side='right';is_fast=True
    def __call__(self,text,**kwargs):
        return {'input_ids':[2+ord(c)%60 for c in text],'offset_mapping':[(i,i+1) for i in range(len(text))]}
    def build_inputs_with_special_tokens(self,ids):return [0,*ids,1]
    def pad(self,chunks,**kwargs):
        width=max(len(c['input_ids']) for c in chunks)
        return {key:torch.tensor([c[key]+[0]*(width-len(c[key])) for c in chunks]) for key in ['input_ids','attention_mask']}
    def convert_ids_to_tokens(self,ids):return ['t'+str(i) for i in ids]


class ToyBackbone(nn.Module):
    def __init__(self,width):
        super().__init__();self.emb=nn.Embedding(64,width)
    def get_input_embeddings(self):return self.emb
    def forward(self,input_ids,attention_mask,output_hidden_states=False,**kwargs):
        x=self.emb(input_ids)
        mean=(x*attention_mask[...,None]).sum(1,keepdim=True)/attention_mask.sum(1)[:,None,None]
        states=tuple(x*(1+k*.1)+mean*.03 for k in range(5))
        return types.SimpleNamespace(last_hidden_state=states[-1],hidden_states=states if output_hidden_states else None)


@pytest.fixture
def runtime(monkeypatch):
    torch.set_num_threads(2)
    m=load_native()
    def encoder(cfg,role):return ToyBackbone(768 if role=='roberta' else 1024).requires_grad_(role=='roberta')
    monkeypatch.setattr(m,'encoder',encoder)
    monkeypatch.setattr(m,'tokenizer',lambda *args:ToyTokenizer())
    return m


def cfg(m,scenario):
    shared={**m.BASE_CONFIG,'epochs':2,'early_stopping_patience':2,'device':'cpu',
            'roberta_max_length':64,'bge_max_length':80,'roberta_overlap':16,'bge_overlap':16,
            'bge_batch':2,'micro_batch':2,'effective_batch':8,
            'rubric_texts':{name:'FIXTURE RUBRIC — not research' for name,*_ in m.TRAITS},
            'runtime_versions':{},'dataset_sha256':'TECHNICAL_FIXTURE_ONLY'}
    return m.configure_scenario(shared,scenario)


def data(m):
    rows=[];labels=[]
    for student in range(6):
        for question in range(1,11):
            rows.append({'row_id':f'fixture_{student}_{question}','student':f'fixture_{student}',
                         'school':'FIXTURE_ONLY','response_number':str(question),
                         'question':f'q{question}?','reference':'ref','text':'answer '+str(student),
                         'raw_text':'answer '+str(student)})
            labels.append([question%5,question%3,(question+1)%3,(question+2)%3])
    b=m.Bundle(rows,np.asarray(labels,np.float32),np.repeat(np.arange(6),10),'TECHNICAL_FIXTURE_ONLY',{})
    dev=list(range(50));test=list(range(50,60))
    folds=[]
    for f in range(5):
        valid=list(range(f*10,(f+1)*10));folds.append({'train':[i for i in dev if i not in valid],'validation':valid})
    split={'seed':42,'development':dev,'test':test,'folds':folds,'row_ids':[r['row_id'] for r in rows],
           'groups':b.groups.tolist()}
    split['split_sha256']=m.identity(split)
    return b,split


def test_architecture_and_gradients(runtime):
    m=runtime;b,split=data(m)
    for scenario in m.SCENARIOS:
        c=cfg(m,scenario);m.seed_everything(42)
        model=m.make_joint_model(c,None);engine=m.JointEngine(model,b,None,c)
        report=m.architecture_audit(model,c)
        assert report['head_count']==4 and report['head_input_dim']==(1024 if scenario=='S3' else 256)
        assert c['use_ema']==(scenario=='S3')
        if scenario!='S3':
            assert not any(x in n for n,_ in model.named_parameters() for x in ['scalar_mix','prompt_residual','trait_residual','fusion'])
            assert all(p.requires_grad for p in model.projection.parameters())
        groups=m.joint_optimizer_groups(model,c)
        assert len({id(p) for g in groups for p in g['params']})==sum(len(g['params']) for g in groups)
        output=engine.forward([0,1]);assert output.shape==(2,4)
        loss,_=m.joint_loss(output,torch.ones_like(output),None,c,None);loss.backward()
        assert any(p.grad is not None and torch.any(p.grad!=0) for p in model.projection.parameters())
        for head in model.trait_heads.values():assert head[-1].weight.grad is not None and torch.any(head[-1].weight.grad!=0)
        if engine.frozen_bge is not None:assert all(p.grad is None and not p.requires_grad for p in engine.frozen_bge.parameters())
        model.eval();previous=engine.predict([0,1]);labels=b.y.copy();b.y[:]=0
        assert np.array_equal(previous,engine.predict([0,1]));b.y[:]=labels


def test_s3_parent_definition_unchanged():
    import subprocess
    parent=json.loads(subprocess.check_output(['git','show','7287f040fe2fcad48f3d1e5b0e9b757a6822c89d:skripsi_final/notebook/AES_Kode_2_Residual_LMF_Empat_Head_Linear.ipynb'],cwd=ROOT))
    old='\n'.join(''.join(c['source']) for c in parent['cells'] if c['cell_type']=='code')
    new=(ROOT/'scripts/revisi_baseline256_native.py').read_text()
    def definitions(source):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(source).body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
    a,b=definitions(old),definitions(new)
    for name in ['ScalarMix','LayerTokenPooling','CommonAttentionModel','ResidualLowRankFusion','WeightEMA',
                 'pair_content_windows','pair_batch_windows','read_joint_data','make_joint_split','joint_loss','four_metrics','gwet_ac2']:
        assert a[name]==b[name],name


def test_full_cv_refit_reports_encoding_and_one_zip(runtime,tmp_path,monkeypatch):
    m=runtime;b,split=data(m);runs={};results={};archives={}
    # Do not render fixture charts into notebook output or publish them as research results.
    monkeypatch.setattr(m,'display',lambda *args:None)
    for scenario in m.SCENARIOS:
        c=cfg(m,scenario);folder=tmp_path/scenario;folder.mkdir()
        cv=m.run_cross_validation(b,split,None,c,None,folder)
        assert len(cv['folds'])==5
        for f in cv['folds']:
            assert f['info']['inference_weights']==('ema' if scenario=='S3' else 'online')
            assert (f['info']['ema_updates']>0)==(scenario=='S3')
            assert not set(f['info']['training_indices'])&set(split['test'])
        # Cache hit must never call training again.
        original=m.train_joint
        monkeypatch.setattr(m,'train_joint',lambda *args:(_ for _ in ()).throw(AssertionError('cache should skip fit')))
        m.cached_training(folder/'fold_1',b,split['folds'][0]['train'],split['folds'][0]['validation'],None,
                          {**c,'stage':'CV'},None,c['epochs'],c['seed'])
        with pytest.raises(ValueError,match='Konfigurasi cache berbeda'):
            m.cached_training(folder/'fold_1',b,split['folds'][0]['train'],split['folds'][0]['validation'],None,
                              {**c,'stage':'CV','head_lr':2e-4},None,c['epochs'],c['seed'])
        monkeypatch.setattr(m,'train_joint',original)
        _,refit=m.cached_training(folder/'refit',b,split['development'],None,None,{**c,'stage':'REFIT'},None,cv['refit_epochs'],42)
        train=m.evaluate_saved_model('TRAIN_MODEL_FINAL',split['development'],b,None,c,None,folder)
        test=m.evaluate_saved_model('TEST',split['test'],b,None,c,None,folder)
        archive=m.export_report(b,split,None,None,c,cv,refit,train,test,folder)
        with pytest.raises(ValueError,match='jenis bobot|Konfigurasi'):
            m.load_final_model(folder/'refit',{**c,'inference_weights':'online' if scenario=='S3' else 'ema'},None)
        results[scenario]={'cfg':c,'folder':folder};archives[scenario]=archive
        runs[scenario]={**results[scenario],'cv':cv,'refit':refit,'test':test}
    summary=m.comparison_reports(archives,tmp_path/'perbandingan')
    m.draw_training_graphs(tmp_path,runs)
    m.draw_test_graphs(tmp_path,b,split,runs)
    import pandas as pd
    cm=pd.read_excel(tmp_path/'Grafik/Data_Grafik.xlsx',sheet_name='Confusion Matrix')
    assert len(cm.groupby(['Skenario','Trait']))==12
    assert all(v==len(split['test']) for v in cm.groupby(['Skenario','Trait'])['Jumlah'].sum())
    encoded=m.export_revision_encoding(tmp_path,b,split,runs)
    book=load_workbook(encoded/'Hasil_Encoding.xlsx',read_only=True,data_only=False)
    assert book.sheetnames[0]=='Teks dan Embedding'
    rows=list(book.worksheets[0].values);assert len(rows)==41 and len(rows[0])==4
    for i,row in enumerate(rows[1:]):
        ordinal=i//4+1;trait=i%4
        for col,scenario in enumerate(m.SCENARIOS,1):
            vector=np.asarray(json.loads(row[col].split('\n',1)[1]),np.float32)
            assert len(vector)==(1024 if scenario=='S3' else 256)
            with np.load(encoded/'Vektor_Lengkap'/f'{scenario}_Soal_{ordinal:02d}.npz',allow_pickle=False) as z:
                assert np.array_equal(vector,z['head_input_four_traits'][trait])
    assert all(c.data_type!='f' for sheet in book for row in sheet for c in row);book.close()
    assert len(list((encoded/'Vektor_Lengkap').glob('*.npz')))==30
    # Inject an unrelated ZIP; packaging must skip nested archives.
    (tmp_path/'S1'/'old.zip').write_bytes(b'not an output')
    path=m.package_all_results(tmp_path,results,summary)
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None and not any(x.endswith('.zip') for x in z.namelist())
        assert 'Grafik/Confusion_Matrix_Gabungan.png' in z.namelist()
        assert 'Encoding/Hasil_Encoding.xlsx' in z.namelist()
        manifest=json.loads(z.read('Daftar_File.json'))
        for item in manifest['files']:assert hashlib.sha256(z.read(item['file'])).hexdigest()==item['sha256']
    print('TECHNICAL FIXTURE OUTPUT ONLY',tmp_path)
