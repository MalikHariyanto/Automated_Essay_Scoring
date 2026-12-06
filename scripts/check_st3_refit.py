"""ST3 checks: real input hashes; synthetic encoder lifecycle, never pretrained training."""
import ast,builtins,hashlib,json,os,subprocess,sys,tempfile,types,zipfile
from copy import deepcopy
from pathlib import Path
os.environ.update(USE_TF='0',USE_FLAX='0',USE_TORCH='1')
import numpy as np
import torch
import nbformat
from openpyxl import load_workbook
sys.path.insert(0,str(Path(__file__).resolve().parent))
import single_rubric_st3 as m
import single_rubric_st2 as old
from check_st1_single_rubric import Tok,must_fail

ROOT=Path(__file__).resolve().parents[1]
NAME='AES_ST3_S3_Lanjut_Refit_Horizon25_Tanpa_CV_Ulang.ipynb'

class TinyEncoder(torch.nn.Module):
    """Random, contextual, 768-wide stand-in solely for technical checks."""
    def __init__(self,width=768,frozen=False):
        super().__init__();self.config=types.SimpleNamespace(num_hidden_layers=4)
        self.emb=torch.nn.Embedding(256,width)
        self.scale=torch.nn.Parameter(torch.ones(4,width));self.bias=torch.nn.Parameter(torch.zeros(4,width))
        if frozen:self.requires_grad_(False)
    def forward(self,input_ids,attention_mask,**kwargs):
        x=self.emb(input_ids);states=[x]
        ctx=(x*attention_mask[...,None]).sum(1)/attention_mask.sum(1,keepdim=True)
        for i in range(4):x=torch.tanh(x*self.scale[i]+self.bias[i]+.1*ctx[:,None,:]);states.append(x)
        return types.SimpleNamespace(hidden_states=tuple(states),last_hidden_state=x)
    def gradient_checkpointing_enable(self,**kwargs):pass

def factory(cfg,rubric):return m.SingleScoreModel(TinyEncoder(),rubric,cfg)
def oldfactory(cfg,rubric):return old.SingleScoreModel(TinyEncoder(),rubric,cfg)

def fixture_reference(bundle,split,cfg):
    r=deepcopy(m.PRIOR_CV);r.update(cfg=cfg,dataset_sha256=bundle.source_sha256,split_sha256=split['split_sha256'],
        development_n=len(split['development']),test_n=len(split['test']),refit_epochs=2,scope='SYNTHETIC_TECHNICAL_FIXTURE_ONLY')
    r['folds']=[]
    for i,part in enumerate(split['folds']):
        y=bundle.y[part['validation']]
        r['folds'].append({'fold':i+1,'training':{'best_epoch':[1,2,2,2,3][i],'epochs_completed':3},
                           'metrics':m.score_metrics(y,y+.2,cfg)})
    y=bundle.y[split['development']];r['oof_metrics']=m.score_metrics(y,y+.2,cfg)
    return r

def run():
    torch.set_num_threads(2)
    nb=json.loads((ROOT/'notebooks/single_trait_latest'/NAME).read_text());nbformat.validate(nbformat.from_dict(nb))
    code=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'];fingerprint=nb['metadata']['aes']['code_sha256']
    assert hashlib.sha256('\n\n'.join(c.replace(fingerprint,'__CODE_SHA256__').rstrip() for c in code).encode()).hexdigest()==fingerprint==m.CODE_SHA256
    for c in code:compile(c,'ST3 native cell','exec')
    assert (ROOT/'eksperimen/02_tiga_input_single_trait/notebooks'/NAME).read_bytes()==(ROOT/'notebooks/single_trait_latest'/NAME).read_bytes()
    assert all(not c.get('outputs') and c.get('execution_count') is None for c in nb['cells'] if c['cell_type']=='code')
    combined='\n\n'.join(code)
    for forbidden in ['run_training(','files.upload(','drive.mount(','DEVICE =','prepare_roberta_rubric(','import_protobuf','import sentencepiece']:
        assert forbidden not in combined,forbidden
    assert nb['metadata']['aes']['new_scenarios']==['S3'] and nb['metadata']['aes']['new_cv_fits']==0
    assert m.SCENARIOS==('S3',)
    print('PASS native schema/fingerprint/mirror; S3 only; no CV training/manual input/Drive/converter')
    with tempfile.TemporaryDirectory(prefix='st3-check-') as folder:
        tmp=Path(folder);paths=m.download_inputs(tmp/'inputs');actual=m.read_data(paths['dataset']);real_split=m.make_split(actual,m.CFG)
        records,text=m.read_rubric(paths['rubric']);assert m.validate_reference(m.PRIOR_CV,{**m.CFG,'scenario':'S3'},actual,real_split)==7
        must_fail(lambda:m.validate_reference(m.PRIOR_CV,{**m.CFG,'scenario':'S3','epochs':24},actual,real_split))
        print('PASS live GitHub SHA/data/rubric, exact split, locked CV decision7, rejected altered recipe')
        cfg={**m.CFG,'scenario':'S3','epochs':3,'effective_batch':4,'show_progress':False}
        rows=[{'row_id':f'fixture_{i:02d}','student':f's{i}','school':'SYNTHETIC','response_number':str(i%2+1),'source_row':i+2,
               'question':'short question','reference':'short reference key','text':f'answer {i}','raw_text':f'answer {i}'} for i in range(12)]
        excluded=[{'row_id':'fixture_pending','source_row':14,'question_no':'1','question':'q','reference':'r','answer':'pending','teacher_subtotal':0.,'reason':'fixture_pending'}]
        bundle=m.Bundle(rows,np.array([4,5,6,7,8,9,10,4,5,6,7,8],np.float32),np.arange(12),'synthetic-fixture-only',
                        {'before':13,'retained':12,'students':12,'excluded':excluded,'fixture_only':True})
        split=m.make_split(bundle,cfg);ref=fixture_reference(bundle,split,cfg);tok=Tok()
        torch.manual_seed(100);bge=torch.nn.functional.normalize(torch.randn(12,1024),dim=1);rubric=torch.nn.functional.normalize(torch.randn(1,1024),dim=1)
        torch.manual_seed(71);a=oldfactory(cfg,rubric);rng_a=torch.get_rng_state()
        torch.manual_seed(71);b=factory(cfg,rubric);rng_b=torch.get_rng_state()
        assert a.state_dict().keys()==b.state_dict().keys()
        assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items()) and torch.equal(rng_a,rng_b)
        for training in [False,True]:
            a.train(training);b.train(training);torch.manual_seed(9);p=old.Engine(a,bundle,bge,cfg,tok).forward([0,1])
            torch.manual_seed(9);q=m.Engine(b,bundle,bge,cfg,tok).forward([0,1]);assert torch.equal(p,q)
        del a,b;m.release()
        # Equal schedule horizons must preserve the entire training result, not just init.
        equal_cfg={**cfg,'epochs':2}
        a,ae,ai=old.fit(bundle,bge,rubric,equal_cfg,tok,split['development'],None,2,142,oldfactory)
        b,be,bi=m.fit(bundle,bge,rubric,equal_cfg,tok,split['development'],None,2,142,factory)
        assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
        assert ai['history']==bi['history'] or all({k:v for k,v in x.items() if k!='elapsed_seconds'}=={k:v for k,v in y.items() if k!='elapsed_seconds'} for x,y in zip(ai['history'],bi['history']))
        assert np.array_equal(ae.predict(split['test']),be.predict(split['test']))
        del a,b,ae,be;m.release()
        print('PASS exact ST2 S3 initialization/RNG/dropout forward and equal-horizon training parity')
        root=tmp/'fixture-run';report=m.run_refit_only(bundle,bge,rubric,cfg,tok,split,root,ref,factory)
        assert report['refit']['training']['schedule_horizon_epochs']==3 and report['refit']['training']['epochs_completed']==2
        assert report['refit']['training']['history'][-1]['lr_after_epoch']['roberta']>0
        assert 'oof' not in report and 'folds' not in report and report['selection']['new_cv_fits']==0
        def forbidden(*a,**kw):raise AssertionError('Completed run must not train/re-evaluate TEST')
        original_fit=m.fit;m.fit=forbidden
        again=m.run_refit_only(bundle,bge,rubric,cfg,tok,split,root,ref,forbidden);assert report==again
        # Simulate export interruption: completed refit and predictions exist, report absent.
        (root/'report.json').unlink();predict=m.Engine.predict;m.Engine.predict=forbidden
        again=m.run_refit_only(bundle,bge,rubric,cfg,tok,split,root,ref,factory);assert again==report
        m.Engine.predict=predict;m.fit=original_fit
        corrupt=deepcopy(report);corrupt['selection']['refit_epochs']=1
        must_fail(lambda:m.validate_refit_report(corrupt,bundle,split,cfg,root,ref))
        print('PASS duration2/horizon3 nonzero LR, one refit/TEST, cache reuse/export interruption and corruption rejection')
        archive=m.export_st3(report,bundle,split,records,[],root,bge,rubric)
        w=load_workbook(root/'Hasil_ST3_S3_Refit_Horizon_25.xlsx',data_only=True)
        assert w['Prediksi Semua Essay'].max_row==14 and w['History Refit'].max_row==3
        assert len(w['History Refit']._charts)==1
        assert 'Baseline S1S2 ST2' in w and w['CV Mean SD'].max_row==8
        headers={c.value:c.column for c in w['Prediksi Per Tahap'][1]}
        for row in w['Prediksi Per Tahap'].iter_rows(min_row=2):
            if row[headers['exact_rounded']-1].value is False:assert row[headers['answer']-1].font.bold
        w.close()
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            assert {'model_final_refit.pt','frozen_bge_for_audit.npz','cv_reference_historical.json'}<=set(z.namelist())
        parts=m.split_st3_upload(archive,payload_limit=200_000,file_limit=300_000)
        assert len(parts)>1 and max(p.stat().st_size for p in parts)<=300_000
        sizes=[]
        with zipfile.ZipFile(parts[0]) as z:manifest=json.loads(z.read('REASSEMBLY_MANIFEST.json'))
        for p in manifest['parts']:sizes.append(p['bytes'])
        assert max(sizes)-min(sizes)<=1
        subprocess.run([sys.executable,str(parts[0].parent/'gabungkan_hasil_st3.py')],check=True,capture_output=True)
        assert m.digest(parts[0].parent/archive.name)==m.digest(archive)
        print('PASS styled workbook/chart/counts, ZIP weights/features/manifest, balanced part cap/reassembly exact SHA')
        # Execute every published code cell in order, changing only external model/data to explicit fixtures.
        ns={'__name__':'st3_native_fixture'};downloads=[]
        fake_colab=types.ModuleType('google.colab');fake_colab.files=types.SimpleNamespace(download=lambda p:downloads.append(p));saved=sys.modules.get('google.colab');sys.modules['google.colab']=fake_colab
        native=tmp/'native';native.mkdir();cwd=Path.cwd();os.chdir(native)
        try:
            for i,cell in enumerate(code):
                if cell.startswith('ROOT=(Path'):
                    ns.update(CFG={k:v for k,v in cfg.items() if k!='scenario'},PRIOR_CV=ref,
                              download_inputs=lambda root:paths,read_data=lambda path:bundle,
                              tokenizer=lambda cfg,role:Tok())
                    ns['encoder']=lambda cfg,role:TinyEncoder(1024,True) if role=='bge' else TinyEncoder()
                exec(compile(cell,f'ST3 published cell {i}','exec'),ns)
            assert len(downloads)==1 and Path(downloads[0]).exists()
            assert ns['report']['selection']['new_cv_fits']==0
            assert ns['report']['refit']['training']['epochs_completed']==2
            # Optional inference uses unlabeled text and does not call training or metrics.
            model_encoder=ns['encoder'];ns['fit']=forbidden;ns['score_metrics']=forbidden
            result=ns['predict_new_answer']('new question','reference key','new student text',cfg,ns['RUN_DIR'],ns['tokens'],text)
            assert np.isfinite(result['prediction_raw']) and result['teacher_score_required'] is False
        finally:
            os.chdir(cwd)
            if saved is None:sys.modules.pop('google.colab',None)
            else:sys.modules['google.colab']=saved
        print('PASS ALL native cells Run-all including export/simulated Colab download and optional unlabeled inference')
    print('ALL ST3 TECHNICAL CHECKS PASSED; random encoder fixtures, not research training.')

if __name__=='__main__':run()
