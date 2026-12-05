"""ST2 integration checks. All model training uses tiny RANDOM encoders/synthetic essays."""
import ast,builtins,hashlib,json,os,subprocess,symtable,sys,tempfile,types,zipfile,shutil
from pathlib import Path
from copy import deepcopy
os.environ.update(USE_TF='0',USE_FLAX='0',USE_TORCH='1',HF_HOME='/tmp/st2-test-hf')
import numpy as np
import torch
import nbformat
from openpyxl import load_workbook
sys.path.insert(0,str(Path(__file__).resolve().parent))
import single_rubric_st2 as m
import single_rubric_st1 as old
from check_st1_single_rubric import Tok, must_fail
from transformers import RobertaConfig,RobertaModel
ROOT=Path(__file__).resolve().parents[1]


def tiny_encoder():
    return RobertaModel(RobertaConfig(vocab_size=256,hidden_size=768,num_hidden_layers=4,num_attention_heads=12,
                       intermediate_size=32,max_position_embeddings=514,pad_token_id=1,hidden_dropout_prob=0.,attention_probs_dropout_prob=0.),add_pooling_layer=False)


def factory(cfg,rubric):
    enc=None if cfg['scenario']=='S2' else tiny_encoder()
    if enc is not None and cfg['gradient_checkpointing']:
        enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    return m.SingleScoreModel(enc,rubric,cfg)


def main():
    nbpath=ROOT/'notebooks/single_trait_latest/AES_ST2_S1_S2_S3_Subtotal_Rubrik_Learnable.ipynb'
    nb=json.loads(nbpath.read_text());nbformat.validate(nbformat.from_dict(nb))
    code=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'];seal=nb['metadata']['aes']['code_sha256']
    canonical='\n\n'.join(c.replace(seal,'__CODE_SHA256__').rstrip() for c in code)
    assert hashlib.sha256(canonical.encode()).hexdigest()==seal==m.CODE_SHA256
    for cell in code:compile(cell,'ST2 native cell','exec')
    combined='\n\n'.join(code)
    for bad in ['validasi silang','DEVICE =','files.upload(','drive.mount(','import tensorflow','import sentencepiece','import google.protobuf','import_protobuf']:
        assert bad not in combined,bad
    assert (ROOT/'eksperimen/02_tiga_input_single_trait/notebooks'/nbpath.name).read_bytes()==nbpath.read_bytes()
    assert all(not c.get('outputs') and c.get('execution_count') is None for c in nb['cells'] if c['cell_type']=='code')
    tree=symtable.symtable(combined,'ST2','exec');defined=set(tree.get_identifiers())|set(dir(builtins));missing=set()
    def visit(t):
        for s in t.get_symbols():
            if s.is_referenced() and s.is_global() and s.get_name() not in defined:missing.add(s.get_name())
        for c in t.get_children():visit(c)
    visit(tree);assert not missing,missing
    assert combined.count("scenario='S1'")==combined.count("scenario='S2'")==combined.count("scenario='S3'")==1
    print('PASS notebook schema, fingerprint, terminology, native sections, global definitions, exactly three scenario calls')
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix='st2-check-') as tmp:
        tmp=Path(tmp);paths=m.download_inputs(tmp)
        actual=m.read_data(paths['dataset']);spactual=m.make_split(actual,m.CFG)
        rubric_records,rubric_text=m.read_rubric(paths['rubric'])
        assert len(actual.rows)==2688 and len(actual.summary['excluded'])==2
        assert (len(spactual['development']),len(spactual['test']))==(2148,540)
        assert spactual['split_sha256']=='180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc'
        assert len(rubric_records)==14
        print('PASS live GitHub inputs/SHA, latest dataset, existing rubric and exact E48 split')
        cfg={**m.CFG,'epochs':2,'effective_batch':4,'patience':1,'show_progress':False}
        # Independent tolerance/category examples and boundary. Accept only raw absolute error <= 0.7.
        for p,exact,within in [(7.,True,True),(7.6,False,True),(7.7,False,True),(7.700001,False,False),(6.3,False,True),(6.299999,False,False)]:
            met=m.score_metrics([7],[p],cfg)
            assert bool(met['exact_rounded'])==exact and bool(met['within_tolerance_count'])==within,(p,met)
        assert m.ordinal_copy([4.5,5.5,-1,12],cfg).tolist()==[4,5,0,10]
        met=m.score_metrics([4,6,10],[5,5,10],cfg)
        assert abs(met['RMSE']-np.sqrt(2/3))<1e-12 and abs(met['NRMSE_full_rubric']-np.sqrt(2/3)/10)<1e-12
        fake={'cfg':{'scenario':'S1'},'folds':[{'metrics':{k:v for k in m.MAIN_METRICS}} for v in [1.,3.]]}
        summary=m.cv_metric_summary(fake)
        assert all(r['mean']==2. and abs(r['SD']-np.sqrt(2))<1e-12 for r in summary)
        assert abs(summary[0]['mean']-np.sqrt((9*1**2+1*3**2)/10))>.5
        fake['folds'][0]['metrics']['QWK']=None
        q=next(r for r in m.cv_metric_summary(fake) if r['metric']=='QWK')
        assert q['mean']==3. and q['SD'] is None and q['n_defined_folds']==1
        print('PASS tolerance vs exact, raw boundaries, normalization and independent CV-mean/SD/undefined checks')
        rows=[{'row_id':f'fixture_{i:02d}','student':f's{i}','school':'synthetic','response_number':str(i%2+1),
               'source_row':i+2,'question':'q','reference':'short key',
               'text':('<script>alert("bad")</script>' if i==0 else f'answer {i}'),'raw_text':f'answer {i}'} for i in range(12)]
        excluded=[{'row_id':'fixture_excluded','source_row':14,'question_no':'1','question':'q','reference':'key','answer':'pending',
                   'teacher_subtotal':0.,'reason':'fixture_pending'}]
        bundle=m.Bundle(rows,np.array([4,5,6,7,8,9,10,4,5,6,7,8],np.float32),np.arange(12),'fixture-only',
                        {'before':13,'retained':12,'students':12,'excluded':excluded,'fixture_only':True})
        split=m.make_split(bundle,cfg);tok=Tok()
        checks=m.preflight(bundle,cfg,{'roberta':tok,'bge':tok});assert len(checks)==24
        bge=torch.nn.functional.normalize(torch.randn(12,1024),dim=1)
        rb=torch.nn.functional.normalize(torch.randn(1,1024),dim=1)
        rr=torch.nn.functional.normalize(torch.randn(1,768),dim=1)
        # True S3 lineage: exact shared parameters and output equal ST1 under identical RNG/input.
        torch.manual_seed(123);base=old.SingleScoreModel(tiny_encoder(),rb,cfg).eval()
        torch.manual_seed(123);new=factory({**cfg,'scenario':'S3'},rb).eval()
        assert base.state_dict().keys()==new.state_dict().keys()
        assert all(torch.equal(v,new.state_dict()[k]) for k,v in base.state_dict().items())
        with torch.no_grad():
            a=old.Engine(base,bundle,bge,cfg,tok).forward([0]);b=m.Engine(new,bundle,bge,{**cfg,'scenario':'S3'},tok).forward([0])
        assert torch.equal(a,b),(a,b)
        del base,new;m.release()
        # S1 ignores BGE, S2 has no RoBERTa or tokenizer forwards.
        s1=factory({**cfg,'scenario':'S1'},rr).eval()
        with torch.no_grad():
            a=m.Engine(s1,bundle,bge,{**cfg,'scenario':'S1'},tok).forward([0])
            b=m.Engine(s1,bundle,bge*100,{**cfg,'scenario':'S1'},tok).forward([0])
        assert torch.equal(a,b) and not hasattr(s1,'projection')
        s2=factory({**cfg,'scenario':'S2'},rb).eval();assert not hasattr(s2,'roberta')
        class ForbiddenTok:
            def __getattr__(self,key):raise AssertionError('S2 must not tokenize')
        with torch.no_grad():assert m.Engine(s2,bundle,bge,{**cfg,'scenario':'S2'},ForbiddenTok()).forward([0,1]).shape==(2,1)
        del s1,s2;m.release()
        print('PASS exact S3-ST1 initialization/output and encoder isolation S1 vs S2')
        # Frozen rubric cache integrity (actual forward on compact random RoBERTa).
        oldenc=m.encoder;m.encoder=lambda cfg,role:tiny_encoder()
        rc=m.prepare_roberta_rubric(rubric_text,cfg,tmp/'rbcache',tok)
        m.encoder=lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Must reuse rubric cache'))
        assert torch.equal(rc,m.prepare_roberta_rubric(rubric_text,cfg,tmp/'rbcache',tok))
        p=next((tmp/'rbcache'/'cache').glob('*.npz'));p.write_bytes(p.read_bytes()+b'corrupt')
        must_fail(lambda:m.prepare_roberta_rubric(rubric_text,cfg,tmp/'rbcache',tok));m.encoder=oldenc
        # Three full scenario pipelines: 15 CV fits, three refits, three TESTs on fixture only.
        reports={};dirs={}
        for s in m.SCENARIOS:
            sc={**cfg,'scenario':s};dirs[s]=tmp/'run'/s
            reports[s]=m.run_training(bundle,bge,rr if s=='S1' else rb,sc,tok,split,dirs[s],factory)
            assert all(f['training']['rubric_residual_changed'] for f in reports[s]['folds'])
        assert m.validate_comparison(reports,bundle,split,cfg,dirs)
        tables,counts,cv,_=m.build_tables(reports,bundle,split,cfg,rubric_records,checks)
        assert len(tables['Prediksi Semua Essay'])==14 # header+12 active+1 excluded
        for c in counts:
            assert c['exact_correct']+c['exact_wrong']==c['n_predicted']
            assert abs(c['exact_correct_fraction']+c['exact_wrong_fraction']-1)<1e-12
            assert c['within_tolerance']+c['outside_tolerance']==c['n_predicted']
        archive=m.export_comparison(reports,bundle,split,cfg,rubric_records,checks,tmp/'run',dirs)
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            manifest=json.loads(z.read('manifest.json'))
            for name,sha in manifest['files'].items():assert hashlib.sha256(z.read(name)).hexdigest()==sha
            for s in m.SCENARIOS:assert f'{s}/model_final_refit.pt' in z.namelist()
            reporthtml=z.read('Laporan_ST2.html').decode()
            assert '<script>alert("bad")</script>' not in reporthtml
            assert '\\u003cscript\\u003e' in reporthtml
            from xml.etree import ElementTree as ET
            for s in m.SCENARIOS:
                ET.fromstring(z.read(f'History_{s}.svg'));ET.fromstring(z.read(f'Loss_{s}.svg'))
            # Syntax-check active JS; inert JSON is parsed as data, not executed.
            scripts=__import__('re').findall(r'<script>(.*?)</script>',reporthtml,__import__('re').S)
            js=tmp/'report.js';js.write_text('\n'.join(scripts));subprocess.check_call(['node','--check',str(js)])
        xlsx=tmp/'run/hasil_perbandingan/Hasil_ST2_S1_S2_S3.xlsx'
        book=load_workbook(xlsx,read_only=False,data_only=True)
        for name in ['CV Mean SD','History Training CV','History Refit','Benar Salah Persen','Prediksi Semua Essay','Prediksi Per Tahap']:
            assert book[name].max_row>1,name
        cvs=book['CV Mean SD'];ch={c.value:c.column for c in cvs[1]}
        for row in cvs.iter_rows(min_row=2):
            if str(row[ch['metric']-1].value).startswith(('NRMSE','NMAE')):
                assert row[ch['mean']-1].number_format=='0.00%'
        ws=book['Prediksi Per Tahap'];h={c.value:c.column for c in ws[1]};wrong=0
        for row in ws.iter_rows(min_row=2):
            if row[h['exact_rounded']-1].value is False:
                assert row[h['answer']-1].font.bold and row[h['prediction_raw']-1].font.bold;wrong+=1
        assert wrong>0
        ws=book['Prediksi Semua Essay'];h={c.value:c.column for c in ws[1]}
        assert ws.max_row==14
        assert sum(ws.cell(i,h['stage']).value=='EXCLUDED_PENDING_ZERO' for i in range(2,ws.max_row+1))==1
        book.close()
        # Keep a synthetic report solely for optional headless rendering checks.
        keep=Path('/tmp/st2-fixture-report')
        if keep.exists():shutil.rmtree(keep)
        keep.mkdir()
        for p in (tmp/'run/hasil_perbandingan').glob('*'):
            if p.suffix in ['.html','.svg','.xlsx']:shutil.copyfile(p,keep/p.name)
        oldfit=m.fit;oldpredict=m.Engine.predict
        def forbid(*a,**kw):raise AssertionError('Completed stages must not retrain or infer again')
        m.fit=forbid;m.Engine.predict=forbid
        for s in m.SCENARIOS:
            cached=m.run_training(bundle,bge,rr if s=='S1' else rb,{**cfg,'scenario':s},tok,split,dirs[s],factory)
            assert cached['seal']==reports[s]['seal']
        # Interrupted report generation reuses sealed TEST, refit and folds.
        (dirs['S2']/'report.json').unlink()
        assert m.run_training(bundle,bge,rb,{**cfg,'scenario':'S2'},tok,split,dirs['S2'],factory)['test']==reports['S2']['test']
        m.fit=oldfit;m.Engine.predict=oldpredict
        bad=deepcopy(reports);bad['S1']['test']['predictions'][0]['within_tolerance']=not bad['S1']['test']['predictions'][0]['within_tolerance']
        must_fail(lambda:m.validate_comparison(bad,bundle,split,cfg,dirs))
        bad=deepcopy(reports);bad['S3']['selection']['test_used_for_selection']=True
        must_fail(lambda:m.validate_comparison(bad,bundle,split,cfg,dirs))
        print('PASS all scenario fits/backward, mean/SD/counts, excluded coverage, bold styles, HTML escaping/JS, SVG, ZIP/bobots, corruption and reuse')
        # Every actual native notebook cell in Run-all order, with explicit fixture substitutions only.
        ns={'__name__':'st2_notebook_test'};download_calls=[];cwd=Path.cwd();os.chdir(tmp)
        fake_google=types.ModuleType('google');fake_colab=types.ModuleType('google.colab')
        fake_colab.files=types.SimpleNamespace(download=lambda p:download_calls.append(p))
        saved={k:sys.modules.get(k) for k in ['google','google.colab']}
        sys.modules['google']=fake_google;sys.modules['google.colab']=fake_colab
        try:
            for c in nb['cells']:
                if c['cell_type']!='code':continue
                source=''.join(c['source'])
                if source.startswith('bundle=read_data('):ns['read_data']=lambda path:bundle
                if source.startswith('split=make_split('):source=source.replace("if split['split_sha256']!='180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc':","if False:")
                if source.startswith('tokens={role:'):ns['tokenizer']=lambda cfg,role:Tok()
                if source.startswith('bge,rubric_bge,'):ns['prepare_features']=lambda *a,**kw:(bge,rb,checks)
                if source.startswith('rubric_roberta='):
                    ns['prepare_roberta_rubric']=lambda *a,**kw:rr;ns['CFG']={**cfg};ns['make_model']=factory
                exec(compile(source,'ST2 cell','exec'),ns)
            assert set(ns['reports'])==set(m.SCENARIOS) and Path(ns['archive']).is_file()
            assert download_calls==[str(ns['archive'])]
        finally:
            os.chdir(cwd)
            for k,oldmod in saved.items():
                if oldmod is None:sys.modules.pop(k,None)
                else:sys.modules[k]=oldmod
        print('PASS every native notebook cell order for S1/S2/S3 through ZIP + simulated Colab auto-download')
    print('ALL ST2 CHECKS PASSED; fixture training only, no research pretrained results.')
if __name__=='__main__':main()
