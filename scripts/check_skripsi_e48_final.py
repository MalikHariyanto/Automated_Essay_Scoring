"""Technical checks of final E48: exact parent parity, real input validation, synthetic Run all."""
import ast,builtins,hashlib,json,os,subprocess,sys,symtable,tempfile,types,zipfile
from copy import deepcopy
from pathlib import Path
os.environ.update(USE_TF='0',USE_FLAX='0',USE_TORCH='1',HF_HOME='/tmp/final-e48-check-hf')
import numpy as np
import torch
import nbformat
from openpyxl import load_workbook
sys.path.insert(0,str(Path(__file__).resolve().parent))
import skripsi_e48_final as m
from check_st3_refit import TinyEncoder
from check_st1_single_rubric import Tok,must_fail
ROOT=Path(__file__).resolve().parents[1]
PARENT='c09ccd3d0b588d9bece6ac0d664b231618bff4bd'

def legacy_module():
    nb=json.loads(subprocess.check_output(['git','show',PARENT+':notebooks/multitrait_reset/AES_Reset_E48_S3_Bayesian_MultiTrait_Total_GPU.ipynb'],cwd=ROOT))
    cells={c['metadata']['aes_multitrait_role']:''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'}
    mod=types.ModuleType('e48_exact_parent_fixture');sys.modules[mod.__name__]=mod
    for role in ['imports','base_settings','e41_architecture_support','joint_data_helpers','joint_models','joint_training','e48_optimizer']:
        exec(compile(cells[role],role,'exec'),mod.__dict__)
    return mod

def run():
    torch.set_num_threads(2)
    nb=json.loads((ROOT/'skripsi_final/notebook/AES_Final.ipynb').read_text());nbformat.validate(nbformat.from_dict(nb))
    code=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'];fingerprint=nb['metadata']['aes_final']['code_sha256']
    assert hashlib.sha256('\n\n'.join(c.replace(fingerprint,'__CODE_SHA256__').rstrip() for c in code).encode()).hexdigest()==fingerprint==m.CODE_SHA256
    assert all(not c['outputs'] and c['execution_count'] is None for c in nb['cells'] if c['cell_type']=='code')
    for c in code:compile(c,'Final native','exec')
    combined='\n\n'.join(code);table=symtable.symtable(combined,'final','exec');defined=set(table.get_identifiers())|set(dir(builtins));missing=set()
    def visit(t):
        for s in t.get_symbols():
            if s.is_referenced() and s.is_global() and s.get_name() not in defined:missing.add(s.get_name())
        for child in t.get_children():visit(child)
    visit(table);assert not missing,missing
    for bad in ['files.upload(','drive.mount(','optuna.create_study','def config(','recall_score(','precision_score(']:assert bad not in combined,bad
    assert m.four_metrics([1,2],[2,1],1,2)['QWK']==-1
    assert abs(m.four_metrics([1,4],[2,3],1,4)['RMSE']-1/3)<1e-12
    print('PASS native schema/fingerprint/globals; simple fixed configuration; four metrics and signed coefficients')
    old=legacy_module()
    with tempfile.TemporaryDirectory(prefix='e48-final-check-') as name:
        tmp=Path(name);paths=m.download_inputs(tmp/'input');actual=m.validate_dataset(paths['dataset'])
        assert len(actual.rows)==2688 and len(actual.summary['excluded_records'])==2
        assert actual.summary['before_cleaning']==2690 and actual.summary['analyzed_answers_per_student']=={10:267,9:2}
        assert m.digest(paths['dataset'])==m.INPUT_FILES['dataset']['sha256']
        split_real=m.make_joint_split(actual);assert split_real['split_sha256']=='180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc'
        texts=m.rubric_excel_descriptors(paths['rubric'].read_bytes())
        texts,h=m.read_rubric_descriptors(None,'Rubrik guru unggahan; SHA256:'+m.digest(paths['rubric']),texts)
        assert h=='712676c7696e1c9a4f771e98c9197b9a78ad1b8634959d51ca75dc9853789595'
        print('PASS two pinned GitHub inputs, original2690/zero2 unchanged, analysis2688, exact split and rubric embedding descriptors')
        cfg={**m.BASE_CONFIG,'device':'cpu','epochs':2,'early_stopping_patience':1,'effective_batch':4,'output':str(tmp/'cache'),
             'rubric_texts':texts,'rubric_descriptors_sha256':h,'runtime_versions':{'scope':'SYNTHETIC_FIXTURE_ONLY'}}
        rows=[{'row_id':f'fixture{i}','student':f's{i}','school':'SYNTHETIC','response_number':str(i%10+1),
            'question':'short question','reference':'short reference','text':f'answer {i}','raw_text':f'answer {i}'} for i in range(12)]
        y=np.array([[1+i%4,1+i%2,1+(i//2)%2,1+(i//3)%2] for i in range(12)],np.float32)
        bundle=m.Bundle(rows,y,np.arange(12),'SYNTHETIC',{'before_cleaning':14,'after_cleaning':12,'students_retained':12,
            'excluded_records':[{'ID_Jawaban':'fixture_excluded1','ID_Siswa':'s0','No_Soal':10,'Alasan':'fixture','Jawaban':'pending text one'},
                                {'ID_Jawaban':'fixture_excluded2','ID_Siswa':'s1','No_Soal':10,'Alasan':'fixture','Jawaban':'pending text two'}]})
        split=m.make_joint_split(bundle);tok=Tok();torch.manual_seed(42)
        bge=torch.nn.functional.normalize(torch.randn(12,1024),dim=1);rubric=torch.nn.functional.normalize(torch.randn(4,1024),dim=1)
        old.make_joint_model=lambda cfg,rv:old.FusionJoint(TinyEncoder(),{**cfg,'lora':False,'fusion_layer_norm':True},rv)
        m.make_joint_model=lambda cfg,rv:m.FusionJoint(TinyEncoder(),cfg,rv)
        torch.manual_seed(61);a=old.make_joint_model(cfg,rubric);rng=torch.get_rng_state()
        torch.manual_seed(61);b=m.make_joint_model(cfg,rubric)
        assert torch.equal(rng,torch.get_rng_state()) and a.state_dict().keys()==b.state_dict().keys()
        assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
        g0=old.e48_optimizer_groups(a,cfg);g1=m.e48_optimizer_groups(b,cfg)
        assert [(g['name'],g['lr'],sum(p.numel() for p in g['params'])) for g in g0]==[(g['name'],g['lr'],sum(p.numel() for p in g['params'])) for g in g1]
        old.tokenizer=lambda *a,**kw:tok;m.tokenizer=lambda *a,**kw:tok
        part=split['folds'][0]
        state0,pred0,info0=old.train_joint(bundle,part['train'],part['validation'],bge,cfg,rubric,2,45)
        state1,pred1,info1=m.train_joint(bundle,part['train'],part['validation'],bge,cfg,rubric,2,45)
        assert all(torch.equal(state0[k],state1[k]) for k in state0)
        assert np.array_equal(pred0,pred1) and info0['best_epoch']==info1['best_epoch']
        for row0,row1 in zip(info0['history'],info1['history']):
            for k in row0:assert row0[k]==row1[k],k
        # The refit schedule must match original E48, not E61's horizon25.
        r0,_,ri0=old.train_joint(bundle,split['development'],None,bge,cfg,rubric,1,44)
        r1,_,ri1=m.train_joint(bundle,split['development'],None,bge,cfg,rubric,1,44)
        assert all(torch.equal(r0[k],r1[k]) for k in r0) and ri1['scheduler_horizon_epochs']==1
        assert all(v==0 for v in ri1['history'][-1]['learning_rates_end'].values())
        del a,b,state0,state1,r0,r1;m.release()
        print('PASS exact parameter/RNG/optimizer groups, bit-identical original E48 CV and refit EMA weights/predictions/loss/LR on fixture')
        output=tmp/'run';output.mkdir();result=m.run_cross_validation(bundle,split,bge,cfg,rubric,output)
        _,refit=m.cached_training(output/'refit',bundle,split['development'],None,bge,{**cfg,'stage':'REFIT'},rubric,result['refit_epochs'],44)
        train=m.evaluate_saved_model('TRAIN_MODEL_FINAL',split['development'],bundle,bge,cfg,rubric,output)
        test=m.evaluate_saved_model('TEST',split['test'],bundle,bge,cfg,rubric,output)
        predict=m.JointEngine.predict;fit=m.train_joint
        def forbidden(*args,**kwargs):raise AssertionError('Completed run must not retrain or re-evaluate TEST')
        m.JointEngine.predict=forbidden;m.train_joint=forbidden
        assert np.array_equal(m.evaluate_saved_model('TEST',split['test'],bundle,bge,cfg,rubric,output),test)
        assert np.array_equal(m.run_cross_validation(bundle,split,bge,cfg,rubric,output)['prediction'],result['prediction'])
        m.JointEngine.predict=predict;m.train_joint=fit
        altered={**result,'prediction':result['prediction'].copy()};altered['prediction'][0,0]+=.1
        must_fail(lambda:m.export_report(bundle,split,bge,rubric,cfg,altered,refit,train,test,output))
        archive=m.export_report(bundle,split,bge,rubric,cfg,result,refit,train,test,output)
        for file in ['04_Prediksi_dan_Evaluasi.xlsx','05_Riwayat_Pelatihan.xlsx']:
            w=load_workbook(archive.parent/file,data_only=True)
            assert not any(any(bad in s.lower() for bad in ['recall','precision','confusion','mae']) for s in w.sheetnames)
            if file.startswith('04'):
                assert w['Prediksi per Jawaban'].max_row==13 and w['Pengecualian Label'].max_row==3 and w['Semua Jawaban'].max_row==15
                values=list(w['Empat Metrik'].values);headers=values[0]
                assert list(headers)==['Tahap','Dimensi',*m.METRICS]
                p=w['Prediksi per Jawaban'];hs={c.value:c.column for c in p[1]}
                for row in p.iter_rows(min_row=2):
                    if not row[hs['Empat_trait_benar']-1].value:assert row[hs['Jawaban']-1].font.bold
                for row in w['Total Siswa'].iter_rows(min_row=2):
                    if not row[3].value:assert all(c.value is None for c in row[4:])
            else:assert {'CV Mean SD','Metrik TRAIN Online','Metrik VALIDATION','Riwayat TEST','Bobot Loss TRAIN'}<=set(w.sheetnames)
            w.close()
        outputs=m.package_final_results(archive)
        assert all(p.stat().st_size<=30_000_000 for p in outputs)
        reportzip=next(p for p in outputs if '_Report_' in p.name)
        with zipfile.ZipFile(reportzip) as z:
            assert z.testzip() is None and '04_Prediksi_dan_Evaluasi.xlsx' in z.namelist() and not any(n.endswith(('.bin','.pt')) for n in z.namelist())
        print('PASS six fits/one TEST/reuse, reports contain four metrics, count/bold/incomplete totals, standalone ZIPs')
        # Run every published cell, only replacing pretrained encoders/data with explicit fixtures.
        ns={'__name__':'final_native_fixture'};downloads=[];displayed=[]
        fake=types.ModuleType('google.colab');fake.files=types.SimpleNamespace(download=lambda p:downloads.append(p));saved=sys.modules.get('google.colab');sys.modules['google.colab']=fake
        native=tmp/'native';native.mkdir();cwd=Path.cwd();os.chdir(native)
        try:
            for i,cell in enumerate(code):
                if cell.startswith('ROOT ='):
                    ns['BASE_CONFIG']=cfg
                    # Replace only the real split SHA assertion during synthetic Run all.
                if 'input_paths = download_inputs' in cell:
                    ns['download_inputs']=lambda folder:paths;ns['validate_dataset']=lambda p:bundle
                if cell.startswith('split = make_joint_split'):
                    cell=cell.replace('180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc',split['split_sha256'])
                if cell.startswith('roberta_tokenizer ='):ns['tokenizer']=lambda *a,**kw:Tok()
                if cell.startswith('rubric_texts ='):
                    ns['bge_features']=lambda *a,**kw:bge;ns['rubric_bge_features']=lambda *a,**kw:rubric
                if cell.startswith('cfg.update(') and 'runtime_versions' in cell:
                    ns['encoder']=lambda *a,**kw:TinyEncoder()
                if cell.startswith('download_paths ='):ns['display']=lambda x:displayed.append(x)
                exec(compile(cell,f'Final native cell{i}','exec'),ns)
            assert len(downloads)==1 and '_Report_' in downloads[0]
            displayed[0].children[1].click();assert len(downloads)==2
            # Test optional unlabeled inference with the same model; no scoring labels required.
            ns['bge_features']=lambda bundle,*a,**kw:bge[:len(bundle.rows)]
            answer=ns['predict_answer']('question','reference','new answer',ns['cfg'],rubric,ns['RUN_DIR'])
            assert len(answer)==5 and 'QWK' not in answer.columns
        finally:
            os.chdir(cwd)
            if saved is None:sys.modules.pop('google.colab',None)
            else:sys.modules['google.colab']=saved
        print('PASS ALL published native cells through CV/refit/TRAIN/TEST/export/download/button/new inference')
    print('ALL FINAL E48 CHECKS PASSED — synthetic training fixtures, not pretrained research results')

if __name__=='__main__':run()
