"""Dual rubric technical checks: exact parent initialization, gradient paths, native lifecycle."""
import os,sys,ast,json,hashlib,tempfile,types,zipfile,subprocess,symtable,builtins
from pathlib import Path
os.environ.update(USE_TF='0',USE_FLAX='0',USE_TORCH='1',HF_HOME='/tmp/e48-dual-rubric-hf')
import numpy as np
import torch
import nbformat
from openpyxl import load_workbook
sys.path.insert(0,str(Path(__file__).resolve().parent))
import e48_dual_rubric as m
import skripsi_e48_final as parent
from check_st3_refit import TinyEncoder
from check_st1_single_rubric import Tok,must_fail
ROOT=Path(__file__).resolve().parents[1]

class RubricTok(Tok):
    def __call__(self,text,**kwargs):
        if not isinstance(text,list):return super().__call__(text,**kwargs)
        rows=[]
        for value in text:
            ids=[3+sum(map(ord,word))%250 for word in value.split()]
            ids=self.build_inputs_with_special_tokens(ids)
            rows.append({'input_ids':ids,'attention_mask':[1]*len(ids)})
        return self.pad(rows)

def run():
    torch.set_num_threads(2)
    path=ROOT/'skripsi_final/notebook/AES_Dual_Rubrik.ipynb';nb=json.loads(path.read_text());nbformat.validate(nbformat.from_dict(nb))
    code=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'];fingerprint=nb['metadata']['aes_final']['code_sha256']
    assert hashlib.sha256('\n\n'.join(c.replace(fingerprint,'__CODE_SHA256__').rstrip() for c in code).encode()).hexdigest()==fingerprint==m.CODE_SHA256
    assert nb['metadata']['aes_final']['scenarios_trained']==['S3'] and nb['metadata']['aes_final']['new_parameters']==49152
    assert all(not c['outputs'] and c['execution_count'] is None for c in nb['cells'] if c['cell_type']=='code')
    table=symtable.symtable('\n'.join(code),'dual','exec');defined=set(table.get_identifiers())|set(dir(builtins));missing=set()
    def visit(t):
        for s in t.get_symbols():
            if s.is_referenced() and s.is_global() and s.get_name() not in defined:missing.add(s.get_name())
        for c in t.get_children():visit(c)
    visit(table);assert not missing,missing
    assert m.BASE_CONFIG=={**parent.BASE_CONFIG,'dual_rubric':True,'roberta_rubric_pooling':'last_layer_CLS','rubric_query_combination':'sum','new_parameters':49152}
    print('PASS native schema/fingerprint/globals, only S3, unchanged parent hyperparameters')
    with tempfile.TemporaryDirectory(prefix='dual-rubric-') as name:
        tmp=Path(name);paths=m.download_inputs(tmp/'input');actual=m.validate_dataset(paths['dataset']);real_split=m.make_joint_split(actual)
        assert len(actual.rows)==2688 and actual.summary['before_cleaning']==2690 and len(actual.summary['excluded_records'])==2
        assert real_split['split_sha256']=='180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc'
        rubric_texts=m.rubric_excel_descriptors(paths['rubric'].read_bytes())
        print('PASS original inputs/checksums/zero policy/exact E48 student split')
        cfg={**m.BASE_CONFIG,'epochs':2,'early_stopping_patience':1,'effective_batch':4,'device':'cpu','output':str(tmp/'cache'),
            'rubric_texts':{name:'rubric for '+name for name,_,_,_ in m.TRAITS},'rubric_descriptors_sha256':'SYNTHETIC_RUBRIC',
            'runtime_versions':{'scope':'SYNTHETIC_FIXTURE_ONLY'}}
        tok=RubricTok();m.tokenizer=lambda *args,**kwargs:tok
        rows=[{'row_id':f'fixture{i}','student':f's{i}','school':'SYNTHETIC','response_number':str(i%10+1),
            'question':'short question','reference':'short reference','text':f'answer {i}','raw_text':f'answer {i}'} for i in range(12)]
        y=np.array([[1+i%4,1+i%2,1+(i//2)%2,1+(i//3)%2] for i in range(12)],np.float32)
        bundle=m.Bundle(rows,y,np.arange(12),'SYNTHETIC',{'before_cleaning':14,'after_cleaning':12,'students_retained':12,
            'excluded_records':[{'ID_Jawaban':'fixture_pending1','ID_Siswa':'s0','No_Soal':10,'Alasan':'fixture','Jawaban':'pending text one'},
                                {'ID_Jawaban':'fixture_pending2','ID_Siswa':'s1','No_Soal':10,'Alasan':'fixture','Jawaban':'pending text two'}]})
        split=m.make_joint_split(bundle);torch.manual_seed(42)
        bge=torch.nn.functional.normalize(torch.randn(12,1024),dim=1);rubric=torch.nn.functional.normalize(torch.randn(4,1024),dim=1)
        torch.manual_seed(44);base=parent.FusionJoint(TinyEncoder(),cfg,rubric);rng=torch.get_rng_state()
        torch.manual_seed(44);dual=m.FusionJoint(TinyEncoder(),cfg,rubric)
        assert torch.equal(rng,torch.get_rng_state())
        assert all(torch.equal(v,dual.state_dict()[k]) for k,v in base.state_dict().items())
        assert sum(p.numel() for p in dual.parameters())-sum(p.numel() for p in base.parameters())==49152
        assert dual.roberta_rubric_ids.dtype==torch.int64 and dual.roberta_rubric_ids.shape[0]==4
        assert not dual.rubric_vectors.requires_grad and all(p.requires_grad for p in dual.roberta.parameters())
        assert torch.count_nonzero(dual.head.roberta_rubric_query.weight)==0
        groups=m.e48_optimizer_groups(dual,cfg)
        matched=[g for g in groups if any(p is dual.head.roberta_rubric_query.weight for p in g['params'])]
        assert len(matched)==1 and matched[0]['name']=='rubric' and matched[0]['lr']==3e-5
        p0=parent.JointEngine(base,bundle,bge,cfg,tok).predict([0,1])
        p1=m.JointEngine(dual,bundle,bge,cfg,tok).predict([0,1]);assert np.array_equal(p0,p1)
        print('PASS unchanged common weights/global RNG, +49152 rubric-group parameters, initial eval output identity')
        # Expose both attention paths on fixture weights and independently verify query addition.
        with torch.no_grad():
            dual.head.roberta_rubric_query.weight.normal_(0,.01)
            for layer in dual.head.rubric_residuals:layer.weight.normal_(0,.01)
        outputs=[];seen=[]
        def capture(module,args,kwargs,out):
            out.last_hidden_state.retain_grad();outputs.append(out.last_hidden_state)
        handle=dual.roberta.register_forward_hook(capture,with_kwargs=True)
        qhook=dual.head.roberta_rubric_query.register_forward_hook(lambda mod,args,out:seen.append((args[0],out)))
        dual.eval();engine=m.JointEngine(dual,bundle,bge,cfg,tok);pred=engine.forward([0]);assert len(outputs)==2
        raw=torch.tensor(m.raw_joint_targets(bundle,[0]));target=(raw-torch.tensor(m.JOINT_MIN))/torch.tensor(m.JOINT_SPAN)
        weights=[r['bobot_loss'] for r in m.organization_loss_weights(bundle.y[:,1],1.2)]
        loss,_,_=m.joint_loss(pred,target,raw,cfg,weights);loss.backward()
        assert outputs[1].grad is not None and outputs[1].grad.norm()>0
        assert outputs[0].grad is not None and outputs[0].grad.norm()>0
        assert dual.head.roberta_rubric_query.weight.grad.norm()>0
        assert len(seen)==4 and all(torch.equal(s[0],outputs[1][i,0]) for i,s in enumerate(seen))
        handle.remove();qhook.remove()
        before=engine.predict([0])
        with torch.no_grad():dual.roberta_rubric_ids[:,1:-1]=3+(dual.roberta_rubric_ids[:,1:-1]+17)%250
        after=engine.predict([0]);assert not np.array_equal(before,after)
        del base,dual,engine;m.release()
        print('PASS two current-RoBERTa forwards, gradient through rubric encoding, content sensitivity and trainable projection')
        m.make_joint_model=lambda cfg,rv:m.FusionJoint(TinyEncoder(),cfg,rv)
        output=tmp/'run';output.mkdir();result=m.run_cross_validation(bundle,split,bge,cfg,rubric,output)
        _,refit=m.cached_training(output/'refit',bundle,split['development'],None,bge,{**cfg,'stage':'REFIT'},rubric,result['refit_epochs'],44)
        assert refit['scheduler_horizon_epochs']==result['refit_epochs']
        train=m.evaluate_saved_model('TRAIN_MODEL_FINAL',split['development'],bundle,bge,cfg,rubric,output)
        test=m.evaluate_saved_model('TEST',split['test'],bundle,bge,cfg,rubric,output)
        fit=m.train_joint;predict=m.JointEngine.predict
        def forbidden(*a,**k):raise AssertionError('No extra training/TEST')
        m.train_joint=forbidden;m.JointEngine.predict=forbidden
        assert np.array_equal(m.evaluate_saved_model('TEST',split['test'],bundle,bge,cfg,rubric,output),test)
        assert np.array_equal(m.run_cross_validation(bundle,split,bge,cfg,rubric,output)['prediction'],result['prediction'])
        m.train_joint=fit;m.JointEngine.predict=predict
        archive=m.export_report(bundle,split,bge,rubric,cfg,result,refit,train,test,output)
        z=np.load(archive.parent/'rubric_dual_final.npz');assert z['bge'].shape==(4,1024) and z['roberta'].shape==(4,768)
        assert z['combined_query'].shape==(4,64) and np.array_equal(z['combined_query'],z['bge_query']+z['roberta_query'])
        assert json.loads((archive.parent/'rubric_dual_final.json').read_text())['roberta_rubric_projection_norm']>0
        files=m.package_final_results(archive)
        with zipfile.ZipFile(next(p for p in files if '_Report_' in p.name)) as z:
            assert z.testzip() is None and 'rubric_dual_final.npz' in z.namelist()
            assert json.loads(z.read('manifest.json'))['experiment']=='E48_DUAL_RUBRIC'
        print('PASS fiveCV/refit/TRAIN/oneTEST/cache, current final EMA rubric vectors and standalone report')
        # Run all published cells using explicit synthetic encoders, not pretrained research training.
        ns={'__name__':'dual_native_fixture'};downloads=[];displayed=[]
        fake=types.ModuleType('google.colab');fake.files=types.SimpleNamespace(download=lambda p:downloads.append(p));saved=sys.modules.get('google.colab');sys.modules['google.colab']=fake
        native=tmp/'native';native.mkdir();cwd=Path.cwd();os.chdir(native)
        try:
            for i,cell in enumerate(code):
                if cell.startswith('ROOT ='):ns['BASE_CONFIG']=cfg
                if 'input_paths = download_inputs' in cell:ns['download_inputs']=lambda folder:paths;ns['validate_dataset']=lambda p:bundle
                if cell.startswith('split = make_joint_split'):cell=cell.replace('180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc',split['split_sha256'])
                if cell.startswith('roberta_tokenizer ='):ns['tokenizer']=lambda *a,**k:RubricTok()
                if cell.startswith('rubric_texts ='):ns['bge_features']=lambda *a,**k:bge;ns['rubric_bge_features']=lambda *a,**k:rubric
                if cell.startswith('cfg.update(') and 'runtime_versions' in cell:ns['encoder']=lambda *a,**k:TinyEncoder()
                if cell.startswith('download_paths ='):ns['display']=lambda value:displayed.append(value)
                exec(compile(cell,f'Dual native cell{i}','exec'),ns)
            assert len(downloads)==1 and '_Report_' in downloads[0] and 'AES_Dual_Rubrik' in downloads[0]
            displayed[0].children[1].click();assert len(downloads)==2
            ns['bge_features']=lambda bundle,*a,**k:bge[:len(bundle.rows)]
            answer=ns['predict_answer']('question','key','answer',ns['cfg'],rubric,ns['RUN_DIR']);assert len(answer)==5
        finally:
            os.chdir(cwd)
            if saved is None:sys.modules.pop('google.colab',None)
            else:sys.modules['google.colab']=saved
    print('ALL DUAL RUBRIC CHECKS PASSED — synthetic encoders, no pretrained GPU results')

if __name__=='__main__':run()
