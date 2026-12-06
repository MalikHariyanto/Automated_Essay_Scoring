"""Technical ST4 checks. Real input hashes, random encoders/fixture training only."""
import ast,hashlib,json,os,sys,tempfile,types,subprocess,zipfile
from pathlib import Path
from copy import deepcopy
os.environ.update(USE_TF='0',USE_FLAX='0',USE_TORCH='1',HF_HOME='/tmp/st4-check-hf')
import numpy as np
import torch
import nbformat
from openpyxl import load_workbook
sys.path.insert(0,str(Path(__file__).resolve().parent))
import single_rubric_st4 as m
import single_rubric_st2 as old
from check_st3_refit import TinyEncoder
from check_st1_single_rubric import Tok,must_fail
ROOT=Path(__file__).resolve().parents[1]
NAME='AES_ST4_S3_CORAL_Ordinal_GPU.ipynb'

def factory(cfg,rubric):return m.SingleScoreModel(TinyEncoder(),rubric,cfg)

def run():
    torch.set_num_threads(2)
    nb=json.loads((ROOT/'notebooks/single_trait_latest'/NAME).read_text());nbformat.validate(nbformat.from_dict(nb))
    code=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'];fingerprint=nb['metadata']['aes']['code_sha256']
    assert hashlib.sha256('\n\n'.join(c.replace(fingerprint,'__CODE_SHA256__').rstrip() for c in code).encode()).hexdigest()==fingerprint==m.CODE_SHA256
    for c in code:compile(c,'ST4 native cell','exec')
    assert all(not c.get('outputs') and c.get('execution_count') is None for c in nb['cells'] if c['cell_type']=='code')
    assert (ROOT/'eksperimen/02_tiga_input_single_trait/notebooks'/NAME).read_bytes()==(ROOT/'notebooks/single_trait_latest'/NAME).read_bytes()
    assert nb['metadata']['aes']['scenarios']==['S3'] and nb['metadata']['aes']['cv_fits']==5
    for bad in ['files.upload(','drive.mount(','DEVICE =','prepare_roberta_rubric(','import_protobuf','import sentencepiece','scenario=\'S1\'','scenario=\'S2\'']:
        assert bad not in '\n'.join(code),bad
    print('PASS notebook schema/fingerprint/mirror, native source, only S3/five new CV/no manual input')
    # Independent formula from the author: log-sigmoid decomposition, threshold sum, example mean.
    cfg=m.CFG
    z=torch.tensor([[2.,1.,0.,-1.,-2.,-3.,-4.,-5.,-6.,-7.],[-2.,-1.,0.,1.,2.,3.,4.,5.,6.,7.],[0.]*10],requires_grad=True)
    y=torch.tensor([0.,5.,10.]);levels=(y[:,None]>torch.arange(10)).float()
    a=m.coral_loss(z,y,cfg);logsig=torch.nn.functional.logsigmoid(z)
    b=-(logsig*levels+(logsig-z)*(1-levels)).sum(1).mean()
    ga=torch.autograd.grad(a,z,retain_graph=True)[0];gb=torch.autograd.grad(b,z)[0]
    assert torch.allclose(a,b,atol=1e-6) and torch.allclose(ga,gb,atol=1e-7)
    assert m.ordinal_levels([0,6,10],cfg).tolist()==[[0.]*10,[1.]*6+[0.]*4,[1.]*10]
    must_fail(lambda:m.ordinal_levels([5.1],cfg));must_fail(lambda:m.ordinal_levels([-1],cfg))
    high=torch.tensor([[1000.,-1000.]*5],requires_grad=True);loss=m.coral_loss(high,torch.tensor([5.]),cfg);loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(high.grad).all()
    p=torch.randn(4,10,requires_grad=True);yy=torch.tensor([4.,6.,9.,10.]);full=m.coral_loss(p,yy,cfg)
    accumulated=sum(m.coral_loss(p[i:i+1],yy[i:i+1],cfg)/4 for i in range(4))
    assert torch.allclose(full,accumulated,atol=1e-6)
    assert torch.allclose(torch.autograd.grad(full,p,retain_graph=True)[0],torch.autograd.grad(accumulated,p)[0],atol=1e-7)
    met=m.score_metrics([4,6,10],[5,5,10],cfg);assert abs(met['RMSE']-np.sqrt(2/3)/10)<1e-12 and met['RMSE_raw']==10*met['RMSE']
    reverse=m.score_metrics([0,10],[10,0],cfg);assert reverse['RMSE']==1 and reverse['QWK']==-1 and reverse['Pearson']==-1
    assert m.score_metrics([5,5],[5,5],cfg)['Pearson'] is None
    print('PASS author-equivalent BCE values/gradients, ordinal labels, finite extreme logits, micro1 accumulation, 0–1 errors and signed coefficients')
    with tempfile.TemporaryDirectory(prefix='st4-check-') as folder:
        tmp=Path(folder);paths=m.download_inputs(tmp/'inputs');actual=m.read_data(paths['dataset']);real_split=m.make_split(actual,cfg)
        records,text=m.read_rubric(paths['rubric'])
        assert len(actual.rows)==2688 and (len(real_split['development']),len(real_split['test']))==(2148,540)
        assert real_split['split_sha256']==m.HISTORICAL_S3_ST2['split_sha256'] and len(records)==14
        print('PASS actual GitHub source/SHA/rubric and unchanged student/duplicate split')
        cfg={**m.CFG,'epochs':2,'effective_batch':4,'patience':1,'show_progress':False}
        rows=[{'row_id':f'fixture_{i:02d}','student':f's{i}','school':'SYNTHETIC','response_number':str(i%2+1),'source_row':i+2,
               'question':'short question','reference':'short reference key','text':f'answer {i}','raw_text':f'answer {i}'} for i in range(12)]
        excluded=[{'row_id':'fixture_pending','source_row':14,'question_no':'1','question':'q','reference':'r','answer':'pending','teacher_subtotal':0.,'reason':'fixture_pending'}]
        bundle=m.Bundle(rows,np.array([4,5,6,7,8,9,10,4,5,6,7,8],np.float32),np.arange(12),'synthetic-fixture-only',
                        {'before':13,'retained':12,'students':12,'excluded':excluded,'fixture_only':True})
        split=m.make_split(bundle,cfg);tok=Tok();torch.manual_seed(42)
        bge=torch.nn.functional.normalize(torch.randn(12,1024),dim=1);rubric=torch.nn.functional.normalize(torch.randn(1,1024),dim=1)
        torch.manual_seed(71);a=old.SingleScoreModel(TinyEncoder(),rubric,cfg);rng_a=torch.get_rng_state()
        torch.manual_seed(71);b=factory(cfg,rubric);rng_b=torch.get_rng_state()
        common={k:v for k,v in a.state_dict().items() if not k.startswith('head.3.')}
        assert all(torch.equal(v,b.state_dict()[k]) for k,v in common.items()) and torch.equal(rng_a,rng_b)
        assert torch.equal(a.head[3].weight,b.head[3].rank_weight)
        assert sum(p.numel() for p in b.parameters())-sum(p.numel() for p in a.parameters())==9
        assert torch.allclose(b.head[3].biases(),torch.arange(10,0,-1)/10,atol=1e-7)
        for training in [False,True]:
            hidden={};ha=a.head[3].register_forward_pre_hook(lambda mod,args:hidden.update(old=args[0].detach().clone()));hb=b.head[3].register_forward_pre_hook(lambda mod,args:hidden.update(new=args[0].detach().clone()))
            a.train(training);b.train(training);torch.manual_seed(17);old.Engine(a,bundle,bge,cfg,tok).forward([0,1])
            torch.manual_seed(17);m.Engine(b,bundle,bge,cfg,tok).forward([0,1]);assert torch.equal(hidden['old'],hidden['new']);ha.remove();hb.remove()
        b.zero_grad(set_to_none=True);features=torch.randn(3,256);loss=m.coral_loss(b.head[3](features),torch.tensor([0.,5.,10.]),cfg);loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in b.head[3].parameters())
        opt=torch.optim.AdamW(b.head[3].parameters(),lr=.01)
        for _ in range(20):
            opt.zero_grad();m.coral_loss(b.head[3](features),torch.tensor([0.,5.,10.]),cfg).backward();opt.step()
            tail=torch.sigmoid(b.head[3](features)).detach().numpy();assert np.all(np.diff(tail,axis=1)<=0)
            pmf=np.concatenate([1-tail[:,:1],tail[:,:-1]-tail[:,1:],tail[:,-1:]],axis=1)
            assert pmf.min()>=0 and np.allclose(pmf.sum(1),1) and np.allclose((pmf*np.arange(11)).sum(1),tail.sum(1),atol=1e-6)
        del a,b; m.release()
        print('PASS shared ST2 feature/RNG/dropout preservation,+9params, all ordinal gradients, ordered probabilities and valid category distribution')
        # ST2 refit scheduling is deliberately retained: configured max3 but fit1 uses horizon1.
        probe,engine,info=m.fit(bundle,bge,rubric,{**cfg,'epochs':3},tok,split['development'],None,1,142,factory)
        assert info['schedule_horizon_epochs']==1 and info['history'][-1]['lr_after_epoch']['roberta']==0
        del probe,engine;m.release()
        root=tmp/'fixture-run';report=m.run_training(bundle,bge,rubric,cfg,tok,split,root,factory)
        assert len(report['folds'])==5 and len(report['oof']['predictions'])==len(split['development'])
        assert report['refit']['training']['schedule_horizon_epochs']==report['selection']['refit_epochs']
        assert all(f['training']['loss']=='CORAL BCE sum thresholds; no MSE term' for f in report['folds'])
        def forbidden(*a,**kw):raise AssertionError('Complete cache must not train/re-evaluate TEST')
        original_fit=m.fit;m.fit=forbidden
        again=m.run_training(bundle,bge,rubric,cfg,tok,split,root,forbidden);assert report==again
        (root/'report.json').unlink();predict=m.Engine.predict;m.Engine.predict=forbidden
        again=m.run_training(bundle,bge,rubric,cfg,tok,split,root,factory);assert report==again
        m.Engine.predict=predict;m.fit=original_fit
        fpath=root/'fold_1_complete.json';good=fpath.read_text();bad=json.loads(good);bad['predictions'][0]['P_score_gt_0']=0.;bad['predictions'][0]['P_score_gt_1']=1.;fpath.write_text(json.dumps(bad))
        must_fail(lambda:m.run_training(bundle,bge,rubric,cfg,tok,split,root,forbidden));fpath.write_text(good)
        print('PASS five CV/new OOF/one refit/one TEST, ST2 schedule, cache/export interruption reuse and probability corruption rejection')
        archive=m.export_results(report,bundle,split,cfg,records,[],bge,rubric,root)
        w=load_workbook(root/'Hasil_ST4_S3_CORAL.xlsx',data_only=True);assert w['Prediksi Semua Essay'].max_row==14
        main=w['Metrik Utama 0-1'];heads={c.value:c.column for c in main[1]}
        for row in main.iter_rows(min_row=2):
            assert 0<=row[heads['RMSE']-1].value<=1 and row[heads['RMSE']-1].number_format=='0.000000'
        assert len(w['Threshold CORAL']['A'])==61 and len(w['History Refit']._charts)==1
        pred=w['Prediksi Per Tahap'];h={c.value:c.column for c in pred[1]}
        for row in pred.iter_rows(min_row=2):
            if row[h['exact_rounded']-1].value is False:assert row[h['answer']-1].font.bold
        w.close()
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None and {'model_final_refit.pt','frozen_bge_for_audit.npz','fold_5_complete.json'}<=set(z.namelist())
        must_fail(lambda:m.export_results(report,bundle,split,cfg,records,[],bge*2,rubric,root))
        parts=m.split_st4_upload(archive,payload_limit=200_000,file_limit=300_000);assert len(parts)>1 and max(p.stat().st_size for p in parts)<=300_000
        subprocess.run([sys.executable,str(parts[0].parent/'gabungkan_hasil_st4.py')],check=True,capture_output=True)
        assert m.digest(parts[0].parent/archive.name)==m.digest(archive)
        print('PASS Excel0–1/raw diagnostics/thresholds/chart/bold, ZIP/weights/features, part cap and byte-exact reassembly')
        # Full published Run-all; only external data/model/fixture split expectation are replaced.
        ns={'__name__':'st4_native_fixture'};downloads=[];fake=types.ModuleType('google.colab');fake.files=types.SimpleNamespace(download=lambda p:downloads.append(p));saved=sys.modules.get('google.colab');sys.modules['google.colab']=fake
        native=tmp/'native';native.mkdir();cwd=Path.cwd();os.chdir(native)
        try:
            for i,cell in enumerate(code):
                if cell.startswith('ROOT=(Path'):
                    reference=deepcopy(m.HISTORICAL_S3_ST2);reference['split_sha256']=split['split_sha256']
                    ns.update(CFG=cfg,HISTORICAL_S3_ST2=reference,download_inputs=lambda root:paths,read_data=lambda path:bundle,tokenizer=lambda cfg,role:Tok())
                    ns['encoder']=lambda cfg,role:TinyEncoder(1024,True) if role=='bge' else TinyEncoder()
                exec(compile(cell,f'ST4 published cell{i}','exec'),ns)
            assert len(downloads)==1 and Path(downloads[0]).is_file() and len(ns['report']['folds'])==5
            ns['fit']=forbidden;ns['score_metrics']=forbidden
            inference=ns['predict_new_answer']('new question','reference key','student answer',cfg,ns['RUN_DIR'],ns['tokens'],text)
            assert 0<=inference['prediction_raw']<=10 and 0<=inference['prediction_normalized']<=1 and inference['teacher_score_required'] is False
        finally:
            os.chdir(cwd)
            if saved is None:sys.modules.pop('google.colab',None)
            else:sys.modules['google.colab']=saved
        print('PASS ALL published native cells through fiveCV/refit/TEST/export/simulated download and unlabeled inference')
    print('ALL ST4 TECHNICAL CHECKS PASSED; random encoder fixtures, not pretrained research results.')

if __name__=='__main__':run()
