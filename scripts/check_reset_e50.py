"""Technical checks for E50, with synthetic labels/random encoders, never research scores."""
import argparse
import ast
import copy
import hashlib
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
NAME='AES_Reset_E50_S3_WeightedMSE_QWK_PerTrait_GPU.ipynb'


def check(check_download=False):
    import nbformat
    path=ROOT/'notebooks/multitrait_reset'/NAME
    notebook=json.loads(path.read_text());nbformat.validate(nbformat.from_dict(notebook))
    fingerprint=notebook['metadata']['aes_standalone']['code_sha256']
    canonical='\n'.join(''.join(c['source']).replace(fingerprint,'__E50_CODE_SHA256__') for c in notebook['cells'] if c['cell_type']=='code')
    assert hashlib.sha256(canonical.encode()).hexdigest()==fingerprint
    assert path.read_bytes()==(ROOT/'eksperimen/03_tiga_input_multi_trait/notebooks'/NAME).read_bytes()
    ns={'__name__':'e50_technical_check'}
    roles={'imports','base_settings','e41_architecture_support','joint_data_helpers','joint_models',
           'e50_optimizer','e50_runtime','e50_cache','e50_final_test_helpers','joint_reports','e50_input_helpers'}
    cells={}
    for c in notebook['cells']:
        if c['cell_type']=='code':
            assert c['outputs']==[] and c['execution_count'] is None
            source=''.join(c['source']);compile(source,c['id'],'exec')
            role=c['metadata']['aes_multitrait_role'];cells[role]=source
            assert not any(isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id=='exec' for x in ast.walk(ast.parse(source)))
            if role in roles:exec(compile(source,c['id'],'exec'),ns)
    torch,np,pd=ns['torch'],ns['np'],ns['pd'];torch.set_num_threads(2)
    def raises(fn):
        try:fn()
        except (ValueError,KeyError,AssertionError):return
        raise AssertionError('Invalid input/cache/seal accepted')
    print('PASS native definition cells executed; schema/hash/mirrors; clean outputs; no hidden exec')
    prep=ast.parse(cells['prepare_e50'])
    base_literal=next(ast.literal_eval(n.value.args[0]) for n in prep.body if isinstance(n,ast.Assign)
                      and any(isinstance(t,ast.Name) and t.id=='BASE_CFG' for t in n.targets) and isinstance(n.value,ast.Call))
    cfg=ns['config']({**base_literal,'device':'cpu','scenario':'S3'})
    recipes=ns['e50_recipes'](cfg)
    assert [r['class_loss_ratios'] for r in recipes]==[[1.2,1.,1.],[1.5]*3,[2.]*3]
    ignored={'candidate','class_loss_ratios'}
    assert all({k:v for k,v in r.items() if k not in ignored}=={k:v for k,v in recipes[0].items() if k not in ignored} for r in recipes)
    dataset=ROOT/'datasets/penelitian/Dataset_AES_4Sekolah.xlsx'
    bundle=ns['read_joint_data'](dataset,ns['digest'](dataset));split=ns['make_joint_split'](bundle)
    assert len(bundle.rows)==2688 and len(split['development'])==2148 and len(split['test'])==540
    assert split['split_sha256']=='180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc'
    assert not {bundle.rows[i]['student'] for i in split['test']}&{bundle.rows[i]['student'] for i in split['development']}
    for fold in split['folds']:
        for recipe in recipes:
            w,rows=ns['e50_class_weights'](bundle.y[fold['train']],recipe['class_loss_ratios'])
            for j in range(3):
                y=bundle.y[fold['train'],j+1];assigned=w[j,(y-1).astype(int)]
                assert np.isclose(assigned.mean(),1.,rtol=1e-6)
                assert np.isclose(w[j,0]/w[j,1],recipe['class_loss_ratios'][j])
                assert sum(r['n_training'] for r in rows if r['trait']==ns['OUTPUT_NAMES'][j+1])==len(y)
    rubric_path=ROOT/'eksperimen/03_tiga_input_multi_trait/rubrik/Rubrik_AES_Guru_E35.xlsx'
    texts=ns['rubric_excel_descriptors'](rubric_path.read_bytes())
    texts,rubric_hash=ns['read_rubric_descriptors'](None,'Rubrik guru unggahan; SHA256:'+ns['digest'](rubric_path),texts)
    assert rubric_hash==cfg['rubric_descriptors_sha256']
    print('PASS actual data/rubric hash, cleaning2688/269, locked2148/540 split; training-only mean1 weights all folds/ratios')
    with tempfile.TemporaryDirectory(prefix='e50_input_') as tmp:
        ns['INPUT_DIR']=Path(tmp)
        target=Path(tmp)/dataset.name;target.write_bytes(dataset.read_bytes())
        assert ns['e50_public_input']('',dataset.name,'https://invalid.example',ns['digest'](dataset))==target
        raises(lambda:ns['e50_public_input'](str(target),dataset.name,'https://invalid.example','wrong'))
        if check_download:
            root='https://raw.githubusercontent.com/MalikHariyanto/Automated_Essay_Scoring/8f1fd236b9b53dd08e0547914dc39bb1ab312e79/'
            for original,relative in [(dataset,'datasets/penelitian/Dataset_AES_4Sekolah.xlsx'),
                (rubric_path,'eksperimen/03_tiga_input_multi_trait/rubrik/Rubrik_AES_Guru_E35.xlsx')]:
                ns['INPUT_DIR']=Path(tmp)/original.stem
                ns['INPUT_DIR'].mkdir()
                downloaded=ns['e50_public_input']('','Downloaded_'+original.name,root+relative,ns['digest'](original))
                assert downloaded.read_bytes()==original.read_bytes()
    print('PASS public input checksum/cache'+('/real GitHub downloads' if check_download else ''))
    # MSE parity with inherited E48 control, including gradients and microbatch1.
    parent=(ROOT/'scripts/reset_e47_joint.py').read_text();tree=ast.parse(parent)
    node=next(n for n in tree.body if getattr(n,'name','')=='joint_loss')
    exec(ast.get_source_segment(parent,node).replace('def joint_loss(','def old_loss('),ns)
    labels=bundle.y[split['folds'][0]['train']]
    weights,_=ns['e50_class_weights'](labels,recipes[0]['class_loss_ratios'])
    old=ns['organization_loss_weights'](labels[:,1],1.2)
    y=torch.tensor(ns['raw_joint_targets'](bundle,split['folds'][0]['train'][:8]));target=(y-torch.tensor(ns['JOINT_MIN']))/torch.tensor(ns['JOINT_SPAN'])
    p=torch.full((8,5),.4,requires_grad=True);p2=p.detach().clone().requires_grad_()
    a,_,_=ns['joint_loss'](p,target,y,recipes[0],torch.tensor(weights))
    b,_,_=ns['old_loss'](p2,target,y,recipes[0],[r['bobot_loss'] for r in old])
    a.backward();b.backward();torch.testing.assert_close(a,b);torch.testing.assert_close(p.grad,p2.grad)
    grad=p.grad.detach().clone();p3=p.detach().clone().requires_grad_()
    for i in range(8):
        loss,_,_=ns['joint_loss'](p3[i:i+1],target[i:i+1],y[i:i+1],recipes[0],torch.tensor(weights))
        (loss/8).backward()
    torch.testing.assert_close(p3.grad,grad)
    bad=labels.copy();bad[:,1]=2;raises(lambda:ns['e50_class_weights'](bad,[1.5]*3))
    print('PASS control loss/gradient parity E48; microbatch1 preserves global class weights; invalid missing-class labels rejected')
    ns['np'].testing.assert_array_equal(ns['category_values'](np.array([1.5,2.5,3.5]),1,4),[1,2,3])
    actual=ns['raw_joint_targets'](bundle,split['development']);prediction=actual.copy()
    q=ns['e50_quality'](actual,prediction);prediction[:,4]+=100
    assert ns['e50_quality'](actual,prediction)==q  # subtotal cannot affect primary objective
    assert q['macro_QWK_4traits']==1. and q['accuracy_mean_traits']==1.
    assert ns['e50_selection_key']({'macro_QWK_4traits':.6,'normalized_RMSE_4traits':.3}) < ns['e50_selection_key']({'macro_QWK_4traits':.5,'normalized_RMSE_4traits':.1})
    assert ns['e50_selection_key']({'macro_QWK_4traits':None,'normalized_RMSE_4traits':0}) > ns['e50_selection_key']({'macro_QWK_4traits':0.,'normalized_RMSE_4traits':1})
    constant=np.tile(np.array([2,2,2,2,8],dtype=np.float32),(6,1))
    assert ns['e50_quality'](constant,constant)['macro_QWK_4traits'] is None
    print('PASS primary objective ignores subtotal; QWK primary/RMSE4 tie and undefined-trait policy; tie-to-lower rounding')
    # Serial15-fit orchestration fixture uses synthetic rows/labels, not teacher data.
    rows=[{'row_id':f'fixture_{i}','student':f'student_{i//10}','school':'fixture','response_number':str(i%10+1),
           'question':'fixture question','reference':'fixture key','text':'fixture answer','raw_text':'fixture answer'} for i in range(60)]
    y=np.array([[1+i%4,1+i%2,1+(i//2)%2,1+(i//3)%2] for i in range(60)],np.float32)
    tiny=ns['Bundle'](rows,y,np.arange(60)//10,'fixture',{'excluded_zero_answers':[]})
    sp={'development':list(range(50)),'test':list(range(50,60)), 'split_sha256':'technical_fixture_only',
        'folds':[{'train':[i for i in range(50) if i//10!=f],'validation':list(range(f*10,f*10+10))} for f in range(5)]}
    calls=[];real_cached=ns['cached_fit']
    def fixture_fit(folder,bundle,training,validation,bge,cfg,rubric,epochs,seed):
        assert validation is not None and not set(validation)&set(sp['test']) and not set(training)&set(validation)
        calls.append((cfg['candidate'],seed))
        w,wr=ns['e50_class_weights'](bundle.y[training],cfg['class_loss_ratios'])
        truth=ns['raw_joint_targets'](bundle,validation)
        offset={ns['E50_NAMES'][0]:.6,ns['E50_NAMES'][1]:.2,ns['E50_NAMES'][2]:.4}[cfg['candidate']]
        pred=np.clip(truth+offset,ns['JOINT_MIN'],ns['JOINT_MIN']+ns['JOINT_SPAN']).astype(np.float32)
        quality=ns['e50_quality'](truth,pred)
        info={'best_epoch':1,'class_weights_training_only':wr,
              'history':[{'epoch':1,'loss':.1,**{'validation_'+k:v for k,v in quality.items()}}]}
        return pred,info
    ns['cached_fit']=fixture_fit
    with tempfile.TemporaryDirectory(prefix='e50_orchestration_') as tmp:
        results=[ns['e50_run_cv'](tiny,sp,None,r,None,tmp) for r in recipes]
        assert len(calls)==15 and len(set(calls))==15
        winner,seal,summary=ns['e50_seal'](results,tiny,sp,tmp)
        assert winner['cfg']['candidate']=='E50_01_ratio_150'
        _,seal2,_=ns['e50_seal'](results,tiny,sp,tmp);assert seal2==seal
        ns['e50_verify_seal'](seal,tmp,sp,winner)
        bad=copy.deepcopy(seal);bad['selected']['S3']['epochs']+=1
        raises(lambda:ns['e50_verify_seal'](bad,tmp,sp,winner))
        wrong=copy.deepcopy(winner);wrong['cfg']['s3_encoder_lr']*=2
        raises(lambda:ns['e50_verify_seal'](seal,tmp,sp,wrong))
        changes=copy.deepcopy(results);changes[0]['prediction'][0,0]+=.1
        raises(lambda:ns['e50_seal'](changes,tiny,sp,tmp))
        z,ta,tb=ns['e50_report'](tiny,sp,results,winner,seal,tmp)
        assert z.name.endswith('_CV_SELESAI.zip') and set(ta['Prediksi'].stage)=={'OOF'}
        assert len(ta['Metrik Utama per Trait'])==12 and len(tb['Bobot per Fold'])==90
        test=ns['raw_joint_targets'](tiny,sp['test'])+.1
        z,ta,tb=ns['e50_report'](tiny,sp,results,winner,seal,tmp,test)
        assert z.name=='Hasil_AES_Reset_E50_04_05.zip'
        assert len(ta['Metrik Utama per Trait'])==16 and set(ta['Metrik Utama per Trait'].output)==set(ns['OUTPUT_NAMES'][:4])
        assert len(ta['Metrik Subtotal Tambahan'])==8 and len(tb['Seleksi'])==1
        with ns['zipfile'].ZipFile(z) as archive:
            manifest=json.loads(archive.read(next(n for n in archive.namelist() if n.endswith('/manifest.json'))))
            for record in manifest['workbooks']:
                data=archive.read(next(n for n in archive.namelist() if n.endswith('/'+record['file'])))
                assert len(data)==record['bytes'] and hashlib.sha256(data).hexdigest()==record['sha256']
                book=pd.ExcelFile(ns['io'].BytesIO(data))
                if record['file'].startswith('04'):
                    info=dict(pd.read_excel(book,sheet_name='Info').values)
                    assert info['primary_metric_is_not_total100'] and info['test_previously_inspected_in_research']
                    assert pd.read_excel(book,sheet_name='Metrik Utama per Trait').shape[0]==16
        import importlib.util
        spec=importlib.util.spec_from_file_location('e50_register',ROOT/'scripts/build_aes_evidence_register.py')
        register=importlib.util.module_from_spec(spec);spec.loader.exec_module(register)
        archive_folder=Path(tmp)/'aggregate_only';archive_folder.mkdir();register.ARCHIVE=archive_folder
        register.ingest('E50',z)
        aggregate=(archive_folder/'E50.json').read_bytes()
        register.ingest('E50',z);assert aggregate==(archive_folder/'E50.json').read_bytes()
        parsed=json.loads(aggregate)
        assert parsed['metadata']['primary_metric_is_not_total100'] is True
        assert parsed['metadata']['test_evaluated'] is True
        assert len(parsed['candidate_configurations'])==3
        assert not any(name in parsed['tables'] for name in ['Prediksi','Total Siswa Tambahan','Split','Pembersihan Nol'])
        assert not any(text in aggregate.decode() for text in ['id_siswa','id_jawaban','fixture_0','student_0'])
    ns['cached_fit']=real_cached
    print('PASS15-fit isolated CV, pooled OOF selection, lock/tamper rejection, provisional/final ZIP checksums and primary/auxiliary separation')
    # Actual CPU optimizer/EMA/model computation, with random four-layer RoBERTa.
    from transformers import RobertaConfig,RobertaModel
    def fake_encoder(cfg,role):
        return RobertaModel(RobertaConfig(vocab_size=64,hidden_size=768,intermediate_size=64,
            num_hidden_layers=4,num_attention_heads=12,max_position_embeddings=64,
            hidden_dropout_prob=0,attention_probs_dropout_prob=0),add_pooling_layer=False)
    ns['encoder']=fake_encoder
    class FixtureEngine:
        def __init__(self,model,bundle,bge,cfg,tok=None):
            self.model,self.bundle,self.bge,self.cfg=model,bundle,bge,cfg;self.tok=None
        def forward(self,indices):
            n=len(indices)
            windows={'input_ids':torch.tensor([[0,5+i%10,6,7,8,2] for i in indices]),'attention_mask':torch.ones(n,6,dtype=torch.long)}
            return self.model(windows=windows,mapping=torch.arange(n),n_essays=n,bge=self.bge[indices],
                question_mask=torch.tensor([[0,1,0,0,0,0]]*n,dtype=torch.bool),
                answer_mask=torch.tensor([[0,0,1,1,1,0]]*n,dtype=torch.bool))
        def predict(self,indices):
            self.model.eval()
            with torch.no_grad():return self.forward(indices).float().numpy()*ns['JOINT_SPAN']+ns['JOINT_MIN']
    ns['JointEngine']=FixtureEngine
    torch.manual_seed(44);bge=torch.randn(60,1024);rubric=torch.nn.functional.normalize(torch.randn(4,1024),dim=1)
    recipe={**recipes[1],'epochs':2,'effective_batch':4,'micro_batch':1}
    # Verify all trainable optimizer parameters appear once, and all candidate losses backpropagate.
    for r in recipes:
        model=ns['make_joint_model'](r,rubric);engine=FixtureEngine(model,tiny,bge,r)
        pred=engine.forward([0,1,2,3]);raw=torch.tensor(ns['raw_joint_targets'](tiny,[0,1,2,3]));target=(raw-torch.tensor(ns['JOINT_MIN']))/torch.tensor(ns['JOINT_SPAN'])
        weights,_=ns['e50_class_weights'](tiny.y[:10],r['class_loss_ratios'])
        loss,_,_=ns['joint_loss'](pred,target,raw,r,torch.tensor(weights));loss.backward()
        assert model.total_head[0].weight.grad.abs().sum()>0
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.roberta.parameters())
        groups=ns['e50_optimizer_groups'](model,r)
        ids=[id(p) for g in groups for p in g['params']]
        assert len(ids)==len(set(ids))==sum(p.requires_grad for p in model.parameters())
        del model,engine,pred,loss,groups;ns['release']()
    with tempfile.TemporaryDirectory(prefix='e50_actual_cpu_') as tmp:
        class ProfileEngine(FixtureEngine):
            # Synthetic validation trajectory only: QWK drops although raw RMSE improves.
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs);self.calls=0
            def predict(self,indices):
                self.calls+=1
                out=ns['raw_joint_targets'](self.bundle,indices).copy()
                if self.calls==1:
                    out[:,1:4]=np.where(out[:,1:4]==1,1.49,1.51)
                else:
                    out[0,1]=1.51
                return out
        ns['JointEngine']=ProfileEngine
        profile={**recipe,'early_stopping_patience':1}
        _,bp,bi=ns['train_joint'](tiny,list(range(8)),[8,9,10,11],bge,profile,rubric,4,44)
        assert bi['best_epoch']==1 and bi['epochs_completed']==2
        assert bi['history'][1]['validation_normalized_RMSE_4traits']<bi['history'][0]['validation_normalized_RMSE_4traits']
        assert bi['history'][1]['validation_macro_QWK_4traits']<bi['history'][0]['validation_macro_QWK_4traits']
        assert np.isclose(bp[0,1],1.49)
        ns['JointEngine']=FixtureEngine
        print('PASS forced synthetic trajectory: early stopping retains higher-QWK epoch despite lower RMSE later')
        pp,info=real_cached(Path(tmp)/'cv',tiny,list(range(8)),[8,9,10,11],bge,recipe,rubric,2,44)
        assert pp.shape==(4,5) and info['ema_updates']>0 and len(info['class_weights_training_only'])==6
        best=min(info['history'],key=lambda r:ns['e50_selection_key']({k.removeprefix('validation_'):v for k,v in r.items() if k.startswith('validation_')}))
        assert info['best_epoch']==best['epoch']
        pp2,info2=real_cached(Path(tmp)/'cv',tiny,list(range(8)),[8,9,10,11],bge,recipe,rubric,2,44)
        assert np.array_equal(pp,pp2) and info==info2
        # Refit/test only after matching the selection lock; reload cached final EMA.
        win=copy.deepcopy(winner);win['cfg']=recipe;win['refit_epochs']=1
        record={'cfg':recipe,'epochs':1};sel={'S3':{'candidate':recipe['candidate'],'epochs':1}}
        lock={'code':fingerprint,'split':sp['split_sha256'],'candidates':[record],'selected':sel}
        lock['sha256']=ns['identity'](lock);ns['dump'](Path(tmp)/'selection_locked.json',lock)
        pred=ns['final_joint_test'](tiny,sp,bge,win,rubric,tmp,lock)
        assert pred.shape==(10,5) and np.isfinite(pred).all()
        pred2=ns['final_joint_test'](tiny,sp,bge,win,rubric,tmp,lock);np.testing.assert_array_equal(pred,pred2)
        actual_weights=json.loads((Path(tmp)/recipe['candidate']/'refit/complete.json').read_text())['info']['class_weights_training_only']
        assert sum(r['n_training'] for r in actual_weights if r['trait']=='organisasi')==50
        # Label-free inference path uses the saved state, without CV or test calls.
        ns['bge_features']=lambda new_bundle,cfg,output:torch.randn(len(new_bundle.rows),1024)
        frame=pd.DataFrame([{'Pertanyaan':'fixture question','Kunci_Jawaban':'fixture key','Jawaban':'fixture new answer'}])
        inferred,new_path=ns['predict_joint_new'](frame,{'S3':win},rubric,tmp)
        assert len(inferred)==1 and new_path.name=='Prediksi_Baru_E50.xlsx'
        assert not any(col.endswith('_guru') for col in inferred)
        pd.read_excel(new_path,sheet_name='Prediksi')
        (Path(tmp)/recipe['candidate']/'refit/test.npz').write_bytes(b'tampered')
        raises(lambda:ns['final_joint_test'](tiny,sp,bge,win,rubric,tmp,lock))
        (Path(tmp)/'cv/validation.npz').write_bytes(b'tampered')
        raises(lambda:real_cached(Path(tmp)/'cv',tiny,list(range(8)),[8,9,10,11],bge,recipe,rubric,2,44))
    print('PASS random S3 forward/backward all3 recipes, optimizer coverage, actual CPU training/EMA/checkpoint selection, cache/refit/reload/test and label-free prediction')
    print('TECHNICAL ONLY: no pretrained GPU research training or claim of improvement.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--download',action='store_true')
    check(parser.parse_args().download)
