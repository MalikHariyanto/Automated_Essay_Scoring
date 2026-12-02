"""CPU technical checks for E48. Random models/fixture predictions are NOT research results."""
import argparse
import ast
import copy
import hashlib
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]


def check(archive_path):
    import nbformat
    name='AES_Reset_E48_S3_Bayesian_MultiTrait_Total_GPU.ipynb'
    path=ROOT/'notebooks/multitrait_reset'/name
    notebook=json.loads(path.read_text());nbformat.validate(nbformat.from_dict(notebook))
    fingerprint=notebook['metadata']['aes_standalone']['code_sha256']
    code='\n'.join(''.join(c['source']).replace(fingerprint,'__E48_CODE_SHA256__') for c in notebook['cells'] if c['cell_type']=='code')
    assert hashlib.sha256(code.encode()).hexdigest()==fingerprint
    assert path.read_bytes()==(ROOT/'eksperimen/03_tiga_input_multi_trait/notebooks'/name).read_bytes()
    ns={'__name__':'e48_check'}
    skip={'dependency_setup','e48_settings','prepare_e48','frozen_features','run_hpo','selection','final_refit_test','export','new_prediction'}
    for c in notebook['cells']:
        if c['cell_type']=='code':
            assert c['outputs']==[] and c['execution_count'] is None
            source=''.join(c['source']);compile(source,c['id'],'exec')
            if c['metadata']['aes_multitrait_role'] not in skip:exec(compile(source,c['id'],'exec'),ns)
    torch,np,pd=ns['torch'],ns['np'],ns['pd'];torch.set_num_threads(2)
    print('PASS notebook schema/fingerprint/mirrors, native definition cells executed, no saved outputs')
    archive=ns['read_e47_archive'](archive_path)
    data=ROOT/'datasets/penelitian/Dataset_AES_4Sekolah.xlsx'
    bundle=ns['read_joint_data'](data,ns['digest'](data));split=ns['make_joint_split'](bundle)
    rubric_path=ROOT/'eksperimen/03_tiga_input_multi_trait/rubrik/Rubrik_AES_Guru_E35.xlsx'
    texts=ns['rubric_excel_descriptors'](rubric_path.read_bytes())
    texts,rubric_hash=ns['read_rubric_descriptors'](None,'Rubrik guru unggahan; SHA256:'+ns['digest'](rubric_path),texts)
    cfg,legacy=ns['e48_base_config'](archive,{'device':'cpu','output':'fixture','rubric_descriptors_sha256':rubric_hash,
                                           'e47_archive_sha256':archive['archive_sha256']})
    ref=ns['validate_e47_reference'](archive,bundle,split,cfg)
    assert set(archive['tables']['Prediksi'].stage)=={'OOF'}
    assert len(bundle.rows)==2688 and len(split['test'])==540 and len(ref['folds'])==5
    assert ref['refit_epochs']==6 and np.isclose(ref['objective'],.227205485,rtol=1e-6)
    assert ns['runtime_matches'](legacy,cfg)
    def raises(fn):
        try:fn()
        except (ValueError,KeyError):return
        raise AssertionError('Invalid reference/cache accepted')
    wrong={**cfg,'rubric_descriptors_sha256':'wrong'}
    raises(lambda:ns['validate_e47_reference'](archive,bundle,split,wrong))
    bundle.y[0,0]+=1
    raises(lambda:ns['validate_e47_reference'](archive,bundle,split,cfg))
    bundle.y[0,0]-=1
    altered=copy.deepcopy(archive);altered['tables']['Prediksi'].loc[altered['tables']['Prediksi'].scenario=='S3_lambda_total_050','isi_prediksi']+=.1
    raises(lambda:ns['validate_e47_reference'](altered,bundle,split,cfg))
    print('PASS actual E47 ZIP hashes, 2688 answers, same locked folds/minima/labels/rubric; mismatches rejected; TEST excluded from search')
    from transformers import RobertaConfig,RobertaModel
    def fake_encoder(cfg,role):
        return RobertaModel(RobertaConfig(vocab_size=64,hidden_size=768,intermediate_size=64,
                  num_hidden_layers=4,num_attention_heads=12,max_position_embeddings=64,
                  hidden_dropout_prob=0,attention_probs_dropout_prob=0),add_pooling_layer=False)
    ns['encoder']=fake_encoder
    rubric=torch.nn.functional.normalize(torch.randn(4,1024),dim=1)
    ns['seed_everything'](44)
    model=ns['make_joint_model'](cfg,rubric).eval();restored=copy.deepcopy(model)
    # Identical gradients: grouping-only change must not change AdamW update at default LR.
    for p in model.parameters():
        if p.requires_grad:p.grad=torch.full_like(p,.001)
    for p in restored.parameters():
        if p.requires_grad:p.grad=torch.full_like(p,.001)
    oldopt=torch.optim.AdamW(ns['optimizer_groups'](model,cfg),weight_decay=cfg['weight_decay'])
    newopt=torch.optim.AdamW(ns['e48_optimizer_groups'](restored,cfg),weight_decay=cfg['weight_decay'])
    oldopt.step();newopt.step()
    for a,b in zip(model.parameters(),restored.parameters()):assert torch.equal(a,b)
    total_ids={id(p) for n,p in restored.named_parameters() if n.startswith('total_head.')}
    groups=ns['e48_optimizer_groups'](restored,{**cfg,'total_head_lr':3e-5})
    selected=[g for g in groups if g['name']=='total_head'][0]
    assert selected['lr']==3e-5 and {id(p) for p in selected['params']}==total_ids
    windows={'input_ids':torch.tensor([[0,5,6,7,8,2],[0,6,7,8,9,2]]),'attention_mask':torch.ones(2,6,dtype=torch.long)}
    kwargs={'windows':windows,'mapping':torch.tensor([0,1]),'n_essays':2,'bge':torch.randn(2,1024),
            'question_mask':torch.tensor([[0,1,0,0,0,0]]*2,dtype=torch.bool),
            'answer_mask':torch.tensor([[0,0,1,1,1,0]]*2,dtype=torch.bool)}
    restored.zero_grad(set_to_none=True);pred=restored(**kwargs)
    target=torch.tensor([[1.,0,1,0,.5],[0,1,0,1,.25]])
    raw=target*torch.tensor(ns['JOINT_SPAN'])+torch.tensor(ns['JOINT_MIN'])
    loss,_,_=ns['joint_loss'](pred,target,raw,cfg,[1.,1.]);loss.backward()
    assert pred.shape==(2,5) and restored.total_head[0].weight.grad.abs().sum()>0
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in restored.roberta.parameters())
    del oldopt,newopt,groups,model,restored;ns['release']()
    print('PASS real S3 architecture + random four-layer RoBERTa forward/backward; total LR isolated; AdamW default-update parity E47/E48')
    # Orchestration fixture: no pretrained model or simulated metrics advertised as research.
    rows=[{'row_id':f'fixture_{i}','student':f'student_{i//10}','school':'fixture','response_number':str(i%10+1),
           'question':'fixture question','reference':'fixture key','text':'fixture answer','raw_text':'fixture answer'} for i in range(20)]
    y=np.array([[1+i%4,1+i%2,1+(i//2)%2,1+(i//3)%2] for i in range(20)],np.float32)
    tiny=ns['Bundle'](rows,y,np.arange(20)//10,'fixture',{'excluded_zero_answers':[]})
    folds=[{'train':[i for i in range(16) if i%5!=f],'validation':[i for i in range(16) if i%5==f]} for f in range(5)]
    sp={'development':list(range(16)),'test':list(range(16,20)),'folds':folds,'split_sha256':'fixture'}
    base={**cfg,'epochs':2,'early_stopping_patience':1};calls=[]
    real_cached=ns['cached_fit']
    def fake_fit(folder,bundle,training,validation,bge,cfg,rubric,epochs,seed):
        calls.append((cfg['candidate'],tuple(training),None if validation is None else tuple(validation)))
        # Deterministic illustrative predictions, no genuine training in orchestration fixture.
        ids=validation if validation is not None else training
        truth=ns['raw_joint_targets'](bundle,ids)
        offset=.1 + abs(np.log10(cfg['s3_encoder_lr'])+5.4)*.01
        pp=truth+np.array([offset,-offset,offset,-offset,offset],np.float32)
        score=ns['selection_score'](truth,pp)
        history=[{'epoch':1,'loss':.1,'trait_loss':.1,'subtotal_loss':.1,'ema_updates':1,'learning_rates_end':{},
                  'validation_normalized_RMSE_5outputs':score}]
        return pp,{'best_epoch':1,'epochs_completed':1,'history':history}
    ns['cached_fit']=fake_fit
    reference=ns['run_joint_cv'](tiny,sp,None,base,rubric,'unused');reference['origin']='E47_verified_OOF'
    with tempfile.TemporaryDirectory(prefix='e48_technical_') as temp:
        result,study,audit=ns['e48_search'](tiny,sp,None,rubric,base,reference,legacy,Path(temp)/'first',total_trials=4)
        assert len(study.trials)==4 and len(result)==4 and not audit['fresh_control']
        saved=[t.params for t in study.trials]
        # Reopen completed search: same numbers/parameters; no new Optuna trial.
        again,study2,audit2=ns['e48_search'](tiny,sp,None,rubric,base,reference,legacy,Path(temp)/'first',total_trials=4)
        assert [t.params for t in study2.trials]==saved
        winner,seal,summary=ns['e48_seal'](result,sp,tiny,Path(temp)/'first',audit)
        winner2,seal2,_=ns['e48_seal'](again,sp,tiny,Path(temp)/'first',audit2);assert seal==seal2
        # Locked selection cannot silently change.
        changed=copy.deepcopy(result);changed[0]['objective']+=1
        raises(lambda:ns['e48_seal'](changed,sp,tiny,Path(temp)/'first',audit))
        # Interrupted RUNNING trial keeps its exact params; cached folds may resume normally.
        third=result[3];storage='sqlite:///'+str((Path(temp)/'interrupted/hpo.sqlite3').resolve())
        folder=Path(temp)/'interrupted';folder.mkdir()
        contract=json.loads((Path(temp)/'first/search_contract.json').read_text());ns['dump'](folder/'search_contract.json',contract)
        interrupted=ns['optuna'].create_study(study_name='E48',storage=storage,direction='minimize')
        for t in study.trials[:3]:interrupted.add_trial(t)
        running=interrupted.ask()
        seed=20261202+1009*running.number
        interrupted.sampler=ns['optuna'].samplers.TPESampler(seed=seed,n_startup_trials=3)
        running.suggest_float('s3_encoder_lr',**ns['SEARCH_SPACE']['s3_encoder_lr'])
        wanted=saved[3]
        resumed,recovered,_=ns['e48_search'](tiny,sp,None,rubric,base,reference,legacy,folder,total_trials=4)
        assert recovered.trials[3].params==wanted and recovered.trials[3].state.name=='COMPLETE'
        # Runtime mismatch forces a fresh five-fold control.
        mismatch={**base,'accelerator_name':'DIFFERENT_FIXTURE_GPU'}
        fresh,_,audit3=ns['e48_search'](tiny,sp,None,rubric,mismatch,reference,legacy,Path(temp)/'fresh',total_trials=2)
        assert audit3['fresh_control'] and fresh[0]['origin']=='E48_fresh_control'
        # Export OOF-only then final TEST; figures here remain synthetic fixture data.
        z,ta,tb=ns['e48_report'](tiny,sp,result,winner,seal,Path(temp)/'first',archive_path)
        assert set(ta['Prediksi'].stage)=={'OOF'} and len(tb['HPO Trials'])==4
        zipfile=ns['zipfile']
        with zipfile.ZipFile(z) as zz:
            manifest=json.loads(zz.read('manifest.json')) if 'manifest.json' in zz.namelist() else json.loads(zz.read(next(n for n in zz.namelist() if n.endswith('/manifest.json'))))
            assert len(manifest['workbooks'])==2
        test=ns['raw_joint_targets'](tiny,sp['test'])+.1
        z,ta,tb=ns['e48_report'](tiny,sp,result,winner,seal,Path(temp)/'first',archive_path,test)
        assert set(ta['Prediksi'].stage)=={'OOF','TEST'} and len(ta['Perbandingan Test E47'])==24
        assert len(ta['Total Siswa'])>0
    assert not any(val is not None and set(val)&set(sp['test']) for _,_,val in calls)
    ns['cached_fit']=real_cached
    class FixtureEngine:
        # Actual S3 model, random encoder, synthetic token/feature inputs.
        def __init__(self,model,bundle,bge,cfg,tok=None):
            self.model,self.bundle,self.bge,self.cfg=model,bundle,bge,cfg
            self.tok=None
        def forward(self,indices):
            n=len(indices)
            windows={'input_ids':torch.tensor([[0,5+i%10,6,7,8,2] for i in indices]),
                     'attention_mask':torch.ones(n,6,dtype=torch.long)}
            return self.model(windows=windows,mapping=torch.arange(n),n_essays=n,bge=self.bge[indices],
                    question_mask=torch.tensor([[0,1,0,0,0,0]]*n,dtype=torch.bool),
                    answer_mask=torch.tensor([[0,0,1,1,1,0]]*n,dtype=torch.bool))
        def predict(self,indices):
            self.model.eval()
            with torch.no_grad():return self.forward(indices).float().numpy()*ns['JOINT_SPAN']+ns['JOINT_MIN']
    ns['JointEngine']=FixtureEngine
    torch.manual_seed(44);bge=torch.randn(20,1024)
    recipe={**base,'epochs':2,'effective_batch':4,'micro_batch':2}
    with tempfile.TemporaryDirectory(prefix='e48_actual_cpu_') as temp:
        pp,info=real_cached(Path(temp)/'cv',tiny,list(range(8)),[8,9],bge,recipe,rubric,2,44)
        assert pp.shape==(2,5) and info['ema_updates']>0
        pp2,info2=real_cached(Path(temp)/'cv',tiny,list(range(8)),[8,9],bge,recipe,rubric,2,44)
        assert np.array_equal(pp,pp2) and info==info2
        rr={'cfg':recipe,'refit_epochs':1}
        test_split={'development':list(range(10)),'test':[10,11]}
        seal={'sha256':'technical_fixture_only'}
        pred=ns['final_joint_test'](tiny,test_split,bge,rr,rubric,temp,seal)
        assert pred.shape==(2,5) and np.isfinite(pred).all()
        pred2=ns['final_joint_test'](tiny,test_split,bge,rr,rubric,temp,seal)
        assert np.array_equal(pred,pred2)
        proof=Path(temp)/recipe['candidate']/'refit/test.npz';proof.write_bytes(b'tampered')
        raises(lambda:ns['final_joint_test'](tiny,test_split,bge,rr,rubric,temp,seal))
        cached=Path(temp)/'cv/validation.npz';cached.write_bytes(b'tampered')
        raises(lambda:real_cached(Path(temp)/'cv',tiny,list(range(8)),[8,9],bge,recipe,rubric,2,44))
    print('PASS actual CPU S3 optimizer/EMA training, completed-fit reuse, refit/reload/test and cache tamper rejection')
    print('PASS deterministic TPE full/resumed/interrupted study, runtime mismatch control, seal tamper rejection, 04/05 ZIP and TEST separation')
    print('TECHNICAL ONLY: no pretrained GPU research training and no claim of E48 improvement.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--e47-zip',required=True,type=Path)
    check(parser.parse_args().e47_zip)
