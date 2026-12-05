"""Inference-only E48 refit diagnosis. Source functions/classes supplied by notebook.

No training, no TEST inference, no claim that refit-development scores are OOF.
"""
import hashlib,json,math,time,warnings,zipfile
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import torch
from torch import nn

EXPECTED_SEAL='68426edb473ba6b5728798c4753b36586f293bfa5c05985c8db5c99dd2c1cba6'
EXPECTED_SPLIT='180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc'
DATA_SHA='9889f3e4046a87af89a2477648016fbf1ccb41051054cde45e55b152d4b341ad'
RUBRIC_SHA='5e36066dfa31d8b158bd54a14211046099ea752ef6f1156866f4c6a34ecf87e3'
CANDIDATE='E48_00_control'
DIAGNOSTIC_STAGE='DEVELOPMENT_REFIT_IN_SAMPLE_DIAGNOSTIC'
VARIANTS=['baseline','without_BGE_projection','without_RoBERTa_CLS','without_rubric_residual','without_prompt_residual','without_intertrait_residual']


def find_e48_run(root,explicit=''):
    root=Path(root)
    candidates=[Path(explicit)/'selection_locked.json'] if explicit else sorted((root/'runs').glob('*/selection_locked.json'))
    matches=[]
    for path in candidates:
        if not path.exists():continue
        seal=json.loads(path.read_text())
        if seal.get('sha256')==EXPECTED_SEAL:matches.append(path.parent)
    if len(matches)!=1:
        raise ValueError(f'Ditemukan {len(matches)} folder E48 yang cocok. Isi E48_RUN_DIR dengan folder run asli yang berisi selection_locked.json, split.json dan E48_00_control/refit/model_final_ema.pt. ZIP Excel saja tidak memuat bobot. Tidak ada training otomatis.')
    return matches[0]


def verify_run(run):
    run=Path(run);seal=json.loads((run/'selection_locked.json').read_text());split=json.loads((run/'split.json').read_text())
    if identity({k:v for k,v in seal.items() if k!='sha256'})!=EXPECTED_SEAL:raise ValueError('Seal tidak cocok.')
    if identity({k:v for k,v in split.items() if k!='split_sha256'})!=EXPECTED_SPLIT:raise ValueError('Split tidak cocok.')
    if seal['split']!=EXPECTED_SPLIT or split['split_sha256']!=EXPECTED_SPLIT:raise ValueError('Identitas split berbeda.')
    if seal['selected_candidate']!=CANDIDATE or seal['selected_trial']!=0 or seal['epochs']!=4:raise ValueError('Bukan refit kontrol E48 yang diaudit.')
    selected=[r for r in seal['candidates'] if r['cfg']['candidate']==CANDIDATE]
    if len(selected)!=1:raise ValueError('Konfigurasi kontrol ambigu.')
    cfg=selected[0]['cfg']
    if cfg['scenario']!='S3' or cfg.get('lora') or cfg['dataset_sha256']!=DATA_SHA:raise ValueError('Resep bukan kontrol yang didukung.')
    refit=run/CANDIDATE/'refit';weights=refit/'model_final_ema.pt';complete=json.loads((refit/'complete.json').read_text())
    # Use the exact fit_contract definition from the pinned E48 source.
    expected=identity(fit_contract(cfg,split['development'],None,4,cfg['seed']))
    model_sha=digest(weights)
    if complete['contract']!=expected or complete['artifact_sha256']!=model_sha:raise ValueError('Bobot/proof refit berubah.')
    info=complete['info']
    if info['training_indices']!=split['development'] or info['inference_weights']!='ema' or info['best_epoch']!=4:raise ValueError('Metadata refit tidak cocok.')
    if set(split['development'])&set(split['test']) or len(split['development'])!=2148:raise ValueError('Partisi salah.')
    # Authenticate correspondence to already completed TEST without running TEST again.
    testproof=refit/'test_complete.json'
    test_archive_verified=False
    if testproof.exists():
        proof=json.loads(testproof.read_text());testcache=refit/'test.npz'
        expected_test=identity({'seal':EXPECTED_SEAL,'model':model_sha,'test':split['test']})
        if proof['contract']!=expected_test or proof['sha256']!=digest(testcache):raise ValueError('Proof TEST historis berbeda.')
        test_archive_verified=True
    return cfg,split,weights,{'selection_sha256':EXPECTED_SEAL,'model_sha256':model_sha,'refit_complete_sha256':digest(refit/'complete.json'),'historical_test_hash_verified_without_inference':test_archive_verified}


def verify_bundle(bundle,split):
    if bundle.source_sha256!=DATA_SHA or len(bundle.rows)!=2688:raise ValueError('Data berubah.')
    if split['row_ids']!=[r['row_id'] for r in bundle.rows] or split['groups']!=bundle.groups.tolist():raise ValueError('Urutan/kelompok data berubah.')


def stored_oof(run,cfg,split):
    parts=[];indices=[]
    for f,partition in enumerate(split['folds'],1):
        folder=Path(run)/CANDIDATE/f'fold_{f}';p=folder/'validation.npz';meta=json.loads((folder/'complete.json').read_text())
        expected=identity(fit_contract(cfg,partition['train'],partition['validation'],cfg['epochs'],cfg['seed']+f))
        if meta['contract']!=expected or meta['artifact_sha256']!=digest(p):raise ValueError('Cache OOF rusak/berbeda.')
        with np.load(p,allow_pickle=False) as z:values=z['prediction']
        if values.shape!=(len(partition['validation']),5) or not np.isfinite(values).all():raise ValueError('Shape OOF tidak sah.')
        parts.append(values[:,:4]);indices.extend(partition['validation'])
    if sorted(indices)!=sorted(split['development']) or len(set(indices))!=2148:raise ValueError('OOF tidak lengkap.')
    return np.asarray(indices),np.concatenate(parts)


def load_frozen_bge(bundle,cfg,root):
    contract={'model':cfg['bge'],'texts':bundle.texts,'contexts':contexts_from_bundle(bundle),
              'maximum':cfg['bge_max_length'],'overlap':cfg['bge_overlap'],
              'context_max_tokens':cfg['context_max_tokens'],'question_max_tokens':cfg['question_max_tokens'],
              'policy':'three_inputs_mean_CLS_then_L2_v2','input_format':cfg['input_format']}
    key=hashlib.sha256(json.dumps(contract,sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:20]
    # Original path plus the normal relocated E48 shared-cache path. Never guess a different feature file.
    candidates=[Path(cfg['output'])/'cache'/f'bge_three_inputs_{key}.npz',Path(root)/'shared_cache/cache'/f'bge_three_inputs_{key}.npz']
    path=next((p for p in candidates if p.exists() and p.with_suffix('.json').exists()),None)
    if path is None:raise FileNotFoundError('Cache BGE asli tidak ditemukan. Pertahankan folder E48/shared_cache/cache dari run lama. Audit tidak menghitung encoder BGE/training ulang secara otomatis.')
    proof=json.loads(path.with_suffix('.json').read_text())
    if proof['file_sha256']!=digest(path):raise ValueError('Checksum cache BGE salah.')
    with np.load(path,allow_pickle=False) as z:values=z['features']
    if values.shape!=(2688,1024) or not np.isfinite(values).all() or not np.allclose(np.linalg.norm(values,axis=1),1,atol=1e-4):raise ValueError('Fitur BGE bukan cache E48 yang sah.')
    return torch.from_numpy(values),digest(path)


class PathCapture:
    """Capture only compact vectors; never keep token activations or autograd graphs."""
    def __init__(self,model):
        self.model=model;self.handles=[];self.reset()
        def save_linear(name):
            def hook(module,args,out):
                self.data['fusion_'+name]=args[0].detach().cpu().numpy().copy()
                self.data['linear_'+name]=out.detach().cpu().numpy().copy()
            return hook
        def save_rubric(name):
            return lambda m,a,o:self.data.__setitem__('rubric_'+name,o.detach().cpu().numpy().copy())
        for i,(name,*_) in enumerate(TRAITS):
            self.handles.append(model.head.heads[name][0].register_forward_hook(save_linear(name)))
            self.handles.append(model.head.rubric_residuals[i].register_forward_hook(save_rubric(name)))
        self.handles.append(model.head.prompt_residual.register_forward_hook(lambda m,a,o:self.prompts.append(o.detach().cpu().numpy().copy())))
    def reset(self):self.data={};self.prompts=[]
    def collect(self,prediction):
        if len(self.prompts)!=3:raise ValueError('Aliran prompt residual berbeda dari E48.')
        j=0
        for name,*_ in TRAITS:
            if name=='organisasi':self.data['prompt_'+name]=np.zeros_like(self.data['linear_'+name])
            else:self.data['prompt_'+name]=self.prompts[j];j+=1
        self.data['prediction']=prediction.detach().cpu().numpy().copy()
        if any(not np.isfinite(v).all() for v in self.data.values()):raise ValueError('Aktivasi nonfinite.')
        return self.data
    def close(self):
        for h in self.handles:h.remove()


@torch.no_grad()
def collect_development(model,engine,indices,output,contract,chunk_size=64):
    model.eval();capture=PathCapture(model);parts=[];output=Path(output);output.mkdir(parents=True,exist_ok=True)
    try:
        for start in range(0,len(indices),chunk_size):
            ids=list(map(int,indices[start:start+chunk_size]));path=output/f'part_{start:05d}.npz';proofpath=path.with_suffix('.json')
            chunk_contract=identity({'contract':contract,'ids':ids})
            if path.exists() and proofpath.exists():
                proof=json.loads(proofpath.read_text())
                if proof['contract']!=chunk_contract or proof['sha256']!=digest(path):raise ValueError('Cache aktivasi berubah.')
                with np.load(path,allow_pickle=False) as z:chunk={k:z[k] for k in z.files}
                if len(chunk['prediction'])!=len(ids):raise ValueError('Cache aktivasi tidak lengkap.')
                print('Reuse diagnostic',start+len(ids),'/',len(indices))
            else:
                rows=[]
                for i in ids:
                    capture.reset();pred=engine.forward([i]);rows.append(capture.collect(pred))
                chunk={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
                np.savez_compressed(path,**chunk)
                dump(proofpath,{'contract':chunk_contract,'sha256':digest(path)})
                print('Capture diagnostic',start+len(ids),'/',len(indices),flush=True)
            parts.append(chunk)
    finally:capture.close()
    return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}


@torch.no_grad()
def replay_head(model,features,variant,batch_size=128):
    if variant not in VARIANTS:raise ValueError('Varian diagnosis tidak dikenal.')
    model.eval();device=next(model.parameters()).device;all_scores=[]
    for start in range(0,len(features['prediction']),batch_size):
        states=[]
        for name,*_ in TRAITS:
            get=lambda key:torch.as_tensor(features[key+'_'+name][start:start+batch_size],device=device)
            fusion=get('fusion');linear=model.head.heads[name][0]
            base=get('linear');prompt=get('prompt');rubric=get('rubric')
            if variant=='without_BGE_projection':base=base-torch.nn.functional.linear(fusion[:,768:],linear.weight[:,768:],None)
            elif variant=='without_RoBERTa_CLS':base=base-torch.nn.functional.linear(fusion[:,:768],linear.weight[:,:768],None)
            elif variant=='without_rubric_residual':rubric=torch.zeros_like(rubric)
            elif variant=='without_prompt_residual':prompt=torch.zeros_like(prompt)
            states.append(model.head.heads[name][2](model.head.heads[name][1](base+prompt+rubric)))
        handle=None
        try:
            if variant=='without_intertrait_residual':handle=model.head.trait_residual.register_forward_hook(lambda m,a,o:torch.zeros_like(o))
            values=model.head.finish(states)
        finally:
            if handle is not None:handle.remove()
        all_scores.append(values.cpu().numpy())
    return np.concatenate(all_scores)*JOINT_SPAN[:4]+JOINT_MIN[:4]


def verify_reconstruction(features,predicted):
    actual=features['prediction'][:,:4]*JOINT_SPAN[:4]+JOINT_MIN[:4]
    maximum=float(np.max(np.abs(actual-predicted)))
    equal=all(np.array_equal(category_values(actual[:,j],1,int(JOINT_MIN[j]+JOINT_SPAN[j])),category_values(predicted[:,j],1,int(JOINT_MIN[j]+JOINT_SPAN[j]))) for j in range(4))
    if maximum>1e-4 or not equal:raise ValueError(f'Rekonstruksi head tidak mereproduksi baseline: max_error={maximum}, same_categories={equal}. Jangan interpretasikan intervensi.')
    return maximum


def primary_metrics(actual,predicted,variant,stage):
    rows=[]
    for j,(name,*_) in enumerate(TRAITS):
        r=one_metric(actual[:,j],predicted[:,j],1,int(1+JOINT_SPAN[j]))
        rows.append({'stage':stage,'variant':variant,'trait':name,**{k:r[k] for k in ['n','RMSE','Pearson','QWK','AC2']},'NRMSE_active_span':r['RMSE']/float(JOINT_SPAN[j])})
    return rows


def feature_statistics(features):
    rows=[]
    for name,*_ in TRAITS:
        for block in ['linear','prompt','rubric']:
            norms=np.linalg.norm(features[block+'_'+name],axis=1)
            rows.append({'trait':name,'path':block,'mean_l2':float(norms.mean()),'median_l2':float(np.median(norms)),'max_l2':float(norms.max()),'near_zero_count':int((norms<=1e-8).sum()),'n':len(norms)})
        for block,values in [('RoBERTa_CLS_normalized',features['fusion_'+name][:,:768]),('BGE_projection_normalized',features['fusion_'+name][:,768:])]:
            norms=np.linalg.norm(values,axis=1)
            rows.append({'trait':name,'path':block,'mean_l2':float(norms.mean()),'median_l2':float(np.median(norms)),'max_l2':float(norms.max()),'near_zero_count':int((norms<=1e-8).sum()),'n':len(norms)})
    return pd.DataFrame(rows)


def diagnostic_report(bundle,split,features,model,oof_ids,oof_prediction,proof,output):
    ids=split['development'];actual=bundle.y[ids];baseline=replay_head(model,features,'baseline');maxdiff=verify_reconstruction(features,baseline)
    metric_rows=[];shift_rows=[];records=[]
    for variant in VARIANTS:
        pred=baseline if variant=='baseline' else replay_head(model,features,variant)
        metric_rows.extend(primary_metrics(actual,pred,variant,DIAGNOSTIC_STAGE))
        for j,(name,*_) in enumerate(TRAITS):
            cats=category_values(pred[:,j],1,int(1+JOINT_SPAN[j]));basecats=category_values(baseline[:,j],1,int(1+JOINT_SPAN[j]))
            shift_rows.append({'stage':DIAGNOSTIC_STAGE,'variant':variant,'trait':name,'mean_abs_score_shift':float(np.mean(abs(pred[:,j]-baseline[:,j]))),'mean_abs_shift_relative_span':float(np.mean(abs(pred[:,j]-baseline[:,j]))/JOINT_SPAN[j]),'max_abs_score_shift':float(np.max(abs(pred[:,j]-baseline[:,j]))),'category_changes':int((cats!=basecats).sum()),'n':len(ids)})
            for i,index in enumerate(ids):records.append({'stage':DIAGNOSTIC_STAGE,'variant':variant,'row_id':bundle.rows[index]['row_id'],'trait':name,'teacher':float(actual[i,j]),'prediction':float(pred[i,j]),'category':int(cats[i])})
    oof=primary_metrics(bundle.y[oof_ids],oof_prediction,'historical_original_OOF','ARCHIVED_OOF_NO_FEATURE_REPLAY')
    parameters=[]
    for name,value in model.named_parameters():
        if name.startswith(('head.rubric_residuals.','head.rubric_queries.','head.rubric_key.','head.question_query.','head.answer_key.','head.prompt_residual.','head.trait_residual.','projection.','scalar_mix.')):
            parameters.append({'parameter':name,'n_elements':value.numel(),'l2':float(value.float().norm().cpu()),'all_zero':bool((value==0).all().cpu())})
    limits=pd.DataFrame([
        {'item':'Evaluation scope','value':DIAGNOSTIC_STAGE+'; model trained on these development examples. Not OOF/test/generalization.'},
        {'item':'Fold weights','value':'Original E48 saves fold validation.npz, not fold model states. Archived OOF metrics are kept separate.'},
        {'item':'Interventions','value':'Zero components at inference on fixed weights; distribution shift possible. No causal proof and not retrained ablations.'},
        {'item':'CLAIM LIMIT','value':'Norm/attention/score shifts do not prove linguistic understanding or identify a unique cause.'},
        {'item':'RoBERTa intervention','value':'Zero CLS feature contribution only; answer-token prompt/rubric routes remain. Not removal of entire encoder.'},
        {'item':'BGE intervention','value':'Zero projected BGE scoring contribution only; BGE-derived rubric embeddings remain. Not removal of entire BGE system.'},
        {'item':'Auxiliary subtotal','value':'Intervention report evaluates four traits only. Subtotal is not recomputed or interpreted under interventions.'},
        {'item':'Organisasi prompt path','value':'This path is disabled by original E48 design. Its zero norm is expected, not proof of a broken branch.'},
        {'item':'Norm interpretation','value':'Different dimensions/scales affect L2 norms. Larger norm is not a ranking of causal importance.'},
        {'item':'TEST','value':'No TEST forward or intervention. Optional historical TEST cache is hash-checked only.'},
    ])
    output=Path(output);output.mkdir(parents=True,exist_ok=True);book=output/'Audit_E48_Representasi.xlsx'
    tables={'Metrik OOF Arsip':pd.DataFrame(oof),'Metrik Refit Diagnostik':pd.DataFrame(metric_rows),'Sensitivitas Jalur':pd.DataFrame(shift_rows),'Norma Aktivasi':feature_statistics(features),'Parameter Jalur':pd.DataFrame(parameters),'ScalarMix':pd.DataFrame([{'trait':name,**r} for name,*_ in TRAITS for r in model.scalar_mix[name].report(model.roberta.config.num_hidden_layers)]),'Prediksi Diagnostik':pd.DataFrame(records),'Batas Interpretasi':limits}
    with pd.ExcelWriter(book,engine='openpyxl') as writer:
        for name,tab in tables.items():
            tab.to_excel(writer,sheet_name=name,index=False);ws=writer.sheets[name];ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
            for row in ws.iter_rows():
                for cell in row:
                    if isinstance(cell.value,str):cell.data_type='s'
    read=pd.read_excel(book,sheet_name='Metrik Refit Diagnostik');assert len(read)==24 and len(tables['Metrik OOF Arsip'])==4
    summary={**proof,'stage':DIAGNOSTIC_STAGE,'training_performed':False,'test_inference_performed':False,'baseline_tail_reconstruction_max_raw_error':maxdiff,'baseline_refit_in_sample':tables['Metrik Refit Diagnostik'].query('variant=="baseline"').to_dict('records'),'historical_oof_metrics':oof,'sheet_rows':{k:len(v) for k,v in tables.items()},'workbook_sha256':digest(book),'limitations':limits.to_dict('records')}
    dump(output/'summary.json',summary)
    archive=output/'Audit_E48_Representasi_Checkpoint.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:z.write(book,book.name);z.write(output/'summary.json','summary.json')
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    return tables,archive
