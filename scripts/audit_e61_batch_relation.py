"""E61 read-only follow-up: natural-prior TRAIN batch gradients and signed relation ablation.
Same completed Colab runtime; no training, optimizer.step, TEST or model selection.
Exports the tokenizer/config once to enable further local audits without another Colab roundtrip.
"""
import hashlib,itertools,json,math,zipfile
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import torch

MODEL_SHA='239af54985da038a53f240c9e373515b2ddf9f8496a20b42711aad4abdeeb730'
CODE_SHA='2997d083c982d261724911acb5eebc311ef71a2fd6095f1f0327d93c17deffbc'
NAMES=['isi','organisasi','kebahasaan','mekanik','subtotal']

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def category(values,low,high):
    cats=np.arange(low,high+1)
    return cats[np.abs(np.clip(values,low,high)[:,None]-cats).argmin(1)]

def bypass_relation(model,states,traits):
    """Use identical detached hidden states. Skip only the cross-trait residual."""
    scores=[]
    with torch.no_grad():
        for j,(name,*_) in enumerate(traits):
            logits=model.head.heads[name][3](states[j]).float()
            positions=torch.linspace(0,1,logits.shape[1],device=logits.device)
            scores.append((logits.softmax(-1)*positions).sum(-1))
    return torch.stack(scores,dim=1)

def summarize_gram(gradients,norms,pairs):
    gram=np.zeros((len(gradients),len(gradients)),dtype=np.float64)
    for i,n in enumerate(norms):gram[i,i]=n*n
    cosines={}
    for i,j in pairs:
        dot=float(torch.dot(gradients[i],gradients[j]));gram[i,j]=gram[j,i]=dot
        cosines[(i,j)]=dot/(norms[i]*norms[j]) if norms[i]*norms[j]>0 else None
    total=float(gram.sum())
    alignment=[]
    for j,name in enumerate(NAMES):
        dot=float(gram[j].sum());denom=norms[j]*math.sqrt(max(total,0))
        alignment.append({'loss':name,'norm':norms[j],'dot_with_joint':dot,'cosine_with_joint':dot/denom if denom>0 else None,'SGD_first_order_uphill':dot<0})
    return cosines,alignment

def measure_batches(model,engine,bundle,indices,ns,cfg,batch_size=8):
    if len(indices)%batch_size:raise ValueError('Only complete effective batches are audited.')
    for p in model.parameters():p.requires_grad_(False)
    layers=[int(n.split('roberta.encoder.layer.')[1].split('.')[0]) for n,_ in model.named_parameters() if 'roberta.encoder.layer.' in n]
    if not layers:raise ValueError('Expected RoBERTa encoder layers.')
    prefix=f'roberta.encoder.layer.{max(layers)}.'
    chosen=[(n,p) for n,p in model.named_parameters() if (n.startswith(prefix) and n.endswith('output.dense.weight')) or n in ['roberta_norm.weight','projection.0.weight','head.rubric_key.weight','head.prompt_residual.weight','head.trait_residual.weight']]
    for _,p in chosen:p.requires_grad_(True)
    params=[p for _,p in chosen];pairs=list(itertools.combinations(range(5),2));pair_rows=[];alignment_rows=[];normal=[];bypass=[];gold=[];batch_support=[]
    raw_all=ns['raw_joint_targets'](bundle,indices)
    ow=ns['organization_loss_weights'](bundle.y[cfg['development_indices'],1],cfg['organization_loss_ratio']);ow=[r['bobot_loss'] for r in ow]
    lam=float(cfg['total_loss_weight']);base=1/(4*(1+lam));subtotal=lam/(1+lam)
    original=model.head.finish;capture={};model.eval()
    def record(states,return_distribution=False):
        capture['states']=states
        return original(states,return_distribution=return_distribution)
    model.head.finish=record
    try:
        for start in range(0,len(indices),batch_size):
            ids=indices[start:start+batch_size];raw=raw_all[start:start+batch_size];loss_terms=[];predictions=[];alternatives=[]
            for k,index in enumerate(ids):
                pred=engine.forward([index]).float()
                target=torch.as_tensor((raw[k:k+1]-ns['JOINT_MIN'])/ns['JOINT_SPAN'],device=pred.device,dtype=pred.dtype)
                weights=pred.new_tensor([base,base*(ow[0] if raw[k,1]==1 else ow[1]),base,base,subtotal])
                loss_terms.append(((pred-target).square()*weights).flatten())
                predictions.append(pred.detach().cpu().numpy())
                alternatives.append(bypass_relation(model,capture['states'],ns['TRAITS']).cpu().numpy());capture.clear()
            terms=torch.stack(loss_terms).mean(0);gradients=[]
            for j in range(5):
                grad=torch.autograd.grad(terms[j],params,retain_graph=j<4,allow_unused=True)
                gradients.append(torch.cat([(torch.zeros_like(p) if g is None else g).detach().float().flatten().cpu() for p,g in zip(params,grad)]))
            norms=[float(g.norm()) for g in gradients]
            if not all(math.isfinite(n) for n in norms):raise ValueError('Nonfinite batch gradient.')
            cosines,alignment=summarize_gram(gradients,norms,pairs);number=start//batch_size+1
            for i,j in pairs:pair_rows.append({'batch':number,'loss_a':NAMES[i],'loss_b':NAMES[j],'cosine':cosines[i,j],'norm_a':norms[i],'norm_b':norms[j]})
            alignment_rows.extend({'batch':number,**r} for r in alignment)
            batch_support.append({'batch':number,'N':len(ids),'Org_score1':int(sum(raw[:,1]==1)),'Lang_score1':int(sum(raw[:,2]==1)),'discordant_Org_Lang':int(sum(raw[:,1]!=raw[:,2]))})
            normal.extend(np.concatenate(predictions));bypass.extend(np.concatenate(alternatives));gold.extend(raw)
            del pred,terms,loss_terms,gradients;capture.clear()
            print(f'TRAIN batch audit {number}/{len(indices)//batch_size} | effective batch {batch_size} | no optimizer.step',flush=True)
    finally:model.head.finish=original
    normal=np.array(normal)*ns['JOINT_SPAN']+ns['JOINT_MIN'];bypass=np.array(bypass)*ns['JOINT_SPAN'][:4]+ns['JOINT_MIN'][:4];gold=np.array(gold)
    relation=[]
    for j,name in enumerate(NAMES[:4]):
        for label in [None,1,2]:
            mask=np.ones(len(gold),bool) if label is None else gold[:,j]==label
            if not mask.any():continue
            a=normal[mask,j];b=bypass[mask,j];y=gold[mask,j];span=ns['JOINT_SPAN'][j];low=int(ns['JOINT_MIN'][j]);high=int(low+span)
            correct_a=category(a,low,high)==y;correct_b=category(b,low,high)==y
            relation.append({'trait':name,'gold_stratum':'all' if label is None else label,'N':int(mask.sum()),'RMSE_raw_normal':float(np.sqrt(np.mean((a-y)**2))),'RMSE_raw_bypass':float(np.sqrt(np.mean((b-y)**2))),'NRMSE_full_normal':float(np.sqrt(np.mean((a-y)**2)))/(4 if j==0 else 2),'NRMSE_full_bypass':float(np.sqrt(np.mean((b-y)**2)))/(4 if j==0 else 2),'mean_signed_raw_prediction_change_bypass_minus_normal':float(np.mean(b-a)),'mean_abs_raw_prediction_change':float(np.mean(abs(b-a))),'mean_squared_error_change_bypass_minus_normal':float(np.mean((b-y)**2-(a-y)**2)),'bypass_error_lower':int(sum(abs(b-y)<abs(a-y))),'bypass_error_higher':int(sum(abs(b-y)>abs(a-y))),'bypass_error_equal':int(sum(abs(b-y)==abs(a-y))),'normal_correct':int(correct_a.sum()),'bypass_correct':int(correct_b.sum()),'normal_errors_fixed':int(sum(~correct_a&correct_b)),'new_errors_from_bypass':int(sum(correct_a&~correct_b))})
    pair_summary=[]
    for i,j in pairs:
        group=[r for r in pair_rows if r['loss_a']==NAMES[i] and r['loss_b']==NAMES[j]];values=[r['cosine'] for r in group if r['cosine'] is not None]
        pair_summary.append({'loss_a':NAMES[i],'loss_b':NAMES[j],'batches':len(group),'defined':len(values),'mean_cosine':float(np.mean(values)) if values else None,'negative_fraction':float(np.mean(np.array(values)<0)) if values else None})
    alignment_summary=[]
    for name in NAMES:
        group=[r for r in alignment_rows if r['loss']==name]
        alignment_summary.append({'loss':name,'batches':len(group),'joint_SGD_first_order_uphill_batches':sum(r['SGD_first_order_uphill'] for r in group)})
    return {'N':len(indices),'effective_batch':batch_size,'parameter_subset':[{'name':n,'shape':list(p.shape)} for n,p in chosen],'batch_support':batch_support,'pairwise_batches':pair_rows,'pairwise_summary':pair_summary,'joint_alignment_batches':alignment_rows,'joint_alignment_summary':alignment_summary,'relation_signed_ablation':relation,'sample_joint_label_support':{f'Org{int(a)}_Lang{int(b)}':int(sum((gold[:,1]==a)&(gold[:,2]==b))) for a,b in itertools.product([1,2],repeat=2)},'scope':'Natural-prior development subset, deterministic shuffled batches, fixed final EMA/eval mode, selected shared parameters. No optimizer or training-mode dropout. SGD first-order geometry is not AdamW history. Relation bypass uses identical hidden states and unmodified weights; TRAIN in-sample effect is not generalization or a trained ablation comparison.'}

def run_existing_runtime(ns):
    from transformers import AutoConfig,AutoModel
    required=['FusionJoint','JointEngine','raw_joint_targets','JOINT_MIN','JOINT_SPAN','TRAITS','organization_loss_weights','device_name','bundle']
    if any(n not in ns for n in required):raise RuntimeError('Use a NEW cell in the SAME completed E61 runtime; no Run all needed.')
    if ns.get('NOTEBOOK_CODE_SHA256')!=CODE_SHA:raise ValueError('Different E61 source identity.')
    root=Path('/content/AES/E61');paths=[p for p in root.rglob('model_final_ema.pt') if (p.parent/'split.json').exists() and (p.parent/'konfigurasi.json').exists()]
    if not paths:raise FileNotFoundError('Completed E61 report folder missing; do not retrain to run this cell.')
    folder=max(paths,key=lambda p:p.stat().st_mtime).parent
    if sha(folder/'model_final_ema.pt')!=MODEL_SHA:raise ValueError('Different checkpoint.')
    manifest=json.loads((folder/'manifest.json').read_text())
    for name in ['split.json','konfigurasi.json','frozen_bge_for_audit.npz']:
        row=next(r for r in manifest['files'] if r['file']==name)
        if sha(folder/name)!=row['sha256']:raise ValueError('Artifact hash mismatch: '+name)
    cfg=json.loads((folder/'konfigurasi.json').read_text());split=json.loads((folder/'split.json').read_text());bundle=ns['bundle']
    if cfg['dataset_sha256']!=bundle.source_sha256 or split['row_ids']!=[r['row_id'] for r in bundle.rows]:raise ValueError('Dataset differs from checkpoint.')
    cfg['development_indices']=split['development']
    if cfg['effective_batch']!=8:raise ValueError('Expected E61 effective batch8.')
    rng=np.random.default_rng(20261207);development=np.array(split['development']);rng.shuffle(development);indices=development[:128].tolist()
    if len(indices)!=128 or set(indices)&set(split['test']):raise ValueError('Expected 128 TRAIN-only answers.')
    state=torch.load(folder/'model_final_ema.pt',map_location='cpu',weights_only=True)
    if not all(torch.isfinite(v).all() for v in state.values()):raise ValueError('Nonfinite state.')
    with np.load(folder/'frozen_bge_for_audit.npz',allow_pickle=False) as a:
        if list(a['row_ids'])!=split['row_ids']:raise ValueError('BGE row order differs.')
        bge=torch.from_numpy(a['features'].copy())
    spec=cfg['roberta'];modelcfg=AutoConfig.from_pretrained(spec['checkpoint'],revision=spec['revision']);encoder=AutoModel.from_config(modelcfg,add_pooling_layer=False)
    model=ns['FusionJoint'](encoder,cfg,state['rubric_vectors']);model.load_state_dict(state,strict=True);del state
    model.to(ns['device_name'](cfg));engine=ns['JointEngine'](model,bundle,bge,cfg)
    result=measure_batches(model,engine,bundle,indices,ns,cfg)
    result.update(model_sha256=MODEL_SHA,code_sha256=CODE_SHA,training_performed=False,test_used=False)
    dest=root/'Audit_E61_Batch_Relasi';dest.mkdir(exist_ok=True)
    (dest/'diagnostic_batch.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    # Export exact original tokenization assets, not a replacement tokenizer/model.
    assets=dest/'roberta_tokenizer';engine.tok.save_pretrained(assets)
    reference=getattr(engine.tok,'_aes_reference_fast',None)
    if reference is not None:reference.save_pretrained(dest/'roberta_reference_fast')
    model.roberta.config.to_json_file(dest/'roberta_config.json')
    files=[p for p in dest.rglob('*') if p.is_file() and p.name!='manifest.json']
    payload_manifest={'files':[{'file':p.relative_to(dest).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(files)],'no_weights':True,'no_student_text_or_ids':True,'model_sha256':MODEL_SHA}
    (dest/'manifest.json').write_text(json.dumps(payload_manifest,indent=2))
    archive=root/'Audit_E61_Batch_Relasi.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(dest.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(dest).as_posix())
    if archive.stat().st_size>30_000_000:raise RuntimeError('Unexpected diagnostic ZIP >30MB; no fragmented download triggered.')
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:raise ValueError('CRC mismatch.')
        for row in payload_manifest['files']:
            if hashlib.sha256(z.read(row['file'])).hexdigest()!=row['sha256']:raise ValueError('Payload checksum mismatch.')
    print('One independent report ZIP:',archive,archive.stat().st_size,'bytes; no retraining or TEST')
    from google.colab import files
    files.download(str(archive))
    return result
