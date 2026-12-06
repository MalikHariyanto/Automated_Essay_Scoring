"""Read-only E61 TRAIN diagnostic for the SAME completed Colab runtime.
No fit, optimizer, label edits, TEST inference, threshold search, or pretrained-weight download.
The original tokenizer/config can be reused from the Colab cache. Output is one small ZIP.
"""
import hashlib,itertools,json,math,zipfile
from pathlib import Path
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

def measure_gradient_terms(model,engine,bundle,indices,ns,cfg):
    """Pointwise evaluation-mode gradient geometry at fixed EMA weights, not training history."""
    for p in model.parameters():p.requires_grad_(False)
    suffixes=['attention.output.dense.weight','output.dense.weight']
    encoder_layers=[int(n.split('roberta.encoder.layer.')[1].split('.')[0]) for n,_ in model.named_parameters() if 'roberta.encoder.layer.' in n]
    if not encoder_layers:raise ValueError('Expected the real RoBERTa encoder layers.')
    last=max(encoder_layers);prefix=f'roberta.encoder.layer.{last}.'
    chosen=[(n,p) for n,p in model.named_parameters() if (n.startswith(prefix) and any(n.endswith(s) for s in suffixes)) or n in ['roberta_norm.weight','projection.0.weight','head.rubric_key.weight','head.prompt_residual.weight','head.trait_residual.weight']]
    if not chosen:raise ValueError('No auditable shared parameter subset.')
    for _,p in chosen:p.requires_grad_(True)
    params=[p for _,p in chosen];pairs=list(itertools.combinations(range(5),2));rows=[];effects=[]
    raw=ns['raw_joint_targets'](bundle,indices)
    org_rows=ns['organization_loss_weights'](bundle.y[cfg['development_indices'],1],cfg['organization_loss_ratio'])
    org_weights=[r['bobot_loss'] for r in org_rows]
    model.eval();original=model.head.finish;captured={}
    def capture(states,return_distribution=False):
        captured['states']=states
        return original(states,return_distribution=return_distribution)
    model.head.finish=capture
    try:
        for position,index in enumerate(indices):
            pred=engine.forward([index]).float()
            target=torch.as_tensor((raw[position:position+1]-ns['JOINT_MIN'])/ns['JOINT_SPAN'],device=pred.device,dtype=pred.dtype)
            if pred.shape!=(1,5) or not torch.isfinite(pred).all():raise ValueError('Invalid fixed-checkpoint forward.')
            losses=(pred-target).square().flatten()
            coefficients=[1/6,(org_weights[0] if raw[position,1]==1 else org_weights[1])/6,1/6,1/6,1/3]
            gradients=[]
            for j in range(5):
                grad=torch.autograd.grad(losses[j]*coefficients[j],params,retain_graph=j<4,allow_unused=True)
                gradients.append(torch.cat([(torch.zeros_like(p) if g is None else g).detach().float().flatten().cpu() for p,g in zip(params,grad)]))
            norms=[float(g.norm()) for g in gradients]
            if not all(math.isfinite(v) for v in norms):raise ValueError('Nonfinite diagnostic gradient.')
            for a,b in pairs:
                denom=norms[a]*norms[b]
                rows.append({'stratum':f'Org{int(raw[position,1])}_Lang{int(raw[position,2])}', 'loss_a':NAMES[a],'loss_b':NAMES[b],'norm_a':norms[a],'norm_b':norms[b],'cosine':float(torch.dot(gradients[a],gradients[b]))/denom if denom>0 else None})
            # Counterfactual relation bypass from the SAME fixed hidden states; no weight modification.
            with torch.no_grad():
                states=captured['states'];scores=[]
                for j,(name,*_) in enumerate(ns['TRAITS']):
                    logits=model.head.heads[name][3](states[j]).float()
                    positions=torch.linspace(0,1,logits.shape[1],device=logits.device)
                    scores.append((logits.softmax(-1)*positions).sum(-1))
                without=torch.stack(scores,dim=1)
                delta=(without-pred[:,:4]).abs().flatten().cpu().numpy()*ns['JOINT_SPAN'][:4]
                effects.append({name:float(delta[j]) for j,name in enumerate(NAMES[:4])})
            del pred,losses,gradients;captured.clear()
            print(f'TRAIN diagnostic {position+1}/{len(indices)} | no optimizer.step',flush=True)
    finally:model.head.finish=original
    aggregate=[]
    for a,b in pairs:
        values=[r for r in rows if r['loss_a']==NAMES[a] and r['loss_b']==NAMES[b]];cos=[r['cosine'] for r in values if r['cosine'] is not None]
        aggregate.append({'loss_a':NAMES[a],'loss_b':NAMES[b],'N':len(values),'defined_cosines':len(cos),'mean_cosine':float(np.mean(cos)) if cos else None,'negative_fraction':float(np.mean(np.array(cos)<0)) if cos else None,'mean_norm_a':float(np.mean([r['norm_a'] for r in values])),'mean_norm_b':float(np.mean([r['norm_b'] for r in values]))})
    return {'parameter_subset':[{'name':n,'shape':list(p.shape)} for n,p in chosen],'pairwise':aggregate,'stratified_pointwise_no_student_ids':rows,'relation_bypass_mean_abs_raw_change':{n:float(np.mean([r[n] for r in effects])) for n in NAMES[:4]},'sample_N':len(indices),'scope':'fixed final EMA, evaluation mode, selected shared parameter subset, TRAIN only; not training-time conflict or causal proof','limitations':'Small stratified diagnostic. Negative cosine does not establish harmful interference; bypass change is sensitivity, not improved accuracy. No method selected automatically.'}

def run_existing_runtime(ns):
    from transformers import AutoConfig,AutoModel
    required=['FusionJoint','JointEngine','raw_joint_targets','JOINT_MIN','JOINT_SPAN','TRAITS','organization_loss_weights','device_name','bundle']
    missing=[n for n in required if n not in ns]
    if missing:raise RuntimeError('Use a NEW cell in the SAME completed E61 runtime. Missing definitions: '+', '.join(missing))
    if ns.get('NOTEBOOK_CODE_SHA256')!=CODE_SHA:raise ValueError('This audit is pinned to the published E61 code.')
    root=Path('/content/AES/E61')
    candidates=[p for p in root.rglob('model_final_ema.pt') if (p.parent/'split.json').exists() and (p.parent/'konfigurasi.json').exists()]
    if not candidates:raise FileNotFoundError('E61 report folder missing; do not Run all or retrain to run this audit.')
    folder=max(candidates,key=lambda p:p.stat().st_mtime).parent;path=folder/'model_final_ema.pt'
    if sha(path)!=MODEL_SHA:raise ValueError('Checkpoint differs from the uploaded E61 result.')
    manifest=json.loads((folder/'manifest.json').read_text())
    for name in ['split.json','konfigurasi.json','frozen_bge_for_audit.npz']:
        r=next(r for r in manifest['files'] if r['file']==name)
        if sha(folder/name)!=r['sha256']:raise ValueError('Artifact hash mismatch: '+name)
    cfg=json.loads((folder/'konfigurasi.json').read_text());split=json.loads((folder/'split.json').read_text());bundle=ns['bundle']
    if cfg['dataset_sha256']!=bundle.source_sha256 or len(bundle.rows)!=2688:raise ValueError('Dataset differs from this checkpoint.')
    if list(split['row_ids'])!=[r['row_id'] for r in bundle.rows]:raise ValueError('Dataset row order differs.')
    cfg['development_indices']=split['development'];development=set(split['development'])
    # Deterministic joint-label strata; no TEST case or stored TEST metric chooses the sample.
    rng=np.random.default_rng(20261206);indices=[];seen=set()
    for org,lang in itertools.product([1,2],repeat=2):
        pool=[i for i in split['development'] if bundle.y[i,1]==org and bundle.y[i,2]==lang];rng.shuffle(pool);count=0
        for i in pool:
            if split['groups'][i] in seen:continue
            indices.append(i);seen.add(split['groups'][i]);count+=1
            if count==4:break
    if not indices or not set(indices)<=development or set(indices)&set(split['test']):raise ValueError('Diagnostic sample must be TRAIN only.')
    state=torch.load(path,map_location='cpu',weights_only=True)
    if not all(torch.isfinite(v).all() for v in state.values()):raise ValueError('Nonfinite checkpoint.')
    with np.load(folder/'frozen_bge_for_audit.npz',allow_pickle=False) as a:
        if list(a['row_ids'])!=split['row_ids']:raise ValueError('BGE row order differs.')
        bge=torch.from_numpy(a['features'].copy())
    spec=cfg['roberta'];config=AutoConfig.from_pretrained(spec['checkpoint'],revision=spec['revision'])
    roberta=AutoModel.from_config(config,add_pooling_layer=False)
    model=ns['FusionJoint'](roberta,cfg,state['rubric_vectors']);model.load_state_dict(state,strict=True);del state
    model.to(ns['device_name'](cfg));engine=ns['JointEngine'](model,bundle,bge,cfg)
    result=measure_gradient_terms(model,engine,bundle,indices,ns,cfg)
    result.update(model_sha256=MODEL_SHA,code_sha256=CODE_SHA,training_performed=False,test_used=False)
    destination=root/'Audit_E61_TRAIN_Gradien';destination.mkdir(exist_ok=True)
    (destination/'diagnostic.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    archive=root/'Audit_E61_TRAIN_Gradien.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:z.write(destination/'diagnostic.json','diagnostic.json')
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:raise ValueError('Diagnostic ZIP CRC mismatch.')
    print('One independent report ZIP:',archive,archive.stat().st_size,'bytes; no student text/IDs or weights')
    from google.colab import files
    files.download(str(archive))
    return result
