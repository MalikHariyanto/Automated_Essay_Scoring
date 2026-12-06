"""Reproduce aggregate evidence for the E48 audit. No encoder/model training or device initialization.

Example:
  python scripts/audit_org_lang_deep_data.py --dataset Dataset_AES_4Sekolah.xlsx \
    --e48-zip Hasil_AES_Reset_E48_04_05.zip --split split.json --output-dir outputs/deep_audit

Private teacher labels/text/IDs are used only for alignment and calculations, never exported.
Bootstrap is conditional on fixed predictions; it does not include training or seed variation.
"""
import argparse,ast,hashlib,io,json,math,re,zipfile,warnings
from collections import Counter
from pathlib import Path
import numpy as np,pandas as pd
from openpyxl import load_workbook
from scipy.stats import spearmanr,ks_2samp
from sklearn.metrics import cohen_kappa_score,roc_auc_score,average_precision_score
parser=argparse.ArgumentParser(description='Recompute aggregate-only E48 evidence; no student rows are exported.')
parser.add_argument('--dataset',required=True,type=Path)
parser.add_argument('--e48-zip',required=True,type=Path)
parser.add_argument('--split',required=True,type=Path)
parser.add_argument('--output-dir',required=True,type=Path)
args=parser.parse_args()
ROOT=args.output_dir;ROOT.mkdir(parents=True,exist_ok=True)
expected='9889f3e4046a87af89a2477648016fbf1ccb41051054cde45e55b152d4b341ad'
if hashlib.sha256(args.dataset.read_bytes()).hexdigest()!=expected:raise ValueError('Source dataset differs from E48; audit before changing versions.')
split=json.load(args.split.open())
seal=hashlib.sha256(json.dumps({k:v for k,v in split.items() if k!='split_sha256'},sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
if seal!=split['split_sha256'] or seal!='180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc':raise ValueError('Split differs from E48.')
groups=np.array(split['groups'])
w=load_workbook(args.dataset,read_only=True,data_only=True);it=w['Sheet1'].iter_rows(values_only=True);header=next(it);allrows=[dict(zip(header,r)) for r in it];w.close()
lookup={r['ID_Jawaban']:r for r in allrows};rows=[lookup[i] for i in split['row_ids']]
traits=['isi','organisasi','kebahasaan','mekanik'];columns=['Skor_Isi','Skor_Organisasi','Skor_Tata_Bahasa','Skor_Mekanik'];y=np.array([[r[c] for c in columns] for r in rows],float)
questions=np.array([str(r['No_Soal']) for r in rows]);schools=np.array([str(r['Nama Sekolah']) for r in rows]);wordcounts=np.array([len(re.findall(r'\b\w+\b',r['Jawaban'])) for r in rows]);sentences=np.array([max(1,len([s for s in re.split(r'[.!?]+',r['Jawaban']) if s.strip()])) for r in rows]);chars=np.array([len(r['Jawaban']) for r in rows])
archive=args.e48_zip
with zipfile.ZipFile(archive) as z:
 w=load_workbook(io.BytesIO(z.read(next(n for n in z.namelist() if '/04_' in n))),read_only=True,data_only=True);it=w['Prediksi'].iter_rows(values_only=True);h=next(it);predrows=[dict(zip(h,r)) for r in it];w.close()
base={}
for stage,ids in [('OOF',split['development']),('TEST',split['test'])]:
 p={r['id_jawaban']:r for r in predrows if r['scenario']=='E48_00_control' and r['stage']==stage}
 base[stage]=np.array([[p[split['row_ids'][i]][t+'_prediksi'] for t in traits] for i in ids]);assert all(p[split['row_ids'][i]][t+'_guru']==y[i,j] for i in ids for j,t in enumerate(traits))
def category(p,j):
 cats=np.arange(1,5 if j==0 else 3);return cats[np.abs(p[:,None]-cats).argmin(1)]
def qwk(y,p,j):
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');v=cohen_kappa_score(y,category(p,j),labels=list(range(1,5 if j==0 else 3)),weights='quadratic')
 return None if not np.isfinite(v) else float(v)
def metrics(y,p,j):
 cat=category(p,j);return {'n':len(y),'QWK':qwk(y,p,j),'RMSE_raw':float(np.sqrt(np.mean((y-p)**2))),'NRMSE_full':float(np.sqrt(np.mean((y-p)**2)))/(4 if j==0 else 2),'correct':int((y==cat).sum()),'accuracy':float((y==cat).mean()),'minority_n':int((y==1).sum()),'minority_recall':float((cat[y==1]==1).mean()) if (y==1).any() else None,'minority_precision':float((y[cat==1]==1).mean()) if (cat==1).any() else None,'score1_AUROC':float(roc_auc_score(y==1,-p)) if len(np.unique(y==1))==2 else None,'score1_AUPRC':float(average_precision_score(y==1,-p)) if len(np.unique(y==1))==2 else None}
distribution=[];errors=[];lengths=[];perquestion=[];margin=[];foldmetrics=[]
for stage,ids in [('ALL',list(range(len(rows)))),('DEVELOPMENT',split['development']),('TEST',split['test'])]+[(f'CV{f}_TRAIN',p['train']) for f,p in enumerate(split['folds'],1)]+[(f'CV{f}_VALIDATION',p['validation']) for f,p in enumerate(split['folds'],1)]:
 for j,t in enumerate(traits):
  labels=y[ids,j];freq=Counter(labels.astype(int));n=len(ids);entropy=-sum((c/n)*math.log2(c/n) for c in freq.values())
  for value,count in sorted(freq.items()):distribution.append({'stage':stage,'trait':t,'score':value,'n':count,'N':n,'proportion':count/n,'entropy_bits':entropy})
  a=wordcounts[ids];lengths.append({'stage':stage,'trait':t,'N':n,'words_p10':float(np.percentile(a,10)),'words_median':float(np.median(a)),'words_p90':float(np.percentile(a,90)),'words_max':int(a.max()),'word_count_score_spearman':float(spearmanr(a,labels).statistic) if np.ptp(labels)>0 else None})
 for question in sorted(set(questions),key=int):
  qids=np.array(ids)[questions[ids]==question]
  for j in [1,2]:
   labels=y[qids,j];perquestion.append({'stage':stage,'question':question,'trait':traits[j],'N':len(qids),'score1_n':int((labels==1).sum()),'score2_n':int((labels==2).sum()),'score1_proportion':float((labels==1).mean()) if len(labels) else None,'score1_students':len({rows[i]['ID_Siswa'] for i in qids if y[i,j]==1})})
for stage,ids in [('OOF',split['development']),('TEST',split['test'])]:
 p=base[stage];ids=np.array(ids)
 for j,t in enumerate(traits):
  m=metrics(y[ids,j],p[:,j],j);errors.append({'stage':stage,'trait':t,**m})
  for gold in sorted(set(y[ids,j])):
   select=y[ids,j]==gold;values=p[select,j];margin.append({'stage':stage,'trait':t,'teacher_score':int(gold),'N':len(values),'prediction_p10':float(np.percentile(values,10)),'prediction_median':float(np.median(values)),'prediction_p90':float(np.percentile(values,90)),'fraction_ge_1_9':float((values>=1.9).mean()),'words_median':float(np.median(wordcounts[ids[select]])),'one_sentence_fraction':float((sentences[ids[select]]==1).mean())})
  for q in sorted(set(questions),key=int):
   mask=questions[ids]==q
   if mask.sum():errors.append({'stage':stage+'_PER_QUESTION','question':q,'trait':t,**metrics(y[ids[mask],j],p[mask,j],j)})
 for f,fold in enumerate(split['folds'],1):
  if stage!='OOF':continue
  mask=np.isin(ids,fold['validation'])
  for j,t in enumerate(traits):foldmetrics.append({'fold':f,'trait':t,**metrics(y[ids[mask],j],p[mask,j],j)})
# Fixed-prediction group bootstrap; sampling distribution only, not retraining/seed variation.
rng=np.random.default_rng(20261206);ci=[]
for stage,ids in [('OOF',split['development']),('TEST',split['test'])]:
 ids=np.array(ids);p=base[stage];g=groups[ids];unique=np.unique(g);members=[np.flatnonzero(g==v) for v in unique]
 draws=np.array([np.bincount(rng.integers(0,len(unique),len(unique)),minlength=len(unique)) for _ in range(3000)])
 for j in [1,2]:
  cat=category(p[:,j],j);conf=np.array([[[np.sum((y[ids[ix],j]==a)&(cat[ix]==b)) for b in [1,2]] for a in [1,2]] for ix in members])
  matrices=np.einsum('rg,gij->rij',draws,conf);a=matrices[:,0,0];b=matrices[:,0,1];c=matrices[:,1,0];d=matrices[:,1,1];n=a+b+c+d
  po=(a+d)/n;pe=((a+b)*(a+c)+(c+d)*(b+d))/n**2;valid=pe<1;values=(po[valid]-pe[valid])/(1-pe[valid])
  ci.append({'stage':stage,'trait':traits[j],'QWK':qwk(y[ids,j],p[:,j],j),'CI_lower':float(np.percentile(values,2.5)),'CI_upper':float(np.percentile(values,97.5)),'groups':len(unique),'draws':3000,'undefined_draws':int((~valid).sum()),'scope':'fixed-prediction connected-group bootstrap; no model/seed uncertainty; exploratory reused TEST'})
# LR horizons: exact get_linear_schedule_with_warmup lambda at successful update t.
lr=[]
def rate(t,total,warm):return t/max(1,warm) if t<warm else max(0,(total-t)/max(1,total-warm))
for part,n,run_epochs,horizon in [('CV',1718,7,25),('REFIT_CURRENT',2148,4,4),('REFIT_HORIZON25',2148,4,25)]:
 batches=math.ceil(n/8);total=batches*horizon;warm=min(int(total*.1),total-1)
 for epoch in range(1,run_epochs+1):
  steps=np.arange((epoch-1)*batches,epoch*batches);rs=np.array([rate(int(t),total,warm) for t in steps])
  lr.append({'phase':part,'N':n,'epoch':epoch,'scheduler_horizon_epochs':horizon,'batches_per_epoch':batches,'scheduler_total_steps':total,'warmup_steps':warm,'LR_end_ratio':rate(epoch*batches,total,warm),'LR_mean_ratio':float(rs.mean()),'encoder_LR_end':5e-6*rate(epoch*batches,total,warm),'head_LR_end':1e-4*rate(epoch*batches,total,warm),'basis':'Calculated from the exact scheduler formula and example N/batch/horizon; not observed epoch logs. CVexampleN1718,refitN2148.'})
# Aggregate exact repeated answer labels: never publish answer text or IDs.
texts={}
for i,r in enumerate(rows):texts.setdefault(' '.join(r['Jawaban'].casefold().split()),[]).append(i)
duplicates=[]
for ix in texts.values():
 if len(ix)>1:
  for j in [1,2]:
   if len(set(y[ix,j]))>1:duplicates.append({'trait':traits[j],'group_size':len(ix),'different_prompts':len(set(questions[ix])),'same_prompt_label_conflict':any(len(set(y[[i for i in ix if questions[i]==q],j]))>1 for q in set(questions[ix]))})
public={'summary':{'n_source':len(allrows),'n_active':len(rows),'students':len(set(r['ID_Siswa'] for r in rows)),'words_median':float(np.median(wordcounts)),'words_p10':float(np.percentile(wordcounts,10)),'words_p90':float(np.percentile(wordcounts,90)),'words_max':int(wordcounts.max()),'one_sentence_fraction':float((sentences==1).mean()),'answers_under_50_words':int((wordcounts<50).sum()),'answers_under_100_words':int((wordcounts<100).sum()),'exact_repeat_groups':sum(len(ix)>1 for ix in texts.values()),'repeat_conflicts':duplicates},'distribution':distribution,'errors':errors,'lengths':lengths,'per_question_support':perquestion,'margins':margin,'fold_metrics':foldmetrics,'confidence_intervals':ci,'lr_horizons':lr}
(ROOT/'data_audit_aggregates.json').write_text(json.dumps(public,ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.item() if isinstance(v,np.generic) else str(v)))
print('Recomputed aggregate audit:',ROOT/'data_audit_aggregates.json',flush=True)

# Conditional diagnostics; words/sentence counts are descriptive, not scoring rules.
q=questions
words=wordcounts
sentence=sentences
out={'length_strata':[],'minority_clusters':[],'cross_trait':[],'length_shift':[],'group_test_support':[]}
for stage,ids in [('DEVELOPMENT',split['development']),('TEST',split['test'])]:
 ids=np.array(ids);p=base['OOF' if stage=='DEVELOPMENT' else 'TEST']
 for j in [1,2]:
  actual=y[ids,j];cat=np.where(p[:,j]<=1.5,1,2);low=actual==1
  count=np.array([int((actual[groups[ids]==g]==1).sum()) for g in np.unique(groups[ids])]);nonzero=count[count>0]
  out['minority_clusters'].append({'stage':stage,'trait':traits[j],'minority_answers':int(low.sum()),'minority_connected_groups':int((count>0).sum()),'all_groups':len(count),'largest_group_minority_count':int(count.max()),'minority_length_only_AUROC':float(roc_auc_score(low,-words[ids])),'prediction_AUROC':float(roc_auc_score(low,-p[:,j]))})
  for lo,hi in [(0,30),(31,50),(51,80),(81,120),(121,10**8)]:
   mask=(words[ids]>=lo)&(words[ids]<=hi);m1=mask&low;m2=mask&~low
   out['length_strata'].append({'stage':stage,'trait':traits[j],'word_bin':str(lo)+'-'+(str(hi) if hi<10**8 else 'max'),'N':int(mask.sum()),'score1_N':int(m1.sum()),'score1_correct':int((cat[m1]==1).sum()),'score1_recall':float((cat[m1]==1).mean()) if m1.any() else None,'score2_N':int(m2.sum()),'score2_false_positives':int((cat[m2]==1).sum()),'score2_false_positive_rate':float((cat[m2]==1).mean()) if m2.any() else None})
  out['cross_trait'].append({'stage':stage,'trait':traits[j],'minority_N':int(low.sum()),'minority_and_Isi_ge3':int((low&(y[ids,0]>=3)).sum()),'minority_and_other_target2':int((low&(y[ids,3-j]==2)).sum())})
  if stage=='TEST':
   for n in np.unique(q[ids]):
    ix=ids[q[ids]==n];out['group_test_support'].append({'question':n,'trait':traits[j],'score1_answers':int((y[ix,j]==1).sum()),'score1_groups':len(set(groups[ix[y[ix,j]==1]]))})
for j in [1,2]:
 dev=np.array(split['development']);test=np.array(split['test']);d=words[dev[y[dev,j]==1]];t=words[test[y[test,j]==1]];res=ks_2samp(d,t)
 out['length_shift'].append({'trait':traits[j],'dev_score1_words_median':float(np.median(d)),'test_score1_words_median':float(np.median(t)),'KS_statistic':float(res.statistic),'KS_pvalue_naive_IID_diagnostic':float(res.pvalue),'warning':'Length distribution only; IID p-value ignores repeated students and is not causal/significance evidence.'})
out['label_correlation']=[{'trait1':traits[i],'trait2':traits[j],'Pearson':float(np.corrcoef(y[:,i],y[:,j])[0,1])} for i in range(4) for j in range(i+1,4)]

(ROOT/'conditional_audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print('Recomputed conditional audit:',ROOT/'conditional_audit.json')
