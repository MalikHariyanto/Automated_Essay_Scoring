"""Read private E54/E48 ZIPs; verify numerics and export aggregate-only evidence.

Usage: python scripts/audit_multitrait_e54_results.py E54.zip --reference E48.zip \
    --notebook original_E54.ipynb --out /tmp/e54-audit
No training, student-level exports, or uploads are performed.
"""
import argparse, hashlib, io, json, math, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
TRAITS=['isi','organisasi','kebahasaan','mekanik']
SPANS=np.array([3.,1.,1.,1.])
MAXIMUM_ERROR=0.

def records(frame):
 return json.loads(frame.to_json(orient='records',double_precision=15))

def near(actual,expected,context,tol=2e-6):
 global MAXIMUM_ERROR
 if expected is None or pd.isna(expected):assert actual is None or pd.isna(actual),context;return
 if isinstance(expected,(str,bool,np.bool_)):assert actual==expected,context;return
 delta=abs(float(actual)-float(expected));MAXIMUM_ERROR=max(MAXIMUM_ERROR,delta)
 assert delta<=tol,(context,actual,expected,delta)

def read_archive(path):
 raw=Path(path).read_bytes();sheets={};workbooks=[]
 with zipfile.ZipFile(io.BytesIO(raw)) as arc:
  assert arc.testzip() is None
  manifest=json.loads(arc.read(next(n for n in arc.namelist() if n.endswith('/manifest.json'))))
  assert len(arc.namelist())==len(manifest['workbooks'])+1
  for entry in manifest['workbooks']:
   name=next(n for n in arc.namelist() if n.rsplit('/',1)[-1]==entry['file']);blob=arc.read(name)
   assert len(blob)==entry['bytes'];assert hashlib.sha256(blob).hexdigest()==entry['sha256']
   book=pd.read_excel(io.BytesIO(blob),sheet_name=None)
   for title,shape in entry['sheet_sizes'].items():assert book[title].shape==(shape['rows'],shape['columns']),(title,book[title].shape,shape)
   sheets[entry['file'][:2]]=book;workbooks.append({'file':entry['file'],'bytes':len(blob),'sha256':entry['sha256']})
 return sheets,{'filename':Path(path).name,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'workbooks':workbooks}

def categories(x,low,high):
 labels=np.arange(low,high+1);return labels[np.abs(np.clip(x,low,high)[:,None]-labels).argmin(1)]

def metrics(y,x,low,high):
 cat=categories(x,low,high);labels=np.arange(low,high+1);q=len(labels)
 counts=np.zeros((q,q),dtype=float);np.add.at(counts,(y.astype(int)-low,cat.astype(int)-low),1)
 weights=1-((labels[:,None]-labels[None,:])/(high-low))**2
 marginal=(counts.sum(0)+counts.sum(1))/(2*len(y));chance=weights.sum()*np.sum(marginal*(1-marginal))/(q*(q-1));observed=(weights*counts).sum()/len(y)
 return dict(n=len(y),RMSE=float(np.sqrt(np.mean((y-x)**2))),MAE=float(np.mean(np.abs(y-x))),Pearson=float(np.corrcoef(y,x)[0,1]),QWK=float(cohen_kappa_score(y,cat,labels=labels,weights='quadratic')),AC2=float((observed-chance)/(1-chance)),correct_category_count=int((cat==y).sum()),correct_tolerance_05_count=int((np.abs(y-x)<=.5).sum()),accuracy_category=float((cat==y).mean()),accuracy_tolerance_05=float((np.abs(y-x)<=.5).mean()),balanced_accuracy_present_classes=float(np.mean([(cat[y==v]==v).mean() for v in np.unique(y)])),majority_baseline_accuracy=float(max((y==v).sum() for v in labels)/len(y)))

def audit(path,reference,notebook,out):
 global MAXIMUM_ERROR
 MAXIMUM_ERROR=0.
 books,proof=read_archive(path);a,b=books['04'],books['05'];pred=a['Prediksi'];split=b['Split'];cfg=b['Konfigurasi'];selected=b['Seleksi'].iloc[0]['candidate']
 assert pred.shape==(4836,38);assert len(split)==2688;assert split.id_jawaban.is_unique
 info=dict(a['Info'].itertuples(index=False,name=None));assert dict(b['Info'].itertuples(index=False,name=None))==info
 assert info['test_evaluated'] and info['development_rows']==2148 and info['test_rows']==540
 group_counts={};student_counts={}
 for field,target in [('group',group_counts),('id_siswa',student_counts)]:
  ds={stage:set(split.loc[split.bagian==stage,field]) for stage in ['development','test']};assert not ds['development']&ds['test'];target.update({stage:len(v) for stage,v in ds.items()})
 assert len(split.id_siswa.unique())==269 and len(split.group.unique())==264
 assert cfg.candidate.tolist()==['E54_00_control','E54_01_org_lang_ce']
 assert cfg.org_lang_ce.tolist()==[False,True]
 differences=[c for c in cfg if str(cfg.iloc[0][c])!=str(cfg.iloc[1][c])];assert set(differences)=={'candidate','org_lang_ce'},differences
 primary=[];binary=[];recalls=[];summaries=[];matrix_tables=[]
 split_lookup=split.set_index('id_jawaban')
 for (candidate,stage),frame in pred.groupby(['scenario','stage'],sort=False):
  assert frame.id_jawaban.is_unique
  expected=set(split.loc[split.bagian==('test' if stage=='TEST' else 'development'),'id_jawaban']);assert set(frame.id_jawaban)==expected
  assert np.array_equal(split_lookup.loc[frame.id_jawaban,'id_siswa'].to_numpy(),frame.id_siswa.to_numpy())
  n=len(frame);ys=frame[[t+'_guru' for t in TRAITS]].to_numpy();xs=frame[[t+'_prediksi' for t in TRAITS]].to_numpy();cs=frame[[t+'_kategori' for t in TRAITS]].to_numpy()
  assert np.isfinite(xs).all() and np.isfinite(ys).all();assert np.all(xs>=1) and np.all(xs<=np.array([4,2,2,2]));assert np.array_equal(ys.sum(1),frame.subtotal_guru)
  for j,t in enumerate(TRAITS):
   y,x=ys[:,j],xs[:,j];high=4 if j==0 else 2;cat=categories(x,1,high);assert np.array_equal(cat,cs[:,j])
   assert np.allclose(frame[t+'_error_abs'],abs(y-x),rtol=0,atol=1e-12)
   assert np.array_equal(frame[t+'_benar_kategori'],y==cat);assert np.array_equal(frame[t+'_toleransi_05'],abs(y-x)<=.5)
   calculated=metrics(y,x,1,high);reported=a['Metrik Utama per Trait'];r=reported[(reported.candidate==candidate)&(reported.stage==stage)&(reported.output==t)].iloc[0]
   for k,v in calculated.items():near(v,r[k],(candidate,stage,t,k))
   primary.append(dict(candidate=candidate,stage=stage,output=t,**calculated,NRMSE=calculated['RMSE']/SPANS[j],NMAE=calculated['MAE']/SPANS[j],score_min=1,score_max=high))
   matrix=[]
   for label in range(1,high+1):
    mask=y==label;recalls.append(dict(candidate=candidate,stage=stage,trait=t,label=label,support=int(mask.sum()),recall=float((cat[mask]==label).mean()) if mask.any() else None))
    matrix.append([int(((y==label)&(cat==other)).sum()) for other in range(1,high+1)])
   matrix_tables.append(dict(candidate=candidate,stage=stage,trait=t,labels=list(range(1,high+1)),matrix=matrix,unit='count of answers; teacher rows, predicted category columns'))
   if j:binary.append(dict(candidate=candidate,stage=stage,trait=t,**{f'guru_{v}_pred_{w}':matrix[v-1][w-1] for v in [1,2] for w in [1,2]}))
  rows=primary[-4:];summary=dict(candidate=candidate,stage=stage,macro_QWK_4traits=float(np.mean([r['QWK'] for r in rows])),normalized_RMSE_4traits=float(np.sqrt(np.mean(((ys-xs)/SPANS)**2))),n_answers=n,n_trait_scores=4*n,correct_trait_scores=int((ys==cs).sum()),accuracy_mean_traits=float((ys==cs).mean()),joint_correct_answers=int(np.all(ys==cs,axis=1).sum()),macro_balanced_accuracy=float(np.mean([r['balanced_accuracy_present_classes'] for r in rows])))
  reported=a['Ringkasan Utama'];r=reported[(reported.candidate==candidate)&(reported.stage==stage)].iloc[0]
  for k,v in summary.items():near(v,r[k],(candidate,stage,k))
  summaries.append(summary)
 for title,calculated,keys in [('Confusion Biner',binary,['candidate','stage','trait']),('Recall per Skor',recalls,['candidate','stage','trait','label'])]:
  reported=a[title]
  for row in calculated:
   match=reported
   for key in keys:match=match[match[key]==row[key]]
   assert len(match)==1
   for key,value in row.items():near(value,match.iloc[0][key],(title,key))
 # Auxiliary metrics are independently reconstructed as well.
 for (candidate,stage),frame in pred.groupby(['scenario','stage'],sort=False):
  for output,column in [('subtotal','subtotal_prediksi'),('subtotal_jumlah_trait','subtotal_jumlah_trait')]:
   result=metrics(frame.subtotal_guru.to_numpy(),frame[column].to_numpy(),4,10)
   table=a['Metrik Subtotal Tambahan'];r=table[(table.candidate==candidate)&(table.stage==stage)&(table.output==output)].iloc[0]
   for k,v in result.items():near(v,r[k],('subtotal',candidate,stage,output,k))
  totals=[]
  for student,rows in frame.groupby('id_siswa',sort=False):
   complete=len(rows)==10 and set(map(str,rows.no_soal))==set(map(str,range(1,11)))
   if complete:totals.append([rows.subtotal_guru.sum(),rows.subtotal_prediksi.sum(),rows.subtotal_jumlah_trait.sum()])
  yy=np.asarray(totals)
  for i,output in enumerate(['total100_head','total100_jumlah_trait'],1):
   result=metrics(yy[:,0],yy[:,i],40,100);table=a['Metrik Total100 Tambahan'];r=table[(table.candidate==candidate)&(table.stage==stage)&(table.output==output)].iloc[0]
   for k,v in result.items():near(v,r[k],('total100',candidate,stage,output,k))
 # Fold membership inferred from source's fold-concatenated OOF order, then checked
 # against validation sizes, group isolation and recorded train-only class counts.
 fold_rows=[];weights=b['Bobot per Fold'];history=b['Riwayat CV']
 for candidate in cfg.candidate:
  oof=pred[(pred.scenario==candidate)&(pred.stage=='OOF')];offset=0;best_epochs=[]
  for fold,epochs in history[history.candidate==candidate].groupby('fold',sort=True):
   assert epochs.epoch.tolist()==list(range(1,len(epochs)+1))
   assert epochs.validation_n_answers.nunique()==1
   count=int(epochs.validation_n_answers.iloc[0]);valid=oof.iloc[offset:offset+count];offset+=count;train=oof[~oof.id_jawaban.isin(valid.id_jawaban)]
   for key in ['group','id_siswa']:assert not set(split_lookup.loc[valid.id_jawaban,key])&set(split_lookup.loc[train.id_jawaban,key])
   best=epochs.sort_values(['validation_macro_QWK_4traits','validation_normalized_RMSE_4traits','epoch'],ascending=[False,True,True]).iloc[0];best_epochs.append(int(best.epoch))
   calculated=[]
   for j,t in enumerate(TRAITS):calculated.append(metrics(valid[t+'_guru'].to_numpy(),valid[t+'_prediksi'].to_numpy(),1,4 if j==0 else 2))
   near(np.mean([r['QWK'] for r in calculated]),best.validation_macro_QWK_4traits,('fold best QWK',candidate,int(fold)))
   near(np.sqrt(np.mean([(r['RMSE']/SPANS[j])**2 for j,r in enumerate(calculated)])),best.validation_normalized_RMSE_4traits,('fold best NRMSE',candidate,int(fold)))
   if len(epochs)<25:assert len(epochs)-int(best.epoch)==5
   for j,t in enumerate(TRAITS[1:],1):
    entries=weights[(weights.candidate==candidate)&(weights.stage=='CV_TRAIN')&(weights.fold==fold)&(weights.trait==t)].sort_values('label');counts=np.array([(train[t+'_guru']==v).sum() for v in [1,2]])
    assert np.array_equal(entries.n_training,counts)
    ratio=1.2 if j==1 else 1.;expected_weights=np.array([ratio,1.])/np.dot(counts,[ratio,1.])*sum(counts)
    assert np.allclose(entries.weight,expected_weights,rtol=0,atol=1e-12);near(np.dot(entries.weight,counts)/sum(counts),1.,'mean weight')
   fold_rows.append(dict(candidate=candidate,fold=int(fold),validation_answers=count,epochs_completed=len(epochs),best_epoch=int(best.epoch),best_macro_QWK=float(best.validation_macro_QWK_4traits),best_NRMSE=float(best.validation_normalized_RMSE_4traits),groups_disjoint=True))
  assert offset==2148
  expected_refit=int(math.ceil(np.median(best_epochs)));near(expected_refit,b['Kandidat OOF'].set_index('candidate').loc[candidate,'refit_epochs'],('refit epochs',candidate))
 assert len(fold_rows)==10
 expected_winner=sorted([s for s in summaries if s['stage']=='OOF'],key=lambda s:(-s['macro_QWK_4traits'],s['normalized_RMSE_4traits'],s['candidate']))[0]['candidate'];assert selected==expected_winner=='E54_00_control'
 for title in ['Kandidat OOF','Seleksi']:
  for row in b[title].to_dict('records'):
   calculated=next(r for r in summaries if r['candidate']==row['candidate'] and r['stage']=='OOF')
   for key,value in calculated.items():
    if key!='stage':near(value,row[key],(title,key))
 assert set(pred.loc[pred.stage=='TEST','scenario'])=={selected};assert len(b['Riwayat Refit'])==int(b['Seleksi'].refit_epochs.iloc[0])==6
 dev=pred[(pred.scenario==selected)&(pred.stage=='OOF')]
 for t in TRAITS[1:]:
  entries=weights[(weights.stage=='REFIT_DEVELOPMENT')&(weights.trait==t)].sort_values('label');assert len(entries)==2;counts=np.array([(dev[t+'_guru']==v).sum() for v in [1,2]]);assert np.array_equal(entries.n_training,counts)
  ratio=1.2 if t=='organisasi' else 1.;near(np.dot(entries.weight,counts)/sum(counts),1.,('refit mean weight',t));assert np.allclose(entries.weight,np.array([ratio,1.])/np.dot(counts,[ratio,1.])*sum(counts),rtol=0,atol=1e-12)
 source_proof={}
 if notebook:
  nb=json.loads(Path(notebook).read_text());fingerprint=nb['metadata']['aes_standalone']['code_sha256'];source='\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code');recomputed=hashlib.sha256(source.replace(fingerprint,'__E54_SOURCE_SHA256__').encode()).hexdigest();assert recomputed==fingerprint==info['code']
  source_proof={'reported_code_sha256':info['code'],'original_notebook_code_fingerprint_verified':True,'original_notebook_sha256':hashlib.sha256(Path(notebook).read_bytes()).hexdigest()}
  if source_proof['original_notebook_sha256']=='1e1b9b6fce8a92ccbd9a888ccc63649529954561e3cb973fefb5c6d0ad80188b':source_proof['matching_published_source_commit']='f3813cfdda737d5a138e975a79a5091e6d5d1fbf'
 comparisons={}
 if reference:
  rb,rproof=read_archive(reference);rp=rb['04']['Prediksi'];rs=rb['05']['Split'];pd.testing.assert_frame_equal(split.sort_values('id_jawaban').reset_index(drop=True),rs.sort_values('id_jawaban').reset_index(drop=True),check_dtype=False)
  chosen=rb['05']['Seleksi'].candidate.iloc[0];et=rp[(rp.scenario==chosen)&(rp.stage=='TEST')].sort_values('id_jawaban');nt=pred[(pred.scenario==selected)&(pred.stage=='TEST')].sort_values('id_jawaban')
  assert np.array_equal(et.id_jawaban,nt.id_jawaban);assert np.array_equal(et[[t+'_guru' for t in TRAITS]],nt[[t+'_guru' for t in TRAITS]])
  trait_comparison=[]
  for j,t in enumerate(TRAITS):
   prev=metrics(et[t+'_guru'].to_numpy(),et[t+'_prediksi'].to_numpy(),1,4 if j==0 else 2);current=next(r for r in primary if r['candidate']==selected and r['stage']=='TEST' and r['output']==t)
   trait_comparison.append(dict(trait=t,E48_QWK=prev['QWK'],E54_QWK=current['QWK'],delta_QWK=current['QWK']-prev['QWK'],E48_RMSE=prev['RMSE'],E54_RMSE=current['RMSE'],E48_NRMSE=prev['RMSE']/SPANS[j],E54_NRMSE=current['NRMSE'],E48_correct=prev['correct_category_count'],E54_correct=current['correct_category_count']))
  groups=split_lookup.loc[nt.id_jawaban,'group'].to_numpy();unique=np.unique(groups);blocks=[]
  for rows in [et,nt]:
   cube=np.zeros((len(unique),4,4,4))
   for gidx,g in enumerate(unique):
    mask=groups==g
    for j,t in enumerate(TRAITS):np.add.at(cube[gidx,j],(rows[t+'_guru'].to_numpy()[mask].astype(int)-1,rows[t+'_kategori'].to_numpy()[mask].astype(int)-1),1)
   blocks.append(cube)
  rng=np.random.default_rng(20261204);sample_weights=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=2000);dist=(np.arange(4)[:,None]-np.arange(4)[None,:])**2
  qvalues=[]
  for cube in blocks:
   matrices=np.einsum('bg,gtij->btij',sample_weights,cube);n=matrices.sum((-1,-2));observed=(matrices*dist).sum((-1,-2))/n;expected=(matrices.sum(-1)[..., :,None]*matrices.sum(-2)[...,None,:]*dist).sum((-1,-2))/n**2;qvalues.append((1-observed/expected).mean(1))
  delta=qvalues[1]-qvalues[0];comparisons=dict(E48_source_sha256=rproof['sha256'],same_split_and_teacher_labels=True,test_group_count=len(unique),traits=trait_comparison,delta_macro_QWK=float(np.mean([r['delta_QWK'] for r in trait_comparison])),paired_cluster_bootstrap=dict(repetitions=2000,seed=20261204,unit='connected group from recorded split',percentile_95_CI=[float(v) for v in np.quantile(delta,[.025,.975])],scope='exploratory reused holdout; not independent confirmation'))
 safe_info={k:v for k,v in info.items() if k not in ['excluded_zero_answers']}
 safe_cfg=cfg.drop(columns=[c for c in ['dataset','output','new_question','new_reference','new_answer'] if c in cfg])
 tables={name:records(a[name]) for name in ['Metrik Subtotal Tambahan','Metrik Total100 Tambahan']}
 tables.update({'Metrik Utama per Trait':primary,'Ringkasan Utama':summaries,'Recall per Skor':recalls,'Confusion Biner':binary,'Confusion Matrices':matrix_tables,'Kandidat OOF':records(b['Kandidat OOF']),'Seleksi':records(b['Seleksi']),'Riwayat CV':records(history),'Riwayat Refit':records(b['Riwayat Refit']),'Bobot per Fold':records(weights),'Audit Fold':fold_rows})
 report=dict(run='E54',experiment='multi-trait concat weighted MSE versus CE Org+Lang',source=proof,metadata=safe_info,source_code_proof=source_proof,config=next(r for r in records(safe_cfg) if r['candidate']==selected),candidate_configurations=[dict(candidate=r['candidate'],config=r) for r in records(safe_cfg)],tables=tables,comparison_E48=comparisons,audit=dict(maximum_absolute_numeric_difference=MAXIMUM_ERROR,split_disjoint=True,group_counts=group_counts,student_counts=student_counts,source_prediction_rows=len(pred),cv_fit_groups=10,cv_epochs=len(history),refit_epochs=len(b['Riwayat Refit']),original_report_has_normalized_columns='NRMSE' in a['Metrik Utama per Trait'],fold_assignment_scope='Inferred from original fold-concatenated OOF order and recorded validation sizes; cross-checked against label counts, validation metrics and group isolation.',selection_lock_scope='Workbook records the lock hash; selection_locked.json and model checkpoint are not in this ZIP, so lock timing/binary weights cannot be independently audited.',no_student_level_records_exported=True))
 out=Path(out);out.mkdir(parents=True,exist_ok=True);(out/'E54.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
 pd.DataFrame(primary).to_csv(out/'metrik_e54_mentah_dan_normalisasi.csv',index=False)
 print(json.dumps(dict(summary=summaries,folds=fold_rows,comparison=comparisons,audit=report['audit']),ensure_ascii=False,indent=2))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('zip');p.add_argument('--reference');p.add_argument('--notebook');p.add_argument('--out',default='/tmp/e54-audit');args=p.parse_args();audit(args.zip,args.reference,args.notebook,args.out)
