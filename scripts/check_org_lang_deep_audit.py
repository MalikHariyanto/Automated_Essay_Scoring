"""Validate public workbook arithmetic, provenance labels, source access and privacy boundaries."""
import argparse,hashlib,html,json,math,re,zipfile
from pathlib import Path
from statistics import mean,stdev
from openpyxl import load_workbook
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'docs/skripsi/bukti/audit_org_lang_deep'

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--private-dataset',type=Path);args=parser.parse_args()
 load=lambda n:json.loads((D/n).read_text())
 m=load('workbook_manifest.json');path=D/m['file'];assert hashlib.sha256(path.read_bytes()).hexdigest()==m['sha256'] and path.stat().st_size==m['bytes']
 with zipfile.ZipFile(path) as z:
  assert z.testzip() is None
  payload='\n'.join(html.unescape(z.read(n).decode()) for n in z.namelist() if n.endswith('.xml'))
 wb=load_workbook(path,data_only=False);assert len(wb.sheetnames)==31 and len(wb['00_Mulai_di_Sini']._charts)==1
 for ws in wb:
  if ws.title!='00_Mulai_di_Sini':assert ws.freeze_panes and ws.auto_filter.ref
  for row in ws:
   for c in row:
    assert c.data_type!='f',(ws.title,c.coordinate,'unexpected formula')
    assert not isinstance(c.value,str) or len(c.value)<=32767
 assert wb['01_Temuan'].max_row==len(load('findings.json'))+1 and wb['03_Paper_Telaah'].max_row==21 and wb['04_Paper_Screening'].max_row==133
 # Exactly three primary full PDFs; metadata access is never silently counted as fulltext review.
 p=load('literature_screening.json');full=[r for r in p if r['evidence_level'].startswith('FullPDF')]
 assert {r['id'] for r in full}=={'2024.bea-1.26','2025.findings-emnlp.142','2026.findings-emnlp.617'}
 dp=next(r for r in p if r['id']=='2026.findings-emnlp.617');assert dp['DOI']=='10.18653/2026.findings-emnlp.617'
 reviews={r['id']:r for r in load('deep_paper_reviews.json')}
 assert reviews['2025.findings-emnlp.142']['reported_Org_QWK']==.548 and reviews['2025.findings-emnlp.142']['reported_Lang_QWK']==.587
 assert reviews['2026.findings-emnlp.617']['reported_Org_QWK']==.705 and reviews['2026.findings-emnlp.617']['reported_Lang_QWK']==.705
 assert reviews['2024.bea-1.26']['reported_Lang_QWK'] is None
 # Full-rubric errors must use raw RMSE/span consistently across all experiments.
 metrics=load('recent_experiment_metrics.json')
 for r in metrics:assert math.isclose(r['NRMSE_full'],r['RMSE_raw']/(4 if r['trait']=='isi' else 2),rel_tol=1e-10,abs_tol=1e-12)
 e48={(r['stage'],r['trait']):r for r in metrics if r['experiment']=='E48'}
 assert math.isclose(e48['TEST','organisasi']['QWK'],.3098239702550398,abs_tol=1e-12)
 assert math.isclose(e48['TEST','kebahasaan']['QWK'],.3775672730321067,abs_tol=1e-12)
 data=load('data_audit_aggregates.json');cond=load('conditional_audit.json');dist=data['distribution']
 for stage,N in [('ALL',2688),('DEVELOPMENT',2148),('TEST',540)]:
  for trait in ['isi','organisasi','kebahasaan','mekanik']:assert sum(r['n'] for r in dist if r['stage']==stage and r['trait']==trait)==N
 cvws=wb['24_CV_MeanSD_E48'];heads=[c.value for c in cvws[1]]
 for row in list(cvws.values)[1:]:
  r=dict(zip(heads,row));values=[f[r['Metrik']] for f in data['fold_metrics'] if f['trait']==r['Trait'] and f[r['Metrik']] is not None]
  assert r['Fold terdefinisi']==len(values)
  if values:assert math.isclose(r['Mean antar-fold'],mean(values),abs_tol=1e-12)
  else:assert r['Mean antar-fold'] is None
  if len(values)>1:assert math.isclose(r['SD sampel'],stdev(values),abs_tol=1e-12)
  else:assert r['SD sampel'] is None
 lr={(r['phase'],r['epoch']):r for r in data['lr_horizons']}
 assert lr['REFIT_CURRENT',4]['LR_end_ratio']==0 and lr['REFIT_HORIZON25',4]['LR_end_ratio']>.93
 assert abs(lr['CV',4]['LR_end_ratio']-lr['REFIT_HORIZON25',4]['LR_end_ratio'])<1e-4
 drift=load('prediction_drift.json');org=next(r for r in drift if r['experiment']=='E59' and r['stage']=='TEST' and r['trait']=='organisasi');lang=next(r for r in drift if r['experiment']=='E59' and r['stage']=='TEST' and r['trait']=='kebahasaan')
 assert org['category_changes']==0 and lang['new_errors']==2 and lang['old_errors_fixed']==0
 cluster={(r['stage'],r['trait']):r for r in cond['minority_clusters']};assert cluster['TEST','organisasi']['minority_connected_groups']==12 and cluster['TEST','kebahasaan']['minority_connected_groups']==18
 qa=load('code_qa.json');nb=json.loads((ROOT/qa['E61_notebook']).read_text());assert qa['code_sha256']==nb['metadata']['aes_standalone']['code_sha256']
 assert qa['test_status']=='ALL E61 CHECKS PASSED' and not m['research_training_performed'] and not m['individual_student_data_included']
 print('PASS workbook CRC/hash/readback, 31 sheets/chart/filter, factual paper/access provenance, all metric normalization, CV meanSD, LR arithmetic, drift/support and codefingerprint')
 if args.private_dataset:
  # Private matching input never leaves the local execution environment.
  src=load_workbook(args.private_dataset,read_only=True,data_only=True);it=src['Sheet1'].iter_rows(values_only=True);h=next(it);secrets=[]
  for raw in it:
   r=dict(zip(h,raw))
   for key in ['ID_Jawaban','ID_Siswa','Email Address','Jawaban']:
    v=r.get(key)
    if isinstance(v,str) and len(v.strip())>=8:secrets.append(v.strip())
  src.close();public_text=payload+'\n'+'\n'.join(p.read_text() for p in D.glob('*.json'))
  for secret in set(secrets):assert secret not in public_text,'Private data found in public artifact.'
  print('PASS private-source comparison: no individual IDs/emails/answer text in public workbook or JSONs')
 else:print('SKIPPED private-source privacy comparison; supply --private-dataset for that check.')
 wb.close();print('ALL PUBLIC AUDIT CHECKS PASSED')
if __name__=='__main__':main()
