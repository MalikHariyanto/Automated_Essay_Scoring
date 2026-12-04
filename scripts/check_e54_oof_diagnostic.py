"""Validate real OOF totals, per-question conservation, edge cases and notebook."""
import argparse,ast,hashlib,json,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,cohen_kappa_score
from diagnose_e54_oof_per_question import analyze,metric_row,export_report,CANDIDATES
ROOT=Path(__file__).resolve().parents[1]
def check(path,dataset):
 before=hashlib.sha256(Path(path).read_bytes()).hexdigest();archive,tables=export_report(path,'/tmp/e54-diagnostic-check',dataset)
 summary=tables['Ringkasan OOF'];expected=[(.5289810055965088,.24499799028093397,7161),(.526157581377221,.2475397170902538,7171)]
 for candidate,(q,n,correct) in zip(CANDIDATES,expected):
  row=summary[summary.candidate==candidate].iloc[0];assert abs(row.macro_QWK_4traits-q)<1e-12;assert abs(row.normalized_RMSE_4traits-n)<1e-12;assert row.correct_trait_scores==correct
 metrics=tables['Metrik per Soal'];assert len(metrics)==80 and len(tables['Fokus Org Lang'])==40
 for _,rows in metrics.groupby(['candidate','trait']):
  assert rows.soal.tolist()==[str(i) for i in range(1,11)];assert rows.n.sum()==2148
  assert rows[rows.soal=='10'].n_versi_soal.iloc[0]==2;assert set(rows[rows.soal!='10'].n_versi_soal)=={1}
 versions=tables['Metrik per Versi'];assert len(versions)==88
 for key,rows in versions.groupby(['candidate','soal','trait']):
  original=metrics.set_index(['candidate','soal','trait']).loc[key];assert rows.n.sum()==original.n
  assert abs(np.sqrt(np.average(rows.NRMSE**2,weights=rows.n))-original.NRMSE)<1e-12
 counts=tables['Skor per Soal']
 for _,rows in counts.groupby(['candidate','soal','trait']):assert rows.n_guru.sum()==rows.n_prediksi.sum();assert abs(rows.persen_guru.sum()-100)<1e-10
 matrices=tables['Confusion per Soal']
 for _,rows in matrices.groupby(['candidate','soal','trait','guru']):
  if rows.support_guru.iloc[0]:assert abs(rows.persen_dalam_skor_guru.sum()-100)<1e-10
  else:assert rows.persen_dalam_skor_guru.isna().all()
 pairs=tables['Pola Pasangan'];assert np.array_equal(pairs[['keduanya_benar','hanya_CE_benar','hanya_kontrol_benar','keduanya_salah']].sum(1),pairs.n)
 for trait,rows in pairs.groupby('trait'):
  delta=metrics.loc[metrics.candidate==CANDIDATES[1]].groupby('trait').benar.sum()[trait]-metrics.loc[metrics.candidate==CANDIDATES[0]].groupby('trait').benar.sum()[trait]
  assert rows.hanya_CE_benar.sum()-rows.hanya_kontrol_benar.sum()==delta
 banned={'id_jawaban','id_siswa','Pertanyaan','Kunci_Jawaban','Jawaban','isi_prediksi','organisasi_prediksi'}
 for frame in tables.values():assert not set(frame.columns)&banned
 with zipfile.ZipFile(archive) as z:assert z.testzip() is None;assert set(z.namelist())=={'Diagnostik_OOF_E54_Per_Soal.xlsx','BACA_DULU.txt'}
 book=pd.read_excel('/tmp/e54-diagnostic-check/Diagnostik_OOF_E54_Per_Soal.xlsx',sheet_name=None);assert set(book)==set(tables)
 # Known small binary example: ROC ties and QWK must match independent sklearn.
 edge=pd.DataFrame({'id_siswa':['a','b','c','d'],'organisasi_guru':[1,1,2,2],'organisasi_prediksi':[1.1,1.5,1.5,1.9],'organisasi_kategori':[1,1,1,2]})
 result=metric_row(edge,'organisasi');assert abs(result['AUROC_skor1']-roc_auc_score(edge.organisasi_guru==1,-edge.organisasi_prediksi))<1e-12;assert abs(result['QWK']-cohen_kappa_score(edge.organisasi_guru,edge.organisasi_kategori,weights='quadratic'))<1e-12
 edge['organisasi_guru']=2;edge['organisasi_prediksi']=2.;edge['organisasi_kategori']=2
 result=metric_row(edge,'organisasi');assert np.isnan(result['QWK']) and np.isnan(result['AUROC_skor1']) and np.isnan(result['recall_skor1'])
 nb=json.loads((ROOT/'notebooks/diagnostics/Diagnostik_E54_OOF_Per_Soal.ipynb').read_text());cells=[c for c in nb['cells'] if c['cell_type']=='code'];assert len(cells)==1
 code=''.join(cells[0]['source']);compile(code,'diagnostic_notebook','exec');tree=ast.parse(code);assert len(tree.body)==2 and isinstance(tree.body[0],ast.FunctionDef)
 assert nb['metadata']['aes_diagnostic']['source_script_sha256']==hashlib.sha256((ROOT/'scripts/diagnose_e54_oof_per_question.py').read_bytes()).hexdigest()
 assert (ROOT/'notebooks/diagnostics/Diagnostik_E54_OOF_Per_Soal.ipynb').read_bytes()==(ROOT/'eksperimen/03_tiga_input_multi_trait/notebooks/Diagnostik_E54_OOF_Per_Soal.ipynb').read_bytes()
 assert not any(isinstance(n,(ast.Import,ast.ImportFrom)) and any('torch' in a.name or 'transformers' in a.name for a in n.names) for n in ast.walk(tree))
 assert before==hashlib.sha256(Path(path).read_bytes()).hexdigest()
 print('PASS: two exact OOF summaries; 80 question metrics/88 context metrics; 560 confusion counts with row percentages; paired deltas; undefined/tied metrics; aggregate-only export; one isolated notebook cell; source ZIP unchanged.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('zip');p.add_argument('--dataset',required=True);args=p.parse_args();check(args.zip,args.dataset)
