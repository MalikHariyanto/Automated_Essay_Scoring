"""Export only aggregate audit fields for the offline learning package."""
import argparse,json
from pathlib import Path
def export(source,target):
    audit=json.loads(source.read_text());out={'kind':'aggregate_from_prior_workbook_audit','code_sha256':'fa7f6245b26e59627a7bd6f0bbf1add77fd4c47fd231709d256f0e4968a88b98','source_workbook_sha256':audit['files_sha256'],'sources':['Ringkasan_Penelitian.xlsx','04_Prediksi_dan_Evaluasi.xlsx','05_Riwayat_Pelatihan.xlsx'],'scenarios':{}}
    for scenario in ['S1','S2','S3']:
        s=audit['scenarios'][scenario];t=s['stages']['Uji']
        assert t['n']==560
        out['scenarios'][scenario]={'n':t['n'],'macro':t['macro'],'traits':[{k:r[k] for k in ['trait','RMSE (poin)','RMSE Normalisasi','Pearson','QWK','Gwet AC2','teacher_counts','prediction_counts','confusion','exact_count']} for r in t['traits']],'all_four_correct':t['all_four_correct'],'exact_cells':t['exact_cells'],'refit_epochs':s['refit_epochs']}
    target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('audit',type=Path);p.add_argument('output',type=Path);a=p.parse_args();export(a.audit,a.output)
