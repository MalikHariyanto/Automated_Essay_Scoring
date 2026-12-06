"""Rebuild public S1/S2 aggregate workbook from reviewed, text-free JSON."""
import json
import math
from pathlib import Path
from statistics import mean,stdev
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter

ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'docs/skripsi/bukti/st2_baseline_s1_s2'

def build():
    payload=json.loads((FOLDER/'ST2_S1_S2_Agregat.json').read_text())
    assert set(payload['scenarios'])=={'S1','S2'}
    cv=[];metrics=[];folds=[];history=[];refit=[];configs=[];counts=[]
    names=['RMSE','NRMSE_full_rubric','MAE','NMAE_full_rubric','Pearson','QWK','AC2']
    for scenario,data in payload['scenarios'].items():
        for key in names:
            values=[f['metrics'][key] for f in data['folds'] if f['metrics'][key] is not None]
            cv.append({'scenario':scenario,'origin':'HISTORICAL_ST2','metric':key,'mean':mean(values) if values else None,
                       'SD':stdev(values) if len(values)>1 else None,'n_defined_folds':len(values)})
        for stage,key in [('POOLED_OOF','oof_metrics'),('TEST','test_metrics'),('TRAIN_REFIT_IN_SAMPLE','train_refit_metrics')]:
            m=data[key];metrics.append({'scenario':scenario,'origin':'HISTORICAL_ST2','stage':stage,**m})
            counts.append({'scenario':scenario,'stage':stage,'n':m['n'],'exact_correct':m['exact_rounded'],
                           'exact_wrong':m['n']-m['exact_rounded'],'exact_fraction':m['exact_rounded_fraction'],
                           'within_tolerance':m['within_tolerance_count'],'tolerance_fraction':m['within_tolerance_fraction'],
                           'tolerance_points':m['tolerance_points']})
        for f in data['folds']:
            folds.append({'scenario':scenario,'fold':f['fold'],'best_epoch':f['training']['best_epoch'],**f['metrics']})
            for r in f['training']['history']:
                history.append({'scenario':scenario,'fold':f['fold'],**{k:v for k,v in r.items() if k!='validation'},
                                **{'val_'+k:v for k,v in r['validation'].items()}})
        refit.extend({'scenario':scenario,**r} for r in data['refit_history'])
        configs.extend({'scenario':scenario,'field':k,'value':v} for k,v in data['cfg'].items())
        configs.append({'scenario':scenario,'field':'source_report_sha256','value':data['source_report_sha256']})
    guide=[{'field':'Status','value':'Hasil aktual S1/S2 ST2 yang diunggah dan direview; baseline historis, tidak dilatih ulang.'},
           {'field':'Target','value':'Satu Skor_Total guru per jawaban, 0–10; jumlah empat trait, bukan nilai per siswa.'},
           {'field':'Cakupan','value':'2688 aktif/2148 development/540TEST; dataset/split sama S3 ST2.'},
           {'field':'CV','value':'Mean aritmetika dari lima metrik fold, SD sampel. Pooled OOF dan TEST dipisahkan.'},
           {'field':'Normalisasi','value':'RMSE/MAE raw poin0–10; NRMSE/NMAE penuh dibagi10. Pearson/QWK/AC2 tidak dibagi.'},
           {'field':'Toleransi','value':'±0,7 raw adalah operasional, bukan tepat kategori/standar paper. Exact dan toleransi terpisah.'},
           {'field':'Privasi','value':'Hanya agregat, history dan konfigurasi. Tidak ada teks, identitas, prediksi individual, fitur atau bobot.'},
           {'field':'Pembanding','value':'Head/conditioning S1/S2/S3 berbeda; bukan ablasi encoder murni. Holdout lama eksploratif.'},
           {'field':'Source commit','value':payload['source_commit']},
           {'field':'Dataset SHA256','value':payload['dataset_sha256']},
           {'field':'Split SHA256','value':payload['split_sha256']}]
    tables={'Panduan':guide,'Metrik OOF TEST TRAIN':metrics,'CV Mean SD':cv,'CV Tiap Fold':folds,
            'History CV':history,'History Refit':refit,'Benar Salah':counts,'Konfigurasi':configs}
    book=Workbook();book.remove(book.active)
    for title,rows in tables.items():
        ws=book.create_sheet(title);keys=list(dict.fromkeys(k for r in rows for k in r));ws.append(keys)
        for r in rows:
            values=[]
            for key in keys:
                v=r.get(key)
                if isinstance(v,(dict,list,tuple)):v=json.dumps(v,ensure_ascii=False,allow_nan=False)
                if isinstance(v,float):assert math.isfinite(v)
                if isinstance(v,str) and v.startswith(('=','+','-','@')):v="'"+v
                values.append(v)
            ws.append(values)
        for c in ws[1]:c.font=Font(bold=True,color='FFFFFF');c.fill=PatternFill('solid',fgColor='23463D')
        ws.freeze_panes='C2';ws.auto_filter.ref=ws.dimensions
        for j,key in enumerate(keys,1):
            ws.column_dimensions[get_column_letter(j)].width=54 if key=='value' else 24
            for row in ws.iter_rows(min_row=2,min_col=j,max_col=j):
                if key=='value':row[0].alignment=Alignment(wrap_text=True,vertical='top')
                if 'fraction' in key or key.startswith(('NRMSE','NMAE','val_NRMSE','val_NMAE')):row[0].number_format='0.00%'
        if title=='CV Mean SD':
            for row in ws.iter_rows(min_row=2):
                if str(row[keys.index('metric')].value).startswith(('NRMSE','NMAE')):
                    for key in ['mean','SD']:row[keys.index(key)].number_format='0.00%'
    output=FOLDER/'Baseline_ST2_S1_S2_Agregat.xlsx';book.save(output);book.close()
    check=load_workbook(output,read_only=True,data_only=True)
    assert set(check.sheetnames)==set(tables)
    for sheet in check:
        for row in sheet.iter_rows(values_only=True):
            assert not any(isinstance(v,str) and ('AES-S' in v or 'row_id' in v or 'prediction_raw' in v) for v in row)
    check.close();print('Built aggregate baseline:',output)
    return output

if __name__=='__main__':build()
