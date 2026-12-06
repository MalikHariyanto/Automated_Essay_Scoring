"""Reproduce the export-only KeyError and verify text-only sheets need no predictions."""
import ast
import os
import subprocess
import tempfile
from pathlib import Path

os.environ.update(USE_TF='0', USE_FLAX='0', HF_HOME='/tmp/workbook-fix-qa-hf')
import pandas as pd
import numpy as np
from openpyxl import load_workbook
import skripsi_e48_final as original
import e48_dual_rubric as dual
import dual_three as three

ROOT=Path(__file__).resolve().parents[1]


def run():
    excluded=pd.DataFrame([{'ID_Jawaban':'pending1','Jawaban':'pending text one','Alasan':'pending zero'},
                           {'ID_Jawaban':'pending2','Jawaban':'pending text two','Alasan':'pending zero'}])
    sample={'Jawaban':'example scored answer'}
    for index,name in enumerate(original.OUTPUT_NAMES[:4]):
        sample.update({name+'_prediksi':np.float64(1.25),name+'_kategori':1,
                       name+'_error':np.float64(.25),name+'_benar':index!=0})
    prediction=pd.DataFrame([sample])
    partial=pd.DataFrame([{'Jawaban':'inspection only','isi_benar':False}])
    # Exercise exactly the former condition, using the published faulty function.
    source=subprocess.check_output(['git','show','770896aa917a84ecb3019f0463056b04f97b898a:scripts/skripsi_e48_final.py'],cwd=ROOT).decode()
    function=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='write_workbook')
    ns=dict(original.__dict__)
    exec(compile(ast.Module(body=[function],type_ignores=[]),'published formatter','exec'),ns)
    with tempfile.TemporaryDirectory(prefix='workbook-exclusion-') as folder:
        try:ns['write_workbook'](Path(folder)/'old.xlsx',{'Pengecualian Label':excluded})
        except KeyError as error:assert error.args==('isi_benar',)
        else:raise AssertionError('Original bug did not reproduce')
        for module in [original,dual,three]:
            path=Path(folder)/(module.__name__+'.xlsx')
            module.write_workbook(path,{'Pengecualian Label':excluded,'Prediksi per Jawaban':prediction,'Inspeksi':partial})
            book=load_workbook(path,data_only=True)
            pending=book['Pengecualian Label']
            assert pending.max_row==3
            assert [r[1].value for r in pending.iter_rows(min_row=2)]==['pending text one','pending text two']
            assert not pending['B2'].font.bold
            pred=book['Prediksi per Jawaban'];headers={c.value:c.column for c in pred[1]}
            assert pred.cell(2,headers['isi_benar']).value is False
            assert pred.cell(2,headers['isi_prediksi']).value==1.25
            assert pred.cell(2,headers['isi_prediksi']).font.bold
            assert pred.cell(2,headers['Jawaban']).font.bold
            assert not pred.cell(2,headers['organisasi_prediksi']).font.bold
            assert book['Inspeksi']['B2'].value is False
            book.close()
    print('PASS original isi_benar error reproduced; all three formatters preserve exclusions and red prediction highlighting')


if __name__=='__main__':run()
