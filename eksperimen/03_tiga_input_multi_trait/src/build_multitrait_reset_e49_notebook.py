"""Build a self-contained CPU Colab notebook; no Torch, encoders or training."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
GROUP=ROOT/'eksperimen/03_tiga_input_multi_trait'
NAME='AES_Reset_E49_S3_Kalibrasi_Ambang_CPU.ipynb'
MARKER='__E49_CODE_SHA256__'


def build():
    base=json.loads((ROOT/'notebooks/multitrait_reset/AES_Reset_E47_S1S2S3_MultiTrait_Total_GPU.ipynb').read_text())
    source='\n'.join(''.join(c['source']) for c in base['cells'] if c['cell_type']=='code')
    definitions={n.name:n for n in ast.parse(source).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    cells=[]
    def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(keepends=True)})
    def code(s,role):
        compile(s,role,'exec');cells.append({'cell_type':'code','metadata':{'aes_multitrait_role':role},
                                'source':s.splitlines(keepends=True),'outputs':[],'execution_count':None})
    md('''# E49 · S3 · kalibrasi ambang kategori · CPU

Lanjutan hasil E48, **tanpa training encoder, tanpa GPU dan tanpa CV model ulang**.
Dataset/rubrik otomatis dari GitHub dengan revisi/checksum terkunci. ZIP hasil
E48 tetap privat: pakai Drive bila ada, upload sekali bila belum ada/ambigu.
Gunakan runtime CPU; GPU tidak mempercepat penulisan workbook ini secara berarti.

S3 dan kelima skor mentah tetap. Hanya aturan kategori Organisasi/Kebahasaan/
Mekanik diganti dari1,50 menjadi ambang tersendiri. Isi, head subtotal, jumlah
trait mentah dan total100 tetap. E49 bukan model yang belajar fitur baru.

**Pemilihan:** maksimum QWK per trait dari OOF development model TERPILIH E48,
semua ambang lokal1,01–1,99 berjarak0,01 termasuk kontrol1,50. Tie memilih yang
paling dekat1,50, lalu ambang lebih rendah. Skor tepat di ambang menjadi1.
Grid ditetapkan sebelum test; bukan nilai optimal yang dikutip paper.

OOF digunakan untuk FITTING kalibrator, bukan validasi independen E49. Test
E47/E48 sudah pernah dilihat, jadi perbandingan holdout yang sama eksploratif.
Tidak menjanjikan QWK0,9/RMSE0,1. RMSE/Pearson mentah wajib tetap sama;
kenaikan agreement dari keputusan kategori dilaporkan terpisah.
''')
    md('## 1 · Setup ringan\nJalankan dari atas. Tidak menginstal Torch atau mengunduh model pretrained.')
    code('''import sys, subprocess
from importlib import metadata
from packaging.requirements import Requirement
requirements=['openpyxl>=3.1,<4']
install=[]
for text in requirements:
    req=Requirement(text)
    try: installed=metadata.version(req.name)
    except metadata.PackageNotFoundError: installed=None
    if installed is None or not req.specifier.contains(installed):install.append(text)
if install:subprocess.check_call([sys.executable,'-m','pip','install','--quiet',*install])
''','dependency_setup')
    code('''import io, json, math, hashlib, unicodedata, zipfile, warnings, re
from pathlib import Path
from dataclasses import dataclass
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import cohen_kappa_score
from openpyxl import Workbook, load_workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from IPython.display import display
TRAITS=(('isi','Skor_Isi',1,4),('organisasi','Skor_Organisasi',1,2),
        ('kebahasaan','Skor_Tata_Bahasa',1,2),('mekanik','Skor_Mekanik',1,2))
E49_CODE_SHA256='''+repr(MARKER)+'\n','imports')
    md('## 2 · Pengaturan\nBiarkan path kosong untuk sumber otomatis. ZIP E48 dicari pada inputs E49 dan runs E48 di Drive.')
    code('''from google.colab import drive, files
drive.mount('/content/drive')
ROOT_DRIVE=Path('/content/drive/MyDrive/AES/E49')
INPUT_DIR=ROOT_DRIVE/'inputs'
INPUT_DIR.mkdir(parents=True,exist_ok=True)
DATASET_PATH=''
RUBRIC_PATH=''
E48_RESULTS_PATH=''
THRESHOLD_GRID=[round(x/100,2) for x in range(101,200)]
EVALUATE_TEST=True
''','settings')
    md('## 3 · Pemeriksaan sumber, metrik dan ekspor\nFungsi pendukung berjalan langsung di cell, tanpa worker tersembunyi.')
    names='clean digest dump Bundle split_rubric_sections rubric_excel_descriptors read_rubric_descriptors gwet_ac2 excel_value write_excel export_excel_zip identity read_joint_data make_joint_split raw_joint_targets'.split()
    code('\n\n'.join(('@dataclass\n' if n=='Bundle' else '')+ast.get_source_segment(source,definitions[n]) for n in names),'source_support')
    runtime=(ROOT/'scripts/reset_e49_threshold.py').read_text()
    nodes=list(ast.parse(runtime).body);parts=[[],[],[]]
    for node in nodes:
        if isinstance(node,ast.Expr) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str):continue
        name=getattr(node,'name','');part=0
        if name in ['nearest_category','binary_category','category_metrics','fit_thresholds','lock_thresholds','verify_seal']:part=1
        if name in ['load_test_after_lock','apply_thresholds','evaluate_frame','export_e49']:part=2
        parts[part].append(ast.get_source_segment(runtime,node))
    for title,role,part in zip(['Baca ZIP E48 dan cocokkan dengan sumber','Fit dan kunci ambang dari development','Evaluasi dan penggunaan ambang'],
                              ['reference_helpers','threshold_helpers','report_helpers'],parts):
        md('## '+title);code('\n\n'.join(part),role)
    helpers=(ROOT/'scripts/e48_inputs.py').read_text().replace('e48_public_input','e49_public_input').replace('e48_private_archive','e49_private_archive').replace('read_e47_archive','read_e48_archive').replace('E47','E48').replace('e47-upload','e48-upload').replace('E47_RESULTS_PATH','E48_RESULTS_PATH')
    code(helpers,'input_helpers')
    md('## 4 · Ambil dataset/rubrik GitHub dan ZIP E48\nSumber lengkap yang dipakai E48 dipertahankan agar label/ID/split/hash cocok. Dataset ringkas satu sheet untuk penyajian tidak menggantikan sumber eksperimen ini.')
    code('''PUBLIC_ROOT='https://raw.githubusercontent.com/MalikHariyanto/Automated_Essay_Scoring/8f1fd236b9b53dd08e0547914dc39bb1ab312e79/'
DATASET_SHA256='9889f3e4046a87af89a2477648016fbf1ccb41051054cde45e55b152d4b341ad'
RUBRIC_SHA256='5e36066dfa31d8b158bd54a14211046099ea752ef6f1156866f4c6a34ecf87e3'
dataset_path=e49_public_input(DATASET_PATH,'Dataset_AES_4Sekolah.xlsx',
    PUBLIC_ROOT+'datasets/penelitian/Dataset_AES_4Sekolah.xlsx',DATASET_SHA256)
rubric_path=e49_public_input(RUBRIC_PATH,'Rubrik_AES_Guru_E35.xlsx',
    PUBLIC_ROOT+'eksperimen/03_tiga_input_multi_trait/rubrik/Rubrik_AES_Guru_E35.xlsx',RUBRIC_SHA256,allow_custom=True)
archive_path=e49_private_archive(E48_RESULTS_PATH)
reference=read_e48_archive(archive_path)
bundle=read_joint_data(dataset_path,DATASET_SHA256)
rubric_texts=rubric_excel_descriptors(rubric_path.read_bytes())
_,rubric_hash=read_rubric_descriptors(None,'Rubrik guru unggahan; SHA256:'+digest(rubric_path),rubric_texts)
split=validate_reference(reference,bundle,rubric_hash)
oof=validate_prediction_frame(reference['oof'],bundle,split['development'],reference['candidate'],'OOF')
reference['oof']=oof
RUN_ID=identity({'code':E49_CODE_SHA256,'source':reference['archive_sha256'],
                 'dataset':DATASET_SHA256,'rubric':rubric_hash,'grid':THRESHOLD_GRID})[:20]
output=ROOT_DRIVE/'runs'/RUN_ID
output.mkdir(parents=True,exist_ok=True)
print('Model sumber:',reference['candidate'])
print('OOF untuk FIT kalibrator:',len(oof),'jawaban; test belum dibaca untuk kalibrasi.')
print('Folder hasil:',output)
''','prepare')
    md('## 5 · Fit ambang dan kunci\nTabel berikut merupakan hasil fitting development. Pemilihan memaksimalkan QWK; recall1/2 dan balanced accuracy dilaporkan agar trade-off terlihat.')
    code('''selected,search=fit_thresholds(oof,THRESHOLD_GRID)
seal=lock_thresholds(reference,selected,THRESHOLD_GRID,rubric_hash,output)
display(selected)
print('Ambang terkunci:',output/'thresholds_locked.json')
oof_eval=evaluate_frame(oof,seal,'OOF_CALIBRATOR_FIT')
cv_zip=export_e49(reference,seal,selected,search,oof_eval,None,output)
print('Cadangan hasil fitting:',cv_zip)
display(oof_eval['summary'])
''','fit_lock')
    md('## 6 · Perbandingan test setelah penguncian\nAmbang tidak dipilih/diubah memakai test. Test sama dengan E48 dan sudah ditinjau dalam penelitian, sehingga hasilnya eksploratif. Set EVALUATE_TEST=False di pengaturan untuk hanya fitting development.')
    code('''test_eval=None
if EVALUATE_TEST:
    test_frame=load_test_after_lock(reference,bundle,split,seal,output,archive_path)
    test_eval=evaluate_frame(test_frame,seal,'TEST_EXPLORATORY')
    display(test_eval['metrics'])
    display(test_eval['summary'])
    display(test_eval['confusion'])
    print('RMSE/Pearson mentah sama persis; hanya kategori tiga trait biner yang dapat berubah.')
else:
    print('Test dilewati. Hasil hanya fitting kalibrator development.')
''','test')
    md('## 7 · Simpan dan unduh hasil\nZIP berisi workbook04 evaluasi/prediksi dan05 kalibrasi/ambang/grid/split. JSON ambang disimpan terpisah di Drive. Isi soal/jawaban tidak diekspor ke workbook hasil; ID/skor individual tetap privat.')
    code('''verify_seal(seal,output,archive_path)
result_zip=export_e49(reference,seal,selected,search,oof_eval,test_eval,output)
print('Hasil tersimpan:',result_zip)
files.download(str(result_zip))
''','export')
    md('## 8 · Terapkan pada prediksi baru E48 (opsional)\nE49 menerima Excel berisi empat kolom isi_prediksi, organisasi_prediksi, kebahasaan_prediksi, mekanik_prediksi. Skor guru tidak diperlukan. Untuk teks baru, jalankan model E48 terlebih dahulu; E49 ini hanya menerapkan ambang, bukan menggantikan encodernya.')
    code('''NEW_PREDICTIONS_PATH=''
if NEW_PREDICTIONS_PATH:
    verify_seal(seal,output,archive_path)
    raw_new=pd.read_excel(NEW_PREDICTIONS_PATH)
    calibrated_new=apply_thresholds(raw_new,seal)
    new_path=output/'Kategori_Prediksi_Baru_E49.xlsx'
    write_excel(new_path,{'Kategori':calibrated_new},{'calibration_sha256':seal['sha256'],
                'parent_model':seal['parent_model'],'raw_scores_changed':False})
    display(calibrated_new)
    files.download(str(new_path))
else:
    print('Opsional: isi path Excel prediksi mentah E48, lalu jalankan ulang hanya cell ini.')
''','new_predictions')
    md('''## Referensi dan batas klaim

PaSTO-GNN2026, DOI https://doi.org/10.3389/frai.2026.1842542, memberi ide mapping
skor/rounding berdasarkan validation. E49 adalah adaptasi lokal ambang pertrait,
bukan replikasi CORAL atau paperholistik tersebut. Bukti venueQ1SJR2025 bukan
verifikasi indeks artikel/kuartil2026. Grid0,01 dan objectiveQWK/tiebreak lokal.

Tidak ada fit model, pelatihan kelas minoritas, lossCE atau normalisasibaru.
Kalibrasi keputusan bisa menukar falsepositive/negative; lebih banyak skor1
bukan bukti lebih baik. QWK/recall/accuracy harus dibaca bersama. OOF yang
memilihambang adalah datafit, testlama bersifat eksploratif; konfirmasi siswa
baru/nested calibration diperlukan untuk klaim generalisasi independen.
''')
    fingerprint=hashlib.sha256('\n'.join(''.join(c['source']) for c in cells if c['cell_type']=='code').encode()).hexdigest()
    for i,c in enumerate(cells):
        c['id']=f'e49-{i:03d}';c['source']=[s.replace(MARKER,fingerprint) for s in c['source']]
    n={'nbformat':4,'nbformat_minor':5,'cells':cells,'metadata':{
        'colab':{'name':NAME,'provenance':[]},'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'aes_standalone':{'experiment':'Reset_E49_ThresholdCalibration','code_sha256':fingerprint,
                          'parent_E48_training_code':'b5a26666ba7cdb11c190ee832f556e74be3ec06ccb7fe8043b48c6c9c5f66be0'}}}
    data=json.dumps(n,ensure_ascii=False,indent=1)+'\n'
    for folder in [ROOT/'notebooks/multitrait_reset',GROUP/'notebooks']:(folder/NAME).write_text(data)
    for path in [Path(__file__),ROOT/'scripts/reset_e49_threshold.py']:(GROUP/'src'/path.name).write_text(path.read_text())
    print(NAME,len(cells),'cells',fingerprint)


if __name__=='__main__':build()
