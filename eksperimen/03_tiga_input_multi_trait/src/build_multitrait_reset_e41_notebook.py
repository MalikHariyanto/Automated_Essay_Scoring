"""Build E41 as the controlled zero-CE ablation of E40."""
import hashlib
import json
from pathlib import Path
from build_multitrait_reset_e40_notebook import BASE, GROUP, ROOT, NAME as SOURCE_NAME
from build_multitrait_reset_e29_notebook import snapshot

NAME = 'AES_Reset_E41_S3_Distribusi_MSE_T4.ipynb'
MARKER = '__RESET_E41_CODE_SHA256__'
INTRO = '''# E41 · Head distribusi tetap, CE dinonaktifkan

Satu perubahan training dari E40: DISTRIBUTION_CE_WEIGHT=0.0, bukan0.02.
Loss aktif adalah MSE ternormalisasi berbobot E37. CE tetap dihitung sebagai
DIAGNOSTIK, kontribusi terhadap objective dan gradien nol. Head/peluang kategori,
expected score, arsitektur, bobot awal/RNG, optimizer, LR, EMA, dropout, split,
seed, threshold kategori dan pemilihan checkpoint A/B identik E40.

Hipotesis: membuang CE mungkin memperbaiki RMSE/Isi tanpa menghilangkan
manfaat head distribusi. Bisa juga QWK turun; ini eksperimen, bukan janji.
E40B mean RMSE0,416817/QWK0,526121, joint51,31%; E37B0,416826/0,512882.
Bandingkan A dengan A, B dengan B; jangan menganggap perubahan kecil signifikan.

Pilih T4, Run all, hubungkan Drive dan pilih dataset yang sama, unggah Excel
Rubrik_AES_Guru_E35.xlsx. Upload ulang rubrik tetap aktif; hanya sheet Rubrik.
Lima fold seed45–49, maksimal25epoch/patience5. Tanpa refit/test/HPO/oversampling.
Progres per fold; cache/folder E41 terpisah, jangan memakai bobot E40 sebagai resume.
ZIP Hasil_AES_Reset_E41_Validasi_04_05.zip memuat Excel04/05+manifest seperti E40.
Loss Distribusi menunjukkan CE diagnostik dan kontribusi0, perbandingan E40
serta E37/E39 tersedia. Tidak ada dashboard baru atau perubahan label.

Koefisien nol adalah ablasi lokal, bukan rekomendasi optimum paper. Referensi
langsung mekanisme distribusi yang memenuhi filter5tahun/ScopusQ1–Q3/SINTA1–2
belum terverifikasi. Jangan klaim semua teknologi memenuhi filter atau hasil
GPU sudah tersedia. Target RMSE relatif0,1 tetap sasaran, bukan jaminan.
'''


def build():
    base=BASE.parent/SOURCE_NAME;raw=base.read_bytes();n=json.loads(raw)
    old=n['metadata']['aes_standalone']['code_sha256']
    ref=json.loads((GROUP/'output/checkpoints/E40.json').read_text())
    folds=[r for r in ref['tables']['Pilihan Checkpoint'] if r['pilihan']=='B']
    for i,c in enumerate(n['cells']):
        role=c['metadata'].get('aes_multitrait_role')
        s=c['source'].replace(old,MARKER)
        if role not in ['rubric_settings','rubric_validation','rubric_bge_execute']:
            s=s.replace('E40','E41').replace('e40','e41')
        if i==0:s=INTRO
        elif role=='hyperparameters':
            s=s.replace('DISTRIBUTION_CE_WEIGHT = 0.02','DISTRIBUTION_CE_WEIGHT = 0.0')
            s=s.replace('E41 mengubah output head dan menambah CE.', 'E41 mempertahankan head E40 dan menonaktifkan CE.')
        elif role=='prepare':
            s=s.replace('output = run_folder(cfg, bundle)',f"E40_REFERENCE = {snapshot('E40')!r}\nE40_FOLD_REFERENCE = {folds!r}\noutput = run_folder(cfg, bundle)")
        elif role=='validation_report':
            s=s.replace("('E39', E39_REFERENCE, E39_FOLD_REFERENCE)]", "('E39', E39_REFERENCE, E39_FOLD_REFERENCE), ('E40', E40_REFERENCE, E40_FOLD_REFERENCE)]")
        elif role=='final_report':
            s=s.replace("        print(f'ZIP validasi A/B", "        display(sheets['E41 vs E40 per Trait'].round(4))\n        display(sheets['E41 vs E40 per Fold'].round(4))\n        print(f'ZIP validasi A/B")
        c['source']=s;c['id']=f'reset-e41-{i}'
        if c['cell_type']=='code':c['outputs']=[];c['execution_count']=None
    fp=hashlib.sha256('\n'.join(c['source'] for c in n['cells'] if c['cell_type']=='code').encode()).hexdigest()
    for c in n['cells']:
        c['source']=c['source'].replace(MARKER,fp)
        if c['cell_type']=='code':compile(c['source'],c['id'],'exec')
    n['metadata']['colab']['name']=NAME
    n['metadata']['aes_standalone']={'code_sha256':fp,'base':base.relative_to(ROOT).as_posix(),'base_sha256':hashlib.sha256(raw).hexdigest(),'experiment':'Reset_E41_S3_PerTrait_EMA_RubricAttention'}
    data=json.dumps(n,ensure_ascii=False,indent=1)+'\n'
    for folder in [BASE.parent,GROUP/'notebooks']:(folder/NAME).write_text(data)
    (GROUP/'src'/Path(__file__).name).write_text(Path(__file__).read_text())

if __name__=='__main__':build()
