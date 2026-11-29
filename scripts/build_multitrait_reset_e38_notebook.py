"""E38: faster rubric queries/residuals for language only, preserving E37."""
import hashlib
import json
from build_multitrait_reset_e37_notebook import BASE,GROUP,ROOT,NAME as SOURCE_NAME
from build_multitrait_reset_e29_notebook import snapshot,replace

NAME='AES_Reset_E38_S3_Rubric_LR_PerTrait_T4.ipynb'
MARKER='__RESET_E38_CODE_SHA256__'
INTRO="""# E38 · Learning rate rubrik khusus kebahasaan

E37 membaik dari E35 pada RMSE dan QWK rata-rata. Organisasi/mekanik naik
empat metrik tetapi kebahasaan turun empat metrik. E38 menguji satu perubahan:
query dan residual rubrik kebahasaan memakai LR1e-4, menggantikan3e-5 di E37.
Query/residual tiga trait lain dan key yang dipakai bersama tetap3e-5.
Parameter model tidak bertambah. Ini melatih S3 baru dengan arsitektur E37.

Hipotesis lokal: kebahasaan membutuhkan pembaruan modul lebih cepat sementara
trait lain mendapat manfaat LR kecil. Angka berasal dari pilot E35/E37, bukan
angka optimum yang dikutip paper. Shared key dan encoder tetap berinteraksi
antartrait, sehingga hasil kebahasaan E35 tidak otomatis dapat direplikasi.
Tidak mencampur prediksi lama atau memilih parameter menurut nomor fold.

Pilih T4, Run all, hubungkan Drive/dataset semi-final, unggah
Rubrik_AES_Guru_E35.xlsx yang sama. Upload ulang aktif; XLSX hanya sheet Rubrik.
LR encoder5e-6, modul lama1e-4, MSE/EMA/dropout/seed44/split tetap E37.
Lima fold seed45–49, maksimal25epoch/patience5. Tidak refit/test.

ZIP Hasil_AES_Reset_E38_Validasi_04_05.zip berisi Excel04/05 dan manifest.
Bandingkan E37 sebagai kontrol perubahan LR; E35 dan E36 T4 tetap tersedia.
Empat metrik, accuracy kategori, balanced accuracy, joint exact-match, skor
rendah, Runtime AMP dan Pembagian LR dicatat. Tujuan tetap RMSE rendah dan
prediksi lebih tepat di semua trait, khususnya fold2/4/5. Hasil belum tersedia.

TRATES2025 memberi konteks fitur rubrik; kuartil belum terverifikasi.
https://aclanthology.org/2025.findings-acl.1054/
Bischl2023 mendukung prosedur HPO umum, bukan nilai LR ini.
https://doi.org/10.1002/widm.1484
Target70–80% isi dan peningkatan empat metrik belum dijamin.
"""


def build():
    base=BASE.parent/SOURCE_NAME;raw=base.read_bytes();n=json.loads(raw)
    old=n['metadata']['aes_standalone']['code_sha256']
    ref=json.loads((GROUP/'output/checkpoints/E37.json').read_text())
    folds=[r for r in ref['tables']['Pilihan Checkpoint'] if r['pilihan']=='B']
    for i,c in enumerate(n['cells']):
        role=c['metadata'].get('aes_multitrait_role');s=c['source'].replace(old,MARKER)
        if role not in ['rubric_settings','rubric_validation','rubric_bge_execute']:
            s=s.replace('E37','E38').replace('e37','e38')
        if i==0:s=INTRO
        elif role=='prepare':
            s=s.replace("'rubric_lr': 3e-5,", "'rubric_lr': 3e-5, 'rubric_language_lr': 1e-4,")
            s=s.replace('output = run_folder(cfg, bundle)', f"E37_REFERENCE = {snapshot('E37')!r}\nE37_FOLD_REFERENCE = {folds!r}\nif E37_REFERENCE['split_sha256'] != manifest['split_sha256'] or E37_REFERENCE['seed'] != cfg['seed']:\n    raise ValueError('Split/seed E37 harus sama.')\noutput = run_folder(cfg, bundle)")
        elif role=='definition:optimizer_groups':
            s=replace(s,{
                "'rubric': []}":"'rubric': [], 'rubric_language': []}",
                '    for name, parameter in model.named_parameters():':
                    "    language = next(i for i, (trait, *_) in enumerate(TRAITS) if trait == 'kebahasaan')\n    language_prefixes = (f'head.rubric_queries.{language}.', f'head.rubric_residuals.{language}.')\n    for name, parameter in model.named_parameters():",
                "        elif name.startswith(('head.rubric_queries.'":
                    "        elif name.startswith(language_prefixes):\n            group = 'rubric_language'\n        elif name.startswith(('head.rubric_queries.'",
                "'rubric': cfg['rubric_lr']}":"'rubric': cfg['rubric_lr'], 'rubric_language': cfg['rubric_language_lr']}",
            })
        elif role=='definition:fit':
            s=replace(s,{
                "'optimizer_learning_rates': learning_rates,":
                    "'optimizer_learning_rates': learning_rates,\n            'optimizer_group_counts': {g['name']: sum(p.numel() for p in g['params']) for g in groups},",
            })
        elif role=='validation_report':
            s=s.replace("('E36', E36_REFERENCE, E36_FOLD_REFERENCE)]", "('E36', E36_REFERENCE, E36_FOLD_REFERENCE), ('E37', E37_REFERENCE, E37_FOLD_REFERENCE)]")
            s=s.replace("            'Konfigurasi': pd.DataFrame", "            'Pembagian LR': pd.DataFrame([{'fold': number, 'group': group, 'learning_rate': lr, 'parameters': result['training']['optimizer_group_counts'][group]} for number,result in sorted(fold_results.items()) for group,lr in result['training']['optimizer_learning_rates'].items()]),\n            'Konfigurasi': pd.DataFrame")
        elif role=='final_report':
            s=s.replace("        print(f'ZIP validasi A/B", "        display(sheets['E38 vs E37 per Trait'].round(4))\n        display(sheets['E38 vs E37 per Fold'].round(4))\n        print(f'ZIP validasi A/B")
        c['source']=s;c['id']=f'reset-e38-{i}'
    fp=hashlib.sha256('\n'.join(c['source'] for c in n['cells'] if c['cell_type']=='code').encode()).hexdigest()
    for c in n['cells']:
        c['source']=c['source'].replace(MARKER,fp)
        if c['cell_type']=='code':compile(c['source'],c['id'],'exec')
    n['metadata']['colab']['name']=NAME
    n['metadata']['aes_standalone']={'code_sha256':fp,'base':base.relative_to(ROOT).as_posix(),'base_sha256':hashlib.sha256(raw).hexdigest(),'experiment':'Reset_E38_S3_PerTrait_EMA_RubricAttention'}
    data=json.dumps(n,ensure_ascii=False,indent=1)+'\n'
    for folder in [BASE.parent,GROUP/'notebooks']:(folder/NAME).write_text(data)

if __name__=='__main__':build()
