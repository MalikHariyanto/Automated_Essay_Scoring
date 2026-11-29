"""E35 architecture with a lower LR for rubric modules; paired T4 references."""
import hashlib
import json
from build_multitrait_reset_e35_notebook import BASE, GROUP, ROOT, NAME as SOURCE_NAME
from build_multitrait_reset_e29_notebook import snapshot, replace
from build_multitrait_reset_e36_notebook import RUNTIME_CHECK

NAME = 'AES_Reset_E37_S3_Rubric_LR3e5_T4.ipynb'
MARKER = '__RESET_E37_CODE_SHA256__'
INTRO = """# E37 · Jalur rubrik dengan learning rate lebih kecil

Tujuan tetap empat trait, RMSE rendah, Pearson/QWK/AC2 dan prediksi kategori
lebih baik, terutama kestabilan fold2/4/5. Perubahan utama dari E35 hanya LR
query/key/residual rubrik: 1e-4 → 3e-5. Hipotesisnya pembaruan lebih pelan dapat
mengurangi gangguan antarfold. Ini pilot lokal, bukan angka optimum dari paper.

Model, inisialisasi, loss MSE, EMA, LR encoder5e-6 dan modul lama1e-4 tetap.
Tidak menambah ordinal loss, tidak mengubah threshold, label, split atau seed.
Lima fold seed dasar44/fit45–49, maksimal25epoch, patience5, checkpoint A/B sama.
E36 adalah kontrol T4 tanpa rubrik; E35 T4 adalah pembanding LR rubrik1e-4.
Satu run per konfigurasi belum membuktikan signifikansi atau optimum global.

Pilih T4, Run all, hubungkan Drive/dataset dan unggah Rubrik_AES_Guru_E35.xlsx.
Upload ulang rubrik aktif; hanya sheet Rubrik dibaca. File rubric yang sama
harus dipakai agar pembandingan LR dapat dinilai. Folder/cache fold E37 terpisah.
Dtype AMP aktual dan GradScaler dicatat mengikuti kebijakan E35/E36.

Progres tampil per fold. ZIP Hasil_AES_Reset_E37_Validasi_04_05.zip memuat
Excel04/05, manifest, empat metrik per trait, ketepatan kategori, balanced
accuracy, empat trait benar sekaligus dan perbandingan E35/E36 per fold.
Tidak refit/test. Belum ada hasil E37; target70–80% tiap trait belum dijamin.

TRATES2025 memberi ide fitur rubrik; kuartilnya belum terverifikasi.
https://aclanthology.org/2025.findings-acl.1054/
Bischl dkk.2023 membahas praktik HPO, bukan nilai LR ini.
https://doi.org/10.1002/widm.1484
Jangan mengklaim seluruh filter literatur atau angka optimal telah terpenuhi.
"""


def build():
    base = BASE.parent / SOURCE_NAME
    raw = base.read_bytes(); notebook = json.loads(raw)
    old = notebook['metadata']['aes_standalone']['code_sha256']
    control = json.loads((BASE.parent/'AES_Reset_E36_S3_PerTrait_EMA_T4_Control.ipynb').read_text())
    fit = next(c['source'] for c in control['cells'] if c['metadata'].get('aes_multitrait_role')=='definition:fit')
    fold_refs = {r:[x for x in json.loads((GROUP/f'output/checkpoints/{r}.json').read_text())['tables']['Pilihan Checkpoint'] if x['pilihan']=='B'] for r in ['E35','E36']}
    for index,c in enumerate(notebook['cells']):
        role = c['metadata'].get('aes_multitrait_role')
        s = ''.join(c['source']).replace(old, MARKER)
        if role not in ['rubric_settings','rubric_validation','rubric_bge_execute']:
            s = s.replace('E35','E37').replace('e35','e37')
        if index==0:s=INTRO
        elif role=='prepare':
            s=RUNTIME_CHECK.replace('E36','E37')+'\n'+s
            s=s.replace("'runtime': runtime_information(),", "'runtime': runtime_information(), 'rubric_lr': 3e-5,")
            refs='\n'.join(f'{r}_REFERENCE = {snapshot(r)!r}\n{r}_FOLD_REFERENCE = {fold_refs[r]!r}' for r in ['E35','E36'])
            s=s.replace('output = run_folder(cfg, bundle)',refs+"\nif any(ref['split_sha256'] != manifest['split_sha256'] or ref['seed'] != cfg['seed'] for ref in (E35_REFERENCE, E36_REFERENCE)):\n    raise ValueError('Split/seed pembanding E35/E36 tidak cocok.')\noutput = run_folder(cfg, bundle)")
        elif role=='definition:optimizer_groups':
            s=replace(s,{
                "'pooling_norm': []}":"'pooling_norm': [], 'rubric': []}",
                "        elif name.startswith('head.'):":"        elif name.startswith(('head.rubric_queries.', 'head.rubric_key.', 'head.rubric_residuals.')):\n            group = 'rubric'\n        elif name.startswith('head.'):",
                "'pooling_norm': cfg['s3_layers_lr']}":"'pooling_norm': cfg['s3_layers_lr'], 'rubric': cfg['rubric_lr']}",
            })
        elif role=='definition:fit':s=fit
        elif role=='validation_report':
            extra="""    for label, reference, baseline_rows in [('E35', E35_REFERENCE, E35_FOLD_REFERENCE), ('E36', E36_REFERENCE, E36_FOLD_REFERENCE)]:
        if final:
            worksheets[f'E37 vs {label} per Trait'] = compare_reference(worksheets, reference)
        baseline = pd.DataFrame(baseline_rows).rename(columns={'RMSE': f'{label} RMSE', 'macro_QWK': f'{label} macro QWK', 'epoch': f'{label} epoch'})
        paired_runtime = observed.merge(baseline, on='fold', suffixes=('', '_reference'), validate='one_to_one')
        paired_runtime['delta RMSE'] = paired_runtime['E37 RMSE'] - paired_runtime[f'{label} RMSE']
        paired_runtime['delta macro QWK'] = paired_runtime['E37 macro QWK'] - paired_runtime[f'{label} macro QWK']
        worksheets[f'E37 vs {label} per Fold'] = paired_runtime.drop(columns=['pilihan_reference'])
"""
            s=s.replace('    export_excel_zip(path, {',extra+'    export_excel_zip(path, {')
            s=s.replace("            'Konfigurasi': pd.DataFrame", "            'Runtime AMP': pd.DataFrame([{'fold': number, **{k: row[k] for k in ('epoch','amp_dtype','gpu_name','bf16_supported','grad_scaler_enabled','amp_skipped_steps')}} for number,result in sorted(fold_results.items()) for row in result['training']['history']]),\n            'Konfigurasi': pd.DataFrame")
        elif role=='final_report':
            s=s.replace("        print(f'ZIP validasi A/B", "        display(sheets['E37 vs E35 per Trait'].round(4))\n        display(sheets['E37 vs E36 per Trait'].round(4))\n        display(sheets['E37 vs E35 per Fold'].round(4))\n        display(sheets['E37 vs E36 per Fold'].round(4))\n        print(f'ZIP validasi A/B")
        c['source']=s;c['id']=f'reset-e37-{index}'
    fp=hashlib.sha256('\n'.join(c['source'] for c in notebook['cells'] if c['cell_type']=='code').encode()).hexdigest()
    for c in notebook['cells']:
        c['source']=c['source'].replace(MARKER,fp)
        if c['cell_type']=='code':compile(c['source'],c['id'],'exec')
    notebook['metadata']['colab']['name']=NAME
    notebook['metadata']['aes_standalone']={'code_sha256':fp,'base':base.relative_to(ROOT).as_posix(),'base_sha256':hashlib.sha256(raw).hexdigest(),'experiment':'Reset_E37_S3_PerTrait_EMA_RubricAttention'}
    content=json.dumps(notebook,ensure_ascii=False,indent=1)+'\n'
    for folder in [BASE.parent,GROUP/'notebooks']:(folder/NAME).write_text(content)

if __name__=='__main__':build()
