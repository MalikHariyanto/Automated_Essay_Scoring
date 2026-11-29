"""Build the E31-controlled E36 ablation without inter-trait attention."""

import hashlib
import json

from build_multitrait_reset_e31_notebook import BASE, GROUP, ROOT, NAME as SOURCE_NAME, replace
from build_multitrait_reset_e29_notebook import snapshot

NAME = 'AES_Reset_E36_S3_PerTrait_EMA_T4_Control.ipynb'
EXPERIMENT = 'Reset_E36_S3_PerTrait_EMA_T4_Control'
MARKER = '__RESET_E36_CODE_SHA256__'

INTRO = """# E36 · Kontrol E31 pada Tesla T4

E35 selesai lima fold dengan T4, sedangkan kontrol E31 sebelumnya memakai L4.
Ulangi resep E31 pada T4 untuk membandingkan runtime lebih sepadan. Ini bukan
teknologi baru atau pencarian seed. Model E31, ScalarMix per trait, attention
soal/jawaban dan antartrait, EMA, MSE, LR5e-6/1e-4, split, seed dasar44 tetap.
Lima fold seed45–49; maksimum25epoch, patience5 dan checkpoint A/B tetap.
Tidak memakai jalur rubrik E35 dan tidak meminta upload file rubrik.

Pilih Tesla T4 lalu Run all. Hubungkan Drive/dataset semi-final yang sama.
GPU diperiksa sebelum training; versi pustaka ditampilkan dibanding runtime
E35. Perbedaan versi perlu dicatat, bukan diperbaiki dengan mengganti Torch
secara otomatis. Catat dtype AMP aktual, dukungan BF16, GradScaler dan langkah
AMP yang dilewati per epoch. Pemilihan dtype tetap memakai kebijakan E31/E35.

Progres tampil per fold. Folder E36 terpisah dari E31/E35; fold selesai dapat
dipakai ulang. ZIP Hasil_AES_Reset_E36_Validasi_04_05.zip memuat Excel04/05,
manifest, perbandingan E31 dan E35 serta diagnostik runtime/AMP. Tidak refit/test.
Ini kontrol reproduksibilitas lokal, bukan resep hyperparameter dari paper.
Bandingkan seluruh trait/fold dan ketepatan skor rendah; jangan menyimpulkan
penyebab GPU hanya dari perbedaan dua run. Dtype E35 historis belum tercatat.
"""

RUNTIME_CHECK = """
def require_t4_for_control():
    if not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name():
        raise RuntimeError('E36 adalah kontrol T4. Pilih Runtime > Change runtime type > T4 GPU, lalu Run all.')
    print('GPU kontrol:', torch.cuda.get_device_name())

require_t4_for_control()
print('Runtime E35 acuan: Torch2.14.1+cu130, Transformers4.48.3, sklearn1.6.1, Tesla T4.')
"""


def build():
    base = BASE.parent / SOURCE_NAME
    raw = base.read_bytes()
    notebook = json.loads(raw)
    previous_hash = notebook['metadata']['aes_standalone']['code_sha256']
    baseline = json.loads((GROUP / 'output/checkpoints/E31.json').read_text())
    folds = [r for r in baseline['tables']['Pilihan Checkpoint'] if r['pilihan'] == 'B']
    for index, cell in enumerate(notebook['cells']):
        source = ''.join(cell['source']).replace(previous_hash, MARKER)
        role = cell['metadata'].get('aes_multitrait_role')
        source = source.replace('E31', 'E36').replace('e31', 'e36')
        if index == 0:
            source = INTRO
        elif role == 'prepare':
            ref_line = next(line for line in source.splitlines() if line.startswith('E29_REFERENCE ='))
            fold_line = next(line for line in source.splitlines() if line.startswith('E29_FOLD_REFERENCE ='))
            source = replace(source, {
                'Reset_E36_S3_PerTrait_EMA': EXPERIMENT,
                "'runtime': runtime_information(),":
                    "'runtime': runtime_information(), 'runtime_control': 'E31_on_Tesla_T4',",
                ref_line: f'E31_REFERENCE = {snapshot("E31")!r}',
                fold_line: f'E31_FOLD_REFERENCE = {folds!r}',
            })
            source = RUNTIME_CHECK + '\n' + source
            source = source.replace('output = run_folder(cfg, bundle)', f"E35_REFERENCE = {snapshot('E35')!r}\noutput = run_folder(cfg, bundle)")
            source = source.replace('E29_REFERENCE[', 'E31_REFERENCE[')
            source = source.replace('Split dan seed harus cocok dengan E29.', 'Split dan seed harus cocok dengan E31.')
        elif role == 'definition:fit':
            source = replace(source, {
                "'amp_skipped_steps': skipped_steps,\n               'effective_batch_target'":
                    "'amp_skipped_steps': skipped_steps, 'amp_dtype': str(dtype) if use_cuda else 'torch.float32',\n"
                    "               'gpu_name': torch.cuda.get_device_name() if use_cuda else 'CPU',\n"
                    "               'bf16_supported': bool(torch.cuda.is_bf16_supported()) if use_cuda else False,\n"
                    "               'grad_scaler_enabled': scaler.is_enabled(),\n"
                    "               'effective_batch_target'",
            })
        elif role in ('validation_report', 'final_report'):
            source = source.replace('E36 vs E29', 'E36 vs E31').replace('E36 dibanding E29', 'E36 dibanding E31')
            source = source.replace('E29_REFERENCE', 'E31_REFERENCE').replace('E29_FOLD_REFERENCE', 'E31_FOLD_REFERENCE')
            source = source.replace('E29 RMSE', 'E31 RMSE').replace('E29 macro QWK', 'E31 macro QWK').replace('E29 epoch', 'E31 epoch')
            source = source.replace("'e29_source_sha256'", "'e31_source_sha256'")
            if role == 'validation_report':
                source = source.replace("        worksheets['E36 vs E31 per Trait']", "        worksheets['E36 vs E35 per Trait'] = compare_reference(worksheets, E35_REFERENCE)\n        worksheets['E36 vs E31 per Trait']")
                source = source.replace("            'Konfigurasi': pd.DataFrame", "            'Runtime AMP': pd.DataFrame([{'fold': number, **{key: row[key] for key in ('epoch', 'amp_dtype', 'gpu_name', 'bf16_supported', 'grad_scaler_enabled', 'amp_skipped_steps')}} for number, result in sorted(fold_results.items()) for row in result['training']['history']]),\n            'Konfigurasi': pd.DataFrame")
            else:
                source = source.replace("        print(f'ZIP validasi A/B", "        display(sheets['E36 vs E35 per Trait'].round(4))\n        print(f'ZIP validasi A/B")

        source = source.replace('aes_reset_e36_pertrait_ema', 'aes_reset_e36_pertrait_ema_t4_control')
        cell['source'], cell['id'] = source, f'reset-e36-{index}'

    fingerprint = hashlib.sha256('\n'.join(c['source'] for c in notebook['cells']
                                           if c['cell_type'] == 'code').encode()).hexdigest()
    for cell in notebook['cells']:
        cell['source'] = cell['source'].replace(MARKER, fingerprint)
        if cell['cell_type'] == 'code':
            compile(cell['source'], cell['id'], 'exec')
    notebook['metadata']['colab']['name'] = NAME
    notebook['metadata']['aes_standalone'] = {
        'code_sha256': fingerprint, 'base': base.relative_to(ROOT).as_posix(),
        'base_sha256': hashlib.sha256(raw).hexdigest(), 'experiment': EXPERIMENT,
    }
    content = json.dumps(notebook, ensure_ascii=False, indent=1) + '\n'
    for folder in (BASE.parent, GROUP / 'notebooks'):
        (folder / NAME).write_text(content, encoding='utf-8')


if __name__ == '__main__':
    build()
