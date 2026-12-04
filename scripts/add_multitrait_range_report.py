"""Add the range-normalized report layer to E54, E55, or E56 notebooks."""
import argparse
import hashlib
from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / 'notebooks/multitrait_reset'
GROUP_NOTEBOOKS = ROOT / 'eksperimen/03_tiga_input_multi_trait/notebooks'
SOURCE_MARKER = '__NOTEBOOK_REPORT_SHA256__'
REPORT_METHOD = 'range_normalized_v1'
REPORT_HELPER = """def report_metric(actual, predicted, low, high):
    raw = one_metric(actual, predicted, low, high)
    span = high - low
    if span <= 0:
        raise ValueError('Rentang rubrik harus positif.')
    normalized_error = np.abs(np.asarray(actual) - np.asarray(predicted)) / span
    within_half = normalized_error <= 0.5
    return {
        'n': raw.pop('n'),
        'rubric_min': low,
        'rubric_max': high,
        'rubric_range': span,
        'NRMSE': raw['RMSE'] / span,
        'NMAE': raw['MAE'] / span,
        'accuracy_tolerance_half_range': float(np.mean(within_half)),
        **raw,
    }


"""
REPORT_NOTE = """

### Cara membaca metrik error per trait

Bandingkan **NRMSE** dan **NMAE**. Keduanya memakai error dibagi rentang
tetap rubrik (maksimum dikurangi minimum), yaitu 3 untuk Isi (1–4)
dan 1 untuk Organisasi, Kebahasaan, dan Mekanik (1–2).
Contoh NRMSE 0,18 berarti RMSE sebesar 18% dari rentang trait itu.

Kolom `accuracy_tolerance_half_range` memakai toleransi 50% rentang untuk
semua trait. Kolom `RMSE`, `MAE`, dan `accuracy_tolerance_05` memakai poin
asli. QWK, AC2, Pearson dan kecocokan kategori memakai definisi yang sama.
`normalized_RMSE_4traits` pada ringkasan tetap merupakan agregat error
ternormalisasi seluruh jawaban dan trait.
"""


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f'Expected one occurrence of {before!r}')
    return source.replace(before, after)


def add_range_report(notebook, run):
    standalone = notebook.metadata.aes_standalone
    if standalone.get('report_method') == REPORT_METHOD:
        return
    training_hash = standalone.code_sha256
    notebook.cells[0].source += REPORT_NOTE
    for cell in notebook.cells:
        role = cell.metadata.get('aes_multitrait_role')
        if 'NOTEBOOK_CODE_SHA256=' in cell.source and cell.cell_type == 'code':
            cell.source = replace_once(cell.source, training_hash, SOURCE_MARKER)
            cell.source = replace_once(
                cell.source, f'{run}_CODE_SHA256 = NOTEBOOK_CODE_SHA256',
                f'{run}_CODE_SHA256 = {training_hash!r}  # identity of the published training code',
            )
        elif role == 'joint_models':
            prefix, body = cell.source.split('def metric_table(actual, predicted):', 1)
            if body.count('**one_metric(') != 2:
                raise ValueError('Expected the trait and subtotal metric calls.')
            cell.source = prefix + REPORT_HELPER + 'def metric_table(actual, predicted):' + body.replace(
                '**one_metric(', '**report_metric('
            )
        elif role == f'{run.lower()}_runtime':
            cell.source = replace_once(cell.source,
                '**one_metric(complete.total100_guru.to_numpy()',
                '**report_metric(complete.total100_guru.to_numpy()')
            cell.source = replace_once(cell.source,
                "'notebook_code_sha256':NOTEBOOK_CODE_SHA256,",
                "'notebook_code_sha256':NOTEBOOK_CODE_SHA256,\n"
                f"        'training_code_sha256':{run}_CODE_SHA256,\n"
                "        'error_metric_scale':'RMSE/MAE divided by fixed rubric max minus min',\n"
                "        'comparable_tolerance_fraction':0.5,")
            cell.source = replace_once(cell.source,
                f'Hasil_AES_Reset_{run}_04_05{{suffix}}.zip',
                f'Hasil_AES_Reset_{run}_04_05_Normalisasi_Rentang{{suffix}}.zip')

    code = '\n'.join(cell.source for cell in notebook.cells if cell.cell_type == 'code')
    if code.count(SOURCE_MARKER) != 1 or code.count('def report_metric(') != 1:
        raise ValueError('Reporting layer did not apply completely.')
    source_hash = hashlib.sha256(code.encode()).hexdigest()
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            cell.source = cell.source.replace(SOURCE_MARKER, source_hash)
            compile(cell.source, cell.id, 'exec')
    standalone.update(code_sha256=source_hash, training_code_sha256=training_hash, report_method=REPORT_METHOD)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', choices=('E54', 'E55', 'E56'))
    args = parser.parse_args()
    path, = NOTEBOOKS.glob(f'AES_Reset_{args.run}_S3_Concat_*.ipynb')
    notebook = nbformat.read(path, as_version=4)
    add_range_report(notebook, args.run)
    nbformat.validate(notebook)
    data = nbformat.writes(notebook) + '\n'
    for directory in (NOTEBOOKS, GROUP_NOTEBOOKS):
        (directory / path.name).write_text(data, encoding='utf-8')


if __name__ == '__main__':
    main()
