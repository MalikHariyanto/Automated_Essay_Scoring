"""Build E55 from the published E54 multi-trait notebook."""
import hashlib
from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / 'notebooks/multitrait_reset'
GROUP = ROOT / 'eksperimen/03_tiga_input_multi_trait'
NAME = 'AES_Reset_E55_S3_Concat_MinorityCE_GPU.ipynb'
MARKER = '__E55_SOURCE_SHA256__'


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f'Expected one occurrence of {before!r}')
    return source.replace(before, after)


def build():
    notebook = nbformat.read(NOTEBOOKS / 'AES_Reset_E54_S3_Concat_WeightedCE_GPU.ipynb', as_version=4)
    parent_hash = notebook.metadata.aes_standalone.code_sha256
    intro = """# E55 multi-trait · Tambahan bobot skor 1 pada CE

E55 berjalan di runtime GPU terpisah dari E54. Dataset dan rubrik diambil
otomatis dari GitHub, dengan verifikasi SHA-256 dan cache Google Drive.
Pilih GPU, klik Run all, lalu izinkan mount Drive.

Pembanding utama adalah kandidat CE E54. E55 menaikkan rasio bobot skor 1
terhadap skor 2 menjadi 1,5 pada organisasi dan kebahasaan. E54 memakai
1,2 dan 1,0. Rasio ini setelan pilot lokal. Rata-rata bobot tetap 1 pada
setiap himpunan training fold dan saat refit. Mekanik dan isi tetap memakai MSE.

Hipotesis: penalti lebih besar untuk kesalahan pada skor 1 meningkatkan
recall dan QWK organisasi serta kebahasaan. Periksa berapa skor 2 tambahan
yang salah diprediksi sebagai skor 1. Jika kesalahan itu mengimbangi kenaikan
recall dan QWK tidak naik, hipotesis perbaikan QWK tidak didukung.

Arsitektur concat, seed, split, EMA, aturan pemilihan epoch dan ambang
1,50 mengikuti E54. Satu resep menjalani lima fold, satu refit dan satu test
eksploratif pada holdout lama. Bandingkan OOF kedua kandidat pada jawaban
yang sama. Test E54 tersedia untuk kandidat CE hanya jika CE menang di OOF.
"""
    headings = {
        '## 5': '## 5 · Lima fold E55',
        '## 6': '## 6 · Kunci hasil OOF sebelum test',
        '## 7': '## 7 · Refit dan test E55',
        '## Interpretasi': (
            '## Interpretasi\n'
            'Bandingkan macro QWK, QWK organisasi dan kebahasaan, serta NRMSE '
            'dengan kandidat CE E54. Baca recall skor 1 bersama jumlah skor 2 '
            'yang keliru diprediksi 1. Hasil satu seed dan holdout lama bersifat eksploratif.'
        ),
    }
    cells = []
    for index, cell in enumerate(notebook.cells):
        role = cell.metadata.get('aes_multitrait_role', '')
        if role == 'cv_E54_00_control' or cell.source.strip() == '### Kontrol · weighted MSE':
            continue
        source = cell.source.replace(parent_hash, MARKER).replace('E54', 'E55').replace('e54', 'e55')
        if index == 0:
            source = intro
        elif cell.cell_type == 'markdown':
            if source.strip() == '### Kandidat · CE organisasi dan kebahasaan':
                source = '### E55 · CE dengan bobot tambahan untuk skor 1'
            for heading, replacement in headings.items():
                if source.startswith(heading):
                    source = replacement
                    break
        elif role == 'e54_runtime':
            source = replace_once(source, "['E55_00_control', 'E55_01_org_lang_ce']", "['E55_org_lang_minority_ce']")
            source = replace_once(source, "'class_loss_ratios': [1.2, 1.0, 1.0]", "'class_loss_ratios': [1.5, 1.5, 1.0]")
            source = replace_once(source, "'org_lang_ce': index == 1", "'org_lang_ce': True")
            source = replace_once(source, 'for index, name in enumerate(E55_NAMES)', 'for name in E55_NAMES')
            source = replace_once(source, 'Selesaikan kedua resep', 'Selesaikan lima fold E55')
            source = replace_once(source, 'E55_S3_WeightedMSE_FourTraitQWK', 'E55_S3_MinorityCE_FourTraitQWK')
        elif role == 'prepare_e54':
            source = replace_once(source, '10 fit CV baru + 1 refit resep terpilih.', '5 fit CV baru + 1 refit E55.')
        elif role == 'cv_E54_01_org_lang_ce':
            source = replace_once(source, 'E55_01_org_lang_ce', 'E55_org_lang_minority_ce')
        if role:
            cell.metadata.aes_multitrait_role = role.replace('E54', 'E55').replace('e54', 'e55')
        cell.id = f'e55-{index:03}'
        cell.source = source
        if cell.cell_type == 'code':
            compile(source, cell.id, 'exec')
            cell.outputs = []
            cell.execution_count = None
        cells.append(cell)
    notebook.cells = cells
    code = '\n'.join(cell.source for cell in cells if cell.cell_type == 'code')
    fingerprint = hashlib.sha256(code.encode()).hexdigest()
    for cell in cells:
        cell.source = cell.source.replace(MARKER, fingerprint)
    notebook.metadata.aes_standalone = {'code_sha256': fingerprint, 'experiment': 'E55', 'parent_E54': parent_hash}
    notebook.metadata.colab.name = NAME
    nbformat.validate(notebook)
    data = nbformat.writes(notebook) + '\n'
    for directory in (NOTEBOOKS, GROUP / 'notebooks'):
        (directory / NAME).write_text(data, encoding='utf-8')


if __name__ == '__main__':
    build()
