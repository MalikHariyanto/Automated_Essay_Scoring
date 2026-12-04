"""Build E56 from the published E55 notebook shell and E54 CE recipe."""
import hashlib
import re
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / 'notebooks/multitrait_reset'
GROUP = ROOT / 'eksperimen/03_tiga_input_multi_trait'
NAME = 'AES_Reset_E56_S3_Concat_BGEBranchDropout_GPU.ipynb'
MARKER = '__E56_SOURCE_SHA256__'
INTRO = """# E56 multi-trait · BGE branch dropout saat training

Hipotesis: sesekali menutup seluruh vektor BGE setelah proyeksi membuat
model belajar lebih banyak dari representasi RoBERTa. Ini dapat menaikkan
macro QWK OOF saat kedua encoder kembali aktif pada evaluasi.

Pembanding adalah kandidat CE E54. Resep CE dan rasio bobot kelas E54
(1,2 organisasi; 1,0 kebahasaan dan mekanik) dipulihkan. Satu perubahan
adalah probabilitas 0,10 per jawaban untuk mengganti seluruh vektor
BGE256 dengan nol saat training. Satu mask berlaku untuk semua trait
dan head subtotal pada jawaban itu. Vektor yang dipertahankan tidak
diskalakan. Validasi dan test selalu memakai kedua encoder.

Gunakan runtime GPU terpisah dari E54. Dataset dan rubrik diunduh
otomatis dari GitHub dan diverifikasi. Satu resep menjalani lima fold,
satu refit, dan satu evaluasi eksploratif pada holdout lama.
"""
GUIDE = """## Interpretasi
Bandingkan macro QWK OOF E56 dengan kandidat CE E54. Cek QWK setiap
trait dan NRMSE untuk melihat sumber perubahan. Uji ini mengukur
regularisasi saat training. Ia tidak mengukur performa dengan BGE
hilang saat inferensi. Peluang 0,10 adalah setelan pilot lokal.
"""


def change(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f'Expected one occurrence of {before!r}')
    return source.replace(before, after)


def build():
    notebook = nbformat.read(NOTEBOOKS / 'AES_Reset_E55_S3_Concat_MinorityCE_GPU.ipynb', as_version=4)
    parent = notebook.metadata.aes_standalone
    for index, cell in enumerate(notebook.cells):
        role = cell.metadata.get('aes_multitrait_role', '')
        source = cell.source.replace(parent.code_sha256, MARKER)
        # Preserve pinned commits and checksums that contain the experiment name as hex.
        source = re.sub(r'\b(?:[0-9a-f]{64}|[0-9a-f]{40})\b|E55|e55',
                        lambda match: {'E55': 'E56', 'e55': 'e56'}.get(match[0], match[0]),
                        source)
        if index == 0:
            source = INTRO
        elif role == 'e55_runtime':
            source = change(source, 'E56_org_lang_minority_ce', 'E56_bge_branch_dropout')
            source = change(source, "'class_loss_ratios': [1.5, 1.5, 1.0]", "'class_loss_ratios': [1.2, 1.0, 1.0],\n             'bge_branch_dropout': 0.10")
            source = change(source, '    engine = JointEngine(model, bundle, bge, cfg)', '''    model.bge_branch_generator = torch.Generator(device='cpu').manual_seed(seed + 560001)
    engine = JointEngine(model, bundle, bge, cfg)''')
            source = change(source, 'E56_S3_MinorityCE_FourTraitQWK', 'E56_S3_BGEBranchDropout_FourTraitQWK')
        elif role == 'joint_models':
            anchor = '        if not cfg[\'fusion_layer_norm\']:'
            source = change(source, anchor, "        self.bge_branch_dropout = cfg['bge_branch_dropout']\n" + anchor)
        elif role == 'e41_architecture_support':
            source = change(source, '        projected = self.projection(bge)', '''        projected = self.projection(bge)
        branch_dropout = getattr(self, 'bge_branch_dropout', 0.0)
        if self.training and branch_dropout:
            keep = torch.rand((len(projected), 1), generator=self.bge_branch_generator,
                              device='cpu') >= branch_dropout
            projected = projected * keep.to(device=projected.device, dtype=projected.dtype)''')
        elif role.startswith('cv_E55'):
            source = change(source, 'E56_org_lang_minority_ce', 'E56_bge_branch_dropout')
        elif cell.cell_type == 'markdown' and source.startswith('### E56'):
            source = '### E56 · BGE branch dropout'
        elif cell.cell_type == 'markdown' and source.startswith('## Interpretasi'):
            source = GUIDE
        if role:
            cell.metadata.aes_multitrait_role = role.replace('E55', 'E56').replace('e55', 'e56')
        cell.id = f'e56-{index:03}'
        cell.source = source
        if cell.cell_type == 'code':
            compile(source, cell.id, 'exec')
    code = '\n'.join(cell.source for cell in notebook.cells if cell.cell_type == 'code')
    fingerprint = hashlib.sha256(code.encode()).hexdigest()
    for cell in notebook.cells:
        cell.source = cell.source.replace(MARKER, fingerprint)
    notebook.metadata.aes_standalone = {
        'code_sha256': fingerprint, 'experiment': 'E56',
        'parent_E55': parent.code_sha256, 'comparison_E54': parent.parent_E54,
    }
    notebook.metadata.colab.name = NAME
    nbformat.validate(notebook)
    data = nbformat.writes(notebook) + '\n'
    for directory in (NOTEBOOKS, GROUP / 'notebooks'):
        (directory / NAME).write_text(data, encoding='utf-8')


if __name__ == '__main__':
    build()
