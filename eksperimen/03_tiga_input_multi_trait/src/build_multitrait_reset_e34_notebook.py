"""Build the E31-controlled E34 ablation without inter-trait attention."""

import hashlib
import json

from build_multitrait_reset_e31_notebook import BASE, GROUP, ROOT, NAME as SOURCE_NAME, replace
from build_multitrait_reset_e29_notebook import snapshot

NAME = 'AES_Reset_E34_S3_PerTrait_EMA_NoInterTrait.ipynb'
EXPERIMENT = 'Reset_E34_S3_PerTrait_EMA_NoInterTrait'
MARKER = '__RESET_E34_CODE_SHA256__'

INTRO = """# E34 · Uji E31 tanpa attention antartrait

E34 menguji satu perubahan dari E31: setiap head memakai hidden trait sendiri
langsung ke regresor, tanpa attention atau residual dari hidden trait lain.
Hipotesisnya, pertukaran fitur antartrait bisa mengganggu sebagian target.
Hipotesis ini belum terbukti dan hasil E34 dapat membaik atau memburuk.

RoBERTa masih dipakai bersama. BGE frozen, proyeksi, ScalarMix per trait,
attention soal–jawaban (Isi/Kebahasaan/Mekanik), EMA dan objective E31 tetap.
Ini tetap AES multi-trait dengan empat skor, bukan empat model encoder terpisah.
Layer residual antartrait 64→64 dilepas, mengurangi 4.096 parameter trainable.
Bobot bersama dan keadaan RNG saat inisialisasi dipertahankan seperti E31.

LR encoder 5e-6, komponen lain 1e-4, dropout 0,2, weight decay 0,01.
Maksimal 25 epoch, patience 5, aturan checkpoint A/B tetap. Lima fold pada
split yang sama, seed dasar 44 dan seed fit 45/46/47/48/49. Ini satu rangkaian
5-fold CV; belum pengulangan seluruh CV dengan beberapa seed dasar.

Pilih T4 lalu Run all, hubungkan Drive dan workbook semi-final seperti E31.
Masing-masing fold melatih model baru dan menampilkan progres pada cell fold
tersebut. Fold selesai dapat dipakai ulang; fold terputus diulang dari awal.
ZIP progres diperbarui setelah setiap fold. ZIP final bernama
Hasil_AES_Reset_E34_Validasi_04_05.zip berisi Excel 04 Prediksi dan Evaluasi,
Excel 05 Riwayat Pelatihan dan manifest. Rekap membandingkan E34 dengan E31
per trait/fold, termasuk fold 2, 4 dan 5. Tidak ada refit/test pada tahap ini.

[ProTACT 2023](https://aclanthology.org/2023.findings-acl.98/) menjadi konteks
penelitian relasi trait. Kuartil sesuai filter penelitian belum terverifikasi.
Ablasi dan angka training ini keputusan lokal berdasarkan seri eksperimen,
bukan angka optimum yang dikutip dari paper. Hasil E33 belum mengungguli E31.
"""

NO_INTERTRAIT = """
    def finish(self, states):
        # Setiap regresor hanya membaca hidden milik trait yang bersangkutan.
        return torch.cat([self.heads[name][3](state)
                          for state, (name, *_) in zip(states, TRAITS)], dim=1)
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
        source = source.replace('E31', 'E34').replace('e31', 'e34')
        if index == 0:
            source = INTRO
        elif role == 'prepare':
            ref_line = next(line for line in source.splitlines() if line.startswith('E29_REFERENCE ='))
            fold_line = next(line for line in source.splitlines() if line.startswith('E29_FOLD_REFERENCE ='))
            source = replace(source, {
                'Reset_E34_S3_PerTrait_EMA': EXPERIMENT,
                "'runtime': runtime_information(),":
                    "'runtime': runtime_information(), 'inter_trait_attention': False, 'ordinal_loss_weight': 0.0,",
                ref_line: f'E31_REFERENCE = {snapshot("E31")!r}',
                fold_line: f'E31_FOLD_REFERENCE = {folds!r}',
            })
            source = source.replace('E29_REFERENCE[', 'E31_REFERENCE[')
            source = source.replace('Split dan seed harus cocok dengan E29.', 'Split dan seed harus cocok dengan E31.')
        elif role == 'definition:SingleScoreModel':
            source = replace(source, {
                '        nn.init.zeros_(self.trait_residual.weight)':
                    '        nn.init.zeros_(self.trait_residual.weight)\n'
                    '        # Temporary E31 allocation preserves initialization RNG, then unregister.\n'
                    '        del self.trait_residual',
            })
            start = source.index('    def finish(self, states):')
            end = source.index('\n\ndef prompt_answer_masks', start)
            source = source[:start] + NO_INTERTRAIT + source[end:]
        elif role == 'architecture':
            source = source.replace("['Attention antartrait', 'E25']", "['Attention antartrait', 'Dilepas; hidden trait sendiri langsung ke regresor']")
            source = source.replace('20 skalar terlatih; +15 dibanding E28', '4.096 parameter lebih sedikit dibanding E31')
        elif role in ('validation_report', 'final_report'):
            source = source.replace('E34 vs E29', 'E34 vs E31').replace('E34 dibanding E29', 'E34 dibanding E31')
            source = source.replace('E29_REFERENCE', 'E31_REFERENCE').replace('E29_FOLD_REFERENCE', 'E31_FOLD_REFERENCE')
            source = source.replace('E29 RMSE', 'E31 RMSE').replace('E29 macro QWK', 'E31 macro QWK').replace('E29 epoch', 'E31 epoch')
            source = source.replace("'e29_source_sha256'", "'e31_source_sha256'")
        source = source.replace('aes_reset_e34_pertrait_ema', 'aes_reset_e34_pertrait_ema_no_intertrait')
        cell['source'], cell['id'] = source, f'reset-e34-{index}'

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
