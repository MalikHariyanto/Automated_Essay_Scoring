"""Build E35 rubric-conditioned token attention on the E31 control."""

import hashlib
import json

from build_multitrait_reset_e31_notebook import BASE, GROUP, ROOT, NAME as SOURCE_NAME, replace
from build_multitrait_reset_e29_notebook import snapshot
import reset_e35_rubric_components as rubric

NAME = 'AES_Reset_E35_S3_PerTrait_EMA_RubricAttention.ipynb'
EXPERIMENT = 'Reset_E35_S3_PerTrait_EMA_RubricAttention'
MARKER = '__RESET_E35_CODE_SHA256__'

INTRO = """# E35 · E31 dengan attention berbasis rubrik untuk empat trait

Model menambahkan query dari embedding BGE frozen deskriptor rubrik guru ke
attention token jawaban. Empat jalur residual masuk ke hidden64 tiap trait.
Query/key64, satu head per trait, dropout jalur baru0,1, proyeksi residual nol.
Fungsi awal evaluasi mengikuti E31. Parameter trainable baru 508.160.

Pilih T4 dan Run all. Unggah Rubrik_AES_Guru_E35.xlsx saat tombol upload rubrik
muncul. Excel dibaca langsung dari sheet Rubrik, kolom Aspek/Skor/Deskriptor.
Workbook asli yang juga memuat jawaban didukung, tetapi hanya sheet Rubrik
yang dibaca. Sheet jawaban, rekap nilai dan data siswa tidak masuk embedding.
Untuk Excel berformat ini tidak ada form pemetaan atau input nama dokumen.

File asli dan pemetaan disimpan privat di MyDrive/AES/rubrics. Bawaan versi ini
FORCE_RUBRIC_UPLOAD=True: setiap Run all meminta upload baru walaupun cache lama
tersedia. Ubah ke False hanya jika ingin memakai rubrik tersimpan.
Cache dari pembaca lama diproses ulang dengan pembaca khusus sheet Rubrik.
Cell BGE jawaban sama dengan E31; embedding rubrik berada pada cell berikutnya.
Skala target, split, LR dan training E31 tetap dipertahankan untuk perbandingan.
Lima cell fold terpisah menampilkan progres langsung. Seed dasar44, seed fit45–49;
satu rangkaian lima fold, belum pengulangan seluruh CV lintas seed dasar.
EMA, MSE, LR5e-6/1e-4, dropout utama0,2, 25epoch, patience5 dan aturan A/B
mengikuti E31. Attention antartrait E31 dipertahankan. Tidak ada refit/test.

ZIP Hasil_AES_Reset_E35_Validasi_04_05.zip berisi Excel04/05 dan manifest,
termasuk perbandingan E31 per trait/fold, ketepatan kategori, balanced accuracy,
baseline mayoritas dari train fold, empat trait benar sekaligus dan diagnostik
jalur rubrik. Nilai accuracy disimpan sebagai proporsi0–1, bukan persen.
Fold selesai dapat dipakai ulang untuk konfigurasi dan hash rubrik yang sama;
fit terputus diulang. Perubahan rubrik menghasilkan identitas run baru.

[TRATES 2025](https://aclanthology.org/2025.findings-acl.1054/) memberi gagasan
fitur berbasis rubrik untuk multi-trait; kuartilnya belum terverifikasi.
[García-Varela dkk.2025](https://doi.org/10.3390/educsci15080946) mendukung
kriteria eksplisit dalam konteks penilai LLM. E35 bukan reproduksi keduanya.
Arsitektur dan angka adalah adaptasi lokal; bukti referensi belum memenuhi
seluruh filter. Target akurasi70–80% per trait belum dijamin oleh rancangan.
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
        source = source.replace('E31', 'E35').replace('e31', 'e35')
        if index == 0:
            source = INTRO
        elif role == 'dependency_setup':
            source = source.replace("'openpyxl>=3.1,<4']", "'openpyxl>=3.1,<4', 'pypdf==5.9.0']")
        elif role == 'prepare':
            ref_line = next(line for line in source.splitlines() if line.startswith('E29_REFERENCE ='))
            fold_line = next(line for line in source.splitlines() if line.startswith('E29_FOLD_REFERENCE ='))
            source = replace(source, {
                'Reset_E35_S3_PerTrait_EMA': EXPERIMENT,
                "'runtime': runtime_information(),":
                    "'runtime': runtime_information(), 'rubric_attention': True, 'rubric_query_dim': 64, 'rubric_heads': 1, 'rubric_dropout': 0.1, 'rubric_descriptors_sha256': RUBRIC_DESCRIPTOR_SHA256,",
                ref_line: f'E31_REFERENCE = {snapshot("E31")!r}',
                fold_line: f'E31_FOLD_REFERENCE = {folds!r}',
            })
            source = source.replace('E29_REFERENCE[', 'E31_REFERENCE[')
            source = source.replace('Split dan seed harus cocok dengan E29.', 'Split dan seed harus cocok dengan E31.')
        elif role == 'definition:SingleScoreModel':
            source = replace(source, {
                '        nn.init.zeros_(self.trait_residual.weight)':
                    '        nn.init.zeros_(self.trait_residual.weight)\n' + rubric.INIT,
                'def trait_state(self, fusion, tokens, question_mask, answer_mask, mapping, index):':
                    'def trait_state(self, fusion, tokens, question_mask, answer_mask, mapping, index, rubric_vector):',
                '        return dropout(activation(state))': rubric.STATE + '\n        return dropout(activation(state))',
                's3_mlp_dropout=0.2, scalar_mix_layers=4, gamma_initial=1.0):': 's3_mlp_dropout=0.2, scalar_mix_layers=4, gamma_initial=1.0, rubric_vectors=None):',
                '        self.scenario, self.roberta = scenario, roberta':
                    "        self.scenario, self.roberta = scenario, roberta\n"
                    "        if rubric_vectors is None or rubric_vectors.shape != (4, 1024) or not torch.isfinite(rubric_vectors).all():\n"
                    "            raise ValueError('Embedding empat rubrik asli harus tersedia sebelum membuat model.')\n"
                    "        self.register_buffer('rubric_vectors', rubric_vectors.detach().float().clone())",
                'mapping, index))': 'mapping, index, self.rubric_vectors[index]))',
            })
        elif role == 'definition:make_model':
            source = source.replace("gamma_initial=cfg['scalar_mix_gamma_initial'])",
                                    "gamma_initial=cfg['scalar_mix_gamma_initial'], rubric_vectors=rubric_embeddings)")
        elif role == 'definition:bge_features':
            source += '\n' + rubric.ENCODING
        elif role == 'fold_helpers':
            source = source.replace("        del engine, model", "        info['rubric_B'] = [{'trait': name, 'residual_norm': float(model.head.rubric_residuals[i].weight.detach().float().norm().item()), 'query_norm': float(model.head.rubric_queries[i].weight.detach().float().norm().item())} for i, (name, *_) in enumerate(TRAITS)]\n        del engine, model")
        elif role == 'architecture':
            source = source.replace("['Attention antartrait', 'E25']", "['Attention antartrait', 'Tetap E31; tambahan attention rubrik untuk empat trait']")
            source = source.replace('20 skalar terlatih; +15 dibanding E28', '508.160 parameter baru dibanding E31')
        elif role in ('validation_report', 'final_report'):
            source = source.replace('E35 vs E29', 'E35 vs E31').replace('E35 dibanding E29', 'E35 dibanding E31')
            source = source.replace('E29_REFERENCE', 'E31_REFERENCE').replace('E29_FOLD_REFERENCE', 'E31_FOLD_REFERENCE')
            source = source.replace('E29 RMSE', 'E31 RMSE').replace('E29 macro QWK', 'E31 macro QWK').replace('E29 epoch', 'E31 epoch')
            source = source.replace("'e29_source_sha256'", "'e31_source_sha256'")
            if role == 'validation_report':
                source = rubric.REPORT + '\n' + replace(source, {
                    '    export_excel_zip(path, {':
                        "    worksheets['Ketepatan Kategori'], worksheets['Akurasi Empat Trait'] = exact_match_tables(worksheets)\n    export_excel_zip(path, {",
                    "            'Konfigurasi': pd.DataFrame":
                        "            'Diagnostik Rubrik B': pd.DataFrame([{'fold': number, **row} for number, result in sorted(fold_results.items()) for row in result['training']['rubric_B']]),\n            'Konfigurasi': pd.DataFrame",
                })
            else:
                source = source.replace("        print(f'ZIP validasi A/B", "        display(sheets['Ketepatan Kategori'].query(\"fold == 'OOF'\").round(4))\n        display(sheets['Akurasi Empat Trait'].query(\"fold == 'OOF'\").round(4))\n        print(f'ZIP validasi A/B")

        source = source.replace('aes_reset_e35_pertrait_ema', 'aes_reset_e35_pertrait_ema_rubric_attention')
        cell['source'], cell['id'] = source, f'reset-e35-{index}'

    # Human-editable descriptors appear next to hyperparameters; validate before prepare.
    settings_cell = {'cell_type': 'code', 'execution_count': None, 'outputs': [],
                     'metadata': {'aes_multitrait_role': 'rubric_settings'}, 'source': rubric.SETTINGS, 'id': 'e35-rubric-settings'}
    validate_cell = {'cell_type': 'code', 'execution_count': None, 'outputs': [],
                     'metadata': {'aes_multitrait_role': 'rubric_validation'}, 'source': rubric.VALIDATE, 'id': 'e35-rubric-validation'}
    index = next(i for i, c in enumerate(notebook['cells']) if c['metadata'].get('aes_multitrait_role') == 'hyperparameters')
    notebook['cells'].insert(index + 1, settings_cell)
    index = next(i for i, c in enumerate(notebook['cells']) if c['metadata'].get('aes_multitrait_role') == 'prepare')
    notebook['cells'].insert(index, validate_cell)

    # Keep E31's answer-BGE stage byte-identical and give new work its own cell.
    index = next(i for i, c in enumerate(notebook['cells']) if c['metadata'].get('aes_multitrait_role') == 'bge_execute')
    notebook['cells'].insert(index + 1, {
        'cell_type': 'code', 'execution_count': None, 'outputs': [],
        'metadata': {'aes_multitrait_role': 'rubric_bge_execute'}, 'id': 'e35-rubric-bge',
        'source': "if model_stage_ready('Encoding rubrik guru', ('bge', 'rubric_texts')):\n    rubric_embeddings = rubric_bge_features(rubric_texts, cfg, output)\n    print('Embedding rubrik siap. Lanjut ke pemeriksaan model dan training fold 1.')\n",
    })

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
