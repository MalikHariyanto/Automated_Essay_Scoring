"""Build the approved supervised E45 replacement from E41."""
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from build_multitrait_reset_e41_notebook import ROOT, GROUP, BASE, NAME as SOURCE_NAME
from build_multitrait_reset_e29_notebook import snapshot

NAME = 'AES_Reset_E45_S3_Trait_MoE_GPU.ipynb'
MARKER = '__RESET_E45_MOE_CODE_SHA256__'
INTRO = """# E45 baru · S3 E41 dengan Mixture of Experts per trait

Skor guru menjadi target pembelajaran. S3 memakai RoBERTa fine-tuning dan BGE
frozen seperti E41, ScalarMix per trait, attention soal/rubrik/antartrait,
head distribusi 4/2/2/2, MSE guru, CE0, dan EMA.

Tambahan MoE menerima hidden64 tiap trait sebelum attention antartrait.
Dua MLP shared64 dan satu MLP private64 per trait dipadukan oleh router
softmax tiga pilihan. Proyeksi residual64 dimulai nol agar prediksi awal
sama dengan E41. Router dimulai merata 1/3. Tambahan42.124parameter memakai
LR1e-4. Tidak ada lapisan penilai eksternal. Semua gradien berasal dari loss guru.

Hipotesis: campuran representasi yang dipelajari per trait membantu membedakan
kualitas jawaban dan mengurangi trade-off antardimensi. Periksa Isi2–3–4,
Isi1, semua trait dan semua fold. Bobot router/norma residual merupakan
diagnostik; interpretasi manfaat memakai metrik terhadap skor guru.

Acuan ide T-MES,Wang dan Liu,COLING2025,1224–1236:
https://aclanthology.org/2025.coling-main.81/
Abstrak penerbit mendukung trait-specific Mixture of Experts. Jumlah expert,
dimensi, posisi modul, inisialisasi dan LR adalah adaptasi lokal yang disetujui.
Resep lengkap paper serta kuartilQ1–Q3 belum terverifikasi. Model ini tidak
mengklaim replikasi penuh T-MES atau setelan optimum paper.

Pilih GPU CUDA,T4/L4/A100. Hubungkan Drive, pilih dataset semi-final yang sama,
dan unggah ulang Excel rubrik sheetRubrik. Run all. Lima fold,seed45–49,
splitseed2026,maks25epoch/patience5,micro1/effective8. LRencoder5e-6,
head/projection/ScalarMix/MoE1e-4,rubrik3e-5,dropoutMLP0,2. MSE/EMA dan
checkpointA/B mengikuti E41. Evaluasi hanya development; test tetap terpisah.
Bandingkan runtime/GPU/dtype aktual dengan E41/E46. E46 tetap kontrol.

Setiap fold menyimpan hasil selesai dan ZIP progres. ZIP final
Hasil_AES_Reset_E45_MoE_Validasi_04_05.zip berisi Excel04/05+manifest,
diagnostik router/residual pada checkpointB dan pembanding E41/E44.
Folder/fingerprint MoE terpisah dari E45 teacher lama. Kode publik bersih
dari output; data, prediksi individual, dan ZIP penelitian tetap privat.
"""


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'Builder E45 MoE mengharapkan satu fragmen: {old[:90]}')
    return source.replace(old, new, 1)


def build():
    base = BASE.parent / SOURCE_NAME
    raw = base.read_bytes()
    notebook = json.loads(raw)
    previous = notebook['metadata']['aes_standalone']['code_sha256']
    helper = (ROOT / 'scripts/reset_e45_trait_moe.py').read_text()
    generated = []
    for index, original in enumerate(notebook['cells']):
        cell = deepcopy(original)
        role = cell['metadata'].get('aes_multitrait_role')
        source = cell['source'].replace(previous, MARKER)
        if role not in ('rubric_settings', 'rubric_validation', 'rubric_bge_execute'):
            source = source.replace('E41', 'E45').replace('e41', 'e45')
        source = source.replace('Hasil_AES_Reset_E45_', 'Hasil_AES_Reset_E45_MoE_')
        if index == 0:
            source = INTRO
        elif role == 'hyperparameters':
            source += """
# Pilot MoE lokal, dengan hidden state dasar64 dan empat trait.
MOE_SHARED_EXPERTS = 2
MOE_WIDTH = 64
MOE_LR = 1e-4
"""
        elif role == 'prepare':
            start = source.index('def require_t4_for_control():')
            end = source.index('cfg = config(', start)
            source = source[:start] + """def require_cuda_for_e45_moe():
    if not torch.cuda.is_available():
        raise RuntimeError('Pilih runtime GPU CUDA T4/L4/A100, lalu Run all.')
    actual = torch.cuda.get_device_name(0)
    print('GPU aktual E45 MoE:', actual)
    print('Cocokkan GPU/dtype/library dengan E41 atau E46 saat membandingkan hasil.')
    return actual
require_cuda_for_e45_moe()
print('Runtime aktual:', runtime_information())

""" + source[end:]
            source = replace_once(source, "'dataset': str(DATASET_PATH),",
                "'moe_shared_experts': MOE_SHARED_EXPERTS, 'moe_width': MOE_WIDTH, 'moe_lr': MOE_LR,\n"
                "    'dataset': str(DATASET_PATH),")
            refs = []
            for run in ('E41', 'E44'):
                archive = json.loads((GROUP / f'output/checkpoints/{run}.json').read_text())
                folds = [r for r in archive['tables']['Pilihan Checkpoint'] if r['pilihan'] == 'B']
                refs.append(f'{run}_REFERENCE = {snapshot(run)!r}\n{run}_FOLD_REFERENCE = {folds!r}')
            source = replace_once(source, 'output = run_folder(cfg, bundle)',
                "\n".join(refs) + "\noutput = run_folder(cfg, bundle)")
            source = source.replace("'Reset_E45_S3_PerTrait_EMA_RubricAttention'", "'Reset_E45_S3_Trait_MoE'")
        elif role == 'definition:SingleScoreModel':
            extra = deepcopy(cell)
            extra['metadata']['aes_multitrait_role'] = 'moe_helpers'
            extra['source'] = helper
            generated.append(extra)
            source = replace_once(source, '        hidden = torch.stack(states, dim=1)',
                '        states = self.trait_moe(states)\n        hidden = torch.stack(states, dim=1)')
            source = replace_once(source, 'gamma_initial=1.0, rubric_vectors=None):',
                'gamma_initial=1.0, rubric_vectors=None, moe_shared_experts=2, moe_width=64):')
            source = replace_once(source, '                self.head.heads[name][3] = layer',
                '''                self.head.heads[name][3] = layer
        if moe_width != self.head.heads[TRAITS[0][0]][0].out_features:
            raise ValueError('MoE width harus sama dengan hidden64 head acuan.')
        with torch.random.fork_rng(devices=[]):
            self.head.trait_moe = TraitMixtureOfExperts(moe_width, moe_shared_experts, len(TRAITS))''')
        elif role == 'definition:make_model':
            source = replace_once(source, 'rubric_vectors=rubric_embeddings)',
                "rubric_vectors=rubric_embeddings,\n"
                "                           moe_shared_experts=cfg['moe_shared_experts'], moe_width=cfg['moe_width'])")
        elif role == 'definition:optimizer_groups':
            source = source.replace("'rubric': []}", "'rubric': [], 'moe': []}")
            source = replace_once(source, "        elif name.startswith('head.'):",
                "        elif name.startswith('head.trait_moe.'):\n"
                "            group = 'moe'\n        elif name.startswith('head.'):")
            source = source.replace("'rubric': cfg['rubric_lr']}", "'rubric': cfg['rubric_lr'], 'moe': cfg['moe_lr']}")
            source = source.replace('Lima kelompok optimizer', 'Enam kelompok optimizer')
        elif role == 'fold_helpers':
            source = replace_once(source, '        fitted_valid = predictions_array(engine.predict(validation), validation)',
                '''        model.head.trait_moe.begin_capture()
        fitted_valid = predictions_array(engine.predict(validation), validation)
        info['moe_B'] = model.head.trait_moe.end_capture([name for name, *_ in TRAITS])''')
            source = replace_once(source, "        'seed': seed,", """        'seed': seed,
        'code': NOTEBOOK_CODE_SHA256,
        'moe': {key: cfg[key] for key in ('moe_shared_experts', 'moe_width', 'moe_lr')},""")
        elif role == 'validation_report':
            source = replace_once(source, "('E40', E40_REFERENCE, E40_FOLD_REFERENCE)]:",
                "('E40', E40_REFERENCE, E40_FOLD_REFERENCE), ('E41', E41_REFERENCE, E41_FOLD_REFERENCE), ('E44', E44_REFERENCE, E44_FOLD_REFERENCE)]:")
            source = replace_once(source, "            'Konfigurasi': pd.DataFrame",
                "            'MoE Validasi B': pd.DataFrame([{'fold': number, **row} for number, result in sorted(fold_results.items()) for row in result['training']['moe_B']]),\n"
                "            'Konfigurasi': pd.DataFrame")
        elif role == 'final_report':
            source = replace_once(source, "        print(f'ZIP validasi A/B",
                "        display(sheets['E45 vs E41 per Trait'].round(4))\n"
                "        display(sheets['E45 vs E41 per Fold'].round(4))\n"
                "        display(pd.DataFrame([{'fold': number, **row} for number, result in sorted(fold_results.items()) for row in result['training']['moe_B']]).round(4))\n"
                "        print(f'ZIP validasi A/B")
        elif role == 'architecture':
            source = """display(pd.DataFrame([
    ['Encoder','RoBERTa fine-tuning, BGE frozen, ScalarMix per trait seperti E41'],
    ['Representasi','Hidden64 dari fusion + attention soal/rubrik'],
    ['MoE','2 shared MLP64 + 1 private MLP64 per trait, router softmax3, residual awal nol'],
    ['Pertukaran trait','Attention antartrait E41 sesudah MoE'],
    ['Output','Kategori4/2/2/2, expected score, MSE guru, CE0, EMA'],
    ['Training','5fold,seed45–49,25epoch/patience5,LR MoE1e-4'],
], columns=['Komponen','E45 MoE']))
"""
        cell['source'] = source
        generated.append(cell)
    notebook['cells'] = generated
    fingerprint = hashlib.sha256('\n'.join(c['source'] for c in generated if c['cell_type'] == 'code').encode()).hexdigest()
    for index, cell in enumerate(generated):
        cell['source'] = cell['source'].replace(MARKER, fingerprint)
        cell['id'] = f'reset-e45-moe-{index}'
        if cell['cell_type'] == 'code':
            compile(cell['source'], cell['id'], 'exec')
            cell['outputs'] = []
            cell['execution_count'] = None
    notebook['metadata']['colab']['name'] = NAME
    notebook['metadata']['aes_standalone'] = {
        'code_sha256': fingerprint, 'base': base.relative_to(ROOT).as_posix(),
        'base_sha256': hashlib.sha256(raw).hexdigest(), 'experiment': 'Reset_E45_S3_Trait_MoE',
    }
    data = json.dumps(notebook, ensure_ascii=False, indent=1) + '\n'
    for folder in (BASE.parent, GROUP / 'notebooks'):
        (folder / NAME).write_text(data)
    for name in ('build_multitrait_reset_e45_moe_notebook.py', 'reset_e45_trait_moe.py'):
        (GROUP / 'src' / name).write_bytes((ROOT / 'scripts' / name).read_bytes())


if __name__ == '__main__':
    build()
