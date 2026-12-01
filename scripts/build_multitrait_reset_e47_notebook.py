"""Build native E47 cells from locked E41 architecture and explicit joint runtime."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUP = ROOT / 'eksperimen/03_tiga_input_multi_trait'
NAME = 'AES_Reset_E47_S1S2S3_MultiTrait_Total_GPU.ipynb'
MARKER = '__E47_CODE_SHA256__'


def build():
    base = ROOT / 'notebooks/multitrait_reset/AES_Reset_E41_S3_Distribusi_MSE_T4.ipynb'
    notebook = json.loads(base.read_text())
    assert notebook['metadata']['aes_standalone']['code_sha256'] == 'a7824f7f44eda83ac971a5b32de7dd9c1de8a878df23cb2bb0a75ee27308f7ab'
    sources = {c['metadata']['aes_multitrait_role']: ''.join(c['source'])
               for c in notebook['cells'] if c['cell_type'] == 'code'}
    original = '\n\n'.join(sources.values())
    definitions = {n.name: n for n in ast.parse(original).body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    reference = json.loads((GROUP / 'output/checkpoints/E41.json').read_text())
    dataset_manifest = json.loads((ROOT / 'datasets/penelitian/Dataset_AES_4Sekolah.manifest.json').read_text())
    dataset_sha = dataset_manifest['workbook_sha256']
    rubric = GROUP / 'rubrik/Rubrik_AES_Guru_E35.xlsx'
    rubric_sha = hashlib.sha256(rubric.read_bytes()).hexdigest()
    public_commit = '8f1fd236b9b53dd08e0547914dc39bb1ab312e79'
    url_root = f'https://raw.githubusercontent.com/MalikHariyanto/Automated_Essay_Scoring/{public_commit}/'
    cells = []
    def md(text):
        cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': text.splitlines(keepends=True)})
    def code(text, role):
        compile(text, role, 'exec')
        cells.append({'cell_type': 'code', 'metadata': {'aes_multitrait_role': role},
                      'source': text.splitlines(keepends=True), 'outputs': [], 'execution_count': None})
    def defs(names, role):
        code('\n\n'.join(('@dataclass\n' if name == 'Bundle' else '') +
                         ast.get_source_segment(original, definitions[name]) for name in names.split()), role)

    md('''# E47 · S1/S2/S3 · empat trait + subtotal terlatih

**Urutan masukan:** `Soal + Jawaban referensi` menjadi satu konteks, lalu
`Jawaban siswa`. Nilai guru bukan fitur; empat skor dan subtotal masuk sebagai
target pada perhitungan loss. RoBERTa membaca konteks secara bidirectional;
urutan teks ini bukan pelatihan terpisah “soal dulu, jawaban kemudian”.

Dataset resmi2690jawaban/269siswa. Dua jawaban dengan skor0 dibuang saat
preprocessing, sehingga2688jawaban/269siswa; dua siswa tinggal9jawaban.
Total100 hanya dihitung untuk siswa dengan sepuluh soal lengkap. Sumber Excel
tidak ditimpa. Label dari guru tidak diubah dan tidak ada LLM teacher/cosine scoring.

S1: RoBERTa + sharedMLP256→5; S2: BGEfrozen + sharedMLP256→5.
Keduanya mentransfer resep HPO S3 Trial60, **bukan optimum terpisah S1/S2**.
S3: komponen E41 dipertahankan + head subtotal1024→64→1sigmoid; input subtotal
adalah rerata fitur fusion empat trait. Ini perubahan tugas, bukan reuse hasilE41.

Default mencakup **30fit CV**: S1/S2 dan empat kandidatS3 ×5fold,
kemudian **3refit final** dan evaluasi test. Bisa memerlukan beberapa sesi GPU.
Fit lengkap direuse; fit yang terputus diulang. Tidak menyimpan checkpoint tiap
epoch. Semua kode berjalan langsung di cell, tidak ada hidden training worker.
Tidak ada jaminan peningkatan metrik. Semua hasil siswa/bobot tetap diDrive.
''')
    md('## 1 · Setup\nPilih runtime GPU T4 atau lebih besar, lalu Run all dari atas.')
    setup = sources['dependency_setup'].replace(
        "TRANSFORMERS_REQUIREMENT = 'transformers==4.48.3' if sys.version_info >= (3, 13) else 'transformers==4.44.2'",
        "TRANSFORMERS_REQUIREMENT = 'transformers==4.48.3'")
    setup = setup.replace("'pypdf==5.9.0'", "'peft==0.14.0'")
    code(setup, 'dependency_setup')
    imports = sources['imports'].replace("SCENARIOS = ('S3',)", "SCENARIOS = ('S1', 'S2', 'S3')")
    imports = imports.replace("NOTEBOOK_CODE_SHA256='a7824f7f44eda83ac971a5b32de7dd9c1de8a878df23cb2bb0a75ee27308f7ab'",
                              f"NOTEBOOK_CODE_SHA256={MARKER!r}")
    code(imports + '\nfrom copy import deepcopy\nimport io, time, platform, urllib.request\nfrom collections import defaultdict\nE47_CODE_SHA256 = ' + repr(MARKER) + '\n', 'imports')
    code(sources['model_names'] + '\n' + sources['columns'] + '\n' + sources['hyperparameters'] + '\n' + sources['configuration_defaults'], 'base_settings')
    md('## 2 · Pengaturan E47\nKandidat ditetapkan sebelum membuka test. Pengurangan daftar kandidat mengubah identitas run; jangan memilih daftar dari hasil test.')
    code('''from google.colab import drive, files
drive.mount('/content/drive')
ROOT_DRIVE = Path('/content/drive/MyDrive/AES/E47')
INPUT_DIR = ROOT_DRIVE / 'inputs'
OUTPUT_ROOT = ROOT_DRIVE / 'runs'
INPUT_DIR.mkdir(parents=True, exist_ok=True)
# False: unduh sumber publik yang sudah diverifikasi; True: tampilkan upload.
UPLOAD_DATASET = False
UPLOAD_RUBRIC = False
ACTIVE_S3 = ['S3_kontrol_E41_total', 'S3_lambda_total_050',
             'S3_tanpa_fusion_LayerNorm', 'S3_LoRA_pilot']
DEVICE = 'cuda'
MAX_EPOCHS = 25
PATIENCE = 5
''', 'e47_settings')
    defs('clean digest dump Bundle contexts_from_bundle mean_by_essay context_token_ids reference_context_positions pair_content_windows pair_batch_windows prompt_answer_masks release device_name ExpectedPoolerNotice encoder tokenizer paired_pretrained_values bge_features split_rubric_sections read_rubric_descriptors rubric_excel_descriptors rubric_bge_features ScalarMix IndependentTraitHeads PromptAwareHeads MultiTraitModel WeightEMA optimizer_groups organization_loss_weights gwet_ac2 excel_value write_excel export_excel_zip seed_everything', 'e41_architecture_support')
    runtime = (ROOT / 'scripts/reset_e47_joint.py').read_text()
    tree = ast.parse(runtime)
    # Split into readable native sections, rather than exec-ing a source string.
    sections = [[], [], [], []]
    for node in tree.body:
        name = getattr(node, 'name', '')
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        part = 0
        if name in ['SingleEncoderJoint', 'FusionJoint', 'make_joint_model', 'JointEngine', 'joint_optimizer_groups', 'joint_loss', 'selection_score', 'category_values', 'one_metric', 'metric_table']:
            part = 1
        elif name in ['train_joint', 'fit_contract', 'cached_fit', 'run_joint_cv', 'seal_selection', 'final_joint_test']:
            part = 2
        elif name in ['prediction_table', 'student_total_table', 'export_joint_results', 'predict_joint_new']:
            part = 3
        sections[part].append(ast.get_source_segment(runtime, node))
    for i, section in enumerate(sections):
        md(['## 3 · Data dan konfigurasi', '## 4 · Lima head dan metrik',
            '## 5 · Training, EMA, cache dan seleksi', '## 6 · Ekspor dan inferensi'][i])
        code('\n\n'.join(section), ['joint_data_helpers', 'joint_models', 'joint_training', 'joint_reports'][i])
    md('## 7 · Ambil dataset dan rubrik\nDefault sumber publik. File input dan hasil disimpan di Drive; file rubrik dibaca dari sheet Rubrik saja.')
    code('''def obtain_input(filename, url, expected_sha=None, upload=False):
    path = INPUT_DIR / filename
    if upload:
        selected = files.upload()
        if len(selected) != 1:
            raise ValueError('Unggah tepat satu file untuk input ini.')
        name, data = next(iter(selected.items()))
        if Path(name).suffix.lower() != '.xlsx':
            raise ValueError('Input harus Excel .xlsx.')
        path.write_bytes(data)
    elif not path.exists():
        with urllib.request.urlopen(url, timeout=120) as response:
            path.write_bytes(response.read())
    if expected_sha and digest(path) != expected_sha:
        raise ValueError('Checksum input tidak cocok: ' + filename)
    return path
''' + f'''
DATASET_SHA256 = {dataset_sha!r}
dataset_path = obtain_input('Dataset_AES_4Sekolah.xlsx',
    {url_root + 'datasets/penelitian/Dataset_AES_4Sekolah.xlsx'!r}, DATASET_SHA256, UPLOAD_DATASET)
rubric_path = obtain_input('Rubrik_AES_Guru_E35.xlsx',
    {url_root + 'eksperimen/03_tiga_input_multi_trait/rubrik/Rubrik_AES_Guru_E35.xlsx'!r},
    None if UPLOAD_RUBRIC else {rubric_sha!r}, UPLOAD_RUBRIC)
bundle = read_joint_data(dataset_path, DATASET_SHA256)
rubric_texts = rubric_excel_descriptors(rubric_path.read_bytes())
rubric_texts, rubric_hash = read_rubric_descriptors(None, 'Rubrik guru unggahan; SHA256:' + digest(rubric_path), rubric_texts)
BASE_CFG = {reference['config']!r}
BASE_CFG.update(dataset=str(dataset_path), output=str(ROOT_DRIVE / 'shared_cache'), device=DEVICE,
                epochs=MAX_EPOCHS, early_stopping_patience=PATIENCE, expected_rows=None,
                input_format='single_sequence', rubric_descriptors_sha256=rubric_hash,
                runtime_versions={{k: version(k) for k in ['torch', 'transformers', 'peft', 'numpy', 'pandas']}},
                python_version=platform.python_version(),
                accelerator_name=torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU',
                bf16_supported=bool(torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else False,
                dataset_sha256=DATASET_SHA256)
BASE_CFG = config(BASE_CFG)
if device_name(BASE_CFG) != 'cuda':
    raise RuntimeError('Pilih runtime GPU untuk training penelitian E47.')
split = make_joint_split(bundle)
ALL_RECIPES = joint_recipes(BASE_CFG)
if not ACTIVE_S3 or any(name not in [r['candidate'] for r in ALL_RECIPES if r['scenario']=='S3'] for name in ACTIVE_S3):
    raise ValueError('Daftar kandidat S3 tidak sah.')
recipes = [r for r in ALL_RECIPES if r['scenario'] != 'S3' or r['candidate'] in ACTIVE_S3]
RUN_ID = identity({{'code': E47_CODE_SHA256, 'dataset': DATASET_SHA256,
                   'split': split['split_sha256'], 'recipes': recipes}})[:20]
output = OUTPUT_ROOT / RUN_ID
output.mkdir(parents=True, exist_ok=True)
dump(output / 'split.json', split)
dump(output / 'cleaning.json', bundle.summary)
dump(output / 'recipes.json', recipes)
print('Setelah pembersihan:', len(bundle.rows), 'jawaban;', bundle.summary['students_retained'], 'siswa')
print('Development:', len(split['development']), 'Test:', len(split['test']))
print('CV fits:', len(recipes)*5, '+ 3 refit; bobot/test disimpan di:', output)
display(pd.DataFrame(recipes)[['candidate','scenario','weight_decay','warmup_ratio','total_loss_weight','lora']])
''', 'prepare_e47')
    md('## 8 · Fitur BGE frozen dan rubrik\nTidak ada skor guru dalam encoder. Cache terikat tiga teks, revision model, dan resep tokenisasi.')
    code("bge = bge_features(bundle, BASE_CFG, output)\nrubric_vectors = rubric_bge_features(rubric_texts, BASE_CFG, output)\n", 'frozen_features')
    md('## 9 · Cross-validation\nSetiap kandidat menjalankan lima fold pada pembagian yang sama. Progres tercetak tiap epoch; hasil fold lengkap dipakai ulang.')
    code('cv_results = []\n', 'cv_start')
    for name in ['S1_transfer_Trial60', 'S2_transfer_Trial60', 'S3_kontrol_E41_total', 'S3_lambda_total_050', 'S3_tanpa_fusion_LayerNorm', 'S3_LoRA_pilot']:
        md('### ' + name)
        code(f'''recipe = next((r for r in recipes if r['candidate'] == {name!r}), None)
if recipe is not None:
    result = run_joint_cv(bundle, split, bge, recipe, rubric_vectors, output)
    cv_results = [r for r in cv_results if r['cfg']['candidate'] != recipe['candidate']] + [result]
    display(metric_table(raw_joint_targets(bundle, result['indices']), result['prediction']).round(5))
''', 'cv_' + name)
    md('## 10 · Kunci seleksi dari development\nObjective: RMSE gabungan lima keluaran setelah normalisasi skala. Subtotal tidak mendominasi karena rentangnya lebih besar. Raw RMSE per trait tetap dilaporkan.')
    code('''if {r['cfg']['candidate'] for r in cv_results} != {r['candidate'] for r in recipes}:
    raise RuntimeError('Selesaikan seluruh CV kandidat aktif sebelum membuka test.')
chosen, seal = seal_selection(cv_results, output, split)
display(pd.DataFrame([{'skenario': s, 'candidate': r['cfg']['candidate'],
                      'objective_development': r['objective'], 'refit_epochs': r['refit_epochs']}
                     for s, r in chosen.items()]))
''', 'selection')
    md('## 11 · Satu refit per skenario dan test\nEpoch refit=ceil median epoch terbaik lima fold. Test tidak memilih kandidat/epoch. Jangan mengubah kandidat setelah melihat test. Hasil test lengkap direuse.')
    code('''test_results = {}
for scenario, result in chosen.items():
    test_results[scenario] = final_joint_test(bundle, split, bge, result, rubric_vectors, output, seal)
    print('TEST', scenario)
    display(metric_table(raw_joint_targets(bundle, split['test']), test_results[scenario]).round(5))
''', 'final_refit_test')
    md('## 12 · Unduh hasil\nExcel04: OOF/test, recall per kategori, dua subtotal, total100 siswa lengkap, dan baris yang dibuang. Excel05: CV/refit/config/seleksi/split. Bobot final EMA terpisah di folder refit setiap skenario.')
    code('''result_zip, result_tables = export_joint_results(bundle, split, cv_results, chosen, test_results, output, seal)
print('ZIP hasil:', result_zip)
files.download(str(result_zip))
''', 'export')
    md('## 13 · Prediksi baru tanpa skor guru\nIsi soal, kunci, dan jawaban. Alternatif: path Excel dengan tiga kolom tersebut; ID_Siswa dan No_Soal opsional untuk agregasi sepuluh soal. Sel ini tidak menjalankan training/test ulang.')
    code('''NEW_QUESTION = ''
NEW_REFERENCE = ''
NEW_ANSWER = ''
NEW_EXCEL_PATH = ''
if NEW_EXCEL_PATH:
    new_frame = pd.read_excel(NEW_EXCEL_PATH)
elif all(t.strip() for t in [NEW_QUESTION, NEW_REFERENCE, NEW_ANSWER]):
    new_frame = pd.DataFrame([{'Pertanyaan':NEW_QUESTION, 'Kunci_Jawaban':NEW_REFERENCE, 'Jawaban':NEW_ANSWER}])
else:
    new_frame = None
    print('Isi tiga teks atau path Excel baru, lalu jalankan ulang hanya cell prediksi ini.')
if new_frame is not None:
    new_predictions, prediction_path = predict_joint_new(new_frame, chosen, rubric_vectors, output)
    display(new_predictions)
    files.download(str(prediction_path))
''', 'new_prediction')
    md('''## Sumber dan batas interpretasi

- S1/S2: transfer resep HPO S3 Trial60. S3 kontrol: kode E41 terverifikasi.
- Lima head, sigmoid subtotal, lambda0.25/0.5, objective seleksi lima output,
  serta LoRA r8/alpha16/LR1e-4 merupakan adaptasi/pilot lokal, bukan optimum paper.
- PaSTO-GNN (2026), DOI10.3389/frai.2026.1842542: rujukan ide LoRA/LayerNorm;
  bukti venueQ1 terbaru2025, bukan verifikasiQ12026. Resep angka LoRA belum
  terkonfirmasi dari paper dan tidak diklaim direplikasi di sini.
- Peters dkk.2018/ScalarMix, AdamW2019 dan sumber EMA mendukung mekanisme;
  sumber dasar tersebut tidak otomatis memenuhi filter paperinti lima tahun/Q1–Q3.
- Perubahan S3 tanpa LayerNorm adalah ablasi komponen yang SUDAH ada diE41;
  normalisasi BGE L2 dan target0–1 tetap. LoRA memakai encoder RoBERTa, bukan
  LLM sebagai penilai. S1/S2 memakai head256, S3 headpertrait64: perbandingan
  adalah tiga sistem yang dirancang, bukan ablasi encoder dengan head identik.
- Tidak ada hasil penelitian GPU E47 saat kode diterbitkan. Uji fixture teknis
  tidak membuktikan akurasi pada dataset penelitian.
''')
    fingerprint = hashlib.sha256('\n'.join(''.join(c['source']) for c in cells if c['cell_type'] == 'code').encode()).hexdigest()
    for i, cell in enumerate(cells):
        cell['id'] = f'e47-{i:03d}'
        cell['source'] = [s.replace(MARKER, fingerprint) for s in cell['source']]
    result = {'nbformat': 4, 'nbformat_minor': 5, 'cells': cells,
              'metadata': {'colab': {'name': NAME, 'provenance': []},
                           'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                           'accelerator': 'GPU', 'aes_standalone': {'experiment': 'Reset_E47_JointTraitTotal',
                                                                   'code_sha256': fingerprint,
                                                                   'base_e41_code_sha256': notebook['metadata']['aes_standalone']['code_sha256']}}}
    data = json.dumps(result, ensure_ascii=False, indent=1) + '\n'
    for folder in [ROOT / 'notebooks/multitrait_reset', GROUP / 'notebooks']:
        (folder / NAME).write_text(data)
    (GROUP / 'src' / Path(__file__).name).write_text(Path(__file__).read_text())
    (GROUP / 'src/reset_e47_joint.py').write_text(runtime)
    print(NAME, len(cells), 'cells', fingerprint)


if __name__ == '__main__':
    build()
