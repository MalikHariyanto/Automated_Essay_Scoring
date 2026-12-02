"""Build standalone E48 native Colab cells from locked E47 and local HPO runtime."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUP = ROOT / 'eksperimen/03_tiga_input_multi_trait'
NAME = 'AES_Reset_E48_S3_Bayesian_MultiTrait_Total_GPU.ipynb'
MARKER = '__E48_CODE_SHA256__'
# Input/report-only revision: retain the validated training/cache contract.
TRAINING_CODE_SHA256 = 'b5a26666ba7cdb11c190ee832f556e74be3ec06ccb7fe8043b48c6c9c5f66be0'


def build():
    base = json.loads((ROOT/'notebooks/multitrait_reset/AES_Reset_E47_S1S2S3_MultiTrait_Total_GPU.ipynb').read_text())
    parent_hash = base['metadata']['aes_standalone']['code_sha256']
    assert parent_hash == 'ddf55072f29a203481004c6d176e061a1841ae810f74c82f8137e3176cd5d750'
    sources = {c['metadata']['aes_multitrait_role']: ''.join(c['source']) for c in base['cells'] if c['cell_type']=='code'}
    cells=[]
    def md(text):cells.append({'cell_type':'markdown','metadata':{},'source':text.splitlines(keepends=True)})
    def code(text,role):
        compile(text,role,'exec')
        cells.append({'cell_type':'code','metadata':{'aes_multitrait_role':role},'source':text.splitlines(keepends=True),'outputs':[],'execution_count':None})
    md('''# E48 · Bayesian optimization S3 · empat trait + subtotal

Lanjutan **E47** pada dataset empat sekolah yang sama. Hanya S3 dilatih;
S1/S2 tetap pembanding historis E47. Soal+kunci menjadi satu konteks, lalu
jawaban siswa; skor guru masuk loss/metrik saja. Tidak ada LLM teacher.

**Input otomatis:** dataset dan rubrik publik diunduh dari revisi GitHub terkunci,
lalu diperiksa checksum-nya. File Drive yang cocok dipakai ulang. ZIP hasil E47
privat dicari di folder input E48 dan hasil run E47 pada Drive; upload hanya
diminta jika belum ditemukan atau ada beberapa versi berbeda. File hasil dan
bobot privat tetap tersimpan di Drive, tidak diunggah ke GitHub.

**Rencana:** delapan konfigurasi termasuk kontrol S3 E47 lambda0,50, lima fold
identik. Empat hyperparameter dicari: LR RoBERTa, LR head trait, LR head subtotal,
dan dropout MLP. TPE Optuna, satu trial/sesi, tanpa pruning. Tujuh kandidat baru
=35fit CV; jika runtime kontrol berbeda, tambah5fit kontrol fresh =40fit.
OOF kontrol lama diverifikasi, bukan dianggap training E48 baru. Fit yang selesai
direuse; fit terputus diulang. Setelah seluruh CV: kunci konfigurasi, satu refit,
test, lalu prediksi baru. Epoch refit=ceil median epoch terbaik, bukan dipaksa25.

Test E47 **sudah pernah dilihat** dalam penelitian. Test tidak menjadi objective
pencarian ini, tetapi perbandingan pada holdout yang sama bersifat eksploratif.
OOF setelah pencarian juga merupakan hasil seleksi, bukan estimasi bebas bias
HPO. Konfirmasi lintas seed/nested CV/data siswa baru tidak dijalankan otomatis.
''')
    md('## 1 · Setup runtime GPU\nPilih L4 jika ingin menyamai kontrol E47. Runtime lain didukung dengan kontrol fresh otomatis. Jalankan dari atas pada sesi Colab baru.')
    setup=sources['dependency_setup'].replace("'peft==0.14.0'", "'peft==0.14.0', 'optuna==4.5.0'")
    code(setup,'dependency_setup')
    imports=sources['imports'].replace("SCENARIOS = ('S1', 'S2', 'S3')", "SCENARIOS = ('S3',)")
    imports=imports.replace('NOTEBOOK_CODE_SHA256='+repr(parent_hash),'NOTEBOOK_CODE_SHA256='+repr(MARKER))
    code(imports+'\nE48_CODE_SHA256 = '+repr(TRAINING_CODE_SHA256)+'\n','imports')
    code(sources['base_settings'],'base_settings')
    md('## 2 · Pengaturan E48\nDelapan konfigurasi termasuk kontrol; empat rentang adalah pilot lokal, bukan optimum paper. Weight decay dan warmup tetap digunakan.')
    code('''from google.colab import drive, files
drive.mount('/content/drive')
ROOT_DRIVE = Path('/content/drive/MyDrive/AES/E48')
INPUT_DIR = ROOT_DRIVE / 'inputs'
INPUT_DIR.mkdir(parents=True, exist_ok=True)
# Kosong = GitHub otomatis untuk dataset/rubrik; cari Drive untuk ZIP E47.
# Isi path sendiri hanya jika ingin memilih file tertentu.
DATASET_PATH = ''
RUBRIC_PATH = ''
E47_RESULTS_PATH = ''
TOTAL_CONFIGURATIONS = 8  # termasuk satu kontrol, bukan delapan kandidat tambahan
SAMPLER_SEED = 20261202
FORCE_FRESH_CONTROL = False  # runtime berbeda selalu membuat kontrol fresh
RUN_FINAL_REFIT_TEST = True
MAX_EPOCHS = 25
PATIENCE = 5
DEVICE = 'cuda'
''','e48_settings')
    for title,role in [('Arsitektur E41 yang diwarisi E47','e41_architecture_support'),
                       ('Data dan split E47','joint_data_helpers'),('Model lima keluaran dan metrik E47','joint_models'),
                       ('Training E47: AdamW, EMA, early stopping, cache','joint_training'),
                       ('Pelaporan dan prediksi tanpa label','joint_reports')]:
        md('## '+title+'\nDefinisi ditampilkan langsung dalam cell; belum menjalankan training.')
        code(sources[role],role)
    runtime=(ROOT/'scripts/reset_e48_hpo.py').read_text();parts=[[],[],[],[],[]]
    for node in ast.parse(runtime).body:
        if isinstance(node,ast.Expr) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str):continue
        name=getattr(node,'name','');part=0
        if name in ['e48_optimizer_groups','fit_contract']:part=1
        elif name in ['read_e47_archive','e48_base_config','validate_e47_reference','runtime_matches']:part=2
        elif name in ['trial_quality','search_distributions','search_recipe','e48_search']:part=3
        elif name in ['e48_seal','e48_report']:part=4
        # Assignment alias must execute AFTER optimizer definition.
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='joint_optimizer_groups' for t in node.targets):part=1
        parts[part].append(ast.get_source_segment(runtime,node))
    for title,role,part in zip(['Ruang pencarian TPE','Kelompok optimizer dan identitas E48','Validasi tiga input dan kontrol OOF',
                              'Pencarian Bayesian yang bisa dilanjutkan','Seleksi dan laporan E48'],
                             ['e48_search_space','e48_optimizer','e48_reference','e48_search','e48_reports'],parts):
        md('## '+title);code('\n\n'.join(part),role)
    md('## 3 · Ambil input otomatis dan verifikasi\nDataset/rubrik berasal dari GitHub dengan revisi dan checksum terkunci. ZIP hasil E47 tetap privat di Drive; upload hanya jika belum ditemukan. Nilai0 dikecualikan pada memori tanpa mengubah workbook sumber.')
    input_helpers=(ROOT/'scripts/e48_inputs.py').read_text()
    code(input_helpers,'e48_input_helpers')
    public_commit='8f1fd236b9b53dd08e0547914dc39bb1ab312e79'
    public_root='https://raw.githubusercontent.com/MalikHariyanto/Automated_Essay_Scoring/'+public_commit+'/'
    rubric_sha=hashlib.sha256((GROUP/'rubrik/Rubrik_AES_Guru_E35.xlsx').read_bytes()).hexdigest()
    code(f"PUBLIC_INPUT_ROOT = {public_root!r}\nDATASET_SHA256 = '9889f3e4046a87af89a2477648016fbf1ccb41051054cde45e55b152d4b341ad'\nRUBRIC_SHA256 = {rubric_sha!r}\n"+'''
dataset_path = e48_public_input(DATASET_PATH, 'Dataset_AES_4Sekolah.xlsx',
    PUBLIC_INPUT_ROOT+'datasets/penelitian/Dataset_AES_4Sekolah.xlsx', DATASET_SHA256)
rubric_path = e48_public_input(RUBRIC_PATH, 'Rubrik_AES_Guru_E35.xlsx',
    PUBLIC_INPUT_ROOT+'eksperimen/03_tiga_input_multi_trait/rubrik/Rubrik_AES_Guru_E35.xlsx',
    RUBRIC_SHA256, allow_custom=True)
e47_path = e48_private_archive(E47_RESULTS_PATH)
'''+'''
archive = read_e47_archive(e47_path)
DATASET_SHA256 = '9889f3e4046a87af89a2477648016fbf1ccb41051054cde45e55b152d4b341ad'
bundle = read_joint_data(dataset_path, DATASET_SHA256)
rubric_texts = rubric_excel_descriptors(rubric_path.read_bytes())
# Sumber menjadi bagian hash rubrik: gunakan string yang persis sama dengan E47.
rubric_texts, rubric_hash = read_rubric_descriptors(None,
    'Rubrik guru unggahan; SHA256:' + digest(rubric_path), rubric_texts)
current_runtime = {
    'dataset':str(dataset_path), 'dataset_sha256':DATASET_SHA256,
    'output':str(ROOT_DRIVE / 'shared_cache'), 'device':DEVICE,
    'epochs':MAX_EPOCHS, 'early_stopping_patience':PATIENCE,
    'rubric_descriptors_sha256':rubric_hash,
    'runtime_versions':{k:version(k) for k in ['torch','transformers','peft','numpy','pandas']},
    'python_version':platform.python_version(),
    'accelerator_name':torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU',
    'bf16_supported':bool(torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else False,
    'optuna_version':version('optuna'), 'e47_archive_sha256':archive['archive_sha256']}
BASE_CFG, legacy_cfg = e48_base_config(archive, current_runtime)
if device_name(BASE_CFG) != 'cuda':
    raise RuntimeError('Pilih runtime GPU sebelum training penelitian.')
split = make_joint_split(bundle)
reference = validate_e47_reference(archive, bundle, split, BASE_CFG)
run_contract = {'code':E48_CODE_SHA256,'cfg':BASE_CFG,'split':split['split_sha256'],
                'trials':TOTAL_CONFIGURATIONS,'sampler_seed':SAMPLER_SEED,
                'force_fresh_control':FORCE_FRESH_CONTROL}
output = ROOT_DRIVE / 'runs' / identity(run_contract)[:20]
output.mkdir(parents=True, exist_ok=True)
dump(output/'split.json', split)
dump(output/'cleaning.json', bundle.summary)
print('Valid:',len(bundle.rows),'jawaban;',bundle.summary['students_retained'],'siswa')
print('Development:',len(split['development']),'Test:',len(split['test']))
print('Runtime sama E47:',runtime_matches(legacy_cfg,BASE_CFG))
print('CV baru:',(TOTAL_CONFIGURATIONS-1)*5,
      '+5 kontrol jika runtime berbeda/force fresh. Belum refit/test.')
print('Folder resume:',output)
display(pd.DataFrame([{'parameter':k,**v} for k,v in SEARCH_SPACE.items()]))
''','prepare_e48')
    md('## 4 · Fitur frozen BGE dan rubrik\nBGE tidak dilatih. Cache fitur hanya bergantung pada teks/revisi/tokenisasi, tidak memakai skor guru sebagai fitur.')
    code("bge = bge_features(bundle, BASE_CFG, output)\nrubric_vectors = rubric_bge_features(rubric_texts, BASE_CFG, output)\n",'frozen_features')
    md('## 5 · Jalankan delapan konfigurasi\nSatu penulis study: jangan buka dua runtime pada folder yang sama. Tiga trial awal (termasuk anchor) adalah startup sampler; trial berikutnya memakai TPE. Tidak melakukan pruning atau menganggap fold parsial sebagai hasil lima fold. Jalankan ulang dari atas untuk resume; input path boleh diisi agar tidak perlu upload ulang.')
    code('''cv_results, study, audit = e48_search(bundle, split, bge, rubric_vectors,
    BASE_CFG, reference, legacy_cfg, output,
    total_trials=TOTAL_CONFIGURATIONS, sampler_seed=SAMPLER_SEED,
    force_fresh_control=FORCE_FRESH_CONTROL)
''','run_hpo')
    md('## 6 · Kunci pilihan dari development\nObjective utama tetap minimum RMSE lima keluaran ternormalisasi. QWK dan jumlah empat trait benar dilaporkan; penurunan keduanya ditandai sebagai trade-off, bukan ditutupi. Belum konfirmasi multi-seed.')
    code('''winner, seal, trial_summary = e48_seal(cv_results, split, bundle, output, audit)
display(trial_summary.sort_values('normalized_RMSE_5outputs'))
print('Terpilih:',winner['cfg']['candidate'],'epoch refit:',winner['refit_epochs'])
print('Trade-off QWK/jumlah benar:',seal['tradeoff_QWK_or_joint'])
cv_zip, _, _ = e48_report(bundle, split, cv_results, winner, seal, output, e47_path)
print('Cadangan hasil CV:',cv_zip)
''','selection')
    md('## 7 · Satu refit dan evaluasi test\nSeluruh kandidat sudah terkunci. Epoch memakai median terbaik CV; refit memakai seluruh development. Test E47 yang sama sudah pernah ditinjau, jadi perbandingan bersifat eksploratif. Set RUN_FINAL_REFIT_TEST=False sebelum Run all jika hanya ingin pencarian CV; jangan memakai hasil test untuk mengubah ruang pencarian.')
    code('''test_prediction = None
if RUN_FINAL_REFIT_TEST:
    test_prediction = final_joint_test(bundle, split, bge, winner, rubric_vectors, output, seal)
    display(metric_table(raw_joint_targets(bundle, split['test']), test_prediction))
    print('TEST S3 selesai. S1/S2 tidak dilatih ulang.')
else:
    print('Refit/test dilewati sesuai pengaturan; hasil hanya CV.')
''','final_refit_test')
    md('## 8 · Unduh workbook04/05\nExcel04: OOF/test, recall, prediksi, dua subtotal dan total100 siswa lengkap. Excel05: seluruh konfigurasi, HPO, riwayat CV/refit, seleksi serta split. Bobot final EMA tetap terpisah di Drive. Jangan mengunggah workbook privat ke repo publik.')
    code('''result_zip, tables04, tables05 = e48_report(bundle, split, cv_results, winner, seal,
                                                output, e47_path, test_prediction)
print('Hasil:', result_zip)
files.download(str(result_zip))
''','export')
    md('## 9 · Prediksi baru tanpa skor guru\nSetelah refit, isi tiga teks atau Excel dengan kolom Pertanyaan, Kunci_Jawaban, Jawaban. Tidak menjalankan CV atau test lagi.')
    code('''NEW_QUESTION = ''
NEW_REFERENCE = ''
NEW_ANSWER = ''
NEW_EXCEL_PATH = ''
if NEW_EXCEL_PATH:
    new_frame = pd.read_excel(NEW_EXCEL_PATH)
elif all(x.strip() for x in [NEW_QUESTION,NEW_REFERENCE,NEW_ANSWER]):
    new_frame = pd.DataFrame([{'Pertanyaan':NEW_QUESTION,'Kunci_Jawaban':NEW_REFERENCE,'Jawaban':NEW_ANSWER}])
else:
    new_frame = None
    print('Isi tiga teks/path Excel, lalu jalankan ulang hanya cell ini.')
if new_frame is not None:
    predictions, prediction_path = predict_joint_new(new_frame, {'S3':winner}, rubric_vectors, output)
    renamed = prediction_path.with_name('Prediksi_Baru_E48.xlsx')
    prediction_path.replace(renamed)
    display(predictions)
    files.download(str(renamed))
''','new_prediction')
    md('''## Provenance dan batas

- Arsitektur/loss berasal dari E47 yang mengadaptasi E41. Delapan konfigurasi
  bukan delapan teknologi; hanya empat hyperparameter training lokal.
- Bischl dkk. (2023), *Hyperparameter optimization: Foundations, algorithms,
  best practices, and open challenges*, DOI https://doi.org/10.1002/widm.1484:
  dasar metode HPO umum, bukan bukti angka optimum AES multi-trait.
- TPE: Bergstra dkk. (2011), *Algorithms for Hyper-Parameter Optimization*;
  Optuna: Akiba dkk. (2019), DOI https://doi.org/10.1145/3292500.3330701.
  Sumber fondasi tersebut di luar rentang lima tahun; tidak diklaim memenuhi
  filter paper inti AES/Q1–Q3/SINTA1–2. Rentang, seed dan budget adalah keputusan lokal.
- Jika kontrol memakai GPU/library berbeda, kontrol fresh dilatih otomatis.
  OOF E47 diarsipkan sebagai pembanding, tidak ditandai hasil fit baru E48.
- Tidak ada jaminan seluruh metrik naik atau S3 mengalahkan S1. Perbandingan
  konfigurasi hasil HPO bukan penjelasan kausal tiap hyperparameter.
- OOF dipakai dalam pencarian sehingga performanya berpotensi optimistis.
  Test lama yang digunakan kembali bersifat eksploratif. Konfirmasi multi-seed
  dan data siswa baru belum menjadi bukti sampai benar-benar dijalankan.
''')
    fingerprint=hashlib.sha256('\n'.join(''.join(c['source']) for c in cells if c['cell_type']=='code').encode()).hexdigest()
    for i,c in enumerate(cells):
        c['id']=f'e48-{i:03d}';c['source']=[x.replace(MARKER,fingerprint) for x in c['source']]
    notebook={'nbformat':4,'nbformat_minor':5,'cells':cells,'metadata':{
        'colab':{'name':NAME,'provenance':[]},'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'accelerator':'GPU','aes_standalone':{'experiment':'Reset_E48_S3_Bayesian','code_sha256':fingerprint,
                                             'parent_e47_code_sha256':parent_hash,'training_code_sha256':TRAINING_CODE_SHA256}}}
    data=json.dumps(notebook,ensure_ascii=False,indent=1)+'\n'
    for directory in [ROOT/'notebooks/multitrait_reset',GROUP/'notebooks']:(directory/NAME).write_text(data)
    (GROUP/'src'/Path(__file__).name).write_text(Path(__file__).read_text())
    (GROUP/'src/reset_e48_hpo.py').write_text(runtime)
    (GROUP/'src/e48_inputs.py').write_text(input_helpers)
    print(NAME,len(cells),'cells',fingerprint)


if __name__=='__main__':build()
