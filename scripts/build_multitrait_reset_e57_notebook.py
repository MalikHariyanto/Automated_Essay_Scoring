"""Build the standalone, sectioned E57 notebook. No training runs in this builder."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'notebooks/multitrait_reset/AES_Reset_E48_S3_Bayesian_MultiTrait_Total_GPU.ipynb'
NAME = 'AES_Reset_E57_S3_E48_SIL_Org_Lang.ipynb'
MARKER = '__E57_NOTEBOOK_CODE_SHA256__'


def definitions(source):
    return {n.name: ast.get_source_segment(source, n)
            for n in ast.parse(source).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


def build():
    base = json.loads(BASE.read_text())
    roles = {c['metadata'].get('aes_multitrait_role'): ''.join(c['source'])
             for c in base['cells'] if c['cell_type'] == 'code'}
    support = definitions(roles['e41_architecture_support'])
    data = definitions(roles['joint_data_helpers'])
    models = definitions(roles['joint_models'])
    reports = definitions(roles['joint_reports'])
    metrics = definitions(roles['joint_models'])
    runtime = definitions((ROOT / 'scripts/reset_e57_sil.py').read_text())
    checkpoint = json.loads((ROOT / 'eksperimen/03_tiga_input_multi_trait/output/checkpoints/E48.json').read_text())
    cfg = next(r['config'] for r in checkpoint['candidate_configurations'] if r['candidate'] == 'E48_00_control').copy()
    cfg.pop('optuna_version', None)
    cells = []

    def md(text):
        cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': text.splitlines(keepends=True)})

    def code(role, text):
        text = text.rstrip() + '\n'
        ast.parse(text)
        cells.append({'cell_type': 'code', 'metadata': {'aes_multitrait_role': role},
                      'source': text.splitlines(keepends=True), 'outputs': [], 'execution_count': None})

    def section(number, title, explanation):
        md(f'<a id="proses-{number:02}"></a>\n## {number:02} · {title}\n\n{explanation}\n')

    def join(group, names):
        return '\n\n'.join(group[name] for name in names)

    md('''# E57 · Satu S3 E48 + SIL Organisasi dan Kebahasaan

**Input GitHub otomatis → Run all → satu ZIP laporan otomatis diunduh.**
Perangkat dipilih otomatis oleh kode. Untuk akselerasi, pilih hardware GPU lewat menu runtime Colab.

**Hipotesis:** regularisasi dua sudut pandang jawaban yang sama dapat membuat
representasi Organisasi dan Kebahasaan lebih stabil terhadap konteks. Fondasi tepat
E48_00_control: concat RoBERTa+BGE, ScalarMix, rubrik, EMA, loss MSE berbobot
Organisasi 1,2 dan subtotal λ=0,50. Target masing-masing QWK ≥0,50 adalah sasaran,
bukan hasil yang dijamin.

**Satu resep S3, bukan pencarian kandidat:** 5 fit CV + 1 refit development + 1
evaluasi TEST. Tidak melatih kontrol E48 lagi, S1/S2, sweep, gate, CE, TCL atau GroupDRO.
Lima fold mengukur satu resep pada partisi berbeda, bukan lima skenario.

SIL memakai hidden64 sebelum residual prompt/rubrik/GELU: dua view memakai
encoder/proyeksi/head-linear yang sama. View aware tetap tiga input asli;
view agnostic hanya jawaban, tanpa prompt/referensi/rubrik. View tambahan hanya
untuk training. Inferensi/validasi/TEST tetap satu view tiga input seperti E48.
Tidak ada parameter model baru. Recompute aktivasi menjaga memori effective batch8;
dua view menambah komputasi dibanding E48 biasa.

Adaptasi lokal dari Wang & Yu2025, SICTS, Persamaan11–12. Paper menyebut constraint
std; implementasi di sini menetapkan MSE fitur +1,0×MSE std, koefisien SIL0,05 dan
epsilon1e−6 sebagai pilihan eksperimen lokal, bukan angka optimum/replika paper.
TCL tidak ditambahkan. [Paper](https://aclanthology.org/2025.findings-emnlp.142/).

ZIP berisi seluruh laporan yang diminta: Excel04 evaluasi/prediksi/benar per jawaban,
Excel05 history training/validasi/refit/testing, grafik, konfigurasi dan manifest hash.
Bobot refit EMA disimpan di folder run untuk penggunaan model berikutnya; ZIP laporan
tetap ringan. Metrik RMSE/MAE utama sudah dinormalisasi rentang skor; nilai asli disimpan
di kolom `_raw`. QWK/Pearson/AC2 tidak dibagi rentang lagi.

Training metrics dihitung **online sebelum setiap update**, tanpa evaluasi training
tambahan yang memperpanjang run; labelnya jelas berbeda dari validasi EMA.
TEST hanya dibuka setelah epoch refit dikunci dari CV. Holdout ini pernah dilihat
dalam penelitian, sehingga hasil berikut bersifat eksploratif.

''')
    md('### Peta proses\n\n' + '\n'.join(
        f'- [{i:02} · {title}](#proses-{i:02})' for i, title in enumerate([
            'Dependensi', 'Import', 'Resep dan folder', 'Unduh input', 'Baca data/rubrik',
            'Split siswa dan duplikat', 'Tokenisasi tiga input', 'Tokenisasi jawaban saja',
            'Encoder dan cache BGE', 'Fitur frozen kedua view', 'Fitur rubrik',
            'ScalarMix dan head E48', 'Model S3 dan dua view', 'EMA dan optimizer',
            'Metrik normalisasi', 'Objective SIL', 'Loop training', 'Cache fit lengkap',
            'Lima fold satu resep', 'Kunci epoch refit', 'Satu refit dan TEST',
            'Susun tabel laporan', 'Buat dan verifikasi ZIP', 'Unduh otomatis'], 1)))

    section(1, 'Dependensi', 'Pertahankan Torch/CUDA dan pustaka numerik runtime; tidak menginstal Optuna atau menjalankan HPO.')
    dep = roles['dependency_setup'].replace(
        "'peft==0.14.0', 'optuna==4.5.0'", "'matplotlib>=3.7,<4'")
    dep = dep.replace('/tmp/aes35_native_constraints.txt', '/tmp/aes57_native_constraints.txt')
    code('dependency_setup', dep)

    section(2, 'Import', 'Semua definisi dan training berjalan langsung di kernel notebook; tidak ada worker/skrip training remote.')
    imports = roles['imports']
    imports = '\n'.join(line for line in imports.splitlines()
                        if not line.startswith(('NOTEBOOK_CODE_SHA256=', 'E47_CODE_SHA256 =', 'E48_CODE_SHA256 =')))
    imports += f"\nfrom datetime import datetime, timezone\nfrom torch.utils.checkpoint import checkpoint as activation_checkpoint\nNOTEBOOK_CODE_SHA256 = '{MARKER}'\n"
    code('imports', imports)

    section(3, 'Resep E48, SIL dan folder', 'Parameter tetap E48_00_control. Tidak perlu mengisi GPU/CPU atau upload ZIP hasil lama. Folder lokal menyimpan fit yang sudah selesai agar cell CV dapat dilanjutkan.')
    settings = roles['base_settings']
    settings = settings.replace("DEVICE = 'cuda'", "DEVICE = 'auto'  # Dipilih otomatis; bukan menu eksperimen.")
    settings = settings.replace("SCOPE = 'reset_e20_e19_checkpoint_ab'", "SCOPE = 'reset_e57_s3_sil_org_lang'")
    code('base_settings', settings)
    code('e57_settings', '''ROOT_RUNS = Path('/content/AES/E57') if Path('/content').exists() else Path.cwd()/'AES_E57'
INPUT_DIR = ROOT_RUNS/'inputs'
INPUT_DIR.mkdir(parents=True, exist_ok=True)
DATASET_PATH = ''  # Kosong = unduh GitHub otomatis dengan SHA256 terkunci.
RUBRIC_PATH = ''
SIL_WEIGHT = 0.05
SIL_STD_WEIGHT = 1.0
SIL_EPSILON = 1e-6
E57_CRITERION = 'minimum pooled normalized RMSE five outputs; E48 checkpoint rule'
''')
    code('serialization', join(runtime, ['json_ready', 'dump']) + '\n\n' + support['digest'])

    section(4, 'Unduh dataset dan rubrik dari GitHub', 'Commit dan checksum dipin. File lokal hanya direuse jika hash cocok. Tidak membaca hasil eksperimen lama.')
    e54 = json.loads((ROOT/'notebooks/multitrait_reset/AES_Reset_E54_S3_Concat_WeightedCE_GPU.ipynb').read_text())
    download = next(''.join(c['source']) for c in e54['cells']
                    if c['metadata'].get('aes_multitrait_role') == 'e54_input_helpers')
    download = download.replace('e54_public_input', 'e57_public_input').replace('file Drive', 'file lokal').replace('File Drive', 'File lokal')
    code('input_helper', download)
    code('download_inputs', '''PUBLIC_INPUT_ROOT = 'https://raw.githubusercontent.com/MalikHariyanto/Automated_Essay_Scoring/8f1fd236b9b53dd08e0547914dc39bb1ab312e79/'
DATASET_SHA256 = '9889f3e4046a87af89a2477648016fbf1ccb41051054cde45e55b152d4b341ad'
RUBRIC_SHA256 = '5e36066dfa31d8b158bd54a14211046099ea752ef6f1156866f4c6a34ecf87e3'
dataset_path = e57_public_input(DATASET_PATH, 'Dataset_AES_4Sekolah.xlsx',
    PUBLIC_INPUT_ROOT+'datasets/penelitian/Dataset_AES_4Sekolah.xlsx', DATASET_SHA256)
rubric_path = e57_public_input(RUBRIC_PATH, 'Rubrik_AES_Guru_E35.xlsx',
    PUBLIC_INPUT_ROOT+'eksperimen/03_tiga_input_multi_trait/rubrik/Rubrik_AES_Guru_E35.xlsx', RUBRIC_SHA256)
''')

    section(5, 'Baca data dan deskriptor rubrik', 'Dua jawaban bernilai nol dikecualikan seperti E48; bukan seluruh siswa. Empat skor guru hanya target, tidak dimasukkan ke input encoder.')
    code('data_definitions', "@dataclass\n" + support['Bundle'] + '\n\n' + support['clean'] + '\n\n' +
         "OUTPUT_NAMES = ['isi','organisasi','kebahasaan','mekanik','subtotal']\nJOINT_MIN = np.array([1,1,1,1,4],dtype=np.float32)\nJOINT_SPAN = np.array([3,1,1,1,6],dtype=np.float32)\n" +
         join(data, ['identity', 'read_joint_data', 'raw_joint_targets']))
    code('rubric_definitions', join(support, ['split_rubric_sections', 'read_rubric_descriptors', 'rubric_excel_descriptors']))
    code('read_inputs', '''bundle = read_joint_data(dataset_path, DATASET_SHA256)
rubric_texts = rubric_excel_descriptors(rubric_path.read_bytes())
rubric_texts, rubric_hash = read_rubric_descriptors(
    None, 'Rubrik guru unggahan; SHA256:'+digest(rubric_path), rubric_texts)
print('Jawaban valid:',len(bundle.rows),'| siswa:',bundle.summary['students_retained'])
''')

    section(6, 'Split kelompok siswa dan jawaban duplikat', 'Split/fold harus identik dengan E48. Kelompok siswa dan jawaban identik tidak boleh menyeberang train/validation/test. Tidak menggunakan skor test untuk memilih treatment.')
    code('split_definitions', data['make_joint_split'] + '\n\n' + support['device_name'])
    code('prepare', 'E48_CONTROL_CFG = '+repr(cfg)+'\n'+'''if rubric_hash != E48_CONTROL_CFG['rubric_descriptors_sha256']:
    raise ValueError('Rubrik berbeda dari E48_00_control.')
BASE_CFG = config({**E48_CONTROL_CFG, 'device':'auto', 'scenario':'S3',
    'candidate':'E57_S3_SIL_Org_Lang', 'dataset':str(dataset_path), 'dataset_sha256':DATASET_SHA256,
    'output':str(ROOT_RUNS/'shared_cache'), 'input_format':'single_sequence',
    'sil_weight':SIL_WEIGHT, 'sil_std_weight':SIL_STD_WEIGHT, 'sil_epsilon':SIL_EPSILON,
    'sil_targets':['organisasi','kebahasaan'], 'sil_view':'answer_only_fixed_capacity_v1',
    'sil_representation':'shared_pre_residual_linear64', 'sil_batch_axis':0,
    'selection_criterion':E57_CRITERION,
    'runtime_versions':{k:version(k) for k in ['torch','transformers','numpy','pandas']},
    'python_version':platform.python_version(),
    'accelerator_name':torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'})
if (BASE_CFG['effective_batch'] < 2 or BASE_CFG['micro_batch'] != 1
    or not math.isfinite(BASE_CFG['sil_weight']) or BASE_CFG['sil_weight'] <= 0
    or not math.isfinite(BASE_CFG['sil_std_weight']) or BASE_CFG['sil_std_weight'] < 0
    or not math.isfinite(BASE_CFG['sil_epsilon']) or BASE_CFG['sil_epsilon'] <= 0):
    raise ValueError('Konfigurasi SIL tidak sah.')
split = make_joint_split(bundle)
if split['split_sha256'] != '180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc':
    raise ValueError('Split/fold berbeda dari E48.')
output = ROOT_RUNS/'runs'/identity({'code':NOTEBOOK_CODE_SHA256,'cfg':BASE_CFG,'split':split['split_sha256']})[:20]
output.mkdir(parents=True,exist_ok=True)
dump(output/'split.json',split)
dump(output/'configuration.json',BASE_CFG)
dump(output/'cleaning.json',bundle.summary)
print('Perangkat otomatis:',device_name(BASE_CFG),'|',BASE_CFG['accelerator_name'])
print('SATU RESEP S3 | 5 CV + 1 refit + 1 TEST | tanpa kontrol/sweep')
print('Development:',len(split['development']),'| TEST:',len(split['test']))
print('Folder hasil/resume:',output)
display(pd.DataFrame([{'candidate':BASE_CFG['candidate'],'SIL':SIL_WEIGHT,
    'target':'Organisasi dan Kebahasaan','epoch_max':BASE_CFG['epochs'],
    'batch_efektif':BASE_CFG['effective_batch'],'micro_batch':BASE_CFG['micro_batch']}]))
''')

    section(7, 'Tokenisasi tiga input utama', 'Jalur inferensi E48 dipertahankan: soal+referensi+jawaban, window meliputi seluruh jawaban. Mask membedakan token konteks dan jawaban.')
    code('paired_tokenization', join(support, ['contexts_from_bundle', 'mean_by_essay', 'context_token_ids',
        'reference_context_positions', 'pair_content_windows', 'pair_batch_windows', 'prompt_answer_masks']))
    section(8, 'Tokenisasi jawaban saja', 'View tambahan benar-benar tidak menerima teks soal, referensi atau rubrik. Kapasitas window tetap, sehingga panjang konteks tidak menjadi petunjuk tersembunyi.')
    code('agnostic_tokenization', runtime['answer_only_windows'])

    section(9, 'Encoder dan cache frozen', 'RoBERTa ikut fine-tuning; BGE frozen. Cache diverifikasi identitas dan SHA256. Tidak ada label yang dibaca saat embedding.')
    code('encoder_helpers', join(support, ['release', 'ExpectedPoolerNotice', 'encoder', 'tokenizer',
                                           'paired_pretrained_values', 'bge_features']))
    code('agnostic_bge_helper', runtime['agnostic_bge_features'])
    section(10, 'Hitung fitur frozen dua view', 'BGE aware untuk inferensi seluruh data; BGE agnostic cukup development. View TEST tambahan tidak dihitung dan tidak digunakan oleh SIL.')
    code('frozen_features', '''bge_aware = bge_features(bundle, BASE_CFG, output)
bge_agnostic = agnostic_bge_features(bundle, split['development'], BASE_CFG, output)
bge = {'aware':bge_aware, 'agnostic':bge_agnostic, 'agnostic_indices':split['development']}
print('BGE aware:',tuple(bge_aware.shape),'| agnostic development:',len(split['development']))
''')
    section(11, 'Embedding rubrik asli', 'Rubrik empat aspek sama dengan E48. Jalur agnostic tidak memanggil attention rubrik; jalur utama tetap memakainya.')
    code('rubric_embedding_helper', support['rubric_bge_features'])
    code('rubric_features', "rubric_vectors = rubric_bge_features(rubric_texts, BASE_CFG, output)\n")

    section(12, 'ScalarMix dan head E48', 'Pertahankan layer, inisialisasi, dropout dan empat head E48. Tidak menambah gate, expert atau parameter baru.')
    code('scalar_mix', support['ScalarMix'])
    code('trait_heads', join(support, ['IndependentTraitHeads', 'PromptAwareHeads']))
    code('base_model', support['MultiTraitModel'])
    section(13, 'Satu model S3 dengan dua view training', 'Hidden64 Org/Lang sebelum residual dibandingkan dengan peta linear yang sama. Prediksi lima keluaran utama identik strukturnya dengan E48. Tidak ada model S1/S2/kontrol.')
    fusion = models['FusionJoint']
    tree = ast.parse(fusion)
    init = tree.body[0].body[0]
    init.body = [n for n in init.body if not (isinstance(n, ast.If) and ast.unparse(n.test) == "cfg['lora']")]
    fusion = ast.unparse(tree)
    code('fusion_e48', fusion)
    code('sil_model', join(runtime, ['SILFusionJoint', 'make_joint_model']))
    code('engine', runtime['JointEngine'])

    section(14, 'EMA dan optimizer', 'AdamW dan LR grup E48 tetap. EMA hanya diperbarui setelah optimizer benar-benar berhasil; BGE tidak dilatih.')
    code('ema_and_optimizer', join(support, ['WeightEMA', 'optimizer_groups', 'organization_loss_weights', 'seed_everything']))
    code('e48_optimizer', roles['e48_optimizer'].split('\ndef fit_contract(')[0])

    section(15, 'Metrik dan normalisasi rentang', 'Isi dibagi rentang3, tiga trait biner rentang1, subtotal6, Total10060. RMSE/MAE utama setara; angka asli terpisah. Hitung skor trait benar dan jawaban yang keempat traitnya tepat.')
    code('base_metrics', support['gwet_ac2'] + '\n\n' + join(metrics, [
        'joint_loss', 'selection_score', 'category_values', 'one_metric']))
    code('normalized_metrics', join(runtime, ['report_metric', 'metric_table', 'e57_quality']))

    section(16, 'Objective SIL dan recompute', 'SIL=MSE fitur+1,0×MSE std, dirata-ratakan Org/Lang; loss akhir=loss E48+0,05×SIL. Std dihitung pada batch efektif, bukan tiap microbatch1. Recompute menjaga graph gradien tanpa menyimpan seluruh aktivasi encoder.')
    code('sil_objective', runtime['sil_objective'])
    code('paired_gradient_batch', join(runtime, ['paired_forward', 'e57_training_batch']))

    section(17, 'Loop training dan validasi', 'Training online dicatat per epoch tanpa forward evaluasi TRAIN tambahan. Validation memakai EMA dan satu view. Early stopping minimum NRMSE5 seperti E48. TEST tidak dipanggil dalam loop.')
    code('training_loop', runtime['train_joint'])
    section(18, 'Cache fit lengkap', 'Fold selesai direuse hanya jika kontrak dan file cocok. Bobot refit EMA disimpan sekali. Fit yang terputus di tengah diulang; fit selesai tidak diulang.')
    code('fit_cache', join(runtime, ['fit_contract', 'cached_fit']))

    section(19, 'Jalankan lima fold satu resep', 'Ini satu-satunya pemanggilan CV. Tidak ada daftar kandidat, kontrol otomatis atau loop multi-seed.')
    code('cv_function', runtime['run_e57_cv'])
    code('run_cv', "result = run_e57_cv(bundle, split, bge, BASE_CFG, rubric_vectors, output)\ndisplay(pd.DataFrame([result['quality']]))\n")

    section(20, 'Kunci epoch refit dari OOF', 'Epoch refit=ceil median best epoch kelima fold. Tidak memilih model atau ambang dari TEST. Target dua QWK dicatat, bukan dipalsukan sebagai hasil.')
    code('selection_lock_helpers', join(runtime, ['lock_e57', 'verify_e57_seal']))
    code('lock_selection', "seal = lock_e57(result, split, output)\nprint('Epoch refit terkunci:',result['refit_epochs'])\nprint('QWK Org/Lang OOF:',result['quality']['QWK_organisasi'],result['quality']['QWK_kebahasaan'])\n")

    section(21, 'Satu refit dan satu evaluasi TEST', 'Refit seluruh development dengan epoch terkunci, lalu satu evaluasi TEST. Test hanya memakai tiga input utama, tidak memakai view agnostic atau skor guru untuk prediksi.')
    code('final_test_helper', runtime['final_e57_test'])
    code('final_refit_test', "test_prediction = final_e57_test(bundle, split, bge, result, rubric_vectors, output, seal)\ndisplay(pd.DataFrame([e57_quality(raw_joint_targets(bundle,split['test']),test_prediction)]))\n")

    section(22, 'Susun seluruh tabel hasil', 'Excel04 memisahkan OOF/TEST, prediksi tiap jawaban, jumlah tepat per trait dan empat trait sekaligus, recall/precision, confusion, hasil per soal dan total siswa. Excel05 berisi history training/validation/refit/testing serta konfigurasi/fold.')
    code('excel_helpers', join(support, ['excel_value', 'write_excel']))
    code('prediction_helpers', join(reports, ['prediction_table', 'student_total_table']))
    code('evaluation_tables', join(runtime, ['enriched_predictions', 'recall_confusion', 'e57_report']))
    code('build_reports', "tables04, tables05, report_metadata = e57_report(bundle, split, result, seal, output, test_prediction)\ndisplay(tables04['Ringkasan Utama'])\ndisplay(tables04['Jumlah Prediksi Benar'])\ndisplay(tables04['Metrik OOF dan Test'])\n")

    section(23, 'Buat satu ZIP dan verifikasi', 'Baca ulang workbook untuk memeriksa jumlah jawaban dan prediksi tepat. Verifikasi checksum anggota dan CRC ZIP sebelum memanggil download. Grafik tidak menjalankan training tambahan.')
    code('zip_helper', runtime['package_e57_results'])
    code('package_results', "result_zip = package_e57_results(tables04, tables05, report_metadata, result, output)\nprint('ZIP terverifikasi:',result_zip)\n")

    section(24, 'Unduh ZIP otomatis', 'Cell ini otomatis memanggil download Google Colab. Jika browser menahan unduhan, jalankan ulang hanya cell ini; training tidak perlu diulang.')
    code('download_helper', runtime['download_e57_result'])
    code('automatic_download', "download_e57_result(result_zip)\n")

    digest = hashlib.sha256('\n'.join(''.join(c['source']) for c in cells if c['cell_type'] == 'code').encode()).hexdigest()
    for i, cell in enumerate(cells):
        cell['source'] = [line.replace(MARKER, digest) for line in cell['source']]
        cell['id'] = f'e57-{i:03d}'
    notebook = {'nbformat': 4, 'nbformat_minor': 5, 'cells': cells,
                'metadata': {'colab': {'name': NAME, 'provenance': []},
                  'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                  'aes_standalone': {'experiment': 'E57', 'code_sha256': digest,
                    'parent_E48_code_sha256': base['metadata']['aes_standalone']['code_sha256'],
                    'parent_notebook_sha256': hashlib.sha256(BASE.read_bytes()).hexdigest(),
                    'recipes_count': 1, 'training_schedule': '5CV+1refit+1TEST',
                    'device': 'auto', 'treatment': 'SIL Org/Lang, local scalar realization',
                    'sil_weight': .05, 'sil_std_weight': 1.0, 'paper_exact_replication': False}}}
    text = json.dumps(notebook, ensure_ascii=False, indent=1) + '\n'
    for folder in ['notebooks/multitrait_reset', 'eksperimen/03_tiga_input_multi_trait/notebooks']:
        (ROOT/folder/NAME).write_text(text, encoding='utf-8')
    print(json.dumps({'notebook': NAME, 'cells': len(cells), 'sections': 24,
                      'code_sha256': digest, 'recipes': 1}))
    return notebook


if __name__ == '__main__':
    build()
