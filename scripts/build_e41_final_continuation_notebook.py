"""Build a four-input, no-CV-rerun E41 final refit/test/prediction notebook."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'notebooks/multitrait_reset/AES_Reset_E41_S3_Distribusi_MSE_T4.ipynb'
NAME='AES_Reset_E41_Lanjut_Refit_Test_Prediksi_GPU.ipynb'
BASE_CODE='a7824f7f44eda83ac971a5b32de7dd9c1de8a878df23cb2bb0a75ee27308f7ab'


def build():
    raw=BASE.read_bytes();n=json.loads(raw)
    if n['metadata']['aes_standalone']['code_sha256']!=BASE_CODE:
        raise ValueError('Kode dasar E41 berubah; audit sebelum membangun lanjutan.')
    sources={c['metadata']['aes_multitrait_role']:''.join(c['source']) for c in n['cells'] if c['cell_type']=='code'}
    original='\n\n'.join(sources.values());tree=ast.parse(original)
    definitions={x.name:x for x in tree.body if isinstance(x,(ast.FunctionDef,ast.ClassDef))}
    constants={}
    names='SCOPE SHEET_NAME QUESTION_COLUMN REFERENCE_COLUMN ANSWER_COLUMN GROUP_COLUMN RESPONSE_NUMBER_COLUMN TRAITS ROBERTA_CHECKPOINT BGE_CHECKPOINT ROBERTA_REVISION BGE_REVISION EPOCHS FOLDS EARLY_STOPPING_PATIENCE TRAIN_SEED SPLIT_SEED TEST_FRACTION MICRO_BATCH EFFECTIVE_BATCH ENCODER_LR S3_MLP_LR S3_LAYERS_LR PROJECTION_LR DROPOUT S3_MLP_DROPOUT WEIGHT_DECAY WARMUP_RATIO GRADIENT_CLIP ROBERTA_MAX_TOKENS BGE_MAX_TOKENS WINDOW_OVERLAP CONTEXT_MAX_TOKENS QUESTION_MAX_TOKENS ORGANIZATION_LOSS_RATIO CHECKPOINT_RMSE_MARGIN DISTRIBUTION_CE_WEIGHT'.split()
    for x in tree.body:
        if isinstance(x,ast.Assign):
            for target in x.targets:
                if isinstance(target,ast.Name) and target.id in names:constants[target.id]=ast.literal_eval(x.value)
    verified_names='clean read_dataset ScalarMix IndependentTraitHeads PromptAwareHeads MultiTraitModel Engine WeightEMA optimizer_groups organization_loss_weights categorical_loss fit context_token_ids reference_context_positions pair_content_windows pair_batch_windows prompt_answer_masks correlated_trait_pairs relation_error'.split()
    expected_defs={name:ast.dump(definitions[name],include_attributes=False) for name in verified_names}
    helper_path=ROOT/'scripts/e41_final_continuation.py';helper=helper_path.read_text()
    ht=ast.parse(helper);hdefs={x.name:ast.get_source_segment(helper,x) for x in ht.body if isinstance(x,ast.FunctionDef)}
    reference=json.loads((ROOT/'eksperimen/03_tiga_input_multi_trait/output/checkpoints/E41.json').read_text())
    reference['config']['input_format']='single_sequence'
    rubric_file=ROOT/'eksperimen/03_tiga_input_multi_trait/rubrik/Rubrik_AES_Guru_E35.xlsx'
    rubric_source=f'File rubrik unggahan: {rubric_file.name}; SHA-256: {hashlib.sha256(rubric_file.read_bytes()).hexdigest()}'
    cells=[]
    def md(text):cells.append({'cell_type':'markdown','metadata':{},'source':text.splitlines(keepends=True)})
    def code(text,role):
        compile(text,'<'+role+'>','exec')
        cells.append({'cell_type':'code','metadata':{'aes_multitrait_role':role},'source':text.splitlines(keepends=True),'outputs':[],'execution_count':None})
    def funcs(names,role):code('\n\n'.join(hdefs[name] for name in names.split()),role)
    md('# Lanjutan E41 · satu refit, test, dan prediksi\n\n'
       '**CV lima fold tidak dijalankan ulang.** Siapkan empat file: rubrik guru, dataset asli, ekspor kode Colab `.py` (atau `.ipynb`), dan ZIP hasil CV E41. '
       'Kode unggahan diperiksa melalui AST; hanya definisi model yang cocok diambil. Sel CV dan kode tingkat atas dari file itu tidak dijalankan.\n\n'
       'Epoch final = pembulatan ke atas median epoch lima fold. ZIP yang dikirim menghasilkan **7 epoch**, seed44. '
       'Satu model baru dilatih pada seluruh 1.070 jawaban development, kemudian diuji pada 270 jawaban holdout. '
       'Selesai refit, bobot EMA disimpan untuk dipakai kembali dan prediksi tiga teks baru. '
       'Bila sesi terputus sebelum refit selesai, satu refit perlu diulang; hasil refit yang lengkap akan dipakai ulang. '
       'Jangan mengubah resep setelah melihat test. File model/hasil siswa tetap privat di Drive.')
    md('## 1 · Setup pustaka\nGunakan runtime GPU Colab. Cell Python berjalan langsung di notebook.')
    setup=sources['dependency_setup'].replace("TRANSFORMERS_REQUIREMENT = 'transformers==4.48.3' if sys.version_info >= (3, 13) else 'transformers==4.44.2'","TRANSFORMERS_REQUIREMENT = 'transformers==4.48.3'")
    code(setup,'dependency_setup')
    code(sources['imports']+'\nimport ast, io\nfrom copy import deepcopy\nCONTINUATION_CODE_SHA256 = "__CONTINUATION_CODE_SHA256__"\n','imports')
    code(sources['model_names']+'\n'+sources['columns']+'\n'+sources['hyperparameters']+'\n'+sources['configuration_defaults'],'base_settings')
    code('BASE_CV_CODE_SHA256 = '+repr(BASE_CODE)+'\nREFERENCE_CONFIG = '+repr(reference['config'])+'\nEXPECTED_DEFINITIONS = '+repr(expected_defs)+'\nEXPECTED_ASSIGNMENTS = '+repr(constants)+'\nEXPECTED_RUBRIC_SOURCE = '+repr(rubric_source)+'\n','identity')
    funcs('file_sha256 select_input workbook_frame load_cv_archive verified_export_definitions verify_config recover_cv_split final_training_plan read_matching_rubric subset_bundle','input_helpers')
    md('## 2 · Empat input\nUpload satu file pada setiap pemilih. Path boleh diisi bila file sudah ada di Drive. '
       'ZIP tidak berisi bobot CV permanen; bobot fold pada kode lama bersifat sementara. ZIP dipakai untuk memulihkan hasil CV dan partisi tanpa melatih lima fold lagi.')
    code('''from google.colab import drive
drive.mount('/content/drive')
INPUT_DIRECTORY = Path('/content/aes_e41_final_inputs')
OUTPUT_ROOT = Path('/content/drive/MyDrive/AES/outputs/e41_final_refit_test')
# Isi path bila file sudah tersedia; kosong berarti membuka upload yang sesuai.
RUBRIC_INPUT_PATH = ''
DATASET_INPUT_PATH = ''
COLAB_CODE_INPUT_PATH = ''
CV_ZIP_INPUT_PATH = ''
FINAL_EPOCH_RULE = 'B'  # A/B hanya memilih epoch CV; pada ZIP ini keduanya menghasilkan median7.
DEVICE = 'cuda'
''','input_paths')
    for title,var,path,suffix in [('1/4 · Rubrik guru','rubric_path','RUBRIC_INPUT_PATH',('.xlsx','.json')),('2/4 · Dataset asli','dataset_path','DATASET_INPUT_PATH',('.xlsx',)),('3/4 · Kode Colab hasil running','colab_code_path','COLAB_CODE_INPUT_PATH',('.py','.ipynb')),('4/4 · ZIP hasil CV','cv_zip_path','CV_ZIP_INPUT_PATH',('.zip',))]:
        md('### '+title)
        code(f'{var} = select_input({title!r}, {path}, {suffix!r}, INPUT_DIRECTORY)\n','upload_'+var)
    md('## 3 · Baca hasil CV dan periksa kode\nPemeriksaan tidak menjalankan training. Dataset, rubrik, kode, serta pembagian harus cocok dengan CV.')
    code('''cv = load_cv_archive(cv_zip_path, BASE_CV_CODE_SHA256, REFERENCE_SOURCE_SHA256)
verify_config(cv['config'], REFERENCE_CONFIG)
checked_definitions = verified_export_definitions(colab_code_path, EXPECTED_DEFINITIONS,
                                                BASE_CV_CODE_SHA256, EXPECTED_ASSIGNMENTS)
exec(checked_definitions, globals())
print('Definisi model dari ekspor kode cocok. Sel CV tidak dijalankan.')
cfg = config({**cv['config'], 'dataset': str(dataset_path), 'device': DEVICE,
              'output': str(OUTPUT_ROOT / 'shared_feature_cache')})
if file_sha256(dataset_path) != cv['info']['source_sha256']:
    raise ValueError('Dataset berbeda dari file yang dipakai CV.')
bundle = read_dataset(cfg)
manifest = recover_cv_split(bundle, cv)
plan = final_training_plan(cv, FINAL_EPOCH_RULE)
output = OUTPUT_ROOT / plan['plan_sha256'][:16]
output.mkdir(parents=True, exist_ok=True)
dump(output/'final_plan.json', plan)
dump(output/'split_dari_cv.json', manifest)
print(f"Development {len(manifest['development'])}; test {len(manifest['test'])}; "
      f"epoch CV {plan['cv_epochs']} → satu refit {plan['refit_epochs']} epoch. CV ulang: 0.")
display(cv['tables']['Pilihan Checkpoint'])
'''.replace('REFERENCE_SOURCE_SHA256',repr(reference['metadata']['source_sha256'])),'prepare_from_cv')
    # Definitions are native cells copied from the locked base; no preparation/fold execute cells.
    needed=['digest','dump','Bundle','read_rubric_descriptors','split_rubric_sections','rubric_excel_descriptors',
            'contexts_from_bundle','mean_by_essay','release','ExpectedPoolerNotice','encoder','tokenizer',
            'paired_pretrained_values','bge_features','rubric_bge_features','seed_everything','make_model',
            'ordinal_prediction','gwet_ac2','evaluate','metrics','predictions_array','excel_value',
            'write_excel','export_excel_zip','lowest_score_rows','trait_rows','prediction_rows']
    support='\n\n'.join(('@dataclass\n' if name=='Bundle' else '')+ast.get_source_segment(original,definitions[name]) for name in needed)
    # Support functions must exist before the prepare cell, while verified models load there.
    prepare_index=next(i for i,c in enumerate(cells) if c.get('metadata',{}).get('aes_multitrait_role')=='prepare_from_cv')
    code(support,'base_support')
    support_cell=cells.pop();cells.insert(prepare_index,support_cell)
    runtime_source=ast.get_source_segment(original,definitions['runtime_information'])
    device_source=sources['definition:device_name']
    code(device_source+'\n'+runtime_source,'runtime_helpers')
    runtime_cell=cells.pop();cells.insert(prepare_index,runtime_cell)
    md('## 4 · Rubrik yang sama\nNama file unggahan boleh berbeda. Isi deskriptor harus menghasilkan identitas rubrik yang sama dengan CV; kategori target tetap 1–4/1–2.')
    code('''rubric_texts, rubric_proof = read_matching_rubric(
    rubric_path, EXPECTED_RUBRIC_SOURCE, cv['config']['rubric_descriptors_sha256'])
dump(output/'rubric_input_proof.json',rubric_proof)
print('Rubrik sesuai CV. Tidak ada perubahan label atau kategori skor.')
''','rubric_check')
    md('## 5 · Fungsi pelatihan final\nLoop optimizer, EMA, loss dan learning rate mengikuti kode CV. '
       'Fungsi berikut hanya menerima seluruh development, tanpa validation/test dan tanpa early stopping.')
    fit=ast.get_source_segment(original,definitions['fit'])
    signature='def fit(scenario, training, validation, bundle, bge, cfg, epochs, seed, candidate_weights):'
    fit=fit.replace(signature,"def fit_final(training, bundle, bge, cfg, epochs, seed):\n    scenario = 'S3'\n    validation = None\n    candidate_weights = None")
    ending="    choices, eligible = choose_checkpoints(history, predictions_by_epoch, cfg['checkpoint_rmse_margin'])"
    if ending not in fit:raise ValueError('Penutup fit E41 berubah.')
    fit=fit[:fit.index(ending)]+'    return ema.model, ema_engine, info\n'
    fit=fit.replace('        history.append(row)',"        row['ema_updates'] = ema.updates\n        row['ema_decay'] = ema.decay\n        history.append(row)")
    code(fit,'definition:fit_final')
    funcs('completed_model_metadata refit_once load_final_model evaluate_test_once final_result_tables predict_new_answers','final_helpers')
    md('## 6 · Satu refit pada development\nModel final yang lengkap dipakai ulang. '
       'Jika belum ada, encoder rubrik dihitung lalu model baru dilatih satu kali. Tidak ada pemanggilan ulang CV.')
    code('''if device_name(cfg) != 'cuda':
    raise RuntimeError('Pilih runtime GPU untuk menjalankan refit penelitian ini.')
if completed_model_metadata(output, plan) is None:
    rubric_embeddings = rubric_bge_features(rubric_texts, cfg, output)
model_info = refit_once(output, plan, bundle, manifest, cfg, bge_features)
display(pd.DataFrame(model_info['training']['history']))
print('Model final EMA tersimpan:',output/'model_final_ema.pt')
''','refit_execute')
    md('## 7 · Evaluasi 270 jawaban test\nBobot dan jumlah epoch telah dikunci sebelum prediksi test. '
       'Model tidak dilatih lagi dan skor test tidak dipakai memilih konfigurasi. Hasil test lengkap disimpan agar tidak dievaluasi berulang.')
    code('''test_result = evaluate_test_once(output,plan,bundle,manifest,cfg)
test_tables = final_result_tables(bundle,manifest,test_result)
display(test_tables['Ringkasan Test'])
display(test_tables['Test per Trait'].round(6))
display(test_tables['Kategori dan Skor Rendah'])
''','test_execute')
    md('## 8 · Simpan hasil dan unduh ZIP\nExcel04 berisi prediksi test per jawaban, skor guru, empat metrik, dan diagnostik kategori. '
       'Excel05 berisi rencana final, riwayat satu refit, runtime, dan konfigurasi. Bobot model tetap di Drive dan tidak dimasukkan ke ZIP Excel.')
    code('''metadata_final = {
    **bundle.summary, 'experiment':'E41_Final_Refit_Test',
    'source_sha256':bundle.source_sha256, 'split_sha256':manifest['split_sha256'],
    'notebook_code_sha256':CONTINUATION_CODE_SHA256, 'base_cv_code_sha256':BASE_CV_CODE_SHA256,
    'final_config':cfg, 'development_rows':len(manifest['development']),
    'test_rows':len(manifest['test']), 'test_dievaluasi':True,
    'test_dipakai_untuk_seleksi_epoch':False, 'test_used_for_training':False,
    'cv_fits_repeated':0, 'new_training_fits':1, 'inference_weights':'ema',
    'fold_selesai':cv['info']['fold_selesai'],
    'refit_epochs':plan['refit_epochs'], 'plan_sha256':plan['plan_sha256'],
    'model_sha256':model_info['model_sha256'], 'cv_zip_sha256':cv['zip_sha256'],
}
worksheets04 = {**test_tables,
    'Ringkasan CV':cv['tables']['Ringkasan CV'],
    'CV Sebelumnya per Trait':cv['tables']['OOF A B per Trait'],
    'Prediksi OOF Sebelumnya':cv['tables']['Prediksi OOF A B'],
    'Checkpoint CV Sebelumnya':cv['tables']['Pilihan Checkpoint']}
worksheets05 = {'Rencana Final':pd.DataFrame(plan.items(),columns=['parameter','nilai']),
    'Riwayat CV Sebelumnya':cv['tables']['Riwayat Training'],
    'Riwayat Refit':pd.DataFrame(model_info['training']['history']),
    'Runtime':pd.DataFrame(model_info['runtime'].items(),columns=['parameter','nilai']),
    'Konfigurasi':pd.DataFrame(cfg.items(),columns=['parameter','nilai'])}
result_zip = output/'Hasil_AES_E41_Final_Test_04_05.zip'
export_excel_zip(result_zip, {'04_Prediksi_dan_Evaluasi':worksheets04,
                             '05_Riwayat_Pelatihan':worksheets05},metadata_final)
dump(output/'inference_config.json',cfg)
from google.colab import files
files.download(str(result_zip))
print('ZIP hasil:',result_zip)
print('Bobot untuk prediksi berikutnya:',output/'model_final_ema.pt')
''','final_export')
    md('## 9 · Prediksi jawaban baru\nIsi tiga teks di bawah lalu jalankan cell ini. Skor guru tidak diperlukan. '
       'Untuk beberapa jawaban sekaligus, isi path Excel dengan kolom Pertanyaan, Kunci_Jawaban, dan Jawaban. '
       'Model dibaca dari bobot final yang tersimpan, tanpa pelatihan atau evaluasi test baru.')
    code('''NEW_QUESTION = ''
NEW_REFERENCE = ''
NEW_ANSWER = ''
BATCH_PREDICTION_XLSX = ''  # Opsional path Excel di Drive; cukup tiga kolom teks.
if BATCH_PREDICTION_XLSX:
    new_inputs = pd.read_excel(BATCH_PREDICTION_XLSX)
elif any(s.strip() for s in [NEW_QUESTION,NEW_REFERENCE,NEW_ANSWER]):
    new_inputs = pd.DataFrame([{QUESTION_COLUMN:NEW_QUESTION,
                               REFERENCE_COLUMN:NEW_REFERENCE,ANSWER_COLUMN:NEW_ANSWER}])
else:
    new_inputs = None
    print('Isi NEW_QUESTION, NEW_REFERENCE, NEW_ANSWER, lalu jalankan ulang cell prediksi ini.')
if new_inputs is not None:
    new_predictions = predict_new_answers(new_inputs,output,cfg)
    display(new_predictions)
    write_excel(output/'Prediksi_Jawaban_Baru.xlsx',{'Prediksi Baru':new_predictions},
                {'model_sha256':model_info['model_sha256'],'inference_only':True})
    files.download(str(output/'Prediksi_Jawaban_Baru.xlsx'))
''','new_prediction')
    # A continuation fingerprint covers native executable cells, with this marker excluded.
    fp=hashlib.sha256('\n'.join(''.join(c['source']) for c in cells if c['cell_type']=='code').encode()).hexdigest()
    for cell in cells:
        if cell['cell_type']=='code':cell['source']=[line.replace('__CONTINUATION_CODE_SHA256__',fp) for line in cell['source']]
    result={'nbformat':4,'nbformat_minor':5,'metadata':{
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python'},'accelerator':'GPU','colab':{'name':NAME,'provenance':[]},
        'aes_standalone':{'code_sha256':fp,'base_code_sha256':BASE_CODE,'base_sha256':hashlib.sha256(raw).hexdigest(),
                          'experiment':'E41_Final_Refit_Test','cv_fits_repeated':0,'input_count':4}},'cells':cells}
    payload=json.dumps(result,ensure_ascii=False,indent=1)+'\n'
    for folder in [ROOT/'notebooks/multitrait_reset',ROOT/'eksperimen/03_tiga_input_multi_trait/notebooks']:
        (folder/NAME).write_text(payload)
    if BASE.read_bytes()!=raw:raise AssertionError('Notebook CV asli berubah.')
    print(NAME,fp,len(cells),'cells; original CV unchanged')
    return result


if __name__=='__main__':build()
