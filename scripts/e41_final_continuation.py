"""Native notebook helpers for continuing E41 after CV, without fitting CV again."""
import ast
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from openpyxl import load_workbook


def file_sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def select_input(role, supplied_path, suffixes, input_directory):
    """One explicit upload per role; never select an old input silently."""
    if supplied_path:
        path = Path(supplied_path)
        if not path.is_file():
            raise FileNotFoundError(f'{role}: file tidak ditemukan: {path}')
    else:
        from google.colab import files
        print(f'Unggah tepat satu file: {role}', flush=True)
        chosen = files.upload()
        if len(chosen) != 1:
            raise ValueError(f'{role}: pilih tepat satu file, lalu jalankan ulang cell ini.')
        name, content = next(iter(chosen.items()))
        directory = Path(input_directory) / role.split()[0].lower()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / Path(name.replace('\\', '/')).name
        path.write_bytes(content)
    if path.suffix.lower() not in suffixes:
        raise ValueError(f'{role}: format yang diterima {suffixes}, ditemukan {path.suffix}.')
    print(f'{role}: {path.name} ({path.stat().st_size:,} byte)')
    return path


def workbook_frame(book, name):
    rows = iter(book[name].values)
    columns = next(rows)
    return pd.DataFrame(list(rows), columns=columns)


def load_cv_archive(path, expected_code, expected_source):
    """Read verified workbook bytes, not Python instructions from the ZIP."""
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError('ZIP hasil CV rusak.')
        manifest_names = [n for n in archive.namelist() if Path(n).name == 'manifest.json']
        if len(manifest_names) != 1:
            raise ValueError('ZIP harus memiliki satu manifest.json.')
        inventory = json.loads(archive.read(manifest_names[0]))
        tables, information = {}, []
        expected_files = {'04_Prediksi_dan_Evaluasi.xlsx', '05_Riwayat_Pelatihan.xlsx'}
        seen = set()
        wanted = {'Pilihan Checkpoint', 'Prediksi OOF A B', 'OOF A B per Trait',
                  'Riwayat Training', 'Ringkasan CV'}
        for entry in inventory['workbooks']:
            name = entry['file']
            if name not in expected_files:
                continue
            members = [n for n in archive.namelist() if Path(n).name == name]
            if len(members) != 1 or name in seen:
                raise ValueError('Workbook CV hilang atau duplikat: ' + name)
            if archive.getinfo(members[0]).file_size > 40_000_000:
                raise ValueError('Workbook CV terlalu besar untuk format lanjutan ini.')
            content = archive.read(members[0])
            if len(content) != entry['bytes'] or hashlib.sha256(content).hexdigest() != entry['sha256']:
                raise ValueError('Checksum workbook CV tidak cocok: ' + name)
            seen.add(name)
            book = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
            try:
                information.append(dict(list(book['Info'].values)[1:]))
                for tab in wanted & set(book.sheetnames):
                    frame = workbook_frame(book, tab)
                    if tab in tables and not tables[tab].equals(frame):
                        raise ValueError('Isi sheet CV berbeda antarworkbook: ' + tab)
                    tables[tab] = frame
            finally:
                book.close()
        if seen != expected_files or len(information) != 2 or information[0] != information[1]:
            raise ValueError('ZIP harus berisi workbook 04/05 dari run CV yang sama.')
        if not wanted <= tables.keys():
            raise ValueError('Sheet hasil CV belum lengkap: '+', '.join(sorted(wanted-tables.keys())))
    info = information[0]
    if info.get('notebook_code_sha256') != expected_code:
        raise ValueError('ZIP ini bukan hasil versi kode E41 yang didukung.')
    if info.get('source_sha256') != expected_source or info.get('fold_selesai') != 5:
        raise ValueError('Dataset sumber atau jumlah fold CV tidak sesuai.')
    if info.get('test_dievaluasi') is not False:
        raise ValueError('Lanjutan ini mengharapkan ZIP CV sebelum evaluasi test.')
    config = json.loads(info['final_config'])
    return {'info': info, 'config': config, 'tables': tables,
            'zip_sha256': file_sha256(path)}


def verified_export_definitions(path, expected_definitions, expected_code, expected_assignments=None):
    """Only return allowlisted definitions after exact AST comparison. No CV cells execute."""
    if Path(path).suffix.lower() == '.ipynb':
        notebook = json.loads(Path(path).read_text(encoding='utf-8'))
        source = '\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code')
    else:
        source = Path(path).read_text(encoding='utf-8-sig')
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        raise ValueError('Kode Colab harus ekspor Python biasa atau ipynb asli; kode tidak dijalankan.') from error
    assignments = {}
    definitions = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    try:
                        assignments[target.id] = ast.literal_eval(node.value)
                    except (ValueError, TypeError):
                        pass
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            if node.name in definitions:
                raise ValueError('Definisi kode ganda tidak diterima: ' + node.name)
            definitions[node.name] = node
    if assignments.get('NOTEBOOK_CODE_SHA256') != expected_code:
        raise ValueError('Identitas kode Colab berbeda dari ZIP CV E41.')
    for name,value in (expected_assignments or {}).items():
        if assignments.get(name) != value:
            raise ValueError('Konstanta kode Colab berbeda dari run CV yang didukung: '+name)
    selected = []
    for name, expected_ast in expected_definitions.items():
        if name not in definitions or ast.dump(definitions[name], include_attributes=False) != expected_ast:
            raise ValueError('Definisi model/proses berbeda dari kode E41 yang diaudit: ' + name)
        # All executable class/function bodies have been compared with the trusted baseline.
        selected.append(definitions[name])
    return compile(ast.Module(body=selected, type_ignores=[]), str(path) + ':verified_definitions', 'exec')


def verify_config(cv_config, expected):
    for key, value in expected.items():
        if key not in cv_config or cv_config[key] != value:
            raise ValueError(f'Konfigurasi CV berbeda pada {key}. Tidak dilanjutkan diam-diam.')


def recover_cv_split(bundle, cv):
    """Recover original membership from OOF IDs instead of running a new splitter."""
    cfg = cv['config']
    frame = cv['tables']['Prediksi OOF A B']
    a = frame[frame['pilihan'] == 'A'].sort_values('id_jawaban').reset_index(drop=True)
    b = frame[frame['pilihan'] == 'B'].sort_values('id_jawaban').reset_index(drop=True)
    identity = ['id_jawaban', 'fold', 'kelompok', 'baris_excel', 'no_soal'] + [t[0] + '_label' for t in TRAITS]
    if len(a) != 1070 or not a['id_jawaban'].is_unique or not a[identity].equals(b[identity]):
        raise ValueError('Identitas prediksi OOF A/B tidak lengkap atau berbeda.')
    by_id = {row['row_id']: i for i, row in enumerate(bundle.rows)}
    validation = {i: [] for i in range(1, 6)}
    for row in a.to_dict('records'):
        if row['id_jawaban'] not in by_id:
            raise ValueError('ID OOF tidak ditemukan dalam dataset.')
        index = by_id[row['id_jawaban']]
        original = bundle.rows[index]
        labels = [row[t[0] + '_label'] for t in TRAITS]
        if (int(row['baris_excel']) != original['source_row'] or
            str(row['no_soal']) != str(original['response_number']) or
            int(row['kelompok']) != int(bundle.groups[index]) or
            not np.array_equal(labels, bundle.y[index])):
            raise ValueError('Dataset, skor, atau kelompok tidak cocok dengan prediksi CV.')
        fold = int(row['fold'])
        if fold not in validation:
            raise ValueError('Nomor fold CV tidak sah.')
        validation[fold].append(index)
    development = sorted(i for values in validation.values() for i in values)
    test = sorted(set(range(len(bundle.rows))) - set(development))
    if len(test) != 270 or len(development) != len(set(development)):
        raise ValueError('Partisi development/test tidak sesuai hasil CV.')
    dev_groups = set(bundle.groups[development]); test_groups = set(bundle.groups[test])
    if dev_groups & test_groups:
        raise ValueError('Kelompok melintasi development dan test.')
    folds = []
    for number, indices in validation.items():
        valid = sorted(indices); train = sorted(set(development) - set(valid))
        if set(bundle.groups[train]) & set(bundle.groups[valid]):
            raise ValueError('Kelompok melintasi training dan validation.')
        folds.append({'fold': number, 'train': train, 'validation': valid})
    manifest = {'scope': SCOPE, 'source_sha256': bundle.source_sha256,
                'development': development, 'test': test, 'folds': folds,
                'development_rows': len(development), 'test_rows': len(test),
                'development_groups': len(dev_groups), 'test_groups': len(test_groups),
                'target_test_row_fraction': cfg['test_fraction'],
                'candidate_group_fraction': cfg['test_fraction'],
                'split_candidates': cfg['split_candidates'], 'selection_uses_labels': False,
                'actual_test_row_fraction': len(test)/len(bundle.rows),
                'policy': 'Holdout kelompok: pilih kandidat deterministik terdekat target proporsi baris berdasarkan ukuran kelompok saja, tanpa label/hasil model. CV hanya di development. Email/duplikat tidak menyeberang. Mengukur kelompok baru pada pertanyaan ini, bukan unseen-prompt.',
                'test_used_for_selection': False}
    manifest['split_sha256'] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if manifest['split_sha256'] != cv['info']['split_sha256']:
        raise ValueError('Hash split hasil pemulihan berbeda dari CV; tidak membuat split pengganti.')
    return manifest


def final_training_plan(cv, rule='B'):
    if rule not in ('A', 'B'):
        raise ValueError('Aturan epoch final harus A atau B.')
    selected = cv['tables']['Pilihan Checkpoint']
    rows = selected[selected['pilihan'] == rule].sort_values('fold')
    if rows['fold'].tolist() != [1, 2, 3, 4, 5]:
        raise ValueError('Epoch dari lima fold belum lengkap.')
    epochs = [int(x) for x in rows['epoch']]
    if any(x < 1 or x > cv['config']['epochs'] for x in epochs):
        raise ValueError('Epoch CV di luar batas.')
    plan = {'base_code_sha256': cv['info']['notebook_code_sha256'],
            'source_sha256': cv['info']['source_sha256'],
            'split_sha256': cv['info']['split_sha256'],
            'cv_zip_sha256': cv['zip_sha256'], 'epoch_rule': rule,
            'cv_epochs': epochs, 'refit_epochs': math.ceil(float(np.median(epochs))),
            'refit_seed': int(cv['config']['seed']), 'cv_fits_repeated': 0,
            'new_training_fits': 1, 'test_used_for_selection': False,
            'inference_weights': 'ema', 'config': cv['config']}
    plan['plan_sha256'] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    return plan


def read_matching_rubric(path, expected_source, expected_hash):
    content = Path(path).read_bytes()
    if Path(path).suffix.lower() == '.xlsx':
        texts = rubric_excel_descriptors(content)
    else:
        record = json.loads(content.decode('utf-8-sig'))
        texts = record.get('traits', record)
    texts, identity = read_rubric_descriptors('', expected_source, texts)
    if identity != expected_hash:
        raise ValueError('Deskriptor rubrik berbeda dari CV. Gunakan rubrik yang sama, tanpa mengubah skornya.')
    # Source identity includes the old filename. Verify content against it, but record
    # the new uploaded filename/bytes separately, so harmless renaming is supported.
    return texts, {'descriptor_sha256': identity, 'uploaded_name': Path(path).name,
                   'uploaded_sha256': file_sha256(path), 'cv_source': expected_source}


def subset_bundle(bundle, indices):
    return Bundle([bundle.rows[i] for i in indices], bundle.y[indices],
                  bundle.groups[indices], bundle.source_sha256, bundle.summary)


def completed_model_metadata(directory, plan):
    directory = Path(directory); model_path = directory/'model_final_ema.pt'
    meta_path = directory/'model_final.json'
    if not model_path.exists() and not meta_path.exists():
        return None
    if not model_path.is_file() or not meta_path.is_file():
        raise ValueError('Penyimpanan model belum lengkap. Jangan memakai bobot tanpa metadata.')
    meta = json.loads(meta_path.read_text())
    if meta['plan_sha256'] != plan['plan_sha256'] or file_sha256(model_path) != meta['model_sha256']:
        raise ValueError('Model tersimpan tidak cocok dengan rencana atau checksum.')
    return meta


def refit_once(directory, plan, bundle, manifest, cfg, feature_function):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    verify_config(cfg, {k:v for k,v in plan['config'].items() if k not in ('dataset','output','device','runtime')})
    previous = completed_model_metadata(directory, plan)
    if previous is not None:
        print('Model final lengkap dipakai ulang; tidak ada training baru.', flush=True)
        return previous
    if manifest['split_sha256'] != plan['split_sha256']:
        raise ValueError('Manifest berubah setelah jumlah epoch final ditetapkan.')
    indices = manifest['development']
    local = subset_bundle(bundle, indices)
    # Engine indexes this subset: labels/features for the holdout are absent.
    features = feature_function(local, cfg, directory/'fit_features')
    model, engine, info = fit_final(list(range(len(local.rows))), local, features,
                                    cfg, plan['refit_epochs'], plan['refit_seed'])
    if info['epochs_completed'] != plan['refit_epochs'] or info['inference_weights'] != 'ema':
        raise ValueError('Pelatihan final tidak menyelesaikan epoch/jenis bobot yang dikunci.')
    model_path = directory/'model_final_ema.pt'
    temporary = directory/'model_final_ema.pending.pt'
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, temporary)
    temporary.replace(model_path)
    meta = {'plan_sha256': plan['plan_sha256'], 'model_sha256': file_sha256(model_path),
            'training': info, 'training_rows': len(indices), 'test_used_for_training': False,
            'base_code_sha256': plan['base_code_sha256'], 'runtime': runtime_information(),
            'model_config': {k:v for k,v in cfg.items() if k not in ('dataset','output','device','runtime')}}
    dump(directory/'model_final.json', meta)
    del model, engine, features
    release()
    return meta


def load_final_model(directory, cfg, device):
    meta=json.loads((Path(directory)/'model_final.json').read_text())
    verify_config(cfg,meta['model_config'])
    state = torch.load(Path(directory)/'model_final_ema.pt', map_location='cpu', weights_only=True)
    model = MultiTraitModel('S3', encoder(cfg, 'roberta'),
                           s3_mlp_dropout=cfg['s3_mlp_dropout'],
                           scalar_mix_layers=cfg['scalar_mix_layers'],
                           gamma_initial=cfg['scalar_mix_gamma_initial'],
                           rubric_vectors=state['rubric_vectors'])
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


def evaluate_test_once(directory, plan, bundle, manifest, cfg):
    directory = Path(directory); meta = completed_model_metadata(directory, plan)
    if meta is None:
        raise ValueError('Selesaikan satu refit sebelum evaluasi test.')
    verify_config(cfg,meta['model_config'])
    path = directory/'test_result.json'
    if path.exists():
        result = json.loads(path.read_text())
        expected = hashlib.sha256(json.dumps({k:v for k,v in result.items() if k!='result_sha256'}, sort_keys=True).encode()).hexdigest()
        if (result.get('result_sha256') != expected or result['model_sha256'] != meta['model_sha256'] or
            result['plan_sha256'] != plan['plan_sha256'] or result['test'] != manifest['test']):
            raise ValueError('Cache test berubah atau memakai model/partisi berbeda.')
        print('Hasil test lengkap dipakai ulang; tidak mengevaluasi test lagi.')
        return result
    test = manifest['test']; local = subset_bundle(bundle, test)
    features = bge_features(local, cfg, directory/'test_features')
    model = load_final_model(directory, cfg, device_name(cfg))
    engine = Engine(model, local.texts, features, cfg, device_name(cfg), contexts=contexts_from_bundle(local))
    prediction = predictions_array(engine.predict(list(range(len(test)))), list(range(len(test))))
    # Labels are used for metrics only after the final prediction is complete.
    evaluation = metrics(bundle.y[test], prediction)
    result = {'plan_sha256': plan['plan_sha256'], 'model_sha256': meta['model_sha256'],
              'test': test, 'prediction': prediction.tolist(), 'evaluation': evaluation,
              'test_used_for_selection': False}
    result['result_sha256'] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    dump(path, result)
    del model, engine, features
    release()
    return result


def final_result_tables(bundle, manifest, result):
    prediction = predictions_array(result['prediction'], manifest['test'])
    per_trait = pd.DataFrame(trait_rows(result['evaluation'], n=len(prediction), bagian='Test S3 final'))
    predictions = pd.DataFrame(prediction_rows(bundle, manifest['test'], prediction, bagian='Test S3 final'))
    category_rows = []; correct_columns = []
    for column, trait in enumerate(RUBRIC['traits']):
        actual = bundle.y[manifest['test'], column]
        category = ordinal_prediction(prediction[:, column], trait)
        correct = actual == category; correct_columns.append(correct)
        low = actual == trait['min']
        category_rows.append({'trait': trait['name'], 'n': len(actual),
                              'accuracy': float(correct.mean()), 'skor_rendah_n': int(low.sum()),
                              'skor_rendah_benar': int((low & correct).sum()),
                              'recall_skor_rendah': float(correct[low].mean()) if low.any() else None})
    summary = pd.DataFrame([{'bagian':'Test S3 final', 'n': len(prediction),
                              'RMSE': result['evaluation']['RMSE'],
                              'macro_QWK': np.mean([v['QWK'] for v in result['evaluation']['traits'].values()])
                              if all(v['QWK'] is not None for v in result['evaluation']['traits'].values()) else None,
                              'accuracy_empat_trait': float(np.all(np.column_stack(correct_columns),axis=1).mean())}])
    return {'Ringkasan Test': summary, 'Test per Trait': per_trait,
            'Prediksi Test': predictions, 'Kategori dan Skor Rendah': pd.DataFrame(category_rows)}


def predict_new_answers(frame, directory, cfg):
    """Only three text columns are required; no teacher scores or training data."""
    required = [QUESTION_COLUMN, REFERENCE_COLUMN, ANSWER_COLUMN]
    if frame.empty or any(key not in frame for key in required):
        raise ValueError('Prediksi baru memerlukan tiga kolom teks yang tidak kosong.')
    for key in required:
        if not frame[key].map(lambda x:isinstance(x,str) and bool(x.strip())).all():
            raise ValueError('Teks prediksi kosong atau bukan string: '+key)
    rows = [{'row_id': f'baru_{i+1:04d}', 'text': clean(r[ANSWER_COLUMN]),
             'question': clean(r[QUESTION_COLUMN]), 'reference': clean(r[REFERENCE_COLUMN])}
            for i,r in enumerate(frame.to_dict('records'))]
    local = Bundle(rows, np.empty((len(rows),4)), np.arange(len(rows)), 'inference_only', {})
    directory = Path(directory)
    model_meta = json.loads((directory/'model_final.json').read_text())
    if file_sha256(directory/'model_final_ema.pt') != model_meta['model_sha256']:
        raise ValueError('Bobot model final berubah.')
    features, _, _, _ = paired_pretrained_values(local,cfg,'bge')
    model = load_final_model(directory,cfg,device_name(cfg))
    engine = Engine(model, local.texts, torch.from_numpy(features),cfg,device_name(cfg),contexts=contexts_from_bundle(local))
    prediction = engine.predict(list(range(len(rows))))
    records=[]
    for i,row in enumerate(rows):
        record={'id_jawaban':row['row_id']}
        for j,trait in enumerate(RUBRIC['traits']):
            record[trait['name']+'_prediksi_mentah']=float(prediction[i,j])
            record[trait['name']+'_prediksi_kategori']=int(ordinal_prediction(prediction[i:i+1,j],trait)[0])
        records.append(record)
    del model,engine
    release()
    return pd.DataFrame(records)
