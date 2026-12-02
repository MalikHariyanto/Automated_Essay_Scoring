"""E48: serial, resumable S3-only TPE search on locked E47 development folds.

Native notebook functions; E47 model/loss/EMA are inherited, not downloaded at run time.
All search ranges are local pilot choices, not values claimed optimal by a paper.
"""
import io
import zipfile
import optuna
from optuna.trial import TrialState

E47_BASE_CODE = 'ddf55072f29a203481004c6d176e061a1841ae810f74c82f8137e3176cd5d750'
ANCHOR_NAME = 'S3_lambda_total_050'
SEARCH_SPACE = {
    's3_encoder_lr': {'low': 1e-6, 'high': 1e-5, 'log': True},
    's3_mlp_lr': {'low': 3e-5, 'high': 3e-4, 'log': True},
    'total_head_lr': {'low': 3e-5, 'high': 3e-4, 'log': True},
    's3_mlp_dropout': {'choices': [0.1, 0.2, 0.3]},
}


def e48_optimizer_groups(model, cfg):
    # E47 sends total_head.* to pooling_norm. Only split that subset out;
    # default equal rates must retain exactly the same updates as E47.
    groups = optimizer_groups(model, cfg)
    total_ids = {id(p) for n, p in model.named_parameters()
                 if n.startswith('total_head.') and p.requires_grad}
    if not total_ids:
        raise ValueError('Head subtotal S3 tidak ditemukan.')
    result = []
    for group in groups:
        remaining = [p for p in group['params'] if id(p) not in total_ids]
        if remaining:
            result.append({**group, 'params': remaining})
    result.append({'name': 'total_head', 'params': [p for p in model.parameters() if id(p) in total_ids],
                   'lr': cfg['total_head_lr']})
    actual = [id(p) for g in result for p in g['params']]
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError('Cakupan optimizer E48 tidak lengkap/duplikat.')
    return result


joint_optimizer_groups = e48_optimizer_groups


def fit_contract(cfg, training, validation, epochs, seed):
    return {'code': E48_CODE_SHA256, 'cfg': cfg, 'train': list(map(int, training)),
            'validation': None if validation is None else list(map(int, validation)),
            'epochs': epochs, 'seed': seed}


def read_e47_archive(path):
    """Verify manifests without extracting files. Test rows never enter the search input."""
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if sum(m.file_size for m in members) > 80_000_000:
            raise ValueError('Arsip terlalu besar; pilih ZIP 04/05 E47 asli.')
        def member(name):
            found = [m for m in members if Path(m.filename).name == name]
            if len(found) != 1:
                raise ValueError('Nama hilang/duplikat dalam ZIP: ' + name)
            return archive.read(found[0])
        manifest = json.loads(member('manifest.json'))
        raw_books = {}
        for row in manifest['workbooks']:
            name = row['file']
            if name not in ['04_Prediksi_dan_Evaluasi.xlsx', '05_Riwayat_Pelatihan.xlsx']:
                continue
            raw = member(name)
            if len(raw) != row['bytes'] or hashlib.sha256(raw).hexdigest() != row['sha256']:
                raise ValueError('Checksum workbook E47 tidak cocok: ' + name)
            raw_books[name] = raw
    if len(raw_books) != 2:
        raise ValueError('ZIP harus memuat kedua workbook E47 dan manifest.')
    tables = {}
    infos = []
    wanted = {'04_Prediksi_dan_Evaluasi.xlsx': ['Info', 'Prediksi'],
              '05_Riwayat_Pelatihan.xlsx': ['Info', 'Konfigurasi', 'Seleksi', 'Split', 'Riwayat CV']}
    for name, sheets in wanted.items():
        book = load_workbook(io.BytesIO(raw_books[name]), read_only=True, data_only=True)
        try:
            for sheet in sheets:
                rows = iter(book[sheet].values); header = next(rows)
                if sheet == 'Info':
                    infos.append(dict(rows)); continue
                if sheet == 'Prediksi':
                    # Keep ONLY OOF; no test predictions/statistics in the HPO object.
                    stage_i = header.index('stage')
                    values = [r for r in rows if r[stage_i] == 'OOF']
                else:
                    values = list(rows)
                tables[sheet] = pd.DataFrame(values, columns=header)
        finally:
            book.close()
    if infos[0] != infos[1] or infos[0].get('code') != E47_BASE_CODE:
        raise ValueError('Info/versi kode E47 berbeda; jangan menggabungkan eksperimen lain.')
    return {'info': infos[0], 'tables': tables, 'archive_sha256': digest(path)}


def e48_base_config(archive, runtime_config):
    frame = archive['tables']['Konfigurasi']
    rows = frame[frame.candidate == ANCHOR_NAME]
    if len(rows) != 1:
        raise ValueError('Kontrol lambda0.50 E47 hilang/duplikat.')
    legacy = rows.iloc[0].dropna().to_dict()
    # Excel stores JSON objects in text cells. Decode model/runtime dictionaries only.
    for key in ['roberta', 'bge', 'runtime_versions']:
        if isinstance(legacy.get(key), str):
            legacy[key] = json.loads(legacy[key])
    result = dict(legacy)
    result.update(runtime_config)
    result.update(scenario='S3', candidate='E48_00_control', lora=False,
                  fusion_layer_norm=True, total_loss_weight=0.5, total_head_lr=float(legacy['s3_layers_lr']),
                  e48_parent=ANCHOR_NAME, source_note='E48 local TPE; E47 lambda0.50 architecture/loss retained')
    result = config(result)
    return result, legacy


def validate_e47_reference(archive, bundle, split, cfg):
    info = archive['info']; tables = archive['tables']
    if info.get('dataset_sha256') != bundle.source_sha256 or info.get('split_sha256') != split['split_sha256']:
        raise ValueError('Data atau split berbeda dari E47. Hentikan, bukan membuat split baru.')
    old = tables['Split'].set_index('id_jawaban')
    if old.index.duplicated().any() or set(old.index) != set(split['row_ids']):
        raise ValueError('ID split berbeda/duplikat.')
    test = set(split['test'])
    for i, row in enumerate(bundle.rows):
        saved = old.loc[row['row_id']]
        expected = 'test' if i in test else 'development'
        if str(saved.id_siswa) != row['student'] or int(saved.group) != int(bundle.groups[i]) or saved.bagian != expected:
            raise ValueError('Keanggotaan siswa/kelompok berubah.')
    data = tables['Prediksi'].query('scenario == @ANCHOR_NAME').set_index('id_jawaban')
    dev_ids = [bundle.rows[i]['row_id'] for i in split['development']]
    if data.index.duplicated().any() or set(data.index) != set(dev_ids):
        raise ValueError('OOF kontrol tidak mencakup development tepat sekali.')
    ordered = data.loc[dev_ids]
    truth = ordered[[n + '_guru' for n in OUTPUT_NAMES]].to_numpy(np.float32)
    expected = raw_joint_targets(bundle, split['development'])
    if not np.array_equal(truth, expected):
        raise ValueError('Label guru E47 tidak cocok dengan dataset.')
    prediction = ordered[[n + '_prediksi' for n in OUTPUT_NAMES]].to_numpy(np.float32)
    if not np.isfinite(prediction).all():
        raise ValueError('OOF kontrol nonfinite.')
    objective = selection_score(expected, prediction)
    selected = tables['Seleksi'].query('candidate == @ANCHOR_NAME')
    if len(selected) != 1 or not np.isclose(objective, float(selected.iloc[0].objective), rtol=2e-6):
        raise ValueError('Objective OOF tidak cocok dengan Seleksi E47.')
    hist = tables['Riwayat CV'].query('candidate == @ANCHOR_NAME')
    indexed = data
    folds = []
    for fold, partition in enumerate(split['folds'], 1):
        hh = hist[hist.fold == fold].sort_values('epoch')
        if hh.empty or hh.epoch.tolist() != list(range(1, len(hh) + 1)):
            raise ValueError('Riwayat fold kontrol tidak lengkap.')
        best = hh.loc[hh.validation_normalized_RMSE_5outputs.idxmin()]
        indices = partition['validation']
        pp = indexed.loc[[bundle.rows[i]['row_id'] for i in indices],
                         [n + '_prediksi' for n in OUTPUT_NAMES]].to_numpy(np.float32)
        value = selection_score(raw_joint_targets(bundle, indices), pp)
        if not np.isclose(value, best.validation_normalized_RMSE_5outputs, rtol=2e-6):
            raise ValueError('Fold/OOF kontrol tidak cocok dengan minimum riwayat.')
        rows = hh.drop(columns=['candidate', 'fold']).to_dict('records')
        folds.append({'fold': fold, 'indices': indices, 'prediction': pp,
                      'info': {'best_epoch': int(best.epoch), 'history': rows,
                               'provenance': 'E47 historical OOF, no retraining'}})
    epochs = int(math.ceil(np.median([f['info']['best_epoch'] for f in folds])))
    if epochs != int(selected.iloc[0].refit_epochs):
        raise ValueError('Median epoch kontrol berbeda.')
    legacy = tables['Konfigurasi'].query('candidate == @ANCHOR_NAME').iloc[0]
    if legacy.rubric_descriptors_sha256 != cfg['rubric_descriptors_sha256']:
        raise ValueError('Rubrik berubah dari E47. Pakai rubrik yang sama.')
    return {'cfg': cfg, 'folds': folds, 'indices': split['development'], 'prediction': prediction,
            'objective': objective, 'refit_epochs': epochs, 'origin': 'E47_verified_OOF'}


def runtime_matches(legacy, current):
    keys = ['accelerator_name', 'bf16_supported', 'python_version', 'runtime_versions']
    return all(legacy.get(k) == current.get(k) for k in keys)


def trial_quality(result, bundle):
    actual = raw_joint_targets(bundle, result['indices']); prediction = result['prediction']
    table = metric_table(actual, prediction)
    categories = np.column_stack([category_values(prediction[:, j], int(JOINT_MIN[j]),
                                                   int(JOINT_MIN[j] + JOINT_SPAN[j])) for j in range(4)])
    return {'normalized_RMSE_5outputs': float(result['objective']),
            'macro_QWK_4traits': float(table.iloc[:4].QWK.mean()),
            'joint_correct_4traits': int(np.all(categories == actual[:, :4], axis=1).sum()),
            'n_answers': len(actual), 'refit_epochs': int(result['refit_epochs'])}


def search_distributions():
    return {k: optuna.distributions.CategoricalDistribution(v['choices']) if 'choices' in v
            else optuna.distributions.FloatDistribution(**v) for k, v in SEARCH_SPACE.items()}


def search_recipe(base, trial, sampler_seed=20261202):
    params = {}
    for column, (key, spec) in enumerate(SEARCH_SPACE.items()):
        # Seed each independent TPE dimension so a partially suggested RUNNING
        # trial resumes identically without depending on an unsaved RNG stream.
        seed = (sampler_seed + 1009 * trial.number + column) % (2**32)
        trial.study.sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=3)
        params[key] = (trial.suggest_categorical(key, spec['choices']) if 'choices' in spec
                       else trial.suggest_float(key, **spec))
    return {**base, **params, 'candidate': f'E48_{trial.number:02d}_TPE'}


def e48_search(bundle, split, bge, rubric_vectors, base, reference, legacy, output,
               total_trials=8, sampler_seed=20261202, force_fresh_control=False):
    if type(total_trials) is not int or total_trials < 2:
        raise ValueError('Jumlah konfigurasi minimal2; default8 termasuk kontrol.')
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    compatible = runtime_matches(legacy, base)
    fresh = force_fresh_control or not compatible
    contract = {'code': E48_CODE_SHA256, 'base': base, 'split': split['split_sha256'],
                'search_space': SEARCH_SPACE, 'trials': total_trials, 'sampler_seed': sampler_seed,
                'fresh_control': fresh, 'archive': base['e47_archive_sha256']}
    contract_path = output / 'search_contract.json'
    if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
        raise ValueError('Kontrak pencarian berubah. Jangan mencampur study/cache.')
    dump(contract_path, contract)
    if fresh:
        print('Kontrol fresh: runtime berbeda atau FORCE_FRESH_CONTROL aktif.', flush=True)
        control = run_joint_cv(bundle, split, bge, base, rubric_vectors, output)
        control['origin'] = 'E48_fresh_control'
    else:
        print('Kontrol: OOF E47 terverifikasi; tidak di-CV ulang.', flush=True)
        control = reference
    storage = 'sqlite:///' + str((output / 'hpo.sqlite3').resolve())
    study = optuna.create_study(study_name='E48', storage=storage, load_if_exists=True,
                               direction='minimize', pruner=optuna.pruners.NopPruner(),
                               sampler=optuna.samplers.TPESampler(seed=sampler_seed, n_startup_trials=3))
    results = {0: control}; dist = search_distributions()
    if not study.trials:
        study.add_trial(optuna.trial.create_trial(params={k: base[k] for k in SEARCH_SPACE},
                        distributions=dist, value=control['objective'],
                        user_attrs={'candidate': base['candidate'], 'origin': control['origin']}))
    if len(study.trials) > total_trials or any(t.state not in [TrialState.COMPLETE, TrialState.RUNNING] for t in study.trials):
        raise ValueError('Study mempunyai trial tambahan/failed/pruned; audit sebelum melanjutkan.')
    if study.trials[0].params != {k: base[k] for k in SEARCH_SPACE} or not np.isclose(study.trials[0].value, control['objective'], rtol=1e-9):
        raise ValueError('Anchor study berubah.')
    for number in range(1, total_trials):
        trials = study.get_trials(deepcopy=False)
        if number < len(trials):
            frozen = trials[number]
            trial = optuna.trial.Trial(study, frozen._trial_id)
        else:
            # A per-number deterministic seed avoids needing unsafe sampler pickle on resume.
            study.sampler = optuna.samplers.TPESampler(seed=sampler_seed + number, n_startup_trials=3)
            trial = study.ask()
        if trial.number != number:
            raise ValueError('Urutan trial berubah; gunakan satu sesi penulis study.')
        recipe = search_recipe(base, trial, sampler_seed)
        print(f"E48 konfigurasi {number+1}/{total_trials}: {recipe['candidate']}", flush=True)
        result = run_joint_cv(bundle, split, bge, recipe, rubric_vectors, output)
        result['origin'] = 'E48_new_CV'; results[number] = result
        frozen = study.get_trials(deepcopy=False)[number]
        if frozen.state == TrialState.RUNNING:
            trial.set_user_attr('candidate', recipe['candidate'])
            trial.set_user_attr('quality', trial_quality(result, bundle))
            study.tell(trial, result['objective'])
        elif not np.isclose(frozen.value, result['objective'], rtol=1e-9):
            raise ValueError('Objective cache berbeda dari study.')
        dump(output / 'hpo_progress.json', {'completed': number + 1,
             'trials': [{'number': i, **trial_quality(r, bundle)} for i, r in results.items()]})
    # Loaded completed trials still pass cached_fit integrity checks; only interrupted fits rerun.
    return results, study, {'runtime_matches_E47': compatible, 'fresh_control': fresh,
                           'test_previously_inspected': True}


def e48_seal(results, split, bundle, output, audit):
    best_number = min(results, key=lambda i: (results[i]['objective'], i))
    winner = results[best_number]
    quality = {i: trial_quality(r, bundle) for i, r in results.items()}
    control = quality[0]; picked = quality[best_number]
    tradeoff = (picked['macro_QWK_4traits'] < control['macro_QWK_4traits'] or
                picked['joint_correct_4traits'] < control['joint_correct_4traits'])
    seal = {'code': E48_CODE_SHA256, 'split': split['split_sha256'],
            'criterion': 'minimum pooled normalized RMSE 5 outputs, development only; ties favor control/earlier trial',
            'selected_trial': best_number, 'selected_candidate': winner['cfg']['candidate'],
            'epochs': winner['refit_epochs'], 'tradeoff_QWK_or_joint': bool(tradeoff),
            'audit': audit, 'candidates': [{'trial': i, 'cfg': r['cfg'], 'quality': quality[i],
                        'OOF_sha256': hashlib.sha256(r['prediction'].tobytes()).hexdigest()} for i, r in results.items()]}
    seal['sha256'] = identity(seal)
    path = Path(output) / 'selection_locked.json'
    if path.exists() and json.loads(path.read_text()) != seal:
        raise ValueError('Seleksi terkunci berubah; jangan retune setelah test.')
    dump(path, seal)
    return winner, seal, pd.DataFrame([{'trial': i, 'candidate': results[i]['cfg']['candidate'], **q}
                                      for i, q in quality.items()])


def e48_report(bundle, split, results, winner, seal, output, archive_path, test_prediction=None):
    if digest(archive_path) != winner['cfg']['e47_archive_sha256']:
        raise ValueError('ZIP E47 berubah selama run; laporan ditolak.')
    evaluations, predictions, histories, recalls = [], [], [], []
    def add(candidate, stage, ids, scores):
        actual = raw_joint_targets(bundle, ids)
        table = metric_table(actual, scores); table.insert(0, 'candidate', candidate); table.insert(1, 'stage', stage)
        evaluations.append(table); predictions.append(prediction_table(bundle, ids, scores, candidate, stage))
        for j, name in enumerate(OUTPUT_NAMES):
            cats = category_values(scores[:, j], int(JOINT_MIN[j]), int(JOINT_MIN[j] + JOINT_SPAN[j]))
            for label in range(int(JOINT_MIN[j]), int(JOINT_MIN[j] + JOINT_SPAN[j]) + 1):
                mask = actual[:, j] == label
                recalls.append({'candidate': candidate, 'stage': stage, 'output': name, 'label': label,
                                'support': int(mask.sum()), 'recall': float(np.mean(cats[mask] == label)) if mask.any() else None})
    for result in results.values():
        candidate = result['cfg']['candidate']
        add(candidate, 'OOF', result['indices'], result['prediction'])
        for fold in result['folds']:
            histories.extend({'candidate': candidate, 'fold': fold['fold'], 'origin': result['origin'], **row}
                             for row in fold['info']['history'])
    if test_prediction is not None:
        add(winner['cfg']['candidate'], 'TEST', split['test'], test_prediction)
    frame = pd.concat(predictions, ignore_index=True); totals = student_total_table(frame)
    tm = []
    for (candidate, stage), group in totals.groupby(['scenario', 'stage']):
        complete = group[group.lengkap_10_soal].dropna(subset=['total100_guru'])
        for column in ['total100_head', 'total100_jumlah_trait']:
            if len(complete):
                tm.append({'candidate': candidate, 'stage': stage, 'output': column,
                           **one_metric(complete.total100_guru.to_numpy(), complete[column].to_numpy(), 40, 100)})
    # Historical S1/S2/S3 TEST is loaded only AFTER search is sealed and final TEST exists.
    comparison = pd.DataFrame()
    total_comparison = pd.DataFrame()
    if test_prediction is not None:
        with zipfile.ZipFile(archive_path) as archive:
            member, = [x for x in archive.namelist() if Path(x).name == '04_Prediksi_dan_Evaluasi.xlsx']
            raw = archive.read(member)
            old = pd.read_excel(io.BytesIO(raw), sheet_name='Metrik OOF dan Test')
            old_totals = pd.read_excel(io.BytesIO(raw), sheet_name='Metrik Total100')
        old = old[old.stage == 'TEST'].copy(); old['origin'] = 'E47 historical TEST, already inspected'
        current = evaluations[-1].copy(); current['origin'] = 'E48 TEST, exploratory comparison on reused holdout'
        comparison = pd.concat([old, current], ignore_index=True)
        old_totals = old_totals[old_totals.stage == 'TEST'].copy()
        old_totals['origin'] = 'E47 historical TEST, already inspected'
        new_totals = pd.DataFrame(tm)
        new_totals = new_totals[new_totals.stage == 'TEST'].copy()
        new_totals['origin'] = 'E48 exploratory reused holdout'
        total_comparison = pd.concat([old_totals, new_totals], ignore_index=True)
    quality = [{'trial': i, 'candidate': r['cfg']['candidate'], 'origin': r['origin'],
                **trial_quality(r, bundle), **{k: r['cfg'][k] for k in SEARCH_SPACE}} for i, r in results.items()]
    refit = []
    path = Path(output) / winner['cfg']['candidate'] / 'refit/complete.json'
    if path.exists():
        refit = json.loads(path.read_text())['info']['history']
    metadata = {**bundle.summary, 'experiment': 'E48_S3_Bayesian_JointTraitTotal',
                'code': E48_CODE_SHA256, 'notebook_code_sha256': NOTEBOOK_CODE_SHA256,
                'training_code_sha256': E48_CODE_SHA256, 'parent_E47_code': E47_BASE_CODE,
                'split_sha256': split['split_sha256'], 'selection_sha256': seal['sha256'],
                'development_rows': len(split['development']), 'test_rows': len(split['test']),
                'test_evaluated': test_prediction is not None, 'test_used_for_selection': False,
                'test_previously_inspected_in_research': True, 'test_claim_scope': 'exploratory reused E47 holdout',
                'E47_archive_sha256': digest(archive_path), 'selection_is_post_HPO': True,
                'independent_multiseed_confirmation': False, **seal['audit']}
    tables04 = {'Metrik OOF dan Test': pd.concat(evaluations, ignore_index=True), 'Prediksi': frame,
                'Recall per Skor': pd.DataFrame(recalls), 'Total Siswa': totals,
                'Metrik Total100': pd.DataFrame(tm), 'Pembersihan Nol': pd.DataFrame(bundle.summary['excluded_zero_answers']),
                'Perbandingan Test E47': comparison, 'Perbandingan Total100 E47': total_comparison}
    tables05 = {'HPO Trials': pd.DataFrame(quality), 'Riwayat CV': pd.DataFrame(histories),
                'Riwayat Refit': pd.DataFrame(refit), 'Konfigurasi': pd.DataFrame([r['cfg'] for r in results.values()]),
                'Seleksi': pd.DataFrame([{'candidate': winner['cfg']['candidate'], 'objective': winner['objective'],
                                        'refit_epochs': winner['refit_epochs'], 'tradeoff': seal['tradeoff_QWK_or_joint']}]),
                'Split': pd.DataFrame([{'id_jawaban': row['row_id'], 'id_siswa': row['student'],
                    'group': int(bundle.groups[i]), 'bagian': 'test' if i in set(split['test']) else 'development'}
                                      for i, row in enumerate(bundle.rows)])}
    target = Path(output) / ('Hasil_AES_Reset_E48_04_05.zip' if test_prediction is not None else 'Hasil_AES_Reset_E48_CV_04_05.zip')
    export_excel_zip(target, {'04_Prediksi_dan_Evaluasi': tables04, '05_Riwayat_Pelatihan': tables05}, metadata)
    return target, tables04, tables05
