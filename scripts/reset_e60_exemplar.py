"""E60 local pilot: E48 + learned TRAIN-exemplar comparison; no claim of paper replication.
Native notebook definitions; imports are declared in the notebook import section.
"""

def json_ready(value):
    """Undefined metrics stay null; never fabricate agreement/correlation zero."""
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value

def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.pending')
    temporary.write_text(json.dumps(json_ready(value), ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)

def report_metric(actual, predicted, low, high):
    # Agreement categories remain E48 active categories; normalize errors separately.
    values = one_metric(actual, predicted, low, high)
    raw_rmse, raw_mae = values['RMSE'], values['MAE']
    span_active, span_full = high-low, high  # Existing rubric full minimum is 0.
    values.update(RMSE_raw=raw_rmse, MAE_raw=raw_mae,
                  RMSE=raw_rmse, MAE=raw_mae,
                  NRMSE=raw_rmse/span_full, NMAE=raw_mae/span_full,
                  NRMSE_percent=100*raw_rmse/span_full, NMAE_percent=100*raw_mae/span_full,
                  NRMSE_active=raw_rmse/span_active, NMAE_active=raw_mae/span_active,
                  rubric_min=0, rubric_max=high, rubric_span=span_full,
                  agreement_min=low, agreement_max=high, active_span=span_active,
                  wrong_category_count=values['n']-values['correct_category_count'],
                  accuracy_wrong_category=1-values['accuracy_category'])
    return values

def metric_table(actual, predicted):
    rows = [{'output': name, **report_metric(actual[:, j], predicted[:, j], int(low), int(low+span))}
            for j, (name, low, span) in enumerate(zip(OUTPUT_NAMES, JOINT_MIN, JOINT_SPAN))]
    rows.append({'output': 'subtotal_jumlah_trait',
                 **report_metric(actual[:, 4], predicted[:, :4].sum(1), 4, 10)})
    return pd.DataFrame(rows)

def e60_quality(actual, predicted):
    table = metric_table(actual, predicted)
    four = table.iloc[:4]
    q = four.QWK.tolist()
    categories = np.column_stack([category_values(predicted[:, j], int(JOINT_MIN[j]),
                                    int(JOINT_MIN[j]+JOINT_SPAN[j])) for j in range(4)])
    good = categories == actual[:, :4]
    return {'macro_QWK_4traits': float(np.mean(q)) if all(pd.notna(v) for v in q) else None,
            'macro_NRMSE_4traits': float(four.NRMSE.mean()),
            'macro_RMSE_raw_4traits_mixed_scales_diagnostic':float(four.RMSE_raw.mean()),
            'macro_Pearson_4traits':None if four.Pearson.isna().any() else float(four.Pearson.mean()),
            'macro_AC2_4traits':None if four.AC2.isna().any() else float(four.AC2.mean()),
            'pooled_NRMSE_4traits_full':float(np.sqrt(np.mean(((actual[:, :4]-predicted[:, :4])/np.array([4,2,2,2]))**2))),
            'pooled_NRMSE_4traits_active':float(np.sqrt(np.mean(((actual[:, :4]-predicted[:, :4])/JOINT_SPAN[:4])**2))),
            'pooled_NRMSE_5outputs': selection_score(actual, predicted),
            'macro_NMAE_4traits': float(four.NMAE.mean()),
            'n_answers': len(actual), 'n_trait_scores': 4*len(actual),
            'correct_trait_scores': int(good.sum()), 'accuracy_trait_scores': float(good.mean()),
            'joint_correct_answers': int(good.all(axis=1).sum()),
            'joint_accuracy_answers': float(good.all(axis=1).mean()),
            'QWK_organisasi': None if pd.isna(q[1]) else float(q[1]),
            'QWK_kebahasaan': None if pd.isna(q[2]) else float(q[2]),
            'both_target_QWK_ge_050': bool(all(pd.notna(v) and v >= .5 for v in (q[1], q[2])))}

def train_joint(bundle, training, validation, bge, cfg, rubric_vectors, epochs, seed):
    started = time.monotonic()
    seed_everything(seed)
    training = list(map(int, training))
    if not set(training).issubset(set(cfg['development_indices'])):
        raise ValueError('Training tidak boleh memakai TEST.')
    if validation is not None and set(training) & set(validation):
        raise ValueError('Training dan validation tumpang tindih.')
    device = device_name(cfg)
    model = make_joint_model(cfg, rubric_vectors).to(device)
    bank = ExemplarBank(bundle, bge, training, cfg)
    engine = ExemplarEngine(model, bundle, bge, cfg, bank=bank, stage="TRAIN")
    ema = WeightEMA(model, cfg['ema_maximum_decay'], cfg['ema_offset'])
    evaluation = ExemplarEngine(ema.model, bundle, bge, cfg, engine.tok, bank, stage="VALIDATION EMA")
    groups = joint_optimizer_groups(model, cfg)
    counts = {g['name']: sum(p.numel() for p in g['params']) for g in groups}
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg['weight_decay'])
    loader = DataLoader(training, batch_size=cfg['effective_batch'], shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    steps = len(loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, min(int(steps*cfg['warmup_ratio']), steps-1), steps)
    cuda = device == 'cuda'
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=cuda and dtype == torch.float16)
    weight_rows = organization_loss_weights(bundle.y[training, 1], cfg['organization_loss_ratio'])
    org_weights = [r['bobot_loss'] for r in weight_rows]
    best, best_epoch, best_state, best_prediction = float('inf'), 0, None, None
    history, metric_history, stale, active_updates = [], [], 0, 0
    online_prediction, online_indices = None, None
    for epoch in range(1, epochs + 1):
        model.train()
        sums, updates_epoch, amp_skips = defaultdict(float), 0, 0
        online_parts, online_ids = [], []
        progress = tqdm(loader, desc=f"S3 E60 | epoch {epoch}/{epochs}", leave=False)
        for batch in progress:
            ids = batch.tolist()
            optimizer.zero_grad(set_to_none=True)
            loss, online, stats = e60_training_batch(engine, ids, bundle, cfg, org_weights, dtype, cuda, scaler)
            scaler.unscale_(optimizer)
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'])
            if not torch.isfinite(gradient_norm) and not scaler.is_enabled():
                raise RuntimeError('Gradien nonfinite; hasil fit tidak disahkan.')
            active = any(g['lr'] > 0 for g in optimizer.param_groups)
            previous = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped = scaler.is_enabled() and scaler.get_scale() < previous
            amp_skips += int(skipped)
            if not skipped:
                if active:
                    ema.update(model)
                    active_updates += 1
                    updates_epoch += 1
                scheduler.step()
            for key, value in stats.items():
                sums[key] += value * len(ids)
            sums['loss'] += float(loss.detach()) * len(ids)
            online_parts.append(online)
            online_ids.extend(ids)
            progress.set_postfix(loss=f"{float(loss):.5f}", updates=active_updates, AMP_skips=amp_skips)
            del loss
        if not active_updates:
            raise RuntimeError('Belum ada update bobot dengan LR aktif.')
        online_prediction = np.concatenate(online_parts)
        online_indices = np.asarray(online_ids, dtype=int)
        if sorted(online_ids) != sorted(training):
            raise ValueError('TRAIN online tidak mencakup setiap jawaban tepat sekali.')
        actual_train = raw_joint_targets(bundle, online_indices)
        train_quality = e60_quality(actual_train, online_prediction)
        row = {'epoch': epoch, **{k: v/len(training) for k, v in sums.items()},
               'optimizer_updates_epoch': updates_epoch,
               'amp_skipped_updates_epoch': amp_skips,
               'ema_updates': ema.updates,
               'training_metric_scope': 'online predictions before each update; not final-epoch snapshot',
               'learning_rates_end': {g['name']: g['lr'] for g in optimizer.param_groups},
               **{'training_online_' + k: v for k, v in train_quality.items()}}
        for r in metric_table(actual_train, online_prediction).to_dict('records'):
            metric_history.append({'epoch': epoch, 'stage': 'TRAIN_ONLINE', **r})
        if validation is not None:
            prediction = evaluation.predict(validation)
            actual_val = raw_joint_targets(bundle, validation)
            val_quality = e60_quality(actual_val, prediction)
            row.update({'validation_' + k: v for k, v in val_quality.items()})
            for r in metric_table(actual_val, prediction).to_dict('records'):
                metric_history.append({'epoch': epoch, 'stage': 'VALIDATION_EMA', **r})
            objective = val_quality['pooled_NRMSE_5outputs']
            if objective < best:
                best, best_epoch, stale = objective, epoch, 0
                best_prediction = prediction.copy()
                best_state = {k: v.detach().cpu().clone() for k, v in ema.model.state_dict().items()}
            else:
                stale += 1
            status = (f"VALIDATION NRMSE5_active={objective:.6f}; macro_NRMSE4_full={val_quality['macro_NRMSE_4traits']:.4%}; Org_QWK={val_quality['QWK_organisasi']}; "
                      f"Lang_QWK={val_quality['QWK_kebahasaan']}")
        else:
            best_epoch = epoch
            status = 'refit development; TEST belum dibuka'
        history.append(row)
        print(f"{cfg['candidate']} | epoch {epoch}/{epochs} | loss={row['loss']:.6f} "
              f"trait={row['trait_loss']:.6f} subtotal={row['subtotal_loss']:.6f} | TRAIN online NRMSE4_full={train_quality['macro_NRMSE_4traits']:.4%} | {status} | "
              f"best_epoch={best_epoch}; early stopping patience={stale}/{cfg['early_stopping_patience']}", flush=True)
        if validation is not None and stale >= cfg['early_stopping_patience']:
            print('Early stopping: minimum NRMSE5 tidak membaik.', flush=True)
            break
    if best_state is not None:
        ema.model.load_state_dict(best_state)
    final = {k: v.detach().cpu().clone() for k, v in ema.model.state_dict().items()}
    info = {'best_epoch': best_epoch, 'epochs_completed': len(history), 'history': history,
            'metric_history': metric_history, 'seconds': time.monotonic()-started,
            'optimizer_counts': counts, 'optimizer_rates_initial': {g['name']: g['initial_lr'] for g in groups},
            'ema_updates': ema.updates, 'inference_weights': 'ema',
            'training_indices': training, 'organization_weights_training_only': weight_rows,
            'selection_criterion': cfg['selection_criterion'], 'BGE_encoder_trained': False,
            'amp_dtype': str(dtype) if cuda else 'float32',
            'accelerator': torch.cuda.get_device_name() if cuda else 'CPU',
            'exemplar_reference_policy':'same question; different connected group; TRAIN only',
            'exemplar_bank_summary':bank.summary(),
            'exemplar_residual_weight_norms':{name:float(ema.model.head.exemplar_matchers[name].residual.weight.detach().float().norm())
                                           for name in ('organisasi','kebahasaan')},
            'extra_parameters':319872}
    online_result = {'indices': online_indices, 'prediction': online_prediction, **bank.audit_arrays()}
    del evaluation, engine, ema, optimizer, scheduler, model, best_state
    release()
    return final, best_prediction, info, online_result

def fit_contract(cfg, training, validation, epochs, seed):
    return {'code': NOTEBOOK_CODE_SHA256, 'cfg': cfg, 'train': list(map(int, training)),
            'validation': None if validation is None else list(map(int, validation)),
            'epochs': epochs, 'seed': seed}

def cached_fit(folder, bundle, training, validation, bge, cfg, rubric_vectors, epochs, seed):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    contract = identity(fit_contract(cfg, training, validation, epochs, seed))
    meta_path, pred_path = folder/'complete.json', folder/'validation.npz'
    model_path, online_path = folder/'model_final_ema.pt', folder/'train_online_last.npz'
    if meta_path.exists():
        record = json.loads(meta_path.read_text())
        if record['contract'] != contract:
            raise ValueError('Identitas fit berubah; cache tidak boleh dipakai.')
        for name, expected in record['artifacts'].items():
            if not (folder/name).is_file() or digest(folder/name) != expected:
                raise ValueError('Cache fit lengkap hilang/berubah: '+name)
        if validation is None:
            prediction = None
        else:
            with np.load(pred_path, allow_pickle=False) as data:
                prediction = data['prediction']
        print('Reuse fit lengkap terverifikasi:', folder.name, flush=True)
        return prediction, record['info']
    state, prediction, info, online = train_joint(
        bundle, training, validation, bge, cfg, rubric_vectors, epochs, seed)
    memory_path = folder/'exemplar_memory_audit.npz'
    np.savez_compressed(memory_path, **{k:v for k,v in online.items() if k.startswith('memory_')})
    online = {k:v for k,v in online.items() if not k.startswith('memory_')}
    if validation is None:
        pending = folder/'model_final_ema.pending.pt'
        torch.save(state, pending)
        pending.replace(model_path)
        np.savez_compressed(online_path, **online)
        artifacts = {model_path.name: digest(model_path), online_path.name: digest(online_path)}
    else:
        np.savez_compressed(pred_path, prediction=prediction)
        artifacts = {pred_path.name: digest(pred_path)}
    artifacts[memory_path.name] = digest(memory_path)
    del state
    # Completion marker last. Interrupted fits restart; completed CV folds reuse.
    dump(meta_path, {'contract': contract, 'artifacts': artifacts, 'info': info})
    return prediction, info

def run_e60_cv(bundle, split, bge, cfg, rubric_vectors, output):
    folds = []
    for f, partition in enumerate(split['folds'], 1):
        print(f'\nSATU RESEP S3 E60 | fold {f}/{len(split["folds"])}', flush=True)
        indices = partition['validation']
        prediction, info = cached_fit(Path(output)/cfg['candidate']/f'fold_{f}', bundle,
            partition['train'], indices, bge, cfg, rubric_vectors, cfg['epochs'], cfg['seed']+f)
        if prediction.shape != (len(indices), 5) or not np.isfinite(prediction).all():
            raise ValueError('Prediksi validation cache tidak sah.')
        folds.append({'fold': f, 'indices': indices, 'prediction': prediction, 'info': info})
    ids = np.concatenate([f['indices'] for f in folds])
    prediction = np.concatenate([f['prediction'] for f in folds])
    if sorted(ids.tolist()) != sorted(split['development']):
        raise ValueError('OOF harus mencakup setiap development tepat sekali.')
    return {'cfg': cfg, 'folds': folds, 'indices': ids, 'prediction': prediction,
            'quality': e60_quality(raw_joint_targets(bundle, ids), prediction),
            'refit_epochs': int(math.ceil(np.median([f['info']['best_epoch'] for f in folds])))}

def lock_e60(result, split, output):
    if len(result['folds']) != 5 or sorted(result['indices'].tolist()) != sorted(split['development']):
        raise ValueError('OOF lima fold belum lengkap.')
    seal = {'code': NOTEBOOK_CODE_SHA256, 'split_sha256': split['split_sha256'],
            'candidate': result['cfg']['candidate'], 'cfg_sha256': identity(result['cfg']),
            'refit_epochs': result['refit_epochs'], 'criterion': result['cfg']['selection_criterion'],
            'OOF_sha256': hashlib.sha256(result['prediction'].tobytes()).hexdigest(),
            'OOF_indices_sha256': identity(list(map(int, result['indices']))),
            'recipes_count': 1, 'test_used_for_selection': False}
    seal['sha256'] = identity(seal)
    path = Path(output)/'selection_locked.json'
    if path.exists() and json.loads(path.read_text()) != seal:
        raise ValueError('Kunci OOF/refit berubah; jangan retune setelah membuka TEST.')
    dump(path, seal)
    return seal

def verify_e60_seal(result, split, output, seal):
    saved = json.loads((Path(output)/'selection_locked.json').read_text())
    if saved != seal or identity({k: v for k, v in saved.items() if k != 'sha256'}) != saved['sha256']:
        raise ValueError('Kunci seleksi berubah/rusak.')
    if saved['code'] != NOTEBOOK_CODE_SHA256 or saved['split_sha256'] != split['split_sha256']:
        raise ValueError('Kode/split tidak cocok dengan kunci seleksi.')
    if saved['cfg_sha256'] != identity(result['cfg']) or saved['refit_epochs'] != result['refit_epochs']:
        raise ValueError('Resep/epoch refit tidak cocok dengan kunci.')
    if saved['OOF_sha256'] != hashlib.sha256(result['prediction'].tobytes()).hexdigest():
        raise ValueError('OOF berubah setelah dikunci.')
    if saved['OOF_indices_sha256'] != identity(list(map(int, result['indices']))):
        raise ValueError('Urutan jawaban OOF berubah setelah dikunci.')

def final_e60_test(bundle, split, bge, result, rubric_vectors, output, seal):
    verify_e60_seal(result, split, output, seal)
    cfg, folder = result['cfg'], Path(output)/result['cfg']['candidate']/'refit'
    cached_fit(folder, bundle, split['development'], None, bge, cfg, rubric_vectors,
               result['refit_epochs'], cfg['seed'])
    model_path = folder/'model_final_ema.pt'
    contract = identity({'seal': seal['sha256'], 'model_sha256': digest(model_path), 'test': split['test']})
    cache, proof = folder/'test.npz', folder/'test_complete.json'
    if proof.exists():
        record = json.loads(proof.read_text())
        if record['contract'] != contract or not cache.exists() or digest(cache) != record['sha256'] or not (folder/'test_exemplar_audit.npz').is_file() or digest(folder/'test_exemplar_audit.npz') != record['memory_sha256']:
            raise ValueError('Cache TEST berubah/rusak.')
        with np.load(cache, allow_pickle=False) as data:
            return data['prediction']
    started = time.monotonic()
    model = make_joint_model(cfg, rubric_vectors)
    model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
    model.to(device_name(cfg))
    bank = ExemplarBank(bundle, bge, split['development'], cfg)
    engine = ExemplarEngine(model, bundle, bge, cfg, bank=bank, stage='TEST FINAL')
    prediction = engine.predict(split['test'])  # One S3; TRAIN exemplars remain active at inference.
    np.savez_compressed(cache, prediction=prediction)
    np.savez_compressed(folder/'test_exemplar_audit.npz', **bank.audit_arrays())
    dump(proof, {'contract': contract, 'sha256': digest(cache),
                 'seconds': time.monotonic()-started, 'n_answers': len(split['test']),
                 'evaluated_at_utc': datetime.now(timezone.utc).isoformat(),
                 'memory_sha256':digest(folder/'test_exemplar_audit.npz'),
                 'stage': 'TEST_FINAL_ONCE', 'test_used_for_training_or_selection': False,
                 'inference_views': 1, 'model_sha256': digest(model_path)})
    del engine, model
    release()
    return prediction

def enriched_predictions(bundle, indices, prediction, candidate, stage):
    frame = prediction_table(bundle, indices, prediction, candidate, stage)
    for name, low, span in zip(OUTPUT_NAMES, JOINT_MIN, JOINT_SPAN):
        full=low+span
        frame[name+'_guru_normalisasi'] = frame[name+'_guru']/full
        frame[name+'_prediksi_normalisasi'] = frame[name+'_prediksi']/full
        frame[name+'_error_normalisasi'] = frame[name+'_error_abs']/full
        frame[name+'_error_normalisasi_aktif'] = frame[name+'_error_abs']/span
    frame['jawaban_siswa']=[bundle.rows[int(i)]['text'] for i in indices]
    correct = frame[[name+'_benar_kategori' for name in OUTPUT_NAMES[:4]]].astype(bool)
    frame['jumlah_trait_benar'] = correct.sum(axis=1)
    frame['empat_trait_benar_sekaligus'] = correct.all(axis=1)
    return frame

def recall_confusion(actual, prediction, stage):
    recalls, matrices = [], []
    for j, (name, low, span) in enumerate(zip(OUTPUT_NAMES[:4], JOINT_MIN[:4], JOINT_SPAN[:4])):
        labels = list(range(int(low), int(low+span)+1))
        y, cat = actual[:, j], category_values(prediction[:, j], labels[0], labels[-1])
        for label in labels:
            support, predicted_n = int(np.sum(y == label)), int(np.sum(cat == label))
            tp = int(np.sum((y == label) & (cat == label)))
            recalls.append({'stage': stage, 'trait': name, 'label': label,
                            'support': support, 'predicted_count': predicted_n, 'correct': tp,
                            'recall': tp/support if support else None,
                            'precision': tp/predicted_n if predicted_n else None})
            for predicted_label in labels:
                matrices.append({'stage': stage, 'trait': name, 'guru': label,
                                 'prediksi': predicted_label,
                                 'n': int(np.sum((y == label) & (cat == predicted_label)))})
    return recalls, matrices

def e60_report(bundle, split, result, seal, output, test_prediction):
    verify_e60_seal(result, split, output, seal)
    if test_prediction is None:
        raise ValueError('Selesaikan satu refit dan TEST sebelum membuat ZIP final.')
    candidate = result['cfg']['candidate']
    predictions, metrics, summaries, recalls, confusions, per_question = [], [], [], [], [], []
    for stage, ids, values in [('OOF', result['indices'], result['prediction']),
                               ('TEST', split['test'], test_prediction)]:
        actual = raw_joint_targets(bundle, ids)
        if values.shape != actual.shape or not np.isfinite(values).all():
            raise ValueError('Prediksi laporan tidak cocok dengan label.')
        frame = enriched_predictions(bundle, ids, values, candidate, stage)
        predictions.append(frame)
        table = metric_table(actual, values)
        table.insert(0, 'stage', stage)
        metrics.append(table)
        quality = e60_quality(actual, values)
        quality.update(stage=stage, candidate=candidate,
                       answers_at_least_one_trait_wrong=quality['n_answers']-quality['joint_correct_answers'])
        summaries.append(quality)
        r, c = recall_confusion(actual, values, stage)
        recalls.extend(r)
        confusions.extend(c)
        numbers = np.asarray([str(bundle.rows[int(i)]['response_number']) for i in ids])
        for q in sorted(set(numbers), key=lambda n: int(n)):
            mask = numbers == q
            for row in metric_table(actual[mask], values[mask]).iloc[:4].to_dict('records'):
                per_question.append({'stage': stage, 'no_soal': q, **row})
    frame = pd.concat(predictions, ignore_index=True)
    totals = student_total_table(frame)
    total_metrics = []
    for stage, group in totals.groupby('stage'):
        complete = group[group.lengkap_10_soal].dropna(subset=['total100_guru'])
        for name in ['total100_head', 'total100_jumlah_trait']:
            if len(complete):
                total_metrics.append({'stage': stage, 'output': name,
                    **report_metric(complete.total100_guru.to_numpy(), complete[name].to_numpy(), 40, 100)})
    fold_rows, history_rows, epoch_metrics, weight_rows = [], [], [], []
    for fold in result['folds']:
        info = fold['info']
        quality = e60_quality(raw_joint_targets(bundle, fold['indices']), fold['prediction'])
        fold_rows.append({'fold': fold['fold'], 'best_epoch': info['best_epoch'],
                          'epochs_completed': info['epochs_completed'], 'seconds': info['seconds'], **quality})
        history_rows.extend({'fold': fold['fold'], **r} for r in info['history'])
        epoch_metrics.extend({'fold': fold['fold'], **r} for r in info['metric_history'])
        weight_rows.extend({'stage': 'CV_TRAIN', 'fold': fold['fold'], **r}
                           for r in info['organization_weights_training_only'])
    folder = Path(output)/candidate/'refit'
    refit = json.loads((folder/'complete.json').read_text())['info']
    refit_metrics = [{'fold': 'REFIT', **r} for r in refit['metric_history']]
    weight_rows.extend({'stage': 'REFIT_DEVELOPMENT', 'fold': None, **r}
                       for r in refit['organization_weights_training_only'])
    with np.load(folder/'train_online_last.npz', allow_pickle=False) as data:
        online_ids, online_values = data['indices'], data['prediction']
    online_frame = enriched_predictions(bundle, online_ids, online_values, candidate, 'TRAIN_REFIT_ONLINE_LAST')
    test_proof = json.loads((folder/'test_complete.json').read_text())
    test_history = pd.DataFrame([{'stage': 'TEST_FINAL_ONCE', **test_proof,
                                  **next(r for r in summaries if r['stage'] == 'TEST')}])
    count_table = pd.DataFrame([{
        'stage': r['stage'], 'jumlah_jawaban': r['n_answers'], 'jumlah_skor_trait': r['n_trait_scores'],
        'skor_trait_benar': r['correct_trait_scores'], 'persen_skor_trait_benar': 100*r['accuracy_trait_scores'],
        'skor_trait_salah':r['n_trait_scores']-r['correct_trait_scores'],
        'persen_skor_trait_salah':100*(1-r['accuracy_trait_scores']),
        'jawaban_empat_trait_benar': r['joint_correct_answers'],
        'persen_jawaban_empat_trait_benar': 100*r['joint_accuracy_answers'],
        'jawaban_minimal_satu_trait_salah': r['answers_at_least_one_trait_wrong'],
        'persen_jawaban_minimal_satu_trait_salah':100*(1-r['joint_accuracy_answers'])} for r in summaries])
    tables04 = {'Ringkasan Utama': pd.DataFrame(summaries), 'Jumlah Prediksi Benar': count_table,
                'Metrik OOF dan Test': pd.concat(metrics, ignore_index=True),
                'Prediksi per Jawaban': frame, 'Recall Precision Skor': pd.DataFrame(recalls),
                'Confusion Matrix': pd.DataFrame(confusions), 'Metrik per Soal': pd.DataFrame(per_question),
                'Metrik Total100': pd.DataFrame(total_metrics), 'Total Siswa': totals,
                'Train Online Akhir': online_frame,
                'Pembersihan Nol': pd.DataFrame(bundle.summary['excluded_zero_answers'])}
    metric_history = pd.DataFrame(epoch_metrics + refit_metrics)
    tables05 = {'Ringkasan Lima Fold': pd.DataFrame(fold_rows), 'Riwayat CV': pd.DataFrame(history_rows),
                'Riwayat Refit': pd.DataFrame(refit['history']),
                'Riwayat Training Metrik': metric_history[metric_history.stage == 'TRAIN_ONLINE'],
                'Riwayat Validasi Metrik': metric_history[metric_history.stage == 'VALIDATION_EMA'],
                'Riwayat Testing': test_history, 'Bobot TRAIN per Fold': pd.DataFrame(weight_rows),
                'Konfigurasi': pd.DataFrame([result['cfg']]),
                'Kunci OOF dan Refit': pd.DataFrame([seal])}
    diagnostics = tables05['Riwayat CV'].copy()
    tables05['Diagnostik Exemplar'] = diagnostics[['fold','epoch'] + [c for c in diagnostics if c.startswith('exemplar_')]]
    tables05['CV Mean SD'] = cv_metric_summary_e60(bundle,result)
    audit = []
    for fold in result['folds']:
        audit.extend(exemplar_audit_table(Path(output)/candidate/f"fold_{fold['fold']}"/'exemplar_memory_audit.npz', bundle, 'CV_TRAIN_AND_VALIDATION', fold['fold']))
    audit.extend(exemplar_audit_table(folder/'exemplar_memory_audit.npz', bundle, 'REFIT_TRAIN'))
    audit.extend(exemplar_audit_table(folder/'test_exemplar_audit.npz', bundle, 'TEST'))
    tables05['Audit Referensi TRAIN'] = pd.DataFrame(audit)
    tables05['Rubrik Existing'] = pd.DataFrame([{'trait':k,'descriptor':v} for k,v in result['cfg']['rubric_texts'].items()])
    split_rows = []
    for i, row in enumerate(bundle.rows):
        validation_fold = next((f for f, p in enumerate(split['folds'], 1) if i in p['validation']), None)
        split_rows.append({'id_jawaban': row['row_id'], 'id_siswa': row['student'],
                           'connected_group': int(bundle.groups[i]),
                           'bagian': 'TEST' if i in split['test'] else 'DEVELOPMENT',
                           'validation_fold': validation_fold})
    tables05['Split dan Fold'] = pd.DataFrame(split_rows)
    metadata = {'experiment': 'E60_E48_S3_Learned_Exemplar_Matching', 'code_sha256': NOTEBOOK_CODE_SHA256,
                'dataset_sha256': bundle.source_sha256, 'split_sha256': split['split_sha256'],
                'rubric_descriptors_sha256': result['cfg']['rubric_descriptors_sha256'],
                'recipes_count': 1, 'cv_fits': 5, 'refit_fits': 1, 'test_evaluations': 1,
                'selection': result['cfg']['selection_criterion'], 'selection_sha256': seal['sha256'],
                'error_metrics': 'RMSE/MAE raw; NRMSE/NMAE full-rubric spans; active-span diagnostics separate; QWK/Pearson/AC2 not range-divided',
                'primary_unit': 'one answer x four traits; subtotal/Total100 auxiliary',
                'train_metric_scope': 'online predictions before each update; not a fixed checkpoint evaluation',
                'test_used_for_training_or_selection': False, 'test_is_reused_exploratory_holdout': True,
                'learned_exemplar_matching_is_local_pilot':True,
                'exact_paper_support_verified':False, 'index_quartile_verified':False,
                'exemplar_per_level':result['cfg']['exemplar_per_level'],
                'query_teacher_scores_as_model_input':False,
                'TRAIN_reference_scores_used_for_memory_partition':True,
                'new_trainable_parameters':319872, 'additional_loss_weight':None,
                'rubric_and_teacher_labels_changed':False,'QWK_target_is_not_guaranteed':True}

    return tables04, tables05, metadata

def package_e60_results(tables04, tables05, metadata, result, output):
    reports = Path(output)/'laporan'
    reports.mkdir(parents=True, exist_ok=True)
    inventory = []
    for name, tables in [('04_Prediksi_dan_Evaluasi.xlsx', tables04),
                          ('05_Riwayat_Pelatihan.xlsx', tables05)]:
        path = reports/name
        sizes = write_excel(path, tables, metadata)
        style_e60_workbook(path)
        inventory.append({'file': name, 'bytes': path.stat().st_size,
                          'sha256': digest(path), 'sheets': sizes})
    dump(reports/'konfigurasi.json', result['cfg'])
    dump(reports/'ringkasan.json', tables04['Ringkasan Utama'].to_dict('records'))
    dump(reports/'kunci_ooF_refit.json', tables05['Kunci OOF dan Refit'].iloc[0].to_dict())
    # Figures add no extra model forward or training run.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for f, frame in tables05['Riwayat CV'].groupby('fold'):
        axes[0].plot(frame.epoch, frame.loss, label=f'Fold {f}')
        axes[1].plot(frame.epoch, frame.validation_pooled_NRMSE_5outputs, label=f'Fold {f}')
    axes[0].set(title='TRAIN loss: E48 objective unchanged', xlabel='Epoch', ylabel='Loss')
    axes[1].set(title='Validasi EMA: kriteria E48', xlabel='Epoch', ylabel='Pooled NRMSE5')
    for ax in axes:
        ax.legend()
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(reports/'06_Kurva_Training_Validasi.png', dpi=150)
    plt.close(fig)
    metrics = tables04['Metrik OOF dan Test']
    fig, ax = plt.subplots(figsize=(8, 4))
    names = OUTPUT_NAMES[:4]
    x = np.arange(4)
    for offset, stage in [(-.18, 'OOF'), (.18, 'TEST')]:
        values = metrics[(metrics.stage == stage) & metrics.output.isin(names)].set_index('output').loc[names]
        ax.bar(x+offset, values.QWK, width=.36, label=stage)
    ax.axhline(.5, color='black', linestyle='--', label='Target Org/Lang 0,50')
    ax.set_xticks(x, names)
    ax.set(ylabel='QWK', title='Empat trait: OOF dan TEST terpisah')
    ax.legend()
    fig.tight_layout()
    fig.savefig(reports/'07_QWK_Empat_Trait.png', dpi=150)
    plt.close(fig)
    import shutil
    source_refit=Path(output)/result['cfg']['candidate']/'refit'
    for name in ['model_final_ema.pt','complete.json','train_online_last.npz','test.npz','test_complete.json','exemplar_memory_audit.npz','test_exemplar_audit.npz']:
        shutil.copyfile(source_refit/name,reports/name)
    shutil.copyfile(Path(output)/'split.json',reports/'split.json')
    shutil.copyfile(Path(output)/'selection_locked.json',reports/'selection_locked.json')
    shutil.copyfile(Path(output)/'frozen_bge_for_audit.npz',reports/'frozen_bge_for_audit.npz')
    for fold in result['folds']:
        shutil.copyfile(Path(output)/result['cfg']['candidate']/f"fold_{fold['fold']}"/'exemplar_memory_audit.npz', reports/f"cv_fold_{fold['fold']}_exemplar_audit.npz")
        shutil.copyfile(Path(output)/result['cfg']['candidate']/f"fold_{fold['fold']}"/'complete.json', reports/f"cv_fold_{fold['fold']}_complete.json")
    for name in ['bge_encoding.json', 'rubric_encoding.json', 'configuration.json', 'cleaning.json']:
        if (Path(output)/name).is_file():
            shutil.copyfile(Path(output)/name, reports/name)
    np.savez_compressed(reports/'oof_predictions.npz',indices=result['indices'],prediction=result['prediction'])
    manifest = {'metadata': metadata, 'workbooks': inventory,
                'files': [{'file': p.name, 'bytes': p.stat().st_size, 'sha256': digest(p)}
                          for p in sorted(reports.iterdir()) if p.name != 'manifest.json']}
    dump(reports/'manifest.json', manifest)
    target = Path(output)/'Hasil_AES_Reset_E60_Learned_Exemplar_Matching.zip'
    pending = target.with_suffix('.pending.zip')
    with zipfile.ZipFile(pending, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(reports.iterdir()):
            archive.write(path,target.stem+'/'+path.name,compress_type=zipfile.ZIP_STORED if path.suffix=='.pt' else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(pending) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('CRC ZIP gagal.')
        prefix = target.stem+'/'
        for row in manifest['files']:
            checksum=hashlib.sha256()
            with archive.open(prefix+row['file']) as stream:
                for chunk in iter(lambda:stream.read(1024*1024),b''):checksum.update(chunk)
            if checksum.hexdigest() != row['sha256']:
                raise RuntimeError('Checksum anggota ZIP berbeda.')
        # Read back serialized workbook counts before triggering the download.
        actual = pd.read_excel(io.BytesIO(archive.read(prefix+'04_Prediksi_dan_Evaluasi.xlsx')),
                               sheet_name='Jumlah Prediksi Benar')
        pd.testing.assert_frame_equal(actual, tables04['Jumlah Prediksi Benar'], check_dtype=False,
                                      check_exact=False, rtol=1e-12)
        predicted = pd.read_excel(io.BytesIO(archive.read(prefix+'04_Prediksi_dan_Evaluasi.xlsx')),
                                  sheet_name='Prediksi per Jawaban')
        if len(predicted) != sum(tables04['Jumlah Prediksi Benar'].jumlah_jawaban):
            raise RuntimeError('Jumlah baris prediksi workbook tidak lengkap.')
        for stage, group in predicted.groupby('stage'):
            expected = tables04['Jumlah Prediksi Benar'].set_index('stage').loc[stage]
            if group.id_jawaban.duplicated().any():
                raise RuntimeError('ID jawaban duplikat dalam satu stage.')
            if int(group.jumlah_trait_benar.sum()) != int(expected.skor_trait_benar):
                raise RuntimeError('Hitungan skor trait benar tidak sesuai prediksi.')
            if int(group.empat_trait_benar_sekaligus.sum()) != int(expected.jawaban_empat_trait_benar):
                raise RuntimeError('Hitungan empat trait benar tidak sesuai prediksi.')
    pending.replace(target)
    return target


def e60_training_batch(engine,ids,bundle,cfg,org_weights,dtype,cuda,scaler):
    sums=defaultdict(float);online=[];loss_sum=torch.zeros((),device=engine.device)
    for start in range(0,len(ids),cfg['micro_batch']):
        indices=ids[start:start+cfg['micro_batch']];fraction=len(indices)/len(ids)
        with torch.autocast(device_type=engine.device.type,dtype=dtype,enabled=cuda):prediction=engine.forward(indices)
        raw=torch.as_tensor(raw_joint_targets(bundle,indices),device=engine.device)
        target=(raw-torch.as_tensor(JOINT_MIN,device=engine.device))/torch.as_tensor(JOINT_SPAN,device=engine.device)
        base,trait,subtotal=joint_loss(prediction,target,raw,cfg,org_weights)
        if not torch.isfinite(base):raise RuntimeError('Nonfinite E48 base loss.')
        scaler.scale(base*fraction).backward();loss_sum+=base.detach()*fraction
        stats={'base_loss':float(base.detach()),'trait_loss':float(trait.detach()),'subtotal_loss':float(subtotal.detach()),
               **engine.model.head.exemplar_diagnostics}
        for key,value in stats.items():sums[key]+=value*fraction
        online.append(prediction.detach().float().cpu().numpy()*JOINT_SPAN+JOINT_MIN)
        del prediction,raw,target,base,trait,subtotal
    return loss_sum,np.concatenate(online),dict(sums)

def cv_metric_summary_e60(bundle,result):
    rows=[]
    for fold in result['folds']:
        table=metric_table(raw_joint_targets(bundle,fold['indices']),fold['prediction'])
        for row in table.iloc[:4].to_dict('records'):rows.append({'fold':fold['fold'],**row})
    data=pd.DataFrame(rows);summary=[]
    for name in OUTPUT_NAMES[:4]:
        part=data[data.output==name]
        for metric in ('RMSE_raw','NRMSE','NRMSE_active','MAE_raw','NMAE','Pearson','QWK','AC2'):
            vals=part[metric].dropna().to_numpy(dtype=float)
            summary.append({'trait':name,'metric':metric,'mean':float(vals.mean()) if len(vals) else None,
                            'SD':float(vals.std(ddof=1)) if len(vals)>1 else None,
                            'defined_folds':len(vals),'total_folds':len(result['folds']),
                            'basis':'mean of independently computed fold metrics, not pooled OOF or accuracy'})
    return pd.DataFrame(summary)

def style_e60_workbook(path):
    from openpyxl.styles import Font,PatternFill,Alignment
    from openpyxl.utils import get_column_letter
    book=load_workbook(path)
    red=PatternFill('solid',fgColor='FBE6E3');green=PatternFill('solid',fgColor='E4F1E8')
    for ws in book:
        headers={str(c.value):c.column for c in ws[1]}
        ws.auto_filter.ref=ws.dimensions
        for name,col in headers.items():
            ws.column_dimensions[get_column_letter(col)].width=52 if name=='jawaban_siswa' else 24
            for cells in ws.iter_rows(min_row=2,min_col=col,max_col=col):
                cell=cells[0]
                if name=='jawaban_siswa':cell.alignment=Alignment(wrap_text=True,vertical='top')
                if name.startswith('persen_'):cell.number_format='0.00"%"'
                if name in ('NRMSE','NMAE','NRMSE_active','NMAE_active','accuracy_category','accuracy_wrong_category'):
                    cell.number_format='0.00%'
        if ws.title=='CV Mean SD':
            for row in ws.iter_rows(min_row=2):
                if str(row[headers['metric']-1].value).startswith(('NRMSE','NMAE')):
                    for name in ('mean','SD'):row[headers[name]-1].number_format='0.00%'
        if ws.title in ('Prediksi per Jawaban','Train Online Akhir'):
            for row in ws.iter_rows(min_row=2):
                wrong=False
                for name in ('isi','organisasi','kebahasaan','mekanik'):
                    if row[headers[name+'_benar_kategori']-1].value is False:
                        wrong=True
                        for suffix in ('_prediksi','_kategori','_error_abs','_benar_kategori'):
                            cell=row[headers[name+suffix]-1];cell.font=Font(bold=True,color='A12E27');cell.fill=red
                if wrong and 'jawaban_siswa' in headers:row[headers['jawaban_siswa']-1].font=Font(bold=True,color='A12E27')
        if ws.title=='Jumlah Prediksi Benar':
            for row in ws.iter_rows(min_row=2):
                yes=row[headers['skor_trait_benar']-1];no=row[headers['skor_trait_salah']-1]
                yes.fill=green;no.fill=red
                if yes.value!=no.value:(yes if yes.value>no.value else no).font=Font(bold=True)
    book.save(path);book.close()

def persist_bge_for_audit(bge,bundle,output):
    path=Path(output)/'frozen_bge_for_audit.npz'
    values=bge.detach().float().cpu().numpy()
    ids=np.asarray([r['row_id'] for r in bundle.rows],dtype=str)
    if values.shape!=(len(ids),1024) or not np.isfinite(values).all():raise ValueError('Invalid audit BGE feature matrix.')
    if path.exists():
        with np.load(path,allow_pickle=False) as data:
            if not np.array_equal(data['features'],values) or not np.array_equal(data['row_ids'],ids):
                raise ValueError('Saved audit features no longer match the actual run.')
    else:
        temp=path.with_suffix('.pending')
        with temp.open('wb') as f:np.savez_compressed(f,features=values,row_ids=ids)
        temp.replace(path)
    return path

class ExemplarBank:
    """TRAIN-only references; lookup never reads the query's teacher score."""
    def __init__(self, bundle, features, training, cfg):
        self.training = np.asarray(training, dtype=np.int64)
        if (not len(self.training) or len(set(self.training.tolist())) != len(self.training)
                or not set(self.training.tolist()).issubset(set(cfg['development_indices']))):
            raise ValueError('Exemplar bank must contain unique TRAIN/development indices only.')
        self.k = cfg['exemplar_per_level']
        if type(self.k) is not int or self.k < 1:
            raise ValueError('Positive integer exemplar_per_level required.')
        self.features = features.detach().float().cpu()
        if self.features.shape != (len(bundle.rows), 1024) or not torch.isfinite(self.features).all():
            raise ValueError('Invalid frozen BGE reference features.')
        self.questions = np.asarray([str(r['response_number']) for r in bundle.rows])
        self.groups = np.asarray(bundle.groups)
        # Copy labels from TRAIN only. No validation/TEST labels are stored/read here.
        self.labels = bundle.y[self.training][:, [1, 2]].copy()
        if not np.isin(self.labels, [1, 2]).all():
            raise ValueError('Reference target levels must be the existing teacher scores 1/2.')
        self.cache = {}

    def select(self, index):
        index = int(index)
        if index not in self.cache:
            valid = ((self.questions[self.training] == self.questions[index])
                     & (self.groups[self.training] != self.groups[index]))
            # Restrict the dot products to this prompt/group-eligible pool, not all TRAIN rows.
            local_valid = np.flatnonzero(valid)
            scores = np.full(len(self.training), -np.inf, dtype=np.float32)
            scores[local_valid] = (self.features[self.training[local_valid]] @ self.features[index]).numpy()
            selected = np.full((2, 2, self.k), -1, dtype=np.int64)
            mask = np.zeros_like(selected, dtype=bool)
            for trait in range(2):
                for level in (1, 2):
                    local = np.flatnonzero(valid & (self.labels[:, trait] == level))
                    # Deterministic ties: smaller global row index first.
                    order = np.lexsort((self.training[local], -scores[local]))[:self.k]
                    chosen = self.training[local[order]]
                    selected[trait, level-1, :len(chosen)] = chosen
                    mask[trait, level-1, :len(chosen)] = True
            self.cache[index] = selected, mask
        return self.cache[index]

    def lookup(self, indices):
        records = [self.select(i) for i in indices]
        selected = np.stack([r[0] for r in records])
        mask = np.stack([r[1] for r in records])
        vectors = self.features[torch.as_tensor(np.maximum(selected, 0))].clone()
        vectors *= torch.as_tensor(mask)[..., None]
        return vectors, torch.as_tensor(mask)

    def audit_arrays(self):
        ids = sorted(self.cache)
        return {'memory_query_indices': np.asarray(ids, dtype=np.int64),
                'memory_reference_indices': np.stack([self.cache[i][0] for i in ids]),
                'memory_reference_mask': np.stack([self.cache[i][1] for i in ids]),
                'memory_training_indices': self.training.copy()}

    def summary(self):
        arrays = self.audit_arrays()
        mask = arrays['memory_reference_mask']
        return {'training_references': len(self.training), 'queries_seen': len(self.cache),
                'reference_policy': 'same question; different connected student/duplicate group; TRAIN only',
                'query_teacher_scores_used': False,
                'queries_missing_one_level_by_trait': {
                    name: int((~mask[:, j].any(-1).all(-1)).sum())
                    for j, name in enumerate(('organisasi', 'kebahasaan'))}}


class ExemplarMatcher(nn.Module):
    """Compare current fine-tuned fusion with frozen, teacher-scored TRAIN examples."""
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(1024, 64)
        self.reference = nn.Linear(1024, 64)
        self.pair = nn.Linear(256, 64)
        self.residual = nn.Linear(192, 64, bias=False)
        nn.init.zeros_(self.residual.weight)

    def forward(self, fusion, references, mask):
        q = torch.nn.functional.gelu(self.query(fusion))[:, None, None, :]
        r = torch.nn.functional.gelu(self.reference(references))
        q = q.expand_as(r)
        pair = torch.nn.functional.gelu(self.pair(torch.cat([q, r, (q-r).abs(), q*r], dim=-1)))
        weights = mask.to(pair.dtype)[..., None]
        pooled = (pair*weights).sum(2) / weights.sum(2).clamp_min(1)
        comparison = torch.cat([pooled[:, 0], pooled[:, 1], pooled[:, 1]-pooled[:, 0]], dim=-1)
        both_levels = mask.any(-1).all(-1)[:, None]
        # Missing a level disables this residual; never fabricate a reference or score.
        return self.residual(comparison) * both_levels.to(comparison.dtype)


class ExemplarHeads(nn.Module):
    def __init__(self, base):
        super().__init__()
        for name, child in base.named_children():
            self.add_module(name, child)
        with torch.random.fork_rng(devices=[]):
            self.exemplar_matchers = nn.ModuleDict({
                name: ExemplarMatcher() for name in ('organisasi', 'kebahasaan')})
        self.exemplar_diagnostics = {}

    finish = PromptAwareHeads.finish

    def trait_state(self, fusion, tokens, question_mask, answer_mask, mapping, index,
                    rubric_vector, exemplar_features=None, exemplar_mask=None):
        name = TRAITS[index][0]
        linear, activation, dropout, _ = self.heads[name]
        state = linear(fusion)
        if name != 'organisasi':
            prompt = (tokens*question_mask.unsqueeze(-1)).sum(1)/question_mask.sum(1, keepdim=True)
            query = self.question_query(prompt).reshape(len(tokens), 4, 64)[:, index:index+1]
            keys = self.answer_key(tokens)
            logits = query.float() @ keys.float().transpose(1, 2)/8
            weights = logits.masked_fill(~answer_mask[:, None, :], float('-inf')).softmax(-1)
            context = mean_by_essay((weights.to(tokens.dtype) @ tokens).squeeze(1), mapping, len(fusion))
            state = state + self.prompt_residual(context)
        query = self.rubric_queries[index](rubric_vector).reshape(1, 1, 64)
        keys = self.rubric_key(tokens)
        logits = query.float() @ keys.float().transpose(1, 2)/8
        if not answer_mask.any(dim=1).all():
            raise ValueError('Each window needs answer tokens for rubric attention.')
        weights = logits.masked_fill(~answer_mask[:, None, :], float('-inf')).softmax(-1)
        context = mean_by_essay((weights.to(tokens.dtype) @ tokens).squeeze(1), mapping, len(fusion))
        state = state + self.rubric_residuals[index](self.rubric_dropout(context))
        if name in self.exemplar_matchers:
            if exemplar_features is None or exemplar_mask is None:
                raise ValueError('TRAIN-only exemplar bank is required during training AND inference.')
            target = ('organisasi', 'kebahasaan').index(name)
            contribution = self.exemplar_matchers[name](fusion, exemplar_features[:, target], exemplar_mask[:, target])
            state = state + contribution
            self.exemplar_diagnostics['exemplar_'+name+'_contribution_RMS'] = float(
                contribution.detach().float().square().mean().sqrt())
        return dropout(activation(state))


class ExemplarFusionJoint(FusionJoint):
    def __init__(self, roberta, cfg, rubric_vectors):
        super().__init__(roberta, cfg, rubric_vectors)
        self.head = ExemplarHeads(self.head)

    def forward(self, windows, mapping, n_essays, bge, question_mask, answer_mask,
                exemplar_features, exemplar_mask, **unused):
        encoded = self.roberta(**windows, output_hidden_states=True, return_dict=True)
        projected = self.projection(bge)
        states, fusions = [], []
        for index, (name, *_) in enumerate(TRAITS):
            hidden = self.scalar_mix[name](encoded.hidden_states, windows['attention_mask'])
            cls = mean_by_essay(hidden[:, 0, :], mapping, n_essays)
            fusion = torch.cat([self.roberta_norm(cls), projected], dim=1)
            states.append(self.head.trait_state(fusion, hidden, question_mask, answer_mask, mapping,
                index, self.rubric_vectors[index], exemplar_features, exemplar_mask))
            fusions.append(fusion)
        return torch.cat([self.head.finish(states), self.total_head(torch.stack(fusions).mean(0))], dim=1)


def make_joint_model(cfg, rubric_vectors=None):
    if cfg['scenario'] != 'S3' or cfg['candidate'] != 'E60_S3_Learned_Exemplar_Matching':
        raise ValueError('This notebook runs exactly one S3 E60 recipe.')
    return ExemplarFusionJoint(encoder(cfg, 'roberta'), cfg, rubric_vectors)


class ExemplarEngine(JointEngine):
    def __init__(self, model, bundle, bge, cfg, tok=None, bank=None, stage='INFERENCE'):
        super().__init__(model, bundle, bge, cfg, tok)
        if bank is None:
            raise ValueError('A TRAIN-only reference bank must be supplied explicitly.')
        self.bank, self.stage = bank, stage

    def forward(self, indices):
        ids = list(map(int, indices))
        rows = [self.bundle.rows[i] for i in ids]
        windows, mapping, detail = pair_batch_windows(
            [r['text'] for r in rows], [(r['question'], r['reference']) for r in rows],
            self.tok, str(self.device), self.cfg['roberta_max_length'], self.cfg['roberta_overlap'], self.cfg)
        qm, am = prompt_answer_masks(detail, windows['input_ids'].shape[1], self.tok.padding_side, str(self.device))
        references, mask = self.bank.lookup(ids)
        return self.model(windows=windows, mapping=mapping, n_essays=len(ids),
            bge=self.bge[ids].to(self.device), question_mask=qm, answer_mask=am,
            exemplar_features=references.to(self.device), exemplar_mask=mask.to(self.device))

    def predict(self, indices):
        self.model.eval()
        values = []
        with torch.no_grad():
            for start in tqdm(range(0, len(indices), self.cfg['micro_batch']), desc=self.stage, leave=False):
                values.append(self.forward(indices[start:start+self.cfg['micro_batch']]).float().cpu().numpy())
        if not values:
            raise ValueError('No answers for inference.')
        scaled = np.concatenate(values)
        if scaled.shape != (len(indices), 5) or not np.isfinite(scaled).all():
            raise ValueError('Invalid prediction shape/nonfinite values.')
        return scaled*JOINT_SPAN+JOINT_MIN


def exemplar_audit_table(path, bundle, stage, fold=None):
    with np.load(path, allow_pickle=False) as data:
        queries, refs = data['memory_query_indices'], data['memory_reference_indices']
        mask, training = data['memory_reference_mask'], set(data['memory_training_indices'].tolist())
    records = []
    for position, query in enumerate(queries):
        for trait, name in enumerate(('organisasi', 'kebahasaan')):
            for level in (1, 2):
                for rank in range(refs.shape[-1]):
                    if not mask[position, trait, level-1, rank]:
                        continue
                    reference = int(refs[position, trait, level-1, rank])
                    if (reference not in training or bundle.groups[query] == bundle.groups[reference]
                            or bundle.rows[query]['response_number'] != bundle.rows[reference]['response_number']
                            or bundle.y[reference, trait+1] != level):
                        raise ValueError('Exemplar leakage/group/question/teacher-score audit failed.')
                    records.append({'stage': stage, 'fold': fold, 'query_id': bundle.rows[query]['row_id'],
                        'trait': name, 'reference_level': level, 'rank': rank+1,
                        'reference_id': bundle.rows[reference]['row_id'], 'reference_is_TRAIN': True,
                        'same_question': True, 'different_connected_group': True})
    return records


def reassembly_script_e60():
    return '''"""Put every numbered ZIP beside this script, then run: python gabungkan_hasil_e60.py"""
import hashlib,json,zipfile
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    folder=Path(__file__).resolve().parent
    candidates=sorted(folder.glob('E60_Upload_Part_*.zip'))
    if not candidates:raise RuntimeError('Put all E60_Upload_Part_*.zip beside this script.')
    with zipfile.ZipFile(candidates[0]) as z:
        manifest=json.loads(z.read('REASSEMBLY_MANIFEST.json'))
    name=manifest['original_name']
    if Path(name).name!=name:raise ValueError('Unsafe output name.')
    target=folder/name
    if target.exists():
        if sha(target)==manifest['original_sha256']:
            print('Already complete:',target);return
        raise RuntimeError('A different output already exists. Use a separate folder.')
    temporary=target.with_suffix('.reassembling')
    try:
        with temporary.open('wb') as output:
            for part in manifest['parts']:
                path=folder/part['file']
                if not path.is_file():raise RuntimeError('Missing part: '+part['file'])
                with zipfile.ZipFile(path) as z:
                    if json.loads(z.read('REASSEMBLY_MANIFEST.json'))!=manifest:
                        raise ValueError('Parts belong to different runs.')
                    h=hashlib.sha256();n=0
                    with z.open(part['payload']) as stream:
                        for block in iter(lambda:stream.read(1024*1024),b''):
                            h.update(block);n+=len(block);output.write(block)
                    if h.hexdigest()!=part['sha256'] or n!=part['bytes']:
                        raise ValueError('Corrupt part: '+part['file'])
        if temporary.stat().st_size!=manifest['original_bytes'] or sha(temporary)!=manifest['original_sha256']:
            raise ValueError('Reassembled archive size/checksum mismatch.')
        with zipfile.ZipFile(temporary) as z:
            if z.testzip() is not None:raise ValueError('Reassembled archive CRC mismatch.')
        temporary.replace(target)
    except BaseException:
        temporary.unlink(missing_ok=True);raise
    print('Complete, checksum verified:',target)

if __name__=='__main__':main()
'''


def split_e60_upload(archive_path, payload_limit=27_000_000, file_limit=30_000_000):
    """Balanced independent ZIP containers; payloads reassemble the original archive byte-for-byte."""
    source = Path(archive_path)
    if not source.is_file() or not zipfile.is_zipfile(source):
        raise ValueError('A complete verified results ZIP is required before partitioning.')
    if not 1 <= payload_limit < file_limit:
        raise ValueError('Payload must leave room for ZIP/manifest overhead.')
    if source.stat().st_size <= file_limit:
        return [source]
    folder = source.parent/'upload_parts'
    folder.mkdir(parents=True, exist_ok=True)
    total = source.stat().st_size
    n = math.ceil(total/payload_limit)
    base, remainder = divmod(total, n)
    parts = []
    with source.open('rb') as stream:
        for i in range(n):
            size = base+int(i < remainder)
            content = stream.read(size)
            if len(content) != size:
                raise ValueError('Archive changed while partitioning.')
            parts.append({'number': i+1, 'file': f'E60_Upload_Part_{i+1:03d}_of_{n:03d}.zip',
                'payload': f'payload_{i+1:03d}.bin', 'bytes': size,
                'sha256': hashlib.sha256(content).hexdigest()})
    manifest = {'format': 'e60-balanced-zip-containers-v1', 'original_name': source.name,
        'original_bytes': total, 'original_sha256': digest(source), 'file_limit_bytes': file_limit,
        'parts': parts, 'instructions': 'Upload ALL numbered ZIPs. Each is an independent ZIP containing a byte fragment. Extract the script from any part; place script beside ALL numbered ZIPs and run it to reconstruct the original archive. Do not open payload fragments with torch.load.'}
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2)
    script = reassembly_script_e60()
    result = []
    with source.open('rb') as stream:
        for part in parts:
            content = stream.read(part['bytes'])
            if hashlib.sha256(content).hexdigest() != part['sha256']:
                raise ValueError('Source archive changed between partition passes.')
            path = folder/part['file']
            reuse = False
            if path.exists():
                with zipfile.ZipFile(path) as z:
                    reuse = (json.loads(z.read('REASSEMBLY_MANIFEST.json')) == manifest
                             and hashlib.sha256(z.read(part['payload'])).hexdigest() == part['sha256'])
            if not reuse:
                pending = path.with_suffix('.pending.zip')
                with zipfile.ZipFile(pending, 'w', compression=zipfile.ZIP_STORED) as z:
                    z.writestr(part['payload'], content)
                    z.writestr('REASSEMBLY_MANIFEST.json', manifest_text)
                    z.writestr('gabungkan_hasil_e60.py', script)
                pending.replace(path)
            if path.stat().st_size > file_limit:
                raise ValueError('Part exceeds upload cap; reduce payload_limit before downloading.')
            with zipfile.ZipFile(path) as z:
                if z.testzip() is not None:
                    raise ValueError('Upload part CRC failed.')
            result.append(path)
    (folder/'gabungkan_hasil_e60.py').write_text(script, encoding='utf-8')
    dump(folder/'upload_manifest.json', manifest)
    print(f'Upload package: {n} balanced ZIPs; maximum {max(p.stat().st_size for p in result)/1e6:.2f} MB; cap 30 MB.')
    return result


def download_e60_result(paths):
    from IPython.display import FileLink
    paths = [Path(p).resolve() for p in paths]
    if any(not p.is_file() or p.stat().st_size > 30_000_000 for p in paths):
        raise ValueError('Download files must exist and be at most 30 MB each.')
    print('Unggah SEMUA bagian bernomor ke chat; jangan hanya bagian pertama.')
    for path in paths:
        print(path.name, '|', f'{path.stat().st_size/1e6:.2f} MB')
        display(FileLink(str(path)))
    try:
        from google.colab import files
    except ImportError:
        print('Di luar Colab: unduh melalui tautan/path di atas.')
    else:
        for path in paths:
            try:
                files.download(str(path))
            except Exception as error:
                print('Browser download gagal:', path.name, repr(error))
        print('Jika browser membatasi multiple downloads, izinkan unduhan atau klik tautan tiap bagian. Cell ini aman diulang tanpa training.')
