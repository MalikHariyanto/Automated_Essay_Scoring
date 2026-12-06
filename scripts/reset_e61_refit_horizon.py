"""E61 protocol audit: E48 S3, preserve CV scheduler horizon during short refit.
Not a new AES architecture or paper replication. All original E48 learned paths and loss remain.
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

def e61_quality(actual, predicted):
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
    engine = JointEngine(model, bundle, bge, cfg)
    ema = WeightEMA(model, cfg['ema_maximum_decay'], cfg['ema_offset'])
    evaluation = JointEngine(ema.model, bundle, bge, cfg, engine.tok)
    groups = joint_optimizer_groups(model, cfg)
    counts = {g['name']: sum(p.numel() for p in g['params']) for g in groups}
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg['weight_decay'])
    loader = DataLoader(training, batch_size=cfg['effective_batch'], shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    horizon = cfg['epochs'] if validation is None else epochs
    if horizon < epochs:
        raise ValueError('Scheduler horizon cannot be shorter than actual fit duration.')
    steps = len(loader) * horizon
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
        # tqdm.auto may eagerly iterate a wrapped DataLoader and advance its generator.
        # A manual counter preserves the exact E48 shuffle/iterator sequence.
        progress=tqdm(total=len(loader),desc=f"S3 E61 | epoch {epoch}/{epochs}",leave=False)
        for batch in loader:
            ids = batch.tolist()
            optimizer.zero_grad(set_to_none=True)
            loss, online, stats = e61_training_batch(engine, ids, bundle, cfg, org_weights, dtype, cuda, scaler)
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
            progress.set_postfix(loss=f"{float(loss):.5f}",updates=active_updates,AMP_skips=amp_skips)
            progress.update(1)
            del loss
        progress.close()
        if not active_updates:
            raise RuntimeError('Belum ada update bobot dengan LR aktif.')
        online_prediction = np.concatenate(online_parts)
        online_indices = np.asarray(online_ids, dtype=int)
        if sorted(online_ids) != sorted(training):
            raise ValueError('TRAIN online tidak mencakup setiap jawaban tepat sekali.')
        actual_train = raw_joint_targets(bundle, online_indices)
        train_quality = e61_quality(actual_train, online_prediction)
        row = {'epoch': epoch, **{k: v/len(training) for k, v in sums.items()},
               'scheduler_horizon_epochs':horizon, 'actual_fit_budget_epochs':epochs,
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
            val_quality = e61_quality(actual_val, prediction)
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
            status = (f"val NRMSE5={objective:.6f}; Org={val_quality['QWK_organisasi']}; "
                      f"Lang={val_quality['QWK_kebahasaan']}")
        else:
            best_epoch = epoch
            status = 'refit development; TEST belum dibuka'
        history.append(row)
        print(f"{cfg['candidate']} | epoch {epoch}/{epochs} | loss={row['loss']:.6f} "
              f"trait={row['trait_loss']:.6f} subtotal={row['subtotal_loss']:.6f} | TRAIN online NRMSE4_full={train_quality['macro_NRMSE_4traits']:.4%} | {status} | horizon={horizon} | "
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
            'scheduler_horizon_epochs':horizon,'actual_fit_budget_epochs':epochs,
            'scheduler_total_steps':steps,'scheduler_warmup_steps':min(int(steps*cfg['warmup_ratio']),steps-1),
            'protocol_change':'preserve maximum CV horizon during refit; same E48 architecture/loss',
            'extra_parameters':0}
    online_result = {'indices': online_indices, 'prediction': online_prediction}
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
    if validation is None:
        pending = folder/'model_final_ema.pending.pt'
        torch.save(state, pending)
        pending.replace(model_path)
        np.savez_compressed(online_path, **online)
        artifacts = {model_path.name: digest(model_path), online_path.name: digest(online_path)}
    else:
        np.savez_compressed(pred_path, prediction=prediction)
        artifacts = {pred_path.name: digest(pred_path)}
    del state
    # Completion marker last. Interrupted fits restart; completed CV folds reuse.
    dump(meta_path, {'contract': contract, 'artifacts': artifacts, 'info': info})
    return prediction, info

def run_e61_cv(bundle, split, bge, cfg, rubric_vectors, output):
    folds = []
    for f, partition in enumerate(split['folds'], 1):
        print(f'\nSATU RESEP S3 E61 | fold {f}/{len(split["folds"])}', flush=True)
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
            'quality': e61_quality(raw_joint_targets(bundle, ids), prediction),
            'refit_epochs': int(math.ceil(np.median([f['info']['best_epoch'] for f in folds])))}

def lock_e61(result, split, output):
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

def verify_e61_seal(result, split, output, seal):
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

def final_e61_test(bundle, split, bge, result, rubric_vectors, output, seal):
    verify_e61_seal(result, split, output, seal)
    cfg, folder = result['cfg'], Path(output)/result['cfg']['candidate']/'refit'
    cached_fit(folder, bundle, split['development'], None, bge, cfg, rubric_vectors,
               result['refit_epochs'], cfg['seed'])
    model_path = folder/'model_final_ema.pt'
    contract = identity({'seal': seal['sha256'], 'model_sha256': digest(model_path), 'test': split['test']})
    cache, proof = folder/'test.npz', folder/'test_complete.json'
    if proof.exists():
        record = json.loads(proof.read_text())
        if record['contract'] != contract or not cache.exists() or digest(cache) != record['sha256']:
            raise ValueError('Cache TEST berubah/rusak.')
        with np.load(cache, allow_pickle=False) as data:
            return data['prediction']
    started = time.monotonic()
    model = make_joint_model(cfg, rubric_vectors)
    model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
    model.to(device_name(cfg))
    engine = JointEngine(model, bundle, bge, cfg)
    prediction = engine.predict(split['test'])  # Single E48 S3; only the refit scheduler horizon differs.
    np.savez_compressed(cache, prediction=prediction)
    dump(proof, {'contract': contract, 'sha256': digest(cache),
                 'seconds': time.monotonic()-started, 'n_answers': len(split['test']),
                 'evaluated_at_utc': datetime.now(timezone.utc).isoformat(),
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

def e61_report(bundle, split, result, seal, output, test_prediction):
    verify_e61_seal(result, split, output, seal)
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
        quality = e61_quality(actual, values)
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
        quality = e61_quality(raw_joint_targets(bundle, fold['indices']), fold['prediction'])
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
    tables05['CV Mean SD'] = cv_metric_summary_e61(bundle,result)
    tables05['Rubrik Existing'] = pd.DataFrame([{'trait':k,'descriptor':v} for k,v in result['cfg']['rubric_texts'].items()])
    tables05['Scheduler Refit vs CV'] = scheduler_comparison_e61(result, refit)
    split_rows = []
    for i, row in enumerate(bundle.rows):
        validation_fold = next((f for f, p in enumerate(split['folds'], 1) if i in p['validation']), None)
        split_rows.append({'id_jawaban': row['row_id'], 'id_siswa': row['student'],
                           'connected_group': int(bundle.groups[i]),
                           'bagian': 'TEST' if i in split['test'] else 'DEVELOPMENT',
                           'validation_fold': validation_fold})
    tables05['Split dan Fold'] = pd.DataFrame(split_rows)
    metadata = {'experiment': 'E61_E48_S3_Refit_Horizon_Parity', 'code_sha256': NOTEBOOK_CODE_SHA256,
                'dataset_sha256': bundle.source_sha256, 'split_sha256': split['split_sha256'],
                'rubric_descriptors_sha256': result['cfg']['rubric_descriptors_sha256'],
                'recipes_count': 1, 'cv_fits': 5, 'refit_fits': 1, 'test_evaluations': 1,
                'selection': result['cfg']['selection_criterion'], 'selection_sha256': seal['sha256'],
                'error_metrics': 'RMSE/MAE raw; NRMSE/NMAE full-rubric spans; active-span diagnostics separate; QWK/Pearson/AC2 not range-divided',
                'primary_unit': 'one answer x four traits; subtotal/Total100 auxiliary',
                'train_metric_scope': 'online predictions before each update; not a fixed checkpoint evaluation',
                'test_used_for_training_or_selection': False, 'test_is_reused_exploratory_holdout': True,
                'experiment_kind':'restored protocol parity check; not a novel architecture',
                'prior_local_implementation':'E17D preserved refit horizon25 on older data; not a new hypothesis family',
                'paper_exact_replication':False,'index_quartile_verified':False,
                'new_trainable_parameters':0, 'additional_loss_weight':None,
                'rubric_and_teacher_labels_changed':False,'QWK_target_is_not_guaranteed':True}

    return tables04, tables05, metadata

def package_e61_results(tables04, tables05, metadata, result, output):
    reports = Path(output)/'laporan'
    reports.mkdir(parents=True, exist_ok=True)
    inventory = []
    for name, tables in [('04_Prediksi_dan_Evaluasi.xlsx', tables04),
                          ('05_Riwayat_Pelatihan.xlsx', tables05)]:
        path = reports/name
        sizes = write_excel(path, tables, metadata)
        style_e61_workbook(path)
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
    for name in ['model_final_ema.pt','complete.json','train_online_last.npz','test.npz','test_complete.json']:
        shutil.copyfile(source_refit/name,reports/name)
    shutil.copyfile(Path(output)/'split.json',reports/'split.json')
    shutil.copyfile(Path(output)/'selection_locked.json',reports/'selection_locked.json')
    shutil.copyfile(Path(output)/'frozen_bge_for_audit.npz',reports/'frozen_bge_for_audit.npz')
    for fold in result['folds']:
        shutil.copyfile(Path(output)/result['cfg']['candidate']/f"fold_{fold['fold']}"/'complete.json',reports/f"cv_fold_{fold['fold']}_complete.json")
    for name in ['bge_encoding.json','rubric_encoding.json','configuration.json','cleaning.json']:
        if (Path(output)/name).is_file():shutil.copyfile(Path(output)/name,reports/name)
    np.savez_compressed(reports/'oof_predictions.npz',indices=result['indices'],prediction=result['prediction'])
    manifest = {'metadata': metadata, 'workbooks': inventory,
                'files': [{'file': p.name, 'bytes': p.stat().st_size, 'sha256': digest(p)}
                          for p in sorted(reports.iterdir()) if p.name != 'manifest.json']}
    dump(reports/'manifest.json', manifest)
    target = Path(output)/'Hasil_AES_Reset_E61_Refit_Horizon_Parity.zip'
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

def e61_training_batch(engine,ids,bundle,cfg,org_weights,dtype,cuda,scaler):
    sums=defaultdict(float);online=[];loss_sum=torch.zeros((),device=engine.device)
    for start in range(0,len(ids),cfg['micro_batch']):
        indices=ids[start:start+cfg['micro_batch']];fraction=len(indices)/len(ids)
        with torch.autocast(device_type=engine.device.type,dtype=dtype,enabled=cuda):prediction=engine.forward(indices)
        raw=torch.as_tensor(raw_joint_targets(bundle,indices),device=engine.device)
        target=(raw-torch.as_tensor(JOINT_MIN,device=engine.device))/torch.as_tensor(JOINT_SPAN,device=engine.device)
        base,trait,subtotal=joint_loss(prediction,target,raw,cfg,org_weights)
        if not torch.isfinite(base):raise RuntimeError('Nonfinite E48 base loss.')
        scaler.scale(base*fraction).backward();loss_sum+=base.detach()*fraction
        stats={'base_loss':float(base.detach()),'trait_loss':float(trait.detach()),'subtotal_loss':float(subtotal.detach())}
        for key,value in stats.items():sums[key]+=value*fraction
        online.append(prediction.detach().float().cpu().numpy()*JOINT_SPAN+JOINT_MIN)
        del prediction,raw,target,base,trait,subtotal
    return loss_sum,np.concatenate(online),dict(sums)

def cv_metric_summary_e61(bundle,result):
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

def style_e61_workbook(path):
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

def make_joint_model(cfg,rubric_vectors=None):
    if cfg['scenario']!='S3' or cfg['candidate']!='E61_S3_E48_Refit_Horizon_Parity':
        raise ValueError('One S3 E61 recipe only.')
    return FusionJoint(encoder(cfg,'roberta'),cfg,rubric_vectors)


def scheduler_comparison_e61(result,refit):
    rows=[]
    for f in result['folds']:
        info=f['info']
        for row in info['history']:
            rows.append({'stage':'CV','fold':f['fold'],'epoch':row['epoch'],
                'best_epoch':info['best_epoch'],'horizon_epochs':info['scheduler_horizon_epochs'],
                'actual_fit_budget_epochs':info['actual_fit_budget_epochs'],
                **{'LR_end_'+k:v for k,v in row['learning_rates_end'].items()}})
    for row in refit['history']:
        rows.append({'stage':'REFIT','fold':None,'epoch':row['epoch'],'best_epoch':refit['best_epoch'],
            'horizon_epochs':refit['scheduler_horizon_epochs'],'actual_fit_budget_epochs':refit['actual_fit_budget_epochs'],
            **{'LR_end_'+k:v for k,v in row['learning_rates_end'].items()}})
    return pd.DataFrame(rows)


def reassembly_script_e61():
    return '''"""Put every numbered ZIP beside this script, then run: python gabungkan_hasil_e61.py"""
import hashlib,json,zipfile
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    folder=Path(__file__).resolve().parent
    candidates=sorted(folder.glob('E61_Upload_Part_*.zip'))
    if not candidates:raise RuntimeError('Put all E61_Upload_Part_*.zip beside this script.')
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

def split_e61_upload(archive_path, payload_limit=27_000_000, file_limit=30_000_000):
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
            parts.append({'number': i+1, 'file': f'E61_Upload_Part_{i+1:03d}_of_{n:03d}.zip',
                'payload': f'payload_{i+1:03d}.bin', 'bytes': size,
                'sha256': hashlib.sha256(content).hexdigest()})
    manifest = {'format': 'e61-balanced-zip-containers-v1', 'original_name': source.name,
        'original_bytes': total, 'original_sha256': digest(source), 'file_limit_bytes': file_limit,
        'parts': parts, 'instructions': 'Upload ALL numbered ZIPs. Each is an independent ZIP containing a byte fragment. Extract the script from any part; place script beside ALL numbered ZIPs and run it to reconstruct the original archive. Do not open payload fragments with torch.load.'}
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2)
    script = reassembly_script_e61()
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
                    z.writestr('gabungkan_hasil_e61.py', script)
                pending.replace(path)
            if path.stat().st_size > file_limit:
                raise ValueError('Part exceeds upload cap; reduce payload_limit before downloading.')
            with zipfile.ZipFile(path) as z:
                if z.testzip() is not None:
                    raise ValueError('Upload part CRC failed.')
            result.append(path)
    (folder/'gabungkan_hasil_e61.py').write_text(script, encoding='utf-8')
    dump(folder/'upload_manifest.json', manifest)
    print(f'Upload package: {n} balanced ZIPs; maximum {max(p.stat().st_size for p in result)/1e6:.2f} MB; cap 30 MB.')
    return result

def download_e61_result(paths):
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
