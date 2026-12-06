"""E62: one E61 S3 plus Org/Lang graph residual; native notebook embeds these definitions."""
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

def e62_quality(actual, predicted):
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
    print(f"START S3 E62 | TRAIN n={len(training)} | VALIDATION n={0 if validation is None else len(validation)} | AdamW | graph +16768 parameters | TEST tidak digunakan",flush=True)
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
        progress=tqdm(total=len(loader),desc=f"S3 E62 | epoch {epoch}/{epochs}",leave=False)
        for batch in loader:
            ids = batch.tolist()
            optimizer.zero_grad(set_to_none=True)
            loss, online, stats = e62_training_batch(engine, ids, bundle, cfg, org_weights, dtype, cuda, scaler)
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
        train_quality = e62_quality(actual_train, online_prediction)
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
            val_quality = e62_quality(actual_val, prediction)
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
              f"best_epoch={best_epoch}; early stopping patience={stale}/{cfg['early_stopping_patience']} | elapsed={time.monotonic()-started:.1f}s", flush=True)
        rmse_train=np.sqrt(np.mean((actual_train[:,:4]-online_prediction[:,:4])**2,axis=0))
        print('  TRAIN RMSE raw [Isi, Org, Lang, Mek]='+', '.join(f'{x:.4f}' for x in rmse_train)+
              f" | LR end roberta={optimizer.param_groups[0]['lr']:.3g}"+
              f" | graph RMS Org={row.get('graph_organisasi_contribution_RMS',0):.5f}, Lang={row.get('graph_kebahasaan_contribution_RMS',0):.5f}",flush=True)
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
            'protocol_change':'E61 refit horizon retained; only Org/Lang trait-graph residual added',
            'extra_parameters':16768,
            'graph_ema_parameter_norms':{n:float(p.detach().float().norm()) for n,p in ema.model.named_parameters() if n.startswith(('head.graph_layers.','head.graph_residuals.'))}}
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

def run_e62_cv(bundle, split, bge, cfg, rubric_vectors, output):
    folds = []
    for f, partition in enumerate(split['folds'], 1):
        print(f'\nSATU RESEP S3 E62 | fold {f}/{len(split["folds"])}', flush=True)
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
            'quality': e62_quality(raw_joint_targets(bundle, ids), prediction),
            'refit_epochs': int(math.ceil(np.median([f['info']['best_epoch'] for f in folds])))}

def lock_e62(result, split, output):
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

def verify_e62_seal(result, split, output, seal):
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

def final_e62_test(bundle, split, bge, result, rubric_vectors, output, seal):
    verify_e62_seal(result, split, output, seal)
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

def e62_report(bundle, split, result, seal, output, test_prediction):
    verify_e62_seal(result, split, output, seal)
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
        quality = e62_quality(actual, values)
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
        quality = e62_quality(raw_joint_targets(bundle, fold['indices']), fold['prediction'])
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
    tables05['CV Mean SD'] = cv_metric_summary_e62(bundle,result)
    tables05['Rubrik Existing'] = pd.DataFrame([{'trait':k,'descriptor':v} for k,v in result['cfg']['rubric_texts'].items()])
    tables05['Scheduler Refit vs CV'] = scheduler_comparison_e62(result, refit)
    tables05['Graph Online History'] = pd.DataFrame([
        {'stage':'CV','fold':r['fold'],'epoch':r['epoch'],**{k:v for k,v in r.items() if k.startswith('graph_')}} for r in history_rows] +
        [{'stage':'REFIT','fold':None,'epoch':r['epoch'],**{k:v for k,v in r.items() if k.startswith('graph_')}} for r in refit['history']])
    graph_norms=[]
    for f in result['folds']:
        graph_norms.extend({'stage':'CV_EMA','fold':f['fold'],'parameter':n,'norm_L2':v} for n,v in f['info']['graph_ema_parameter_norms'].items())
    graph_norms.extend({'stage':'REFIT_EMA','fold':None,'parameter':n,'norm_L2':v} for n,v in refit['graph_ema_parameter_norms'].items())
    tables05['Graph EMA Norms'] = pd.DataFrame(graph_norms)
    split_rows = []
    for i, row in enumerate(bundle.rows):
        validation_fold = next((f for f, p in enumerate(split['folds'], 1) if i in p['validation']), None)
        split_rows.append({'id_jawaban': row['row_id'], 'id_siswa': row['student'],
                           'connected_group': int(bundle.groups[i]),
                           'bagian': 'TEST' if i in split['test'] else 'DEVELOPMENT',
                           'validation_fold': validation_fold})
    tables05['Split dan Fold'] = pd.DataFrame(split_rows)
    metadata = {'experiment': 'E62_E61_S3_Trait_GAT_Org_Lang', 'code_sha256': NOTEBOOK_CODE_SHA256,
                'dataset_sha256': bundle.source_sha256, 'split_sha256': split['split_sha256'],
                'rubric_descriptors_sha256': result['cfg']['rubric_descriptors_sha256'],
                'recipes_count': 1, 'cv_fits': 5, 'refit_fits': 1, 'test_evaluations': 1,
                'selection': result['cfg']['selection_criterion'], 'selection_sha256': seal['sha256'],
                'error_metrics': 'RMSE/MAE raw; NRMSE/NMAE full-rubric spans; active-span diagnostics separate; QWK/Pearson/AC2 not range-divided',
                'primary_unit': 'one answer x four traits; subtotal/Total100 auxiliary',
                'train_metric_scope': 'online predictions before each update; not a fixed checkpoint evaluation',
                'test_used_for_training_or_selection': False, 'test_is_reused_exploratory_holdout': True,
                'experiment_kind':'GAT-AES-inspired pilot residual on E61; not an exact paper replication',
                'prior_local_implementation':'Research B untrained graph pilot; old inter-trait attention family acknowledged',
                'paper_exact_replication':False,'index_quartile_verified':False,
                'new_trainable_parameters':16768, 'additional_loss_weight':None,
                'rubric_and_teacher_labels_changed':False,'QWK_target_is_not_guaranteed':True}

    guide=pd.DataFrame([
        {'Istilah':'TRAIN online','Penjelasan':'Prediksi sebelum setiap update; model berubah sepanjang epoch. Bukan evaluasi checkpoint akhir.'},
        {'Istilah':'VALIDATION EMA / early stopping','Penjelasan':'Minimum pooled NRMSE5 aktif memilih checkpoint tiap CV fold. TEST tidak ikut memilih.'},
        {'Istilah':'CV mean ± SD','Penjelasan':'Hitung metrik setiap validation fold, lalu mean aritmetika dan SD sampel. Pooled OOF dihitung terpisah.'},
        {'Istilah':'Metrik total / macro4','Penjelasan':'Mean metrik empat trait. NRMSE dirata-ratakan setelah tiap trait dinormalisasi; bukan benar dibagi jumlah jawaban.'},
        {'Istilah':'RMSE raw dan NRMSE','Penjelasan':'Raw dalam satuan skor asli. NRMSE utama dibagi span rubrik penuh Isi4/Org2/Lang2/Mek2; diagnostic span aktif terpisah.'},
        {'Istilah':'QWK / Pearson / Gwet AC2','Penjelasan':'Tidak dibagi rentang skor. Agreement bukan persentase prediksi tepat.'},
        {'Istilah':'Benar per trait vs per esai','Penjelasan':'Skor trait benar memakai penyebut4×N. Esai benar sekaligus berarti keempat trait tepat, memakai penyebutN.'},
        {'Istilah':'Toleransi','Penjelasan':'Definisi tepat memakai kategori sama dengan guru. Kolom toleransi0,5 adalah diagnostic lama terpisah; tidak menganggap toleransi0,7 standar paper.'},
        {'Istilah':'Bold merah / highlight','Penjelasan':'Prediksi trait yang salah dibold merah. Teks esai terkait dibold; bukan penandaan kata bahasa yang salah. Jumlah benar hijau/salah merah.'},
        {'Istilah':'Graph diagnostics','Penjelasan':'History RMS/entropy online dan norm parameter EMA mengonfirmasi jalur belajar; nonzero tidak membuktikan peningkatan QWK.'},
        {'Istilah':'ZIP laporan vs bobot','Penjelasan':'Laporan berupa file utuh di ZIP mandiri. Bobot tensor terpisah, tiap ZIP<=30MB; unduh satu per satu.'},
        {'Istilah':'Target penelitian','Penjelasan':'Organisasi dan Kebahasaan ditargetkan>=0,50, tanpa jaminan. TEST lama sudah berulang digunakan sehingga eksploratif.'},
    ])
    tables04['Panduan Baca']=guide;tables05['Panduan Baca']=guide
    return tables04, tables05, metadata

def package_e62_results(tables04, tables05, metadata, result, output):
    reports = Path(output)/'laporan'
    reports.mkdir(parents=True, exist_ok=True)
    (reports/'WEIGHTS_INDEX.json').unlink(missing_ok=True)
    inventory = []
    for name, tables in [('04_Prediksi_dan_Evaluasi.xlsx', tables04),
                          ('05_Riwayat_Pelatihan.xlsx', tables05)]:
        path = reports/name
        sizes = write_excel(path, tables, metadata)
        style_e62_workbook(path)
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
    target = Path(output)/'Hasil_AES_Reset_E62_Trait_GAT_Org_Lang_FULL.zip'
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

def e62_training_batch(engine,ids,bundle,cfg,org_weights,dtype,cuda,scaler):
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
        stats.update({k:float(v) for k,v in engine.model.head.graph_diagnostics.items()})
        for key,value in stats.items():sums[key]+=value*fraction
        online.append(prediction.detach().float().cpu().numpy()*JOINT_SPAN+JOINT_MIN)
        del prediction,raw,target,base,trait,subtotal
    return loss_sum,np.concatenate(online),dict(sums)

def cv_metric_summary_e62(bundle,result):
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

def style_e62_workbook(path):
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
        if ws.title=='Panduan Baca':
            ws.column_dimensions['A'].width=30;ws.column_dimensions['B'].width=105
            for row in ws.iter_rows(min_row=2):
                row[1].alignment=Alignment(wrap_text=True,vertical='top');ws.row_dimensions[row[1].row].height=42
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
    if cfg['scenario']!='S3' or cfg['candidate']!='E62_S3_E61_Trait_GAT_Org_Lang':
        raise ValueError('Exactly one E62 S3 graph recipe is supported.')
    return GraphFusionJoint(encoder(cfg,'roberta'),cfg,rubric_vectors)



def scheduler_comparison_e62(result,refit):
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



"""Local GAT-AES-inspired residual; definitions embedded in the native notebook.

The author model is not copied/reproduced: E48 input, encoders and heads remain.
Only Org/Lang receive a learned two-layer trait-graph residual. No teacher labels.
"""
class DenseTraitGAT(nn.Module):
    def __init__(self, width=64, heads=4):
        super().__init__()
        if width % heads:raise ValueError('GAT width must be divisible by heads.')
        self.width,self.heads,self.depth=width,heads,width//heads
        self.weight=nn.Linear(width,width,bias=False)
        self.source=nn.Parameter(torch.empty(heads,self.depth))
        self.target=nn.Parameter(torch.empty(heads,self.depth))
        self.bias=nn.Parameter(torch.zeros(width))
        nn.init.xavier_uniform_(self.weight.weight)
        nn.init.xavier_uniform_(self.source)
        nn.init.xavier_uniform_(self.target)
        self.last_entropy=None

    def forward(self, nodes):
        if nodes.ndim!=3 or nodes.shape[1:]!=(4,self.width):
            raise ValueError('Graph expects [batch,4 traits,64] without any gold scores.')
        # Incoming attention over source j for destination i, including self-loops.
        with torch.autocast(device_type=nodes.device.type,enabled=False):
            z=self.weight(nodes.float()).reshape(len(nodes),4,self.heads,self.depth)
            src=(z*self.source).sum(-1)
            dst=(z*self.target).sum(-1)
            scores=torch.nn.functional.leaky_relu(dst[:,:,None,:]+src[:,None,:,:],negative_slope=.2)
            attention=scores.softmax(dim=2)
            message=torch.einsum('bijh,bjhd->bihd',attention,z).reshape(len(nodes),4,self.width)
            result=message+self.bias
            self.last_entropy=float((-(attention.detach()*attention.detach().clamp_min(1e-12).log()).sum(2)).mean())
        return result.to(nodes.dtype)


class GraphResidualHeads(PromptAwareHeads):
    def __init__(self,base):
        nn.Module.__init__(self)
        # Preserve every old registered module name and initialization exactly.
        for name,module in base._modules.items():setattr(self,name,module)
        with torch.random.fork_rng(devices=[]):
            self.graph_layers=nn.ModuleList([DenseTraitGAT(heads=4),DenseTraitGAT(heads=1)])
            self.graph_residuals=nn.ModuleDict({name:nn.Linear(64,64,bias=False)
                for name in ('organisasi','kebahasaan')})
        for layer in self.graph_residuals.values():nn.init.zeros_(layer.weight)
        self.graph_diagnostics={}

    def finish(self,states,return_distribution=False):
        hidden=torch.stack(states,dim=1)
        # Unchanged E48 one-step relation branch.
        logits=hidden.float() @ hidden.float().transpose(1,2)/8
        diagonal=torch.eye(4,dtype=torch.bool,device=hidden.device)
        weights=logits.masked_fill(diagonal,float('-inf')).softmax(-1)
        updated=hidden+self.trait_residual(weights.to(hidden.dtype) @ hidden)
        graph=hidden
        for layer in self.graph_layers:graph=torch.relu(layer(graph))
        pieces=[]
        for i,(name,*_) in enumerate(TRAITS):
            if name in self.graph_residuals:
                delta=self.graph_residuals[name](graph[:,i])
                pieces.append(updated[:,i]+delta)
                self.graph_diagnostics['graph_'+name+'_contribution_RMS']=float(delta.detach().float().square().mean().sqrt())
            else:pieces.append(updated[:,i])
        self.graph_diagnostics.update({f'graph_layer_{i+1}_entropy':layer.last_entropy for i,layer in enumerate(self.graph_layers)})
        self.graph_diagnostics['graph_state_RMS']=float(graph.detach().float().square().mean().sqrt())
        updated=torch.stack(pieces,dim=1)
        category_logits=tuple(self.heads[name][3](updated[:,i]).float()
            for i,(name,*_) in enumerate(TRAITS))
        scores=[]
        for values in category_logits:
            positions=torch.linspace(0,1,values.shape[1],device=values.device)
            scores.append((values.softmax(-1)*positions).sum(-1))
        prediction=torch.stack(scores,dim=1)
        return (prediction,category_logits) if return_distribution else prediction


class GraphFusionJoint(FusionJoint):
    def __init__(self,roberta,cfg,rubric_vectors):
        super().__init__(roberta,cfg,rubric_vectors)
        self.head=GraphResidualHeads(self.head)




def reconstruct_e62_weights(folder,destination=None):
    """Rebuild tensor-identical state_dict, not byte-identical torch.save container."""
    import hashlib,json,zipfile,io
    from pathlib import Path
    import torch
    def checksum_tensor(t):return hashlib.sha256(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
    folder=Path(folder)
    paths=sorted(folder.glob('E62_Weights_*.zip'))
    if not paths:raise FileNotFoundError('Put all E62_Weights_*.zip beside this script.')
    with zipfile.ZipFile(paths[0]) as z:manifest=json.loads(z.read('STATE_MANIFEST.json'))
    expected={r['file'] for r in manifest['parts']}
    if {p.name for p in paths}!=expected:raise ValueError('Missing or mixed weight ZIPs; all numbered files are required.')
    target=Path(destination) if destination else folder/'model_final_ema_reconstructed.pt'
    if target.exists():raise FileExistsError('Output exists; choose another name instead of overwriting it.')
    state={};coverage={r['name']:[] for r in manifest['tensors']}
    for row in manifest['tensors']:
        dtype=getattr(torch,row['dtype'].removeprefix('torch.'),None)
        if not isinstance(dtype,torch.dtype):raise ValueError('Invalid tensor dtype.')
        state[row['name']]=torch.empty(row['shape'],dtype=dtype)
    for part in manifest['parts']:
        name=part['file']
        if Path(name).name!=name:raise ValueError('Unsafe ZIP name.')
        with zipfile.ZipFile(folder/name) as z:
            if z.testzip() is not None or json.loads(z.read('STATE_MANIFEST.json'))!=manifest:raise ValueError('Corrupt or mixed weight ZIP.')
            local=json.loads(z.read('PART_MANIFEST.json'));content=z.read(local['payload'])
            if hashlib.sha256(content).hexdigest()!=local['payload_sha256']:raise ValueError('Payload checksum mismatch.')
            chunks=torch.load(io.BytesIO(content),map_location='cpu',weights_only=True)
            if set(chunks)!={r['key'] for r in local['chunks']}:raise ValueError('Unexpected payload keys.')
            for r in local['chunks']:
                t=chunks[r['key']];dest=state[r['name']].reshape(-1);lo,hi=r['start'],r['stop']
                if not isinstance(t,torch.Tensor) or t.dtype!=dest.dtype or t.numel()!=hi-lo or not 0<=lo<=hi<=dest.numel():raise ValueError('Tensor chunk shape/range mismatch.')
                dest[lo:hi].copy_(t.reshape(-1));coverage[r['name']].append((lo,hi))
    for row in manifest['tensors']:
        cursor=0
        for lo,hi in sorted(coverage[row['name']]):
            if lo!=cursor:raise ValueError('Missing/overlapping tensor slices.')
            cursor=hi
        if cursor!=row['numel'] or checksum_tensor(state[row['name']])!=row['sha256']:raise ValueError('Reconstructed tensor checksum mismatch.')
    canonical=hashlib.sha256(json.dumps(manifest['tensors'],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    if canonical!=manifest['canonical_state_sha256']:raise ValueError('State identity mismatch.')
    pending=target.with_suffix('.pending.pt');torch.save(state,pending);pending.replace(target)
    proof={'original_model_file_sha256':manifest['original_model_file_sha256'],'reconstructed_file_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'canonical_state_sha256':canonical,'all_tensors_identical':True,'note':'Tensor values, dtype and shape are identical. torch.save container bytes/SHA can differ.'}
    (folder/'RECONSTRUCTION_PROOF.json').write_text(json.dumps(proof,indent=2))
    print('Complete; all tensor hashes verified:',target)
    return target


def package_e62_weights(model_path,folder,payload_limit=25_000_000,file_limit=30_000_000):
    """Balance tensor payloads; each file is a ZIP with a standard weights-only .pt, not a .bin ZIP fragment."""
    import io,hashlib,json,math,zipfile
    from pathlib import Path
    model_path,folder=Path(model_path),Path(folder);folder.mkdir(parents=True,exist_ok=True)
    state=torch.load(model_path,map_location='cpu',weights_only=True)
    if not state or any(not isinstance(v,torch.Tensor) or not torch.isfinite(v).all() for v in state.values()):raise ValueError('Only finite tensor state_dicts are supported.')
    tensors=[]
    for name,t in state.items():
        if not isinstance(name,str):raise ValueError('Expected named model tensors.')
        flat=t.detach().cpu().contiguous().reshape(-1)
        tensors.append({'name':name,'shape':list(t.shape),'dtype':str(t.dtype),'numel':t.numel(),'sha256':hashlib.sha256(flat.view(torch.uint8).numpy().tobytes()).hexdigest()})
    total=sum(t.numel()*t.element_size() for t in state.values());n=max(1,math.ceil(total/payload_limit));target=max(8,math.ceil(total/n/8)*8);plans=[];current=[];used=0
    for name,t in state.items():
        size=t.element_size();start=0
        while start<t.numel():
            room=(target-used)//size
            if room<1:
                plans.append(current);current=[];used=0;continue
            take=min(room,t.numel()-start);current.append({'name':name,'start':start,'stop':start+take,'key':f'chunk_{len(current):04d}'})
            used+=take*size;start+=take
    if current:plans.append(current)
    manifest={'format':'e62-tensor-zips-v1','original_model_file_sha256':digest(model_path),'canonical_state_sha256':hashlib.sha256(json.dumps(tensors,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),'tensors':tensors,'parts':[{'number':i+1,'file':f'E62_Weights_{i+1:03d}_of_{len(plans):03d}.zip'} for i in range(len(plans))],'instructions':'Each ZIP opens independently and holds a standard .pt tensor payload. Reconstruct with ALL numbered weight ZIPs plus the included script. Report ZIP does NOT need these. Reconstruction preserves tensors; serialized .pt file SHA may differ.'}
    paths=[]
    for i,plan in enumerate(plans):
        payload={r['key']:state[r['name']].detach().cpu().contiguous().reshape(-1)[r['start']:r['stop']].clone() for r in plan}
        buffer=io.BytesIO();torch.save(payload,buffer);content=buffer.getvalue()
        local={'number':i+1,'payload':f'weights_{i+1:03d}.pt','payload_sha256':hashlib.sha256(content).hexdigest(),'chunks':plan}
        path=folder/manifest['parts'][i]['file'];pending=path.with_suffix('.pending.zip')
        with zipfile.ZipFile(pending,'w',compression=zipfile.ZIP_STORED) as z:
            z.writestr(local['payload'],content);z.writestr('STATE_MANIFEST.json',json.dumps(manifest,ensure_ascii=False,indent=2));z.writestr('PART_MANIFEST.json',json.dumps(local,ensure_ascii=False,indent=2));z.writestr('gabungkan_bobot_e62.py',e62_weights_script())
        if pending.stat().st_size>file_limit:raise ValueError('Weight ZIP exceeds30MB; no download triggered.')
        with zipfile.ZipFile(pending) as z:
            if z.testzip() is not None:raise ValueError('Weight ZIP CRC failed.')
        pending.replace(path);paths.append(path)
    index={'format':manifest['format'],'original_model_file_sha256':manifest['original_model_file_sha256'],'canonical_state_sha256':manifest['canonical_state_sha256'],'parts':[{'file':p.name,'bytes':p.stat().st_size,'sha256':digest(p)} for p in paths],'note':manifest['instructions']}
    dump(folder/'WEIGHTS_INDEX.json',index)
    return paths,index


def prepare_e62_deliverables(full_archive,file_limit=30_000_000):
    """Report ZIPs contain WHOLE files. Weight tensor ZIPs are separate and never gate report analysis."""
    import json,zipfile,math,hashlib
    from pathlib import Path
    full_archive=Path(full_archive);reports=full_archive.parent/'laporan'
    model=reports/'model_final_ema.pt'
    if not full_archive.is_file() or not model.is_file():raise FileNotFoundError('Complete run artifacts missing; do not retrain to repeat packaging.')
    folder=full_archive.parent/'download_packages';folder.mkdir(exist_ok=True)
    weights,index=package_e62_weights(model,folder/'weights')
    dump(reports/'WEIGHTS_INDEX.json',index)
    source_manifest=json.loads((reports/'manifest.json').read_text())
    candidates=[p for p in reports.iterdir() if p.is_file() and p.name not in ['model_final_ema.pt','manifest.json']]
    if any(p.stat().st_size>26_000_000 for p in candidates):raise ValueError('A report file exceeds the whole-file package budget; do not silently fragment report files.')
    n=max(1,math.ceil(sum(p.stat().st_size for p in candidates)/26_000_000));bins=[[] for _ in range(n)];sizes=[0]*n
    for p in sorted(candidates,key=lambda p:p.stat().st_size,reverse=True):
        valid=[i for i in range(len(bins)) if sizes[i]+p.stat().st_size<=26_000_000]
        if not valid:bins.append([]);sizes.append(0);valid=[len(bins)-1]
        i=min(valid,key=lambda i:sizes[i]);bins[i].append(p);sizes[i]+=p.stat().st_size
    paths=[]
    for i,group in enumerate(bins):
        name='E62_Report_Lengkap.zip' if len(bins)==1 else f'E62_Report_{i+1:03d}_of_{len(bins):03d}.zip'
        path=folder/name;pending=path.with_suffix('.pending.zip')
        manifest={**source_manifest,'files':[{'file':p.name,'bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted(group)],'package_role':'standalone reports; whole files; no model weights','report_part':i+1,'report_parts':len(bins),'weights_separate':index,'training_performed_by_packaging':False}
        with zipfile.ZipFile(pending,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(group):z.write(p,p.name)
            z.writestr('manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
            z.writestr('BACA_DULU.txt','ZIP ini langsung berisi file laporan utuh. Tidak perlu menggabungkan bobot untuk membaca Excel/prediksi/history. Bobot terpisah; index menjelaskan semua bagian. Semua data siswa tetap privat.\n')
        if pending.stat().st_size>file_limit:raise ValueError('Report ZIP exceeds30MB.')
        with zipfile.ZipFile(pending) as z:
            if z.testzip() is not None:raise ValueError('Report ZIP CRC failed.')
            for r in manifest['files']:
                if hashlib.sha256(z.read(r['file'])).hexdigest()!=r['sha256']:raise ValueError('Report file checksum mismatch.')
        pending.replace(path);paths.append(path)
    return {'reports':[str(p) for p in paths],'weights':[str(p) for p in weights],'full_archive_local':str(full_archive),'weights_index':str(folder/'weights'/'WEIGHTS_INDEX.json')}


def download_e62_deliverables(deliverables):
    """Automatically download ONE report; explicit per-file buttons avoid a20-download browser queue."""
    from pathlib import Path
    from IPython.display import display,FileLink
    reports=[Path(p) for p in deliverables['reports']];weights=[Path(p) for p in deliverables['weights']]
    for path in reports+weights:
        if not path.is_file() or path.stat().st_size>30_000_000:raise ValueError('Invalid download package.')
    print('LAPORAN: upload report ZIP(s) to chat; weight packages are not needed to read reports.')
    for p in reports:print(p.name,f'{p.stat().st_size/1e6:.2f} MB');display(FileLink(str(p)))
    print('Bobot disimpan terpisah:',len(weights),'ZIP tensor <=30MB. Full original ZIP remains at:',deliverables['full_archive_local'])
    if weights:print('Folder ZIP bobot:',weights[0].parent)
    try:
        from google.colab import files
    except ImportError:return
    files.download(str(reports[0]))
    try:
        import ipywidgets as widgets
        options=[(p.name,str(p)) for p in reports+weights];choose=widgets.Dropdown(options=options,layout=widgets.Layout(width='600px'));button=widgets.Button(description='Download satu file');status=widgets.Output()
        def one(_):
            with status:
                status.clear_output();print('Mengirim',Path(choose.value).name);files.download(choose.value)
        button.on_click(one);display(choose,button,status)
        print('Tunggu satu unduhan selesai sebelum klik berikutnya. Untuk audit bobot lengkap, kirim semua ZIP bobot bernomor; laporan dapat dikirim sendiri.')
    except ImportError:
        print('Gunakan panel Files Colab untuk download file lain satu per satu.')

def e62_weights_script():
    return 'def reconstruct_e62_weights(folder,destination=None):\n    """Rebuild tensor-identical state_dict, not byte-identical torch.save container."""\n    import hashlib,json,zipfile,io\n    from pathlib import Path\n    import torch\n    def checksum_tensor(t):return hashlib.sha256(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()\n    folder=Path(folder)\n    paths=sorted(folder.glob(\'E62_Weights_*.zip\'))\n    if not paths:raise FileNotFoundError(\'Put all E62_Weights_*.zip beside this script.\')\n    with zipfile.ZipFile(paths[0]) as z:manifest=json.loads(z.read(\'STATE_MANIFEST.json\'))\n    expected={r[\'file\'] for r in manifest[\'parts\']}\n    if {p.name for p in paths}!=expected:raise ValueError(\'Missing or mixed weight ZIPs; all numbered files are required.\')\n    target=Path(destination) if destination else folder/\'model_final_ema_reconstructed.pt\'\n    if target.exists():raise FileExistsError(\'Output exists; choose another name instead of overwriting it.\')\n    state={};coverage={r[\'name\']:[] for r in manifest[\'tensors\']}\n    for row in manifest[\'tensors\']:\n        dtype=getattr(torch,row[\'dtype\'].removeprefix(\'torch.\'),None)\n        if not isinstance(dtype,torch.dtype):raise ValueError(\'Invalid tensor dtype.\')\n        state[row[\'name\']]=torch.empty(row[\'shape\'],dtype=dtype)\n    for part in manifest[\'parts\']:\n        name=part[\'file\']\n        if Path(name).name!=name:raise ValueError(\'Unsafe ZIP name.\')\n        with zipfile.ZipFile(folder/name) as z:\n            if z.testzip() is not None or json.loads(z.read(\'STATE_MANIFEST.json\'))!=manifest:raise ValueError(\'Corrupt or mixed weight ZIP.\')\n            local=json.loads(z.read(\'PART_MANIFEST.json\'));content=z.read(local[\'payload\'])\n            if hashlib.sha256(content).hexdigest()!=local[\'payload_sha256\']:raise ValueError(\'Payload checksum mismatch.\')\n            chunks=torch.load(io.BytesIO(content),map_location=\'cpu\',weights_only=True)\n            if set(chunks)!={r[\'key\'] for r in local[\'chunks\']}:raise ValueError(\'Unexpected payload keys.\')\n            for r in local[\'chunks\']:\n                t=chunks[r[\'key\']];dest=state[r[\'name\']].reshape(-1);lo,hi=r[\'start\'],r[\'stop\']\n                if not isinstance(t,torch.Tensor) or t.dtype!=dest.dtype or t.numel()!=hi-lo or not 0<=lo<=hi<=dest.numel():raise ValueError(\'Tensor chunk shape/range mismatch.\')\n                dest[lo:hi].copy_(t.reshape(-1));coverage[r[\'name\']].append((lo,hi))\n    for row in manifest[\'tensors\']:\n        cursor=0\n        for lo,hi in sorted(coverage[row[\'name\']]):\n            if lo!=cursor:raise ValueError(\'Missing/overlapping tensor slices.\')\n            cursor=hi\n        if cursor!=row[\'numel\'] or checksum_tensor(state[row[\'name\']])!=row[\'sha256\']:raise ValueError(\'Reconstructed tensor checksum mismatch.\')\n    canonical=hashlib.sha256(json.dumps(manifest[\'tensors\'],sort_keys=True,ensure_ascii=False).encode()).hexdigest()\n    if canonical!=manifest[\'canonical_state_sha256\']:raise ValueError(\'State identity mismatch.\')\n    pending=target.with_suffix(\'.pending.pt\');torch.save(state,pending);pending.replace(target)\n    proof={\'original_model_file_sha256\':manifest[\'original_model_file_sha256\'],\'reconstructed_file_sha256\':hashlib.sha256(target.read_bytes()).hexdigest(),\'canonical_state_sha256\':canonical,\'all_tensors_identical\':True,\'note\':\'Tensor values, dtype and shape are identical. torch.save container bytes/SHA can differ.\'}\n    (folder/\'RECONSTRUCTION_PROOF.json\').write_text(json.dumps(proof,indent=2))\n    print(\'Complete; all tensor hashes verified:\',target)\n    return target\n\nif __name__==\'__main__\':\n    from pathlib import Path\n    reconstruct_e62_weights(Path(__file__).resolve().parent)\n'
