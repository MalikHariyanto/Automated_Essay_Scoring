"""E50 native runtime: fold-local weighted MSE and four-trait QWK selection.

Architecture, EMA, optimizer and tokenization are inherited from E48/E47.
This is a local controlled experiment, not a replicated paper prescription.
"""

E50_NAMES = ['E50_00_control', 'E50_01_ratio_150', 'E50_02_ratio_200']
E50_CRITERION = 'maximum macro QWK over four traits; tie minimum pooled normalized RMSE four traits'


def e50_recipes(base):
    ratios = [(1.2, 1., 1.), (1.5, 1.5, 1.5), (2., 2., 2.)]
    return [{**base, 'scenario': 'S3', 'candidate': name, 'class_loss_ratios': list(ratio),
             'selection_criterion': E50_CRITERION,
             'source_note': 'E48 architecture; E50 local class-weight pilot and four-trait selection'}
            for name, ratio in zip(E50_NAMES, ratios)]


def e50_class_weights(labels, ratios):
    """Population mean weight=1 per trait. Never normalize a microbatch of size1."""
    labels = np.asarray(labels)
    if labels.ndim != 2 or labels.shape[1] != 4 or not len(labels) or len(ratios) != 3:
        raise ValueError('Bobot kelas memerlukan label training [N,4] dan tiga rasio.')
    rows, values = [], []
    for j, (trait, ratio) in enumerate(zip(OUTPUT_NAMES[1:4], ratios), 1):
        if not math.isfinite(ratio) or ratio < 1 or set(np.unique(labels[:, j])) != {1., 2.}:
            raise ValueError('Kedua kelas training harus ada; rasio wajib >=1 dan finite.')
        n1, n2 = int(np.sum(labels[:, j] == 1)), int(np.sum(labels[:, j] == 2))
        average = (ratio * n1 + n2) / len(labels)
        weights = [ratio / average, 1. / average]
        values.append(weights)
        for label, count, weight in zip([1, 2], [n1, n2], weights):
            rows.append({'trait': trait, 'label': label, 'n_training': count,
                         'ratio_1_to_2': float(ratio), 'weight': float(weight)})
    return np.asarray(values, dtype=np.float32), rows


def joint_loss(prediction, targets, raw, cfg, class_weights):
    if prediction.shape != targets.shape or prediction.ndim != 2 or prediction.shape[1] != 5:
        raise ValueError('Prediksi/target harus [batch,5].')
    squared = (prediction.float() - targets).square()
    weights = torch.ones_like(squared[:, :4])
    for j in range(1, 4):
        weights[:, j] = torch.where(raw[:, j] == 1, class_weights[j-1, 0], class_weights[j-1, 1])
    trait_loss = (squared[:, :4] * weights).mean()
    subtotal_loss = squared[:, 4].mean()
    ratio = cfg['total_loss_weight']
    return (trait_loss + ratio * subtotal_loss) / (1 + ratio), trait_loss, subtotal_loss


def e50_quality(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if actual.shape != predicted.shape or actual.ndim != 2 or actual.shape[1] != 5:
        raise ValueError('Evaluasi perlu pasangan [N,5], dengan empat trait sebagai keluaran utama.')
    if not len(actual) or not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError('Evaluasi kosong/nonfinite.')
    categories = np.column_stack([category_values(predicted[:, j], int(JOINT_MIN[j]),
                                int(JOINT_MIN[j]+JOINT_SPAN[j])) for j in range(4)])
    four = [one_metric(actual[:, j], predicted[:, j], int(JOINT_MIN[j]),
                       int(JOINT_MIN[j]+JOINT_SPAN[j])) for j in range(4)]
    qwks = [r['QWK'] for r in four]
    return {'macro_QWK_4traits': float(np.mean(qwks)) if all(q is not None for q in qwks) else None,
            'normalized_RMSE_4traits': float(np.sqrt(np.mean(((actual[:, :4]-predicted[:, :4])/JOINT_SPAN[:4])**2))),
            'n_answers': len(actual), 'n_trait_scores': 4*len(actual),
            'correct_trait_scores': int(np.sum(categories == actual[:, :4])),
            'accuracy_mean_traits': float(np.mean(categories == actual[:, :4])),
            'joint_correct_answers': int(np.all(categories == actual[:, :4], axis=1).sum()),
            'macro_balanced_accuracy': float(np.mean([r['balanced_accuracy_present_classes'] for r in four]))}


def e50_selection_key(quality):
    q = quality['macro_QWK_4traits']
    # Do not silently drop undefined traits from the mean. Validation-only fallback is explicit.
    return (q is None, -q if q is not None else 0., quality['normalized_RMSE_4traits'])


def train_joint(bundle, training, validation, bge, cfg, rubric_vectors, epochs, seed):
    started = time.monotonic()
    seed_everything(seed)
    device = device_name(cfg)
    model = make_joint_model(cfg, rubric_vectors).to(device)
    engine = JointEngine(model, bundle, bge, cfg)
    ema = WeightEMA(model, cfg['ema_maximum_decay'], cfg['ema_offset'])
    evaluation = JointEngine(ema.model, bundle, bge, cfg, engine.tok)
    groups = joint_optimizer_groups(model, cfg)
    counts = {g['name']: sum(p.numel() for p in g['params']) for g in groups}
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg['weight_decay'])
    loader = DataLoader(list(map(int, training)), batch_size=cfg['effective_batch'], shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    steps = len(loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, min(int(steps * cfg['warmup_ratio']), steps - 1), steps)
    cuda = device == 'cuda'
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=cuda and dtype == torch.float16)
    class_array, weight_rows = e50_class_weights(bundle.y[training], cfg['class_loss_ratios'])
    class_weights = torch.tensor(class_array, device=device)
    best_key, best_epoch, best_state, best_prediction = None, 0, None, None
    history, stale, active_updates = [], 0, 0
    for epoch in range(1, epochs + 1):
        model.train(); sums = np.zeros(3, dtype=float)
        for batch in loader:
            ids = batch.tolist(); optimizer.zero_grad(set_to_none=True)
            for start in range(0, len(ids), cfg['micro_batch']):
                micro = ids[start:start + cfg['micro_batch']]
                raw = torch.tensor(raw_joint_targets(bundle, micro), device=device)
                target = (raw - torch.as_tensor(JOINT_MIN, device=device)) / torch.as_tensor(JOINT_SPAN, device=device)
                with torch.autocast(device_type=device, dtype=dtype, enabled=cuda):
                    pred = engine.forward(micro)
                    loss, tl, sl = joint_loss(pred, target, raw, cfg, class_weights)
                if not torch.isfinite(loss):
                    raise RuntimeError('Loss nonfinite; training dihentikan.')
                scaler.scale(loss * len(micro) / len(ids)).backward()
                sums += np.array([loss.item(), tl.item(), sl.item()]) * len(micro)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'])
            active = any(g['lr'] > 0 for g in optimizer.param_groups)
            previous = scaler.get_scale(); scaler.step(optimizer); scaler.update()
            skipped = scaler.is_enabled() and scaler.get_scale() < previous
            if not skipped:
                if active:
                    ema.update(model); active_updates += 1
                scheduler.step()
        row = {'epoch': epoch, 'loss': sums[0] / len(training), 'trait_loss': sums[1] / len(training),
               'subtotal_loss': sums[2] / len(training), 'ema_updates': ema.updates,
               'learning_rates_end': {g['name']: g['lr'] for g in optimizer.param_groups}}
        if not active_updates:
            raise RuntimeError('Belum ada pembaruan bobot dengan LR aktif.')
        if validation is not None:
            prediction = evaluation.predict(validation)
            quality = e50_quality(raw_joint_targets(bundle, validation), prediction)
            row.update({'validation_'+k: v for k, v in quality.items()})
            row['validation_QWK_undefined_fallback'] = quality['macro_QWK_4traits'] is None
            key = e50_selection_key(quality)
            if best_key is None or key < best_key:
                best_key, best_epoch, stale = key, epoch, 0
                best_prediction = prediction.copy()
                best_state = {k: v.detach().cpu().clone() for k, v in ema.model.state_dict().items()}
            else:
                stale += 1
            status = f"QWK4 {quality['macro_QWK_4traits']} · NRMSE4 {quality['normalized_RMSE_4traits']:.6f}"
        else:
            best_epoch = epoch; status = 'refit; test tidak dibuka'
        history.append(row)
        print(f"{cfg['candidate']} · epoch {epoch}/{epochs} · loss {row['loss']:.5f} · {status}", flush=True)
        if validation is not None and stale >= cfg['early_stopping_patience']:
            print(f'Early stopping: {stale} epoch tanpa perbaikan kriteria empat trait.', flush=True)
            break
    if best_state is not None:
        ema.model.load_state_dict(best_state)
    final = {k: v.detach().cpu().clone() for k, v in ema.model.state_dict().items()}
    info = {'best_epoch': best_epoch, 'epochs_completed': len(history), 'history': history,
            'seconds': time.monotonic()-started, 'optimizer_counts': counts,
            'optimizer_rates_initial': {g['name']: g['initial_lr'] for g in groups},
            'ema_updates': ema.updates, 'inference_weights': 'ema', 'training_indices': list(map(int, training)),
            'class_weights_training_only': weight_rows, 'selection_criterion': E50_CRITERION,
            'BGE_encoder_trained': False, 'amp_dtype': str(dtype) if cuda else 'float32',
            'accelerator': torch.cuda.get_device_name() if cuda else 'CPU'}
    del evaluation, engine, ema, optimizer, scheduler, model
    release()
    return final, best_prediction, info


def fit_contract(cfg, training, validation, epochs, seed):
    return {'code': E50_CODE_SHA256, 'cfg': cfg, 'train': list(map(int, training)),
            'validation': None if validation is None else list(map(int, validation)),
            'epochs': epochs, 'seed': seed}


def e50_run_cv(bundle, split, bge, cfg, rubric_vectors, output):
    folds = []
    for f, partition in enumerate(split['folds'], 1):
        print(f"{cfg['candidate']} · fold {f}/{len(split['folds'])}", flush=True)
        ids = partition['validation']
        prediction, info = cached_fit(Path(output)/cfg['candidate']/f'fold_{f}', bundle,
            partition['train'], ids, bge, cfg, rubric_vectors, cfg['epochs'], cfg['seed']+f)
        if prediction.shape != (len(ids), 5) or not np.isfinite(prediction).all():
            raise ValueError('Cache OOF tidak sesuai.')
        folds.append({'fold': f, 'indices': ids, 'prediction': prediction, 'info': info})
    ids = np.concatenate([f['indices'] for f in folds]); prediction = np.concatenate([f['prediction'] for f in folds])
    if sorted(ids.tolist()) != sorted(split['development']):
        raise ValueError('OOF harus mencakup setiap jawaban development tepat sekali.')
    quality = e50_quality(raw_joint_targets(bundle, ids), prediction)
    if quality['macro_QWK_4traits'] is None:
        raise ValueError('QWK OOF wajib terdefinisi untuk seluruh empat trait sebelum seleksi.')
    return {'cfg': cfg, 'folds': folds, 'indices': ids, 'prediction': prediction, 'quality': quality,
            'refit_epochs': int(math.ceil(np.median([f['info']['best_epoch'] for f in folds])))}


def e50_seal(results, bundle, split, output):
    if sorted(r['cfg']['candidate'] for r in results) != E50_NAMES:
        raise ValueError('Selesaikan ketiga kandidat sebelum membuka test.')
    rows, candidates = [], []
    for r in results:
        if len(r['folds']) != 5 or sorted(r['indices'].tolist()) != sorted(split['development']):
            raise ValueError('Lima fold/OOF belum lengkap.')
        quality = e50_quality(raw_joint_targets(bundle, r['indices']), r['prediction'])
        if quality != r['quality'] or quality['macro_QWK_4traits'] is None:
            raise ValueError('Ringkasan OOF berubah atau QWK tidak terdefinisi.')
        rows.append({'candidate': r['cfg']['candidate'], **quality, 'refit_epochs': r['refit_epochs']})
        candidates.append({'cfg': r['cfg'], 'quality': quality, 'epochs': r['refit_epochs'],
            'OOF_sha256': hashlib.sha256(r['prediction'].tobytes()).hexdigest(),
            'OOF_indices_sha256': identity(list(map(int, r['indices'])))})
    winner = min(results, key=lambda r: (*e50_selection_key(r['quality']), r['cfg']['candidate']))
    seal = {'code': E50_CODE_SHA256, 'split': split['split_sha256'], 'criterion': E50_CRITERION,
            'candidates': sorted(candidates, key=lambda c:c['cfg']['candidate']),
            'selected': {'S3': {'candidate': winner['cfg']['candidate'], 'epochs': winner['refit_epochs']}}}
    seal['sha256'] = identity(seal)
    path = Path(output)/'selection_locked.json'
    if path.exists() and json.loads(path.read_text()) != seal:
        raise ValueError('Seleksi telah berubah. Jangan retune setelah melihat test.')
    dump(path, seal)
    return winner, seal, pd.DataFrame(rows).sort_values(['macro_QWK_4traits','normalized_RMSE_4traits'], ascending=[False,True])


def e50_verify_seal(seal, output, split=None, winner=None):
    saved = json.loads((Path(output)/'selection_locked.json').read_text())
    if saved != seal or identity({k:v for k,v in saved.items() if k!='sha256'}) != saved['sha256'] or saved['code'] != E50_CODE_SHA256:
        raise ValueError('Seleksi terkunci berubah/rusak.')
    if split is not None and saved['split'] != split['split_sha256']:
        raise ValueError('Split berbeda dari seleksi.')
    if winner is not None:
        selected = saved['selected']['S3']
        matching = [r for r in saved['candidates'] if r['cfg']['candidate']==selected['candidate']]
        if len(matching)!=1 or matching[0]['cfg']!=winner['cfg'] or selected['epochs']!=winner['refit_epochs']:
            raise ValueError('Model/epoch bukan pilihan development yang terkunci.')


def e50_report(bundle, split, results, winner, seal, output, test_prediction=None):
    e50_verify_seal(seal, output, split, winner)
    primary, auxiliary, summaries, predictions, recalls, confusions, histories, weights = [], [], [], [], [], [], [], []
    def add(result, stage, ids, prediction):
        name = result['cfg']['candidate']; actual = raw_joint_targets(bundle, ids)
        table = metric_table(actual, prediction); table.insert(0,'candidate',name);table.insert(1,'stage',stage)
        primary.append(table[table.output.isin(OUTPUT_NAMES[:4])])
        auxiliary.append(table[~table.output.isin(OUTPUT_NAMES[:4])])
        summaries.append({'candidate':name, 'stage':stage, **e50_quality(actual,prediction)})
        predictions.append(prediction_table(bundle,ids,prediction,name,stage))
        for j, trait in enumerate(OUTPUT_NAMES[:4]):
            cats = category_values(prediction[:,j], int(JOINT_MIN[j]), int(JOINT_MIN[j]+JOINT_SPAN[j]))
            y = actual[:,j]
            for label in range(int(JOINT_MIN[j]), int(JOINT_MIN[j]+JOINT_SPAN[j])+1):
                mask = y==label
                recalls.append({'candidate':name,'stage':stage,'trait':trait,'label':label,
                                'support':int(mask.sum()),'recall':float(np.mean(cats[mask]==label)) if mask.any() else None})
            if j:
                confusions.append({'candidate':name,'stage':stage,'trait':trait,
                    **{f'guru_{a}_pred_{b}':int(np.sum((y==a)&(cats==b))) for a in [1,2] for b in [1,2]}})
    for result in results:
        add(result,'OOF',result['indices'],result['prediction'])
        for fold in result['folds']:
            histories.extend({'candidate':result['cfg']['candidate'],'fold':fold['fold'],**r} for r in fold['info']['history'])
            weights.extend({'candidate':result['cfg']['candidate'],'fold':fold['fold'],'stage':'CV_TRAIN',**r}
                           for r in fold['info']['class_weights_training_only'])
    if test_prediction is not None:
        add(winner,'TEST',split['test'],test_prediction)
    frame = pd.concat(predictions,ignore_index=True)
    totals = student_total_table(frame); total_metrics=[]
    for (candidate,stage),group in totals.groupby(['scenario','stage']):
        complete=group[group.lengkap_10_soal].dropna(subset=['total100_guru'])
        for column in ['total100_head','total100_jumlah_trait']:
            if len(complete):
                total_metrics.append({'candidate':candidate,'stage':stage,'output':column,
                    **one_metric(complete.total100_guru.to_numpy(),complete[column].to_numpy(),40,100)})
    refit=[]; path=Path(output)/winner['cfg']['candidate']/'refit/complete.json'
    if path.exists():
        info=json.loads(path.read_text())['info'];refit=info['history']
        weights.extend({'candidate':winner['cfg']['candidate'],'fold':None,'stage':'REFIT_DEVELOPMENT',**r}
                       for r in info['class_weights_training_only'])
    metadata={**bundle.summary,'experiment':'E50_S3_WeightedMSE_FourTraitQWK','code':E50_CODE_SHA256,
        'notebook_code_sha256':NOTEBOOK_CODE_SHA256,'parent_E48_training_code':E48_PARENT_CODE,
        'parent_E48_checkpoint_sha256':E48_CHECKPOINT_SHA256,'split_sha256':split['split_sha256'],
        'rubric_descriptors_sha256':winner['cfg']['rubric_descriptors_sha256'],
        'selection_sha256':seal['sha256'],'selection_criterion':E50_CRITERION,
        'primary_evaluation_unit':'one student answer, four traits separately',
        'subtotal_total100_are_auxiliary':True,'primary_metric_is_not_total100':True,
        'development_rows':len(split['development']),'test_rows':len(split['test']),
        'test_evaluated':test_prediction is not None,'test_used_for_selection':False,
        'test_previously_inspected_in_research':True,'test_claim_scope':'exploratory reused E47/E48 holdout',
        'OOF_used_for_model_selection':True,'independent_multiseed_confirmation':False}
    tables04={'Metrik Utama per Trait':pd.concat(primary,ignore_index=True),
        'Ringkasan Utama':pd.DataFrame(summaries),'Recall per Skor':pd.DataFrame(recalls),
        'Confusion Biner':pd.DataFrame(confusions),'Prediksi':frame,
        'Metrik Subtotal Tambahan':pd.concat(auxiliary,ignore_index=True),
        'Metrik Total100 Tambahan':pd.DataFrame(total_metrics),'Total Siswa Tambahan':totals,
        'Pembersihan Nol':pd.DataFrame(bundle.summary['excluded_zero_answers'])}
    selection=[{'candidate':winner['cfg']['candidate'],**winner['quality'],'refit_epochs':winner['refit_epochs']}]
    tables05={'Kandidat OOF':pd.DataFrame([{'candidate':r['cfg']['candidate'],**r['quality'],'refit_epochs':r['refit_epochs']} for r in results]),
        'Riwayat CV':pd.DataFrame(histories),'Riwayat Refit':pd.DataFrame(refit),'Bobot per Fold':pd.DataFrame(weights),
        'Konfigurasi':pd.DataFrame([r['cfg'] for r in results]),'Seleksi':pd.DataFrame(selection),
        'Split':pd.DataFrame([{'id_jawaban':row['row_id'],'id_siswa':row['student'],'group':int(bundle.groups[i]),
                'bagian':'test' if i in set(split['test']) else 'development'} for i,row in enumerate(bundle.rows)])}
    suffix='' if test_prediction is not None else '_CV_SELESAI'
    target=Path(output)/f'Hasil_AES_Reset_E50_04_05{suffix}.zip'
    export_excel_zip(target,{'04_Prediksi_dan_Evaluasi':tables04,'05_Riwayat_Pelatihan':tables05},metadata)
    return target,tables04,tables05
