"""E57 native notebook helpers: one E48 S3 recipe, Org/Lang dual-view SIL.

The builder embeds these definitions in the notebook; no remote worker executes
training. Scalar SIL coefficients are local adaptation choices, not a claim of
an exact SICTS reproduction. The supervised/inference path remains E48.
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


def answer_only_windows(texts, tok, device, maximum, overlap, cfg):
    """Tokenize answers only; neither context text nor context length is read."""
    if not texts:
        raise ValueError('View agnostic memerlukan jawaban.')
    prefix = tok.encode('\nJawaban siswa:\n', add_special_tokens=False)
    reserved = max(tok.num_special_tokens_to_add(False), tok.num_special_tokens_to_add(True))
    capacity = maximum - cfg['context_max_tokens'] - len(prefix) - reserved
    if not 0 <= overlap < capacity:
        raise ValueError('Kapasitas view agnostic harus lebih besar dari overlap.')
    chunks, mapping, details = [], [], []
    for index, text in enumerate(texts):
        ids = tok.encode(text, add_special_tokens=False)
        if not ids:
            raise ValueError('Token jawaban kosong.')
        starts = [0]
        while starts[-1] + capacity < len(ids):
            starts.append(starts[-1] + capacity - overlap)
        covered = set()
        for start in starts:
            answer = ids[start:start + capacity]
            prepared = tok.build_inputs_with_special_tokens(prefix + answer)
            if len(prepared) > maximum:
                raise ValueError('Window agnostic melebihi batas model.')
            chunks.append({'input_ids': prepared, 'attention_mask': [1] * len(prepared)})
            mapping.append(index)
            covered.update(range(start, start + len(answer)))
        if len(covered) != len(ids):
            raise ValueError('Ada token jawaban agnostic yang tidak tercakup.')
        details.append({'content_tokens': len(ids), 'windows': len(starts),
                        'capacity': capacity, 'starts': starts, 'answer_tokens_uncovered': 0,
                        'question_used': False, 'reference_used': False, 'rubric_used': False})
    batch = tok.pad(chunks, padding=True, return_tensors='pt')
    return ({k: v.to(device) for k, v in batch.items()},
            torch.tensor(mapping, dtype=torch.long, device=device), details)


def agnostic_bge_features(bundle, indices, cfg, output):
    """One frozen answer-only cache, development only; TEST has no SIL view."""
    indices = list(map(int, indices))
    if not indices or len(indices) != len(set(indices)):
        raise ValueError('Indeks cache agnostic kosong/duplikat.')
    contract = {'view': 'answer_only_fixed_capacity_v1', 'indices': indices,
                'answers': [bundle.rows[i]['text'] for i in indices], 'model': cfg['bge'],
                'maximum': cfg['bge_max_length'], 'overlap': cfg['bge_overlap'],
                'reserved_context_budget': cfg['context_max_tokens'],
                'pooling': 'mean_window_CLS_then_L2'}
    key = identity(contract)
    cache = Path(cfg['output']) / 'cache' / f'e57_agnostic_bge_{key}.npz'
    proof = cache.with_suffix('.json')
    reused = cache.is_file() and proof.is_file()
    if reused:
        record = json.loads(proof.read_text())
        if record['contract_sha256'] != key or digest(cache) != record['sha256']:
            raise ValueError('Cache BGE agnostic berubah/rusak.')
        with np.load(cache, allow_pickle=False) as data:
            values, covered = data['features'], data['indices']
        if covered.tolist() != indices:
            raise ValueError('Urutan indeks cache agnostic berbeda.')
    else:
        device = device_name(cfg)
        model, tok = encoder(cfg, 'bge').to(device), tokenizer(cfg, 'bge')
        model.eval()
        if any(p.requires_grad for p in model.parameters()):
            raise ValueError('Encoder BGE agnostic harus frozen.')
        vectors = []
        with torch.no_grad():
            for position, index in enumerate(indices):
                windows, mapping, _ = answer_only_windows(
                    [bundle.rows[index]['text']], tok, device,
                    cfg['bge_max_length'], cfg['bge_overlap'], cfg)
                parts = []
                for start in range(0, len(mapping), cfg['bge_batch']):
                    part = {k: v[start:start + cfg['bge_batch']] for k, v in windows.items()}
                    parts.append(model(**part).last_hidden_state[:, 0].float())
                cls = mean_by_essay(torch.cat(parts), mapping, 1)
                vectors.append(torch.nn.functional.normalize(cls, dim=1).cpu().numpy())
                if (position + 1) % 50 == 0 or position + 1 == len(indices):
                    print(f'BGE jawaban saja: {position+1}/{len(indices)}', flush=True)
        values = np.concatenate(vectors).astype(np.float32)
        del model, tok
        release()
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, features=values, indices=np.asarray(indices))
        dump(proof, {'contract_sha256': key, 'sha256': digest(cache),
                     'n_answers': len(indices), 'frozen': True})
    if values.shape != (len(indices), 1024) or not np.isfinite(values).all():
        raise ValueError('Shape/angka cache agnostic tidak sah.')
    if not np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-4):
        raise ValueError('Cache agnostic bukan embedding L2 unit.')
    full = np.zeros((len(bundle.rows), 1024), dtype=np.float32)
    full[indices] = values
    dump(Path(output) / 'agnostic_encoding.json', {
        'contract_sha256': key, 'sha256': digest(cache), 'reused': reused,
        'n_answers': len(indices), 'view_reads_only_answers': True,
        'test_view_computed': False, 'frozen': True})
    return torch.from_numpy(full)


class SILFusionJoint(FusionJoint):
    """No added parameters. Align the same pre-residual 64-d trait maps."""

    def forward(self, windows, mapping, n_essays, bge, question_mask, answer_mask,
                return_sil=False, **unused):
        traits, features = MultiTraitModel.forward(
            self, windows, mapping, n_essays, bge, question_mask,
            answer_mask, return_features=True)
        fusion = torch.stack([features['concat_' + name] for name, *_ in TRAITS]).mean(0)
        prediction = torch.cat([traits, self.total_head(fusion)], dim=1)
        if not return_sil:
            return prediction
        representation = torch.stack([
            self.head.heads[name][0](features['concat_' + name])
            for name in ('organisasi', 'kebahasaan')], dim=1)
        return prediction, representation

    def agnostic_representation(self, windows, mapping, n_essays, bge):
        encoded = self.roberta(**windows, output_hidden_states=True, return_dict=True)
        projected = self.projection(bge)
        states = []
        for name in ('organisasi', 'kebahasaan'):
            hidden = self.scalar_mix[name](encoded.hidden_states, windows['attention_mask'])
            cls = mean_by_essay(hidden[:, 0], mapping, n_essays)
            fusion = torch.cat([self.roberta_norm(cls), projected], dim=1)
            # No prompt query, rubric query, intertrait block or subtotal in this view.
            states.append(self.head.heads[name][0](fusion))
        return torch.stack(states, dim=1)


def make_joint_model(cfg, rubric_vectors=None):
    if cfg['scenario'] != 'S3' or cfg['candidate'] != 'E57_S3_SIL_Org_Lang':
        raise ValueError('Notebook ini hanya mempunyai satu resep S3 E57.')
    return SILFusionJoint(encoder(cfg, 'roberta'), cfg, rubric_vectors)


class JointEngine:
    def __init__(self, model, bundle, bge, cfg, tok=None):
        self.model, self.bundle, self.cfg = model, bundle, cfg
        self.bge = bge['aware']
        self.agnostic_bge = bge.get('agnostic')
        self.agnostic_indices = frozenset(map(int, bge.get('agnostic_indices', [])))
        self.device = next(model.parameters()).device
        self.tok = tok or tokenizer(cfg, 'roberta')

    def forward(self, indices, return_sil=False):
        ids = list(map(int, indices))
        rows = [self.bundle.rows[i] for i in ids]
        windows, mapping, detail = pair_batch_windows(
            [r['text'] for r in rows], [(r['question'], r['reference']) for r in rows],
            self.tok, str(self.device), self.cfg['roberta_max_length'],
            self.cfg['roberta_overlap'], self.cfg)
        qm, am = prompt_answer_masks(detail, windows['input_ids'].shape[1],
                                     self.tok.padding_side, str(self.device))
        return self.model(windows, mapping, len(ids), self.bge[ids].to(self.device),
                          qm, am, return_sil=return_sil)

    def forward_agnostic(self, indices):
        ids = list(map(int, indices))
        if self.agnostic_bge is None or not set(ids).issubset(self.agnostic_indices):
            raise ValueError('SIL hanya boleh membaca indeks development yang dicache.')
        windows, mapping, _ = answer_only_windows(
            [self.bundle.rows[i]['text'] for i in ids], self.tok, str(self.device),
            self.cfg['roberta_max_length'], self.cfg['roberta_overlap'], self.cfg)
        return self.model.agnostic_representation(
            windows, mapping, len(ids), self.agnostic_bge[ids].to(self.device))

    def predict(self, indices):
        self.model.eval()
        indices = list(map(int, indices))
        with torch.no_grad():
            values = [self.forward(indices[i:i + self.cfg['micro_batch']]).float().cpu().numpy()
                      for i in range(0, len(indices), self.cfg['micro_batch'])]
        if not values:
            raise ValueError('Tidak ada jawaban untuk diprediksi.')
        scaled = np.concatenate(values)
        if scaled.shape != (len(indices), 5) or not np.isfinite(scaled).all():
            raise ValueError('Prediksi wajib finite [N,5].')
        return scaled * JOINT_SPAN + JOINT_MIN


def sil_objective(aware, agnostic, std_weight=1.0, epsilon=1e-6):
    """Local scalar realization of Eq11-12: MSE + coefficient * std-MSE.

    Input [effective_batch, 2 traits, 64 features]. Variance uses the batch axis;
    correction=0 and sqrt(var+eps) keep constant dimensions differentiable/finite.
    A singleton tail has alignment but no informative standard-deviation term.
    """
    if aware.shape != agnostic.shape or aware.ndim != 3 or aware.shape[1] != 2:
        raise ValueError('SIL memerlukan dua view [batch,2,fitur] yang sejajar.')
    if not len(aware) or epsilon <= 0 or std_weight < 0:
        raise ValueError('Batch/koefisien SIL tidak sah.')
    a, b = aware.float(), agnostic.float()
    alignment = (a - b).square().mean(dim=(0, 2))
    std_a = (a.var(dim=0, unbiased=False) + epsilon).sqrt()
    std_b = (b.var(dim=0, unbiased=False) + epsilon).sqrt()
    std_error = (std_a - std_b).square().mean(dim=1)
    if len(a) == 1:
        std_error = std_error * 0
    per_trait = alignment + std_weight * std_error
    stats = {'sil_alignment_org': float(alignment[0].detach()),
             'sil_alignment_lang': float(alignment[1].detach()),
             'sil_std_org': float(std_error[0].detach()),
             'sil_std_lang': float(std_error[1].detach()),
             'sil_aware_std_mean': float(std_a.detach().mean()),
             'sil_agnostic_std_mean': float(std_b.detach().mean()),
             'sil_std_valid_batch': int(len(a) > 1)}
    return per_trait.mean(), stats


def paired_forward(engine, index_tensor):
    ids = index_tensor.detach().cpu().tolist()
    prediction, aware = engine.forward(ids, return_sil=True)
    devices = []
    if engine.device.type == 'cuda':
        devices = [engine.device.index if engine.device.index is not None else torch.cuda.current_device()]
    # Preserve the supervised branch's global RNG stream despite the extra view.
    with torch.random.fork_rng(devices=devices):
        agnostic = engine.forward_agnostic(ids)
    return prediction, aware, agnostic


def e57_training_batch(engine, ids, bundle, cfg, org_weights, dtype, cuda):
    predictions, aware_states, agnostic_states = [], [], []
    for start in range(0, len(ids), cfg['micro_batch']):
        indices = torch.tensor(ids[start:start + cfg['micro_batch']],
                               dtype=torch.long, device=engine.device)
        with torch.autocast(device_type=engine.device.type, dtype=dtype, enabled=cuda):
            # Exact differentiable effective batch without retaining all encoder activations.
            prediction, aware, agnostic = activation_checkpoint(
                lambda batch: paired_forward(engine, batch), indices,
                use_reentrant=False, preserve_rng_state=True)
        predictions.append(prediction.float())
        aware_states.append(aware.float())
        agnostic_states.append(agnostic.float())
    prediction = torch.cat(predictions)
    raw = torch.as_tensor(raw_joint_targets(bundle, ids), device=engine.device)
    target = (raw - torch.as_tensor(JOINT_MIN, device=engine.device)) / torch.as_tensor(
        JOINT_SPAN, device=engine.device)
    base, trait, subtotal = joint_loss(prediction, target, raw, cfg, org_weights)
    sil, stats = sil_objective(torch.cat(aware_states), torch.cat(agnostic_states),
                               cfg['sil_std_weight'], cfg['sil_epsilon'])
    combined = base + cfg['sil_weight'] * sil
    if not torch.isfinite(combined):
        raise RuntimeError('Loss E57 nonfinite; training dihentikan.')
    info = {'base_loss': float(base.detach()), 'trait_loss': float(trait.detach()),
            'subtotal_loss': float(subtotal.detach()), 'sil_loss': float(sil.detach()), **stats}
    online = prediction.detach().cpu().numpy() * JOINT_SPAN + JOINT_MIN
    return combined, online, info


def report_metric(actual, predicted, low, high):
    values = one_metric(actual, predicted, low, high)
    span = high - low
    raw_rmse, raw_mae = values['RMSE'], values['MAE']
    values.update(RMSE_raw=raw_rmse, MAE_raw=raw_mae,
                  RMSE=raw_rmse / span, MAE=raw_mae / span,
                  NRMSE=raw_rmse / span, NMAE=raw_mae / span,
                  NRMSE_percent=100 * raw_rmse / span, NMAE_percent=100 * raw_mae / span,
                  rubric_min=low, rubric_max=high, rubric_span=span)
    return values


def metric_table(actual, predicted):
    rows = [{'output': name, **report_metric(actual[:, j], predicted[:, j], int(low), int(low+span))}
            for j, (name, low, span) in enumerate(zip(OUTPUT_NAMES, JOINT_MIN, JOINT_SPAN))]
    rows.append({'output': 'subtotal_jumlah_trait',
                 **report_metric(actual[:, 4], predicted[:, :4].sum(1), 4, 10)})
    return pd.DataFrame(rows)


def e57_quality(actual, predicted):
    table = metric_table(actual, predicted)
    four = table.iloc[:4]
    q = four.QWK.tolist()
    categories = np.column_stack([category_values(predicted[:, j], int(JOINT_MIN[j]),
                                    int(JOINT_MIN[j]+JOINT_SPAN[j])) for j in range(4)])
    good = categories == actual[:, :4]
    return {'macro_QWK_4traits': float(np.mean(q)) if all(pd.notna(v) for v in q) else None,
            'pooled_NRMSE_4traits': float(np.sqrt(np.mean(((actual[:, :4]-predicted[:, :4])/JOINT_SPAN[:4])**2))),
            'pooled_NRMSE_5outputs': selection_score(actual, predicted),
            'macro_NMAE_4traits': float(four.MAE.mean()),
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
    if not set(training).issubset(set(bge['agnostic_indices'])):
        raise ValueError('Training SIL tidak boleh memakai TEST.')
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
        sums, std_batches, updates_epoch, amp_skips = defaultdict(float), 0, 0, 0
        online_parts, online_ids = [], []
        for batch in loader:
            ids = batch.tolist()
            optimizer.zero_grad(set_to_none=True)
            loss, online, stats = e57_training_batch(engine, ids, bundle, cfg, org_weights, dtype, cuda)
            scaler.scale(loss).backward()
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
                if key != 'sil_std_valid_batch':
                    sums[key] += value * len(ids)
            sums['loss'] += float(loss.detach()) * len(ids)
            std_batches += stats['sil_std_valid_batch']
            online_parts.append(online)
            online_ids.extend(ids)
            del loss
        if not active_updates:
            raise RuntimeError('Belum ada update bobot dengan LR aktif.')
        online_prediction = np.concatenate(online_parts)
        online_indices = np.asarray(online_ids, dtype=int)
        if sorted(online_ids) != sorted(training):
            raise ValueError('TRAIN online tidak mencakup setiap jawaban tepat sekali.')
        actual_train = raw_joint_targets(bundle, online_indices)
        train_quality = e57_quality(actual_train, online_prediction)
        row = {'epoch': epoch, **{k: v/len(training) for k, v in sums.items()},
               'sil_weight': cfg['sil_weight'], 'sil_std_weight': cfg['sil_std_weight'],
               'sil_std_effective_batches': std_batches, 'optimizer_updates_epoch': updates_epoch,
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
            val_quality = e57_quality(actual_val, prediction)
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
              f"base={row['base_loss']:.6f} SIL={row['sil_loss']:.6f} | {status}", flush=True)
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
            'sil_scope': 'Org/Lang pre-residual hidden64; effective-batch differentiable alignment+std',
            'extra_parameters': 0}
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


def run_e57_cv(bundle, split, bge, cfg, rubric_vectors, output):
    folds = []
    for f, partition in enumerate(split['folds'], 1):
        print(f'\nSATU RESEP S3 E57 | fold {f}/{len(split["folds"])}', flush=True)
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
            'quality': e57_quality(raw_joint_targets(bundle, ids), prediction),
            'refit_epochs': int(math.ceil(np.median([f['info']['best_epoch'] for f in folds])))}


def lock_e57(result, split, output):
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


def verify_e57_seal(result, split, output, seal):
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


def final_e57_test(bundle, split, bge, result, rubric_vectors, output, seal):
    verify_e57_seal(result, split, output, seal)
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
    prediction = engine.predict(split['test'])  # One three-input view, no SIL on TEST.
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
        frame[name+'_guru_normalisasi'] = (frame[name+'_guru']-low)/span
        frame[name+'_prediksi_normalisasi'] = (frame[name+'_prediksi']-low)/span
        frame[name+'_error_normalisasi'] = frame[name+'_error_abs']/span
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


def e57_report(bundle, split, result, seal, output, test_prediction):
    verify_e57_seal(result, split, output, seal)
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
        quality = e57_quality(actual, values)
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
        quality = e57_quality(raw_joint_targets(bundle, fold['indices']), fold['prediction'])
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
        'jawaban_empat_trait_benar': r['joint_correct_answers'],
        'persen_jawaban_empat_trait_benar': 100*r['joint_accuracy_answers'],
        'jawaban_minimal_satu_trait_salah': r['answers_at_least_one_trait_wrong']} for r in summaries])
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
    split_rows = []
    for i, row in enumerate(bundle.rows):
        validation_fold = next((f for f, p in enumerate(split['folds'], 1) if i in p['validation']), None)
        split_rows.append({'id_jawaban': row['row_id'], 'id_siswa': row['student'],
                           'connected_group': int(bundle.groups[i]),
                           'bagian': 'TEST' if i in split['test'] else 'DEVELOPMENT',
                           'validation_fold': validation_fold})
    tables05['Split dan Fold'] = pd.DataFrame(split_rows)
    metadata = {'experiment': 'E57_E48_S3_SIL_Org_Lang', 'code_sha256': NOTEBOOK_CODE_SHA256,
                'dataset_sha256': bundle.source_sha256, 'split_sha256': split['split_sha256'],
                'rubric_descriptors_sha256': result['cfg']['rubric_descriptors_sha256'],
                'recipes_count': 1, 'cv_fits': 5, 'refit_fits': 1, 'test_evaluations': 1,
                'selection': result['cfg']['selection_criterion'], 'selection_sha256': seal['sha256'],
                'error_metrics': 'RMSE/MAE/NRMSE/NMAE use fixed rubric range; raw columns separate',
                'primary_unit': 'one answer x four traits; subtotal/Total100 auxiliary',
                'train_metric_scope': 'online predictions before each update; not a fixed checkpoint evaluation',
                'test_used_for_training_or_selection': False, 'test_is_reused_exploratory_holdout': True,
                'SIL_is_local_adaptation_not_exact_SICTS': True, 'QWK_target_is_not_guaranteed': True}
    return tables04, tables05, metadata


def package_e57_results(tables04, tables05, metadata, result, output):
    reports = Path(output)/'laporan'
    reports.mkdir(parents=True, exist_ok=True)
    inventory = []
    for name, tables in [('04_Prediksi_dan_Evaluasi.xlsx', tables04),
                          ('05_Riwayat_Pelatihan.xlsx', tables05)]:
        path = reports/name
        sizes = write_excel(path, tables, metadata)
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
    axes[0].set(title='Loss training: E48 + SIL', xlabel='Epoch', ylabel='Loss')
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
    manifest = {'metadata': metadata, 'workbooks': inventory,
                'files': [{'file': p.name, 'bytes': p.stat().st_size, 'sha256': digest(p)}
                          for p in sorted(reports.iterdir()) if p.name != 'manifest.json']}
    dump(reports/'manifest.json', manifest)
    target = Path(output)/'Hasil_AES_Reset_E57_SIL_Org_Lang.zip'
    pending = target.with_suffix('.pending.zip')
    with zipfile.ZipFile(pending, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(reports.iterdir()):
            archive.write(path, target.stem+'/'+path.name)
    with zipfile.ZipFile(pending) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('CRC ZIP gagal.')
        prefix = target.stem+'/'
        for row in manifest['files']:
            content = archive.read(prefix+row['file'])
            if hashlib.sha256(content).hexdigest() != row['sha256']:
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


def download_e57_result(path):
    path = Path(path).resolve()
    if not path.is_file() or not zipfile.is_zipfile(path):
        raise ValueError('ZIP hasil belum tersedia.')
    print('ZIP semua laporan:', path, '|', f'{path.stat().st_size/1e6:.2f} MB')
    from IPython.display import FileLink
    display(FileLink(str(path)))
    try:
        from google.colab import files
    except ImportError:
        print('Di luar Colab: unduh melalui tautan/path di atas.')
    else:
        try:
            files.download(str(path))
        except Exception as error:
            print('Pemanggilan download browser gagal:', repr(error))
            print('ZIP tetap tersimpan; jalankan ulang cell unduh atau klik tautan di atas.')
