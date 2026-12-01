"""E47 native notebook runtime: supervised four-trait plus subtotal scoring.

This module is inlined by its builder, after locked E41 definitions.
No teacher label is ever an encoder/model input.
"""
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import cohen_kappa_score


OUTPUT_NAMES = ['isi', 'organisasi', 'kebahasaan', 'mekanik', 'subtotal']
JOINT_MIN = np.array([1, 1, 1, 1, 4], dtype=np.float32)
JOINT_SPAN = np.array([3, 1, 1, 1, 6], dtype=np.float32)


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def read_joint_data(path, expected_sha):
    if digest(path) != expected_sha:
        raise ValueError('Dataset bukan workbook acuan E47. Periksa versi, jangan memakai hasil lama.')
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        values = iter(book['Sheet1'].values)
        header = next(values)
        records = [dict(zip(header, row)) for row in values if any(v is not None for v in row)]
    finally:
        book.close()
    rows, labels, excluded = [], [], []
    seen = set()
    for record in records:
        scores = [record[column] for _, column, *_ in TRAITS]
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
               or int(v) != v for v in scores):
            raise ValueError('Skor guru wajib integer finite, bukan teks/kosong.')
        if any(v == 0 for v in scores):
            excluded.append({k: record[k] for k in ['ID_Jawaban', 'ID_Siswa', 'No_Soal']})
            continue  # User explicitly authorized excluding ANSWERS with zero, not entire students.
        if any(not low <= v <= high for v, (_, _, low, high) in zip(scores, TRAITS)):
            raise ValueError('Skor di luar rubrik setelah pembersihan nol.')
        if sum(scores) != record['Skor_Total']:
            raise ValueError('Subtotal bukan jumlah empat skor guru.')
        key = (record['ID_Siswa'], record['No_Soal'])
        if key in seen:
            raise ValueError('Siswa/soal duplikat.')
        seen.add(key)
        for column in ['Pertanyaan', 'Kunci_Jawaban', 'Jawaban']:
            if not isinstance(record[column], str) or not record[column].strip():
                raise ValueError('Tiga teks wajib tersedia; tidak mengarang jawaban.')
        rows.append({'row_id': record['ID_Jawaban'], 'student': record['ID_Siswa'],
                     'school': record['Nama Sekolah'], 'response_number': str(record['No_Soal']),
                     'question': clean(record['Pertanyaan']), 'reference': clean(record['Kunci_Jawaban']),
                     'text': clean(record['Jawaban']), 'raw_text': record['Jawaban']})
        labels.append(scores)
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(a, b):
        parent[find(b)] = find(a)
    students, texts = {}, {}
    for i, row in enumerate(rows):
        for lookup, key in [(students, row['student']),
                            (texts, ' '.join(row['text'].casefold().split()))]:
            if key in lookup:
                union(i, lookup[key])
            lookup[key] = i
    roots = {root: i for i, root in enumerate(sorted({find(i) for i in range(len(rows))}))}
    groups = np.array([roots[find(i)] for i in range(len(rows))])
    summary = {'dataset_sha256': digest(path), 'before_cleaning': len(records),
               'after_cleaning': len(rows), 'excluded_zero_answers': excluded,
               'students_retained': len(students), 'connected_groups': len(roots),
               'input_order': 'Soal + Jawaban referensi -> Jawaban siswa',
               'teacher_scores_are_targets_not_features': True}
    if (len(records), len(rows), len(students), len(excluded)) != (2690, 2688, 269, 2):
        raise ValueError('Jumlah sumber/acuan berubah; audit sebelum melanjutkan E47.')
    return Bundle(rows, np.asarray(labels, dtype=np.float32), groups, digest(path), summary)


def raw_joint_targets(bundle, indices):
    four = bundle.y[np.asarray(indices, dtype=int)]
    return np.column_stack([four, four.sum(axis=1)]).astype(np.float32)


def make_joint_split(bundle, seed=2026, folds=5):
    indices = np.arange(len(bundle.rows))
    dev, test = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(
        indices, groups=bundle.groups))
    rng = np.random.default_rng(seed)
    groups = np.unique(bundle.groups[dev]); rng.shuffle(groups)
    groups = sorted(groups, key=lambda g: -int(np.sum(bundle.groups[dev] == g)))
    if len(groups) < folds:
        raise ValueError('Kelompok development tidak cukup untuk lima fold.')
    buckets, sizes = [[] for _ in range(folds)], [0] * folds
    for group in groups:
        f = int(np.argmin(sizes)); buckets[f].append(int(group))
        sizes[f] += int(np.sum(bundle.groups[dev] == group))
    partitions = []
    for bucket in buckets:
        val = dev[np.isin(bundle.groups[dev], bucket)]
        train = dev[~np.isin(bundle.groups[dev], bucket)]
        assert not set(bundle.groups[train]) & set(bundle.groups[val])
        partitions.append({'train': train.tolist(), 'validation': val.tolist()})
    assert not set(bundle.groups[dev]) & set(bundle.groups[test])
    assert sorted(i for f in partitions for i in f['validation']) == sorted(dev.tolist())
    result = {'seed': seed, 'development': dev.tolist(), 'test': test.tolist(), 'folds': partitions,
              'row_ids': [r['row_id'] for r in bundle.rows], 'groups': bundle.groups.tolist()}
    result['split_sha256'] = identity(result)
    return result


def joint_recipes(base_cfg):
    common = {**base_cfg, 'total_loss_weight': 0.25, 'fusion_layer_norm': True,
              'lora': False, 'simple_hidden': 256, 'seed': 44}
    trial60 = {'encoder_lr': 1.640743321580258e-5, 'head_lr': 3.345252006826264e-5,
               'weight_decay': 0.03, 'warmup_ratio': 0.10, 'simple_dropout': 0.30}
    s3 = {**common, 'scenario': 'S3', 'candidate': 'S3_kontrol_E41_total',
          'source_note': 'E41 + head subtotal; lambda0.25 lokal, bukan optimum paper'}
    return [
        {**common, **trial60, 'scenario': 'S1', 'candidate': 'S1_transfer_Trial60',
         'source_note': 'Transfer hasil HPO S3 Trial60; bukan HPO terpisah S1'},
        {**common, **trial60, 'scenario': 'S2', 'candidate': 'S2_transfer_Trial60',
         'source_note': 'Transfer head Trial60; BGE frozen, bukan HPO terpisah S2'},
        s3,
        {**s3, 'candidate': 'S3_lambda_total_050', 'total_loss_weight': 0.5},
        {**s3, 'candidate': 'S3_tanpa_fusion_LayerNorm', 'fusion_layer_norm': False},
        {**s3, 'candidate': 'S3_LoRA_pilot', 'lora': True, 'lora_r': 8, 'lora_alpha': 16,
         'lora_dropout': 0.0, 'lora_lr': 1e-4,
         'source_note': 'Pilot lokal LoRA r8/alpha16/LR1e-4; bukan angka optimum PaSTO-GNN'},
    ]


class SingleEncoderJoint(nn.Module):
    def __init__(self, scenario, roberta, cfg):
        super().__init__()
        self.scenario, self.roberta = scenario, roberta
        width = 768 if scenario == 'S1' else 1024
        self.norm = nn.LayerNorm(width)
        self.head = nn.Sequential(nn.Linear(width, cfg['simple_hidden']), nn.GELU(),
                                  nn.Dropout(cfg['simple_dropout']), nn.Linear(cfg['simple_hidden'], 5))

    def forward(self, windows=None, mapping=None, n_essays=None, bge=None, **unused):
        if self.scenario == 'S1':
            hidden = self.roberta(**windows, return_dict=True).last_hidden_state
            features = mean_by_essay(hidden[:, 0], mapping, n_essays)
        else:
            features = bge
        return self.head(self.norm(features)).sigmoid()


class FusionJoint(MultiTraitModel):
    def __init__(self, roberta, cfg, rubric_vectors):
        super().__init__('S3', roberta, cfg['s3_mlp_dropout'], cfg['scalar_mix_layers'],
                         cfg['scalar_mix_gamma_initial'], rubric_vectors)
        self.total_head = nn.Sequential(nn.Linear(1024, 64), nn.GELU(),
                                        nn.Dropout(cfg['s3_mlp_dropout']), nn.Linear(64, 1), nn.Sigmoid())
        if not cfg['fusion_layer_norm']:
            self.roberta_norm = nn.Identity()
            self.projection[1] = nn.Identity()
        if cfg['lora']:
            from peft import LoraConfig, get_peft_model
            # Wrap AFTER base initialization: never unfreeze the LoRA base again.
            self.roberta = get_peft_model(self.roberta, LoraConfig(
                r=cfg['lora_r'], lora_alpha=cfg['lora_alpha'], lora_dropout=cfg['lora_dropout'],
                target_modules=['query', 'value'], bias='none'))
            trainable = [n for n, p in self.roberta.named_parameters() if p.requires_grad]
            if not trainable or any('lora_' not in name for name in trainable):
                raise ValueError('LoRA harus melatih hanya adapter di encoder.')

    def forward(self, windows, mapping, n_essays, bge, question_mask, answer_mask, **unused):
        traits, features = super().forward(windows, mapping, n_essays, bge,
                                            question_mask, answer_mask, return_features=True)
        fusion = torch.stack([features['concat_' + name] for name, *_ in TRAITS]).mean(0)
        return torch.cat([traits, self.total_head(fusion)], dim=1)


def make_joint_model(cfg, rubric_vectors=None):
    roberta = encoder(cfg, 'roberta') if cfg['scenario'] != 'S2' else None
    if cfg['scenario'] == 'S3':
        return FusionJoint(roberta, cfg, rubric_vectors)
    return SingleEncoderJoint(cfg['scenario'], roberta, cfg)


class JointEngine:
    def __init__(self, model, bundle, bge, cfg, tok=None):
        self.model, self.bundle, self.bge, self.cfg = model, bundle, bge, cfg
        self.device = next(model.parameters()).device
        self.tok = tok or (tokenizer(cfg, 'roberta') if cfg['scenario'] != 'S2' else None)

    def forward(self, indices):
        ids = list(map(int, indices))
        kwargs = {'bge': self.bge[ids].to(self.device), 'n_essays': len(ids)}
        if self.cfg['scenario'] != 'S2':
            # Only these three texts enter tokenization. Labels enter joint_loss below.
            rows = [self.bundle.rows[i] for i in ids]
            windows, mapping, detail = pair_batch_windows(
                [r['text'] for r in rows], [(r['question'], r['reference']) for r in rows],
                self.tok, str(self.device), self.cfg['roberta_max_length'],
                self.cfg['roberta_overlap'], self.cfg)
            qm, am = prompt_answer_masks(detail, windows['input_ids'].shape[1], self.tok.padding_side, str(self.device))
            kwargs.update(windows=windows, mapping=mapping, question_mask=qm, answer_mask=am)
        return self.model(**kwargs)

    def predict(self, indices):
        self.model.eval()
        with torch.no_grad():
            values = [self.forward(indices[i:i + self.cfg['micro_batch']]).float().cpu().numpy()
                      for i in range(0, len(indices), self.cfg['micro_batch'])]
        if not values:
            raise ValueError('Tidak ada jawaban untuk diprediksi.')
        scaled = np.concatenate(values)
        if scaled.shape != (len(indices), 5) or not np.isfinite(scaled).all():
            raise ValueError('Prediksi harus finite dan berbentuk [jumlah jawaban,5].')
        return scaled * JOINT_SPAN + JOINT_MIN


def joint_optimizer_groups(model, cfg):
    if cfg['scenario'] == 'S3':
        selected = {**cfg, 's3_encoder_lr': cfg.get('lora_lr', cfg['s3_encoder_lr'])}
        return optimizer_groups(model, selected)
    groups = []
    for name, rate in [('roberta', cfg['encoder_lr']), ('other', cfg['head_lr'])]:
        parameters = [p for n, p in model.named_parameters() if p.requires_grad
                      and n.startswith('roberta.') == (name == 'roberta')]
        if parameters:
            groups.append({'name': name, 'params': parameters, 'lr': rate})
    ids = [id(p) for g in groups for p in g['params']]
    assert len(ids) == len(set(ids)) == sum(p.requires_grad for p in model.parameters())
    return groups


def joint_loss(prediction, targets, raw, cfg, org_weights):
    if prediction.shape != targets.shape or prediction.shape[1] != 5:
        raise ValueError('Prediksi dan target harus [batch,5].')
    squared = (prediction.float() - targets).square()
    weights = torch.ones_like(squared[:, :4])
    if cfg['scenario'] == 'S3':
        weights[:, 1] = torch.where(raw[:, 1] == 1, org_weights[0], org_weights[1])
    trait_loss = (squared[:, :4] * weights).mean()
    total_loss = squared[:, 4].mean()
    return (trait_loss + cfg['total_loss_weight'] * total_loss) / (1 + cfg['total_loss_weight']), trait_loss, total_loss


def selection_score(actual, predicted):
    return float(np.sqrt(np.mean(((actual - predicted) / JOINT_SPAN) ** 2)))


def category_values(values, low, high):
    cats = np.arange(low, high + 1)
    return cats[np.abs(np.clip(values, low, high)[:, None] - cats).argmin(1)]


def one_metric(actual, predicted, low, high):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    category = category_values(predicted, low, high)
    qwk = None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        value = cohen_kappa_score(actual, category, labels=list(range(low, high + 1)), weights='quadratic')
    if np.isfinite(value):
        qwk = float(value)
    recalls = [float(np.mean(category[actual == c] == c)) for c in np.unique(actual)]
    return {'n': len(actual), 'RMSE': float(np.sqrt(np.mean((actual - predicted) ** 2))),
            'MAE': float(np.mean(np.abs(actual - predicted))),
            'Pearson': float(np.corrcoef(actual, predicted)[0, 1]) if len(actual) > 1 and np.ptp(actual) > 0 and np.ptp(predicted) > 0 else None,
            'QWK': qwk, 'QWK_undefined': qwk is None,
            'AC2': gwet_ac2(actual, category, list(range(low, high + 1))) if len(actual) > 1 else None,
            'correct_category_count': int(np.sum(category == actual)),
            'correct_tolerance_05_count': int(np.sum(np.abs(actual - predicted) <= 0.5)),
            'accuracy_category': float(np.mean(category == actual)),
            'accuracy_tolerance_05': float(np.mean(np.abs(actual - predicted) <= 0.5)),
            'balanced_accuracy_present_classes': float(np.mean(recalls)),
            'majority_baseline_accuracy': max(Counter(actual.tolist()).values()) / len(actual)}


def metric_table(actual, predicted):
    rows = []
    for i, (name, low, span) in enumerate(zip(OUTPUT_NAMES, JOINT_MIN, JOINT_SPAN)):
        rows.append({'output': name, **one_metric(actual[:, i], predicted[:, i], int(low), int(low + span))})
    rows.append({'output': 'subtotal_jumlah_trait', **one_metric(actual[:, 4], predicted[:, :4].sum(1), 4, 10)})
    return pd.DataFrame(rows)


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
    organization = organization_loss_weights(bundle.y[training, 1], cfg['organization_loss_ratio'])
    org_weights = [r['bobot_loss'] for r in organization]
    best, best_epoch, best_state, best_prediction = float('inf'), 0, None, None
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
                    loss, tl, sl = joint_loss(pred, target, raw, cfg, org_weights)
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
            objective = selection_score(raw_joint_targets(bundle, validation), prediction)
            row['validation_normalized_RMSE_5outputs'] = objective
            if objective < best:
                best, best_epoch, stale = objective, epoch, 0
                best_prediction = prediction.copy()
                best_state = {k: v.detach().cpu().clone() for k, v in ema.model.state_dict().items()}
            else:
                stale += 1
        else:
            best_epoch = epoch
        history.append(row)
        print(f"{cfg['candidate']} · epoch {epoch}/{epochs} · loss {row['loss']:.5f} · "
              f"validasi {row.get('validation_normalized_RMSE_5outputs', 'refit; test tidak dibuka')}", flush=True)
        if validation is not None and stale >= cfg['early_stopping_patience']:
            break
    if best_state is not None:
        ema.model.load_state_dict(best_state)
    final = {k: v.detach().cpu().clone() for k, v in ema.model.state_dict().items()}
    info = {'best_epoch': best_epoch, 'epochs_completed': len(history), 'history': history,
            'seconds': time.monotonic() - started, 'optimizer_counts': counts,
            'optimizer_rates_initial': {g['name']: g['initial_lr'] for g in groups},
            'ema_updates': ema.updates, 'inference_weights': 'ema', 'training_indices': list(map(int, training)),
            'BGE_encoder_trained': False, 'amp_dtype': str(dtype) if cuda else 'float32',
            'accelerator': torch.cuda.get_device_name() if cuda else 'CPU'}
    del evaluation, engine, ema, optimizer, scheduler, model
    release()
    return final, best_prediction, info


def fit_contract(cfg, training, validation, epochs, seed):
    return {'code': E47_CODE_SHA256, 'cfg': cfg, 'train': list(map(int, training)),
            'validation': None if validation is None else list(map(int, validation)), 'epochs': epochs, 'seed': seed}


def cached_fit(folder, bundle, training, validation, bge, cfg, rubric_vectors, epochs, seed):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    contract = identity(fit_contract(cfg, training, validation, epochs, seed))
    meta_path = folder / 'complete.json'
    model_path = folder / 'model_final_ema.pt'
    pred_path = folder / 'validation.npz'
    if meta_path.exists():
        record = json.loads(meta_path.read_text())
        artifact = model_path if validation is None else pred_path
        if record['contract'] != contract or not artifact.exists() or digest(artifact) != record['artifact_sha256']:
            raise ValueError('Hasil tersimpan berbeda/rusak; tidak direuse diam-diam.')
        prediction = None
        if validation is not None:
            with np.load(pred_path, allow_pickle=False) as file:
                prediction = file['prediction']
        print('Reuse fit lengkap:', folder.name, flush=True)
        return prediction, record['info']
    state, prediction, info = train_joint(bundle, training, validation, bge, cfg, rubric_vectors, epochs, seed)
    if validation is None:
        torch.save(state, model_path)
        artifact = model_path
    else:
        np.savez_compressed(pred_path, prediction=prediction)
        artifact = pred_path
    # Completion marker written last; interrupted fits restart, completed fits reuse.
    dump(meta_path, {'contract': contract, 'artifact_sha256': digest(artifact), 'info': info})
    return prediction, info


def run_joint_cv(bundle, split, bge, cfg, rubric_vectors, output):
    folder = Path(output) / cfg['candidate']; cv = []
    for f, partition in enumerate(split['folds'], 1):
        print(f"{cfg['candidate']} · fold {f}/5", flush=True)
        val = partition['validation']
        prediction, info = cached_fit(folder / f'fold_{f}', bundle, partition['train'], val,
                                      bge, cfg, rubric_vectors, cfg['epochs'], cfg['seed'] + f)
        if prediction.shape != (len(val), 5):
            raise ValueError('Shape cache OOF tidak cocok.')
        cv.append({'fold': f, 'indices': val, 'prediction': prediction, 'info': info})
    ids = np.concatenate([f['indices'] for f in cv])
    predictions = np.concatenate([f['prediction'] for f in cv])
    if sorted(ids.tolist()) != sorted(split['development']):
        raise ValueError('OOF tidak mencakup setiap development tepat sekali.')
    return {'cfg': cfg, 'folds': cv, 'indices': ids, 'prediction': predictions,
            'objective': selection_score(raw_joint_targets(bundle, ids), predictions),
            'refit_epochs': int(math.ceil(np.median([f['info']['best_epoch'] for f in cv])))}


def seal_selection(results, output, split):
    results = sorted(results, key=lambda r: r['cfg']['candidate'])
    chosen = {}
    for scenario in ['S1', 'S2', 'S3']:
        eligible = [r for r in results if r['cfg']['scenario'] == scenario]
        if not eligible:
            raise ValueError('CV belum lengkap untuk ' + scenario)
        chosen[scenario] = min(eligible, key=lambda r: (r['objective'], r['cfg']['candidate']))
    seal = {'code': E47_CODE_SHA256, 'split': split['split_sha256'],
            'candidates': [{'cfg': r['cfg'], 'objective': r['objective'], 'epochs': r['refit_epochs'],
                            'OOF_sha256': hashlib.sha256(r['prediction'].tobytes()).hexdigest()} for r in results],
            'selected': {s: {'candidate': r['cfg']['candidate'], 'epochs': r['refit_epochs']} for s, r in chosen.items()},
            'criterion': 'pooled normalized RMSE over five outputs; development only'}
    seal['sha256'] = identity(seal)
    path = Path(output) / 'selection_locked.json'
    if path.exists() and json.loads(path.read_text()) != seal:
        raise ValueError('Seleksi tersimpan berbeda; gunakan folder eksperimen baru, jangan retune test.')
    dump(path, seal)
    return chosen, seal


def final_joint_test(bundle, split, bge, result, rubric_vectors, output, seal):
    cfg = result['cfg']; folder = Path(output) / cfg['candidate'] / 'refit'
    cached_fit(folder, bundle, split['development'], None, bge, cfg, rubric_vectors,
               result['refit_epochs'], cfg['seed'])
    model_path = folder / 'model_final_ema.pt'
    contract = identity({'seal': seal['sha256'], 'model': digest(model_path), 'test': split['test']})
    cache, proof = folder / 'test.npz', folder / 'test_complete.json'
    if proof.exists():
        record = json.loads(proof.read_text())
        if record['contract'] != contract or not cache.exists() or record['sha256'] != digest(cache):
            raise ValueError('Cache test berubah; tidak dipakai.')
        with np.load(cache, allow_pickle=False) as data:
            return data['prediction']
    model = make_joint_model(cfg, rubric_vectors)
    model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
    model.to(device_name(cfg))
    engine = JointEngine(model, bundle, bge, cfg)
    prediction = engine.predict(split['test'])
    np.savez_compressed(cache, prediction=prediction)
    dump(proof, {'contract': contract, 'sha256': digest(cache), 'used_for_training_or_selection': False})
    del engine, model
    release()
    return prediction


def prediction_table(bundle, indices, prediction, scenario, stage):
    rows = []
    for i, scores in zip(indices, prediction):
        source = bundle.rows[int(i)]
        row = {'scenario': scenario, 'stage': stage, 'id_jawaban': source['row_id'],
               'id_siswa': source['student'], 'sekolah': source['school'], 'no_soal': source['response_number']}
        if np.all(bundle.y[int(i)] >= 1):
            actual = raw_joint_targets(bundle, [i])[0]
            for name, value in zip(OUTPUT_NAMES, actual):
                row[name + '_guru'] = float(value)
        for name, value, low, span in zip(OUTPUT_NAMES, scores, JOINT_MIN, JOINT_SPAN):
            row[name + '_prediksi'] = float(value)
            row[name + '_kategori'] = int(category_values(np.array([value]), int(low), int(low + span))[0])
            if name + '_guru' in row:
                row[name + '_error_abs'] = abs(float(value) - row[name + '_guru'])
                row[name + '_benar_kategori'] = row[name + '_kategori'] == row[name + '_guru']
                row[name + '_toleransi_05'] = row[name + '_error_abs'] <= 0.5
        row['subtotal_jumlah_trait'] = float(sum(scores[:4]))
        row['selisih_dua_subtotal'] = float(abs(scores[4] - sum(scores[:4])))
        rows.append(row)
    return pd.DataFrame(rows)


def student_total_table(predictions):
    rows = []
    for (scenario, stage, student), frame in predictions.groupby(['scenario', 'stage', 'id_siswa']):
        complete = len(frame) == 10 and set(frame['no_soal'].astype(str)) == set(map(str, range(1, 11)))
        row = {'scenario': scenario, 'stage': stage, 'id_siswa': student,
               'jumlah_jawaban': len(frame), 'lengkap_10_soal': complete,
               'total100_head': frame['subtotal_prediksi'].sum() if complete else None,
               'total100_jumlah_trait': frame['subtotal_jumlah_trait'].sum() if complete else None}
        if 'subtotal_guru' in frame:
            row['total100_guru'] = frame['subtotal_guru'].sum() if complete else None
        rows.append(row)
    return pd.DataFrame(rows)


def export_joint_results(bundle, split, results, chosen, tests, output, seal):
    evaluations, predictions, histories, recalls = [], [], [], []
    for result in results:
        cfg = result['cfg']; scenario = cfg['candidate']
        for stage, ids, pred in [('OOF', result['indices'], result['prediction'])]:
            truth = raw_joint_targets(bundle, ids)
            table = metric_table(truth, pred); table.insert(0, 'candidate', scenario); table.insert(1, 'stage', stage)
            evaluations.append(table); predictions.append(prediction_table(bundle, ids, pred, scenario, stage))
            for j, name in enumerate(OUTPUT_NAMES):
                category = category_values(pred[:, j], int(JOINT_MIN[j]), int(JOINT_MIN[j] + JOINT_SPAN[j]))
                for label in range(int(JOINT_MIN[j]), int(JOINT_MIN[j] + JOINT_SPAN[j]) + 1):
                    mask = truth[:, j] == label
                    recalls.append({'candidate': scenario, 'stage': stage, 'output': name, 'label': label,
                                    'support': int(mask.sum()), 'recall': float(np.mean(category[mask] == label)) if mask.any() else None})
        for fold in result['folds']:
            for row in fold['info']['history']:
                histories.append({'candidate': scenario, 'fold': fold['fold'], **row})
    for scenario, result in chosen.items():
        truth = raw_joint_targets(bundle, split['test']); pred = tests[scenario]
        table = metric_table(truth, pred); table.insert(0, 'candidate', result['cfg']['candidate']); table.insert(1, 'stage', 'TEST')
        evaluations.append(table)
        predictions.append(prediction_table(bundle, split['test'], pred, result['cfg']['candidate'], 'TEST'))
        for j, name in enumerate(OUTPUT_NAMES):
            category = category_values(pred[:, j], int(JOINT_MIN[j]), int(JOINT_MIN[j] + JOINT_SPAN[j]))
            for label in range(int(JOINT_MIN[j]), int(JOINT_MIN[j] + JOINT_SPAN[j]) + 1):
                mask = truth[:, j] == label
                recalls.append({'candidate': result['cfg']['candidate'], 'stage': 'TEST', 'output': name,
                                'label': label, 'support': int(mask.sum()),
                                'recall': float(np.mean(category[mask] == label)) if mask.any() else None})
    prediction_frame = pd.concat(predictions, ignore_index=True)
    student_totals = student_total_table(prediction_frame)
    total_metrics = []
    for (candidate, stage), frame in student_totals.groupby(['scenario', 'stage']):
        complete = frame[frame['lengkap_10_soal']].dropna(subset=['total100_guru'])
        if not complete.empty:
            for column in ['total100_head', 'total100_jumlah_trait']:
                total_metrics.append({'candidate': candidate, 'stage': stage, 'output': column,
                                      **one_metric(complete['total100_guru'].to_numpy(),
                                                   complete[column].to_numpy(), 40, 100)})
    tables04 = {'Metrik OOF dan Test': pd.concat(evaluations, ignore_index=True),
                'Prediksi': prediction_frame, 'Recall per Skor': pd.DataFrame(recalls),
                'Total Siswa': student_totals,
                'Metrik Total100': pd.DataFrame(total_metrics),
                'Pembersihan Nol': pd.DataFrame(bundle.summary['excluded_zero_answers'])}
    refit_history = []
    for scenario, result in chosen.items():
        info = json.loads((Path(output) / result['cfg']['candidate'] / 'refit/complete.json').read_text())['info']
        refit_history.extend({'scenario': scenario, **r} for r in info['history'])
    tables05 = {'Riwayat CV': pd.DataFrame(histories), 'Riwayat Refit': pd.DataFrame(refit_history),
                'Konfigurasi': pd.DataFrame([r['cfg'] for r in results]),
                'Seleksi': pd.DataFrame([{'candidate': r['cfg']['candidate'], 'objective': r['objective'],
                                         'refit_epochs': r['refit_epochs']} for r in results]),
                'Split': pd.DataFrame([{'id_jawaban': row['row_id'], 'id_siswa': row['student'],
                                       'group': int(bundle.groups[i]), 'bagian': 'test' if i in set(split['test']) else 'development'}
                                      for i, row in enumerate(bundle.rows)])}
    metadata = {**bundle.summary, 'experiment': 'E47_S1S2S3_JointTraitTotal', 'code': E47_CODE_SHA256,
                'split_sha256': split['split_sha256'], 'selection_sha256': seal['sha256'],
                'five_heads': True, 'subtotal_target_is_derived': True, 'test_used_for_selection': False,
                'best_parameters_claim': 'S1/S2 transfer Trial60; S3 finite local development candidates',
                'development_rows': len(split['development']), 'test_rows': len(split['test'])}
    target = Path(output) / 'Hasil_AES_Reset_E47_04_05.zip'
    export_excel_zip(target, {'04_Prediksi_dan_Evaluasi': tables04, '05_Riwayat_Pelatihan': tables05}, metadata)
    return target, tables04


def predict_joint_new(frame, chosen, rubric_vectors, output):
    required = ['Pertanyaan', 'Kunci_Jawaban', 'Jawaban']
    if any(c not in frame for c in required) or frame.empty:
        raise ValueError('Masukkan tiga teks, tanpa memerlukan skor guru.')
    rows = []
    for i, record in frame.reset_index(drop=True).iterrows():
        if any(not isinstance(record[c], str) or not record[c].strip() for c in required):
            raise ValueError('Tiga teks tidak boleh kosong.')
        rows.append({'row_id': f'baru_{i + 1}', 'student': str(record.get('ID_Siswa', f'baru_{i + 1}')),
                     'school': str(record.get('Nama Sekolah', 'baru')), 'response_number': str(record.get('No_Soal', '')),
                     'question': record['Pertanyaan'], 'reference': record['Kunci_Jawaban'],
                     'text': record['Jawaban'], 'raw_text': record['Jawaban']})
    bundle = Bundle(rows, np.zeros((len(rows), 4), np.float32), np.arange(len(rows)), 'inference', {})
    cfg = next(iter(chosen.values()))['cfg']
    bge = bge_features(bundle, cfg, output)
    tables = []
    for scenario, result in chosen.items():
        cfg = result['cfg']; folder = Path(output) / cfg['candidate'] / 'refit'
        proof = json.loads((folder / 'complete.json').read_text())
        path = folder / 'model_final_ema.pt'
        if digest(path) != proof['artifact_sha256']:
            raise ValueError('Bobot model final berubah.')
        model = make_joint_model(cfg, rubric_vectors)
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        model.to(device_name(cfg)); engine = JointEngine(model, bundle, bge, cfg)
        prediction = engine.predict(list(range(len(rows))))
        tables.append(prediction_table(bundle, range(len(rows)), prediction, scenario, 'BARU'))
        del engine, model; release()
    result = pd.concat(tables, ignore_index=True)
    path = Path(output) / 'Prediksi_Baru_E47.xlsx'
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        result.to_excel(writer, sheet_name='Prediksi', index=False)
        student_total_table(result).to_excel(writer, sheet_name='Total Siswa', index=False)
    return result, path
