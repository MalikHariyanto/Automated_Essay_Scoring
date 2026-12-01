"""Technical CPU checks; never claims pretrained research performance."""
import json
import hashlib
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def check():
    name = 'AES_Reset_E47_S1S2S3_MultiTrait_Total_GPU.ipynb'
    path = ROOT / 'notebooks/multitrait_reset' / name
    n = json.loads(path.read_text())
    fingerprint = n['metadata']['aes_standalone']['code_sha256']
    canonical = '\n'.join(''.join(c['source']).replace(fingerprint, '__E47_CODE_SHA256__')
                          for c in n['cells'] if c['cell_type'] == 'code')
    assert hashlib.sha256(canonical.encode()).hexdigest() == fingerprint
    assert path.read_bytes() == (ROOT / 'eksperimen/03_tiga_input_multi_trait/notebooks' / name).read_bytes()
    ns = {'__name__': 'e47_technical_check'}
    roles = {'imports', 'base_settings', 'e41_architecture_support', 'joint_data_helpers',
             'joint_models', 'joint_training', 'joint_reports'}
    for c in n['cells']:
        if c['cell_type'] == 'code':
            assert c['outputs'] == [] and c['execution_count'] is None
            source = ''.join(c['source'])
            compile(source, c['id'], 'exec')
            if c['metadata']['aes_multitrait_role'] in roles:
                exec(compile(source, c['id'], 'exec'), ns)
    np, torch, pd = ns['np'], ns['torch'], ns['pd']
    torch.set_num_threads(2)
    from transformers import RobertaConfig, RobertaModel
    cfg = ns['config']({**json.loads((ROOT / 'eksperimen/03_tiga_input_multi_trait/output/checkpoints/E41.json').read_text())['config'],
                        'input_format': 'single_sequence', 'device': 'cpu'})
    fields = ['candidate', 'scenario', 'source_note', 'total_loss_weight', 'fusion_layer_norm',
              'simple_hidden', 'simple_dropout', 's3_mlp_dropout', 'encoder_lr', 's3_encoder_lr',
              'head_lr', 's3_mlp_lr', 'projection_lr', 'rubric_lr', 'weight_decay', 'warmup_ratio',
              'epochs', 'early_stopping_patience', 'effective_batch', 'micro_batch', 'seed',
              'roberta_max_length', 'roberta_overlap', 'bge_max_length', 'bge_overlap',
              'scalar_mix_layers', 'ema_maximum_decay', 'lora', 'lora_r', 'lora_alpha', 'lora_lr']
    summary = [{key: recipe[key] for key in fields if key in recipe} for recipe in ns['joint_recipes'](cfg)]
    evidence_dir = ROOT / 'outputs/e47_verification'
    evidence_dir.mkdir(parents=True, exist_ok=True)
    (evidence_dir/'recipe_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    p = ROOT / 'datasets/penelitian/Dataset_AES_4Sekolah.xlsx'
    dataset = ns['read_joint_data'](p, ns['digest'](p))
    assert len(dataset.rows) == 2688 and len({r['student'] for r in dataset.rows}) == 269
    assert np.all(dataset.y >= 1)
    actual_rows = ns['prediction_table'](dataset, list(range(len(dataset.rows))),
                                         ns['raw_joint_targets'](dataset, range(len(dataset.rows))), 'FIXTURE', 'OOF')
    totals = ns['student_total_table'](actual_rows)
    assert totals['lengkap_10_soal'].sum() == 267
    assert totals.loc[~totals['lengkap_10_soal'], 'total100_head'].isna().all()
    split = ns['make_joint_split'](dataset)
    assert ns['make_joint_split'](dataset) == split
    students_train = {dataset.rows[i]['student'] for i in split['development']}
    assert not students_train & {dataset.rows[i]['student'] for i in split['test']}
    print('PASS actual dataset cleaning2688/269 and shared student/duplicate-group split',
          len(split['development']), len(split['test']))

    class ToyTokenizer:
        padding_side = 'right'
        def __init__(self):
            self.calls = []
        def encode(self, text, add_special_tokens=False):
            self.calls.append(text)
            return [3 + sum(w.encode()) % 55 for w in text.split()]
        def __call__(self, text, **kwargs):
            import re
            return {'input_ids': self.encode(text),
                    'offset_mapping': [(m.start(), m.end()) for m in re.finditer(r'\S+', text)]}
        def num_special_tokens_to_add(self, pair=False):
            return 4 if pair else 2
        def build_inputs_with_special_tokens(self, a, b=None):
            return [0] + a + [2] if b is None else [0] + a + [2, 2] + b + [2]
        def pad(self, chunks, padding=True, return_tensors='pt'):
            longest = max(len(c['input_ids']) for c in chunks)
            return {k: torch.tensor([c[k] + ([1] if k == 'input_ids' else [0]) * (longest - len(c[k]))
                                     for c in chunks]) for k in ['input_ids', 'attention_mask']}

    tok = ToyTokenizer()
    cfg.update(roberta_max_length=48, roberta_overlap=4, context_max_tokens=16,
               question_max_tokens=6, micro_batch=1, effective_batch=2, epochs=2,
               early_stopping_patience=1, output='technical_fixture', seed=44)
    def fake_encoder(config, role):
        assert role == 'roberta'
        return RobertaModel(RobertaConfig(vocab_size=64, hidden_size=768, intermediate_size=128,
                                         num_hidden_layers=4, num_attention_heads=12,
                                         hidden_dropout_prob=0, attention_probs_dropout_prob=0,
                                         max_position_embeddings=64), add_pooling_layer=False)
    ns['encoder'] = fake_encoder
    ns['tokenizer'] = lambda *a, **k: tok
    rows = [{'row_id': f'technical_{i}', 'student': f'student_{i//2}', 'school': 'fixture',
             'response_number': str(i % 2 + 1), 'question': 'pertanyaan contoh',
             'reference': 'kunci jawaban contoh', 'text': f'jawaban siswa contoh {i}',
             'raw_text': f'jawaban siswa contoh {i}'} for i in range(8)]
    y = np.array([[1 + i % 4, 1 + i % 2, 1 + (i // 2) % 2, 1 + i % 2] for i in range(8)], np.float32)
    bundle = ns['Bundle'](rows, y, np.arange(8) // 2, 'fixture', {'excluded_zero_answers': []})
    bge = torch.nn.functional.normalize(torch.randn(8, 1024), dim=1)
    rubric = torch.nn.functional.normalize(torch.randn(4, 1024), dim=1)
    recipes = ns['joint_recipes'](cfg)
    for recipe in recipes:
        model = ns['make_joint_model'](recipe, rubric)
        model.eval()
        engine = ns['JointEngine'](model, bundle, bge, recipe)
        out = engine.forward([0, 1])
        assert out.shape == (2, 5) and torch.isfinite(out).all()
        raw = torch.tensor(ns['raw_joint_targets'](bundle, [0, 1]))
        target = (raw - torch.tensor(ns['JOINT_MIN'])) / torch.tensor(ns['JOINT_SPAN'])
        loss, _, _ = ns['joint_loss'](out, target, raw, recipe, [1., 1.])
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters() if p.requires_grad)
        if recipe['scenario'] == 'S3':
            assert model.total_head[0].weight.grad.abs().sum() > 0
        if recipe['lora']:
            assert any('lora_' in name and p.grad is not None and p.grad.abs().sum() > 0
                       for name, p in model.roberta.named_parameters())
        grouped = ns['joint_optimizer_groups'](model, recipe)
        assert sum(len(g['params']) for g in grouped) == sum(p.requires_grad for p in model.parameters())
        with torch.no_grad():
            before = engine.forward([0]).clone()
            labels = bundle.y.copy(); bundle.y[:] = 4
            after = engine.forward([0])
            bundle.y[:] = labels
            assert torch.equal(before, after), 'Teacher label leaked into prediction'
        restored = ns['make_joint_model'](recipe, rubric).eval()
        restored.load_state_dict(model.state_dict())
        with torch.no_grad():
            reloaded = ns['JointEngine'](restored, bundle, bge, recipe).forward([0])
        assert torch.allclose(before, reloaded, atol=1e-7)
        del engine, restored, model
        print('PASS forward/backward, five outputs, optimizer coverage, no label leakage, reload:', recipe['candidate'])
    assert any(t.startswith('Soal: ') for t in tok.calls)
    assert any(t.startswith('\nJawaban referensi: ') for t in tok.calls)
    assert '\nJawaban siswa:\n' in tok.calls
    windows, info = ns['pair_content_windows']('jawaban siswa', ('soal contoh', 'kunci contoh'), tok,
                                              maximum=48, overlap=4, cfg=cfg)
    segments = info['segments'][0]
    answer_start = segments.index('Jawaban siswa')
    assert all(i < answer_start for i, tag in enumerate(segments) if tag in ('Soal/referensi', 'Isi referensi'))
    assert ns['category_values'](np.array([1.5, 1.51]), 1, 2).tolist() == [1, 2]
    print('PASS context before answer, window order, tie-to-lower rounding')
    recipe = recipes[1]  # Real optimizer/EMA on synthetic S2 features.
    with tempfile.TemporaryDirectory(prefix='e47check_') as temporary:
        pred, info = ns['cached_fit'](Path(temporary)/'cv', bundle, [0, 1, 2, 3], [4, 5], bge, recipe, rubric, 2, 44)
        assert info['ema_updates'] > 0 and pred.shape == (2, 5)
        again, info2 = ns['cached_fit'](Path(temporary)/'cv', bundle, [0, 1, 2, 3], [4, 5], bge, recipe, rubric, 2, 44)
        assert np.array_equal(pred, again) and info == info2
        ns['cached_fit'](Path(temporary)/'final', bundle, list(range(6)), None, bge, recipe, rubric, 2, 44)
        saved = torch.load(Path(temporary)/'final/model_final_ema.pt', weights_only=True)
        assert saved
        test_split = {'development': list(range(6)), 'test': [6, 7], 'split_sha256': 'technical',
                      'folds': [{'train': [2, 3, 4, 5], 'validation': [0, 1]},
                                {'train': [0, 1, 4, 5], 'validation': [2, 3]},
                                {'train': [0, 1, 2, 3], 'validation': [4, 5]}]}
        cv = ns['run_joint_cv'](bundle, test_split, bge, recipe, rubric, temporary)
        # Selection identity must survive re-running native CV cells in a different order.
        mock_results = [{**cv, 'cfg': {**cv['cfg'], 'scenario': s, 'candidate': s + '_technical'}}
                        for s in ['S1', 'S2', 'S3']]
        _, first_seal = ns['seal_selection'](mock_results, Path(temporary)/'seal', test_split)
        _, reordered_seal = ns['seal_selection'](mock_results[::-1], Path(temporary)/'seal', test_split)
        assert first_seal == reordered_seal
        seal = {'sha256': 'technical-fixture-only'}
        test = ns['final_joint_test'](bundle, test_split, bge, cv, rubric, temporary, seal)
        repeated = ns['final_joint_test'](bundle, test_split, bge, cv, rubric, temporary, seal)
        assert test.shape == (2, 5) and np.array_equal(test, repeated)
        refit = json.loads((Path(temporary)/recipe['candidate']/'refit/complete.json').read_text())
        assert refit['info']['training_indices'] == list(range(6))
        report_zip, report = ns['export_joint_results'](bundle, test_split, [cv], {'S2': cv},
                                                       {'S2': test}, temporary, seal)
        assert report_zip.exists() and len(report['Metrik OOF dan Test']) == 12
        ns['bge_features'] = lambda new_bundle, *args: bge[:len(new_bundle.rows)]
        new_frame = pd.DataFrame([{'Pertanyaan': 'soal baru', 'Kunci_Jawaban': 'referensi baru',
                                   'Jawaban': 'jawaban baru'}])
        new_predictions, inference_path = ns['predict_joint_new'](new_frame, {'S2': cv}, rubric, temporary)
        assert inference_path.exists() and not any(c.endswith('_guru') for c in new_predictions)
        test_path = Path(temporary)/recipe['candidate']/'refit/test.npz'
        test_path.write_bytes(b'changed')
        try:
            ns['final_joint_test'](bundle, test_split, bge, cv, rubric, temporary, seal)
        except ValueError:
            pass
        else:
            raise AssertionError('Modified test cache accepted')
        table = ns['metric_table'](ns['raw_joint_targets'](bundle, [4, 5]), pred)
        frame = ns['prediction_table'](bundle, [4, 5], pred, 'S2', 'OOF')
        destination = Path(temporary)/'fixture.zip'
        ns['export_excel_zip'](destination, {'04_Prediksi_dan_Evaluasi': {'Metrics': table, 'Predictions': frame}}, {'technical_fixture': True})
        assert destination.exists()
        completion = Path(temporary)/'cv/validation.npz'
        completion.write_bytes(b'changed')
        try:
            ns['cached_fit'](Path(temporary)/'cv', bundle, [0, 1, 2, 3], [4, 5], bge, recipe, rubric, 2, 44)
        except ValueError:
            pass
        else:
            raise AssertionError('Modified cache accepted')
    print('PASS optimizer/EMA CV/refit/test, reuse, cache tamper rejection, full Excel ZIP, label-free inference,267 complete totals')
    print('TECHNICAL CHECK ONLY: random encoder/synthetic features; not pretrained GPU research results.')


if __name__ == '__main__':
    check()
