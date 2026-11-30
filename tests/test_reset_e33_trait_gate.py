"""E33 technical fixtures only; no claim about pretrained AES performance."""
import ast
import hashlib
import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'notebooks/multitrait_reset'
E31 = FOLDER / 'AES_Reset_E31_S3_PerTrait_EMA.ipynb'
E33 = FOLDER / 'AES_Reset_E33_S3_PerTrait_EMA_TraitGate.ipynb'


def cells(path):
    return {c['metadata']['aes_multitrait_role']: c['source']
            for c in json.loads(path.read_text())['cells'] if c['cell_type'] == 'code'}


def namespace(path):
    ns = {}
    source = cells(path)
    for role in ('imports', 'columns', 'definition:mean_by_essay',
                 'trait_features', 'trait_structure', 'trait_module_class', 'pairwise_helpers', 'moe_helpers',
                 'definition:SingleScoreModel', 'definition:optimizer_groups'):
        if role in source: exec(source[role], ns)
    return ns


def test_control_equivalence_gate_gradients_capture_and_roundtrip():
    torch.set_num_threads(1)
    control, current = namespace(E31), namespace(E33)
    torch.manual_seed(44)
    before = control['PromptAwareHeads'](0.)
    rng_before = torch.random.get_rng_state()
    torch.manual_seed(44)
    after = current['PromptAwareHeads'](0.)
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    for key, value in before.state_dict().items():
        assert torch.equal(value, after.state_dict()[key])
    assert sum(p.numel() for p in after.parameters()) - sum(p.numel() for p in before.parameters()) == 260
    states = [torch.randn(7, 64, requires_grad=True) for _ in range(4)]
    # Equivalence also holds once the shared residual carries nonzero information.
    with torch.no_grad():
        before.trait_residual.weight.normal_(0, .1)
        after.trait_residual.weight.copy_(before.trait_residual.weight)
    after.begin_gate_capture()
    prediction = after.finish(states)
    torch.testing.assert_close(prediction, before.finish(states), rtol=0, atol=0)
    report = after.end_gate_capture()
    assert all(r['n'] == 7 and r['gate mean'] == 1 and r['gate std'] == 0 for r in report)
    prediction.square().mean().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in after.trait_gates.parameters())
    optimizer = torch.optim.AdamW(after.parameters(), lr=1e-4)
    optimizer.step()
    after.begin_gate_capture()
    after.finish([x[:3] for x in states]); after.finish([x[3:] for x in states])
    report = after.end_gate_capture()
    assert all(r['n'] == 7 and 0 < r['gate min'] <= r['gate max'] < 2 for r in report)
    assert any(r['gate std'] > 0 for r in report)
    restored = current['PromptAwareHeads'](0.)
    restored.load_state_dict(after.state_dict())
    torch.testing.assert_close(restored.finish(states), after.finish(states))


def test_notebook_identity_and_controlled_recipe():
    source, before = cells(E33), cells(E31)
    for role in ('hyperparameters', 'configuration_defaults', 'definition:fit',
                 'definition:optimizer_groups', 'definition:Engine', 'definition:make_split', 'metrics'):
        assert source[role] == before[role]
    n = json.loads(E33.read_text())
    fp = n['metadata']['aes_standalone']['code_sha256']
    codes = []
    for c in n['cells']:
        if c['cell_type'] == 'code':
            ast.parse(c['source'])
            assert c['outputs'] == [] and c['execution_count'] is None
            codes.append(c['source'].replace(fp, '__RESET_E33_CODE_SHA256__'))
    assert hashlib.sha256('\n'.join(codes).encode()).hexdigest() == fp
    assert E33.read_bytes() == (ROOT / 'eksperimen/03_tiga_input_multi_trait/notebooks' / E33.name).read_bytes()
    assert list(source).index('fold_1') < list(source).index('fold_5') < list(source).index('final_report')
    assert 'ordinal_threshold_loss' not in '\n'.join(codes)


def run_five_fold_fixture(tmp_path, notebook=E33, real_engine=False, slow_tokenizer=False):
    torch.set_num_threads(1)
    ns, source = namespace(notebook), cells(notebook)
    run = notebook.name.split("_")[2]
    uses_moe = 'moe_helpers' in source
    for role in ('dataset_definitions', 'definition:device_name', 'definition:seed_everything',
                 'definition:trait_metrics', 'metrics', 'definition:fit',
                 'definition:excel_value', 'definition:write_excel', 'report',
                 'validation_report', 'fold_helpers'):
        exec(source[role], ns)

    class Encoder(nn.Embedding):
        config = SimpleNamespace(num_hidden_layers=4)

        def forward(self, input_ids, **kwargs):
            hidden = super().forward(input_ids)
            return SimpleNamespace(hidden_states=tuple(hidden * (1 + i * .01) for i in range(5)))

    class FixtureEngine:
        def __init__(self, model, texts, bge, cfg, device, **kwargs):
            self.model, self.bge = model, bge
            self.tokenizer, self.contexts = None, None

        def forward(self, ids, return_distribution=False):
            tokens = torch.tensor([[i % 24, (i + 1) % 24, (i + 2) % 24] for i in ids])
            question = torch.tensor([[True, False, False]] * len(ids))
            return self.model({'input_ids': tokens, 'attention_mask': torch.ones_like(tokens)},
                              torch.arange(len(ids)), len(ids), self.bge[ids], question, ~question, **({'return_distribution': True} if return_distribution else {}))

        @torch.no_grad()
        def predict(self, ids):
            self.model.eval()
            return self.forward(ids).numpy() * ns['SCORE_SPAN'] + ns['SCORE_MIN']

    cfg = dict(experiment='TECHNICAL_FIXTURE_' + run, seed=44, device='cpu', epochs=2,
               early_stopping_patience=5, effective_batch=4, micro_batch=2,
               s3_encoder_lr=5e-6, projection_lr=1e-4, s3_mlp_lr=1e-4, s3_layers_lr=1e-4,
               ema_maximum_decay=.99, ema_offset=10, trait_corr_threshold=.7,
               trait_relation_weight=0., isi_loss_ratio=1., organization_loss_ratio=1.2,
               checkpoint_rmse_margin=.01, weight_decay=.01, warmup_ratio=.1, gradient_clip=1.)
    if run in ('E37', 'E38', 'E39', 'E40', 'E41', 'E42', 'E43', 'E44', 'E45', 'E46'):
        cfg['rubric_lr'] = 3e-5
    if run in ('E43','E44'):
        cfg.update(distribution_ce_weight=0.,trait_module_lr=3e-5)
    if run=='E46':
        cfg.update(pairwise_weight=0.,teacher_enabled=False,pairwise_enabled=False,e45_gpu_user_reported='A100')
    if run == 'E42':
        cfg.update(distribution_ce_weight=.02, distribution_ce_traits=[0.,0.,0.,1.])
    if run in ('E41','E45','E46'):
        cfg['distribution_ce_weight'] = 0.
    if uses_moe:
        cfg.update(moe_shared_experts=2, moe_width=64, moe_lr=1e-4)
    if run == 'E40':
        cfg['distribution_ce_weight'] = .02
    if run == 'E38':
        cfg['rubric_language_lr'] = 1e-4
    labels = np.array([[1 + i % 4, 1 + i % 2, 1 + (i // 2) % 2, 1 + (i // 3) % 2]
                       for i in range(20)], dtype=np.float32)
    bundle = SimpleNamespace(y=labels, texts=['fixture'] * 20, summary={'rows': 20},
                             groups=np.arange(20), rows=[dict(row_id=i, source_row=i+2, response_number=1)
                                                        for i in range(20)])
    folds = [dict(fold=i+1, validation=list(range(i*4, i*4+4)),
                  train=[j for j in range(20) if not i*4 <= j < i*4+4]) for i in range(5)]
    model_kwargs = {}
    if run in ('E35', 'E37', 'E38', 'E39', 'E40', 'E41', 'E42', 'E43', 'E44', 'E45', 'E46'):
        model_kwargs['rubric_vectors'] = torch.nn.functional.normalize(torch.randn(4, 1024), dim=1)
    ns.update(cfg=cfg, bundle=bundle, bge=torch.randn(20, 1024), output=tmp_path,
              manifest=dict(folds=folds, development=list(range(20)), split_sha256='fixture'),
              Engine=FixtureEngine, contexts_from_bundle=lambda b: None, release=lambda: None,
              make_model=lambda *a: ns['MultiTraitModel']('S3', Encoder(24, 768), s3_mlp_dropout=0., **model_kwargs))
    if real_engine:
        if run in ('E39','E40','E41','E42','E43','E44','E45','E46'):
            # One-token answers make softmax identically one and cannot train queries.
            bundle.texts = [f'TECHNICAL FIXTURE essay {i} contains several distinct response tokens.' for i in range(20)]
        if run in ('E43','E44'):
            bundle.texts = [f'TECHNICAL FIXTURE essay {i} has several tokens. Second sentence contains distinct words.\nFinal sentence ends here.' for i in range(20)]
        from transformers import RobertaConfig, RobertaModel
        from test_e6_three_input_notebook import ThreeTechnicalTokenizer
        for role in ('definition:contexts_from_bundle', 'definition:context_token_ids',
                     'definition:reference_context_positions', 'definition:pair_content_windows',
                     'definition:pair_batch_windows', 'definition:Engine'):
            exec(source[role], ns)
        cfg.update(roberta_max_length=32, roberta_overlap=4, context_max_tokens=12,
                   question_max_tokens=4, input_format='single_sequence',
                   roberta={'checkpoint': 'TECHNICAL_FIXTURE_ROBERTA'})
        for row in bundle.rows:
            row.update(question='TECHNICAL FIXTURE question', reference='TECHNICAL FIXTURE reference')
        vocabulary_size = 64
        if slow_tokenizer:
            from tokenizers import ByteLevelBPETokenizer
            from transformers import RobertaTokenizer, RobertaTokenizerFast
            folder=tmp_path/'local_bpe';folder.mkdir()
            trainer=ByteLevelBPETokenizer()
            trainer.train_from_iterator(bundle.texts+['TECHNICAL FIXTURE question reference Jawaban siswa: Soal:'],vocab_size=512,special_tokens=['<s>','<pad>','</s>','<unk>','<mask>'])
            trainer.save_model(str(folder))
            parameters=dict(vocab_file=str(folder/'vocab.json'),merges_file=str(folder/'merges.txt'))
            actual_slow=RobertaTokenizer(**parameters)
            actual_fast=RobertaTokenizerFast(**parameters)
            actual_slow._aes_reference_fast=actual_fast  # Existing reference-offset companion, local fixture only.
            vocabulary_size=len(actual_slow)
            cfg.update(roberta_max_length=96,context_max_tokens=48,question_max_tokens=12)
            ns['tokenizer']=lambda cfg,role,fast=False: actual_fast if fast else actual_slow
            assert not actual_slow.is_fast
            audit=ns['validate_development_offsets'](bundle.texts,list(range(20)),actual_slow)
            assert audit['offset_mode']=='converted_slow_local' and audit['answer_id_parity'] is True
        else:
            ns['tokenizer'] = lambda *args: ThreeTechnicalTokenizer()

        def transformer_model(*args):
            definition = RobertaConfig(vocab_size=vocabulary_size, hidden_size=768, num_hidden_layers=4,
                num_attention_heads=12, intermediate_size=16, max_position_embeddings=max(64,cfg['roberta_max_length']+4),
                pad_token_id=1, bos_token_id=0, eos_token_id=2,
                hidden_dropout_prob=0., attention_probs_dropout_prob=0.)
            return ns['MultiTraitModel']('S3', RobertaModel(definition, add_pooling_layer=False),
                                         s3_mlp_dropout=0., **model_kwargs)

        ns['make_model'] = transformer_model
    # Extract only embedded aggregate references, without reading private data/Drive.
    for line in source['prepare'].splitlines():
        if line.startswith(('E31_REFERENCE =', 'E31_FOLD_REFERENCE =', 'E28_REFERENCE =', 'E25_REFERENCE =', 'E35_REFERENCE =', 'E36_REFERENCE =', 'E35_FOLD_REFERENCE =', 'E36_FOLD_REFERENCE =', 'E37_REFERENCE =', 'E37_FOLD_REFERENCE =', 'E38_REFERENCE =', 'E38_FOLD_REFERENCE =', 'E39_REFERENCE =', 'E39_FOLD_REFERENCE =', 'E40_REFERENCE =', 'E40_FOLD_REFERENCE =', 'E41_REFERENCE =', 'E41_FOLD_REFERENCE =', 'E42_REFERENCE =', 'E42_FOLD_REFERENCE =', 'E43_REFERENCE =', 'E43_FOLD_REFERENCE =', 'E44_REFERENCE =', 'E44_FOLD_REFERENCE =')):
            exec(line, ns)
    if run=='E45' and not uses_moe:
        cfg.update(teacher_model='FIXTURE_NO_DOWNLOAD',teacher_revision='fixture',teacher_max_tokens=4096,
                   teacher_pairs_per_trait=4,teacher_min_confidence=.75,pairwise_weight=.02,
                   pairwise_temperature=.25,pairwise_every=2)
        class FakeTeacher:
            metadata={'model':'FIXTURE','resolved_commit':'fixture','device':'CPU','dtype':'float32'}
            def __init__(self,cfg):pass
            def score(self,prompt):
                record=json.loads(prompt.split('\n',1)[1])
                preference=record['jawaban_A']>record['jawaban_B']
                return {'status':'ok','p_A':.95 if preference else .05,'p_B':.05 if preference else .95,'tokens':20}
            def close(self):pass
        ns['teacher_data']={f['fold']:ns['prepare_teacher_fold'](bundle,f['train'],
            {name:'TECHNICAL rubric' for name,*_ in ns['TRAITS']},[name for name,*_ in ns['TRAITS']],
            cfg,cfg['seed']+f['fold'],tmp_path/f'teacher_fold_{f["fold"]}.json',FakeTeacher)
            for f in folds}
    for fold in range(1, 6):
        result = ns['run_validation_fold'](fold)
        ns['fold_results'][fold] = result
        assert ns['run_validation_fold'](fold) == result
        if run == 'E33':
            assert all(row['n'] == 4 for row in result['training']['gate_B'])
        assert result['training']['ema_updates_final'] > 0
    destination = tmp_path / f'Hasil_AES_Reset_{run}_Validasi_04_05.zip'
    tables = ns['export_validation'](destination, final=True)
    assert len(tables['Prediksi OOF A B']) == 40
    assert len(tables[f'{run} vs E31 per Trait']) == 16
    with zipfile.ZipFile(destination) as archive:
        assert archive.testzip() is None
        manifest = json.loads(archive.read(next(n for n in archive.namelist() if n.endswith('manifest.json'))))
        books = [name for name in archive.namelist() if name.endswith('.xlsx')]
        assert len(books) == 2
        assert len(manifest['workbooks']) == 2
        training = next(name for name in books if '05_Riwayat' in name)
        wb = ns['load_workbook'](io.BytesIO(archive.read(training)), read_only=True)
        metadata = dict(list(wb['Info'].values)[1:])
        assert metadata['test_dievaluasi'] is False
        if run == 'E33':
            rows = list(wb['Gate Validasi B'].values)
            assert len(rows) == 21
        else:
            assert 'Gate Validasi B' not in wb.sheetnames
        assert 'Diagnostik EMA' in wb.sheetnames
        if run in ('E36', 'E37', 'E38', 'E39', 'E40', 'E41', 'E42', 'E43', 'E44', 'E45', 'E46'):
            audit = list(wb['Runtime AMP'].values)
            assert len(audit) == 11
            assert all(dict(zip(audit[0], row))['amp_dtype'] == 'torch.float32' for row in audit[1:])
        if run == 'E39':
            assert len(list(wb['Pembagian LR'].values)) == 26
            assert len(tables['E39 vs E37 per Trait']) == 16
            assert len(tables['E39 vs E38 per Fold']) == 5
            assert len(tables['Performa per Kategori']) == 20
            assert all(r['context_query_norm'] > 0 for result in ns['fold_results'].values() for r in result['training']['rubric_B'])
        if run in ('E40','E41','E42','E43','E44','E45','E46'):
            assert len(tables[f'{run} vs E37 per Trait']) == 16
            assert len(tables[f'{run} vs E39 per Fold']) == 5
            assert len(list(wb['Loss Distribusi'].values)) == 11
            assert len(list(wb['Pembagian LR'].values)) == (31 if run in ('E43','E44') or uses_moe else 26)
            for result in ns['fold_results'].values():
                for row in result['training']['history']:
                    if run == 'E42':
                        assert np.isclose(row['train_ce_normalized'], row['ce_mekanik']/4)
                        assert all(row['ce_'+name] > 0 for name,*_ in ns['TRAITS'])
                    assert row['train_ce_normalized'] > 0
                    assert np.isclose(row['train_ce_contribution'], cfg['distribution_ce_weight']*row['train_ce_normalized'])
                    assert np.isclose(row['train_total_loss'], row['train_weighted_mse_scaled']+row['train_ce_contribution']+row.get('pair_loss_contribution',0))
            frame=tables['Prediksi OOF A B']
            for trait, _, low, high in ns['TRAITS']:
                assert frame[f'{trait}_prediksi_mentah'].between(low, high).all()
        if run in ('E43','E44'):
            assert len(tables[f'{run} vs E41 per Trait']) == 16
            assert len(tables[f'{run} vs E42 per Fold']) == 5
            assert len(list(wb['Diagnostik Jalur B'].values)) == 21
            assert len(list(wb['Scaler Fitur Fold'].values)) == 91
            assert len(list(wb['Audit Tokenizer Offset'].values)) == 6
            if slow_tokenizer:
                assert all(result['training']['tokenizer_offsets']['offset_mode']=='converted_slow_local' for result in ns['fold_results'].values())
            assert len(list(wb['Pembagian LR'].values)) == 31
            assert all((r['residual_norm'] == 0 if run=='E44' and r['trait']=='organisasi' else r['residual_norm'] > 0) for result in ns['fold_results'].values() for r in result['training']['trait_paths_B'])
            if run=='E44':
                assert len(list(wb['Aktivasi Residual B'].values))==21
                for result in ns['fold_results'].values():
                    rows=result['training']['residual_activations_B']
                    assert all(r['n']==4 and r['zero_hidden_n']==0 for r in rows)
                    assert next(r for r in rows if r['trait']=='organisasi')['residual_l2_mean']==0
                    assert all(r['ratio_l2_mean']>0 for r in rows if r['trait']!='organisasi')
            assert all(r['n_training']==16 for result in ns['fold_results'].values() for r in result['training']['surface_scaler'])
        if run=='E46':
            assert len(list(wb['Status Kontrol'].values))==6
            assert len(list(wb['Loss Pairwise'].values))==11
            assert len(tables['E46 vs E41 per Trait'])==16
            assert all(r['pair_loss_contribution']==0 and r['pair_updates']==0 for f in ns['fold_results'].values() for r in f['training']['history'])
        if run=='E45' and not uses_moe:
            assert len(list(wb['Audit Teacher'].values))==21
            assert len(list(wb['Runtime Teacher'].values))==6
            assert len(list(wb['Loss Pairwise'].values))==11
            assert len(tables['E45 vs E41 per Trait'])==16
            assert len(tables['E45 vs E44 per Fold'])==5
            assert all(r['pair_updates']>0 and r['pair_loss_contribution']>0 for f in ns['fold_results'].values() for r in f['training']['history'])
        if uses_moe:
            assert len(list(wb['MoE Validasi B'].values)) == 61
            assert len(tables['E45 vs E41 per Trait']) == 16
            assert len(tables['E45 vs E44 per Fold']) == 5
            assert 'Audit Teacher' not in wb.sheetnames
            assert all(row['n'] == 4 for result in ns['fold_results'].values() for row in result['training']['moe_B'])
        if run == 'E38':
            lr_rows = list(wb['Pembagian LR'].values)
            assert len(lr_rows) == 31
            assert len(tables['E38 vs E37 per Trait']) == 16
            assert len(tables['E38 vs E37 per Fold']) == 5
        if run in ('E35', 'E37', 'E38', 'E39', 'E40', 'E41', 'E42', 'E43', 'E44', 'E45', 'E46'):
            assert len(list(wb['Diagnostik Rubrik B'].values)) == 21
            assert all(row['residual_norm'] > 0 for result in ns['fold_results'].values() for row in result['training']['rubric_B'])
            assert len(tables['Ketepatan Kategori']) == 48
            assert len(tables['Akurasi Empat Trait']) == 12

    return ns

def test_five_fold_fit_ema_resume_and_excel_export(tmp_path):
    run_five_fold_fixture(tmp_path)
