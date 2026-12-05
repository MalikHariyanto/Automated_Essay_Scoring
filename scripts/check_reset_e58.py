"""Technical E58 anchored-LRO checks with tiny synthetic encoders, never research results.

Run with torch/transformers/nbformat installed. --public-inputs also verifies
the pinned public XLSX inputs and exact E48 split without loading model weights.
"""
import argparse
import ast
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
NAME = 'AES_Reset_E58_S3_E48_Anchored_LRO_Org_Lang.ipynb'


def load_definitions():
    import nbformat
    path = ROOT/'notebooks/multitrait_reset'/NAME
    notebook = json.loads(path.read_text())
    nbformat.validate(nbformat.from_dict(notebook))
    assert path.read_bytes() == (ROOT/'eksperimen/03_tiga_input_multi_trait/notebooks'/NAME).read_bytes()
    fp = notebook['metadata']['aes_standalone']['code_sha256']
    code = '\n'.join(''.join(c['source']).replace(fp, '__E58_NOTEBOOK_CODE_SHA256__')
                     for c in notebook['cells'] if c['cell_type'] == 'code')
    assert hashlib.sha256(code.encode()).hexdigest() == fp
    execute = {'imports', 'base_settings', 'serialization', 'input_helper', 'data_definitions',
               'rubric_definitions', 'split_definitions', 'paired_tokenization',
               'encoder_helpers', 'rubric_embedding_helper',
               'scalar_mix', 'trait_heads', 'base_model', 'fusion_e48', 'lro_model', 'engine',
               'ema_and_optimizer', 'e48_optimizer', 'base_metrics', 'normalized_metrics',
               'lro_objective', 'training_batch', 'training_loop', 'fit_cache',
               'cv_function', 'selection_lock_helpers', 'final_test_helper', 'excel_helpers',
               'prediction_helpers', 'evaluation_tables', 'zip_helper', 'download_helper'}
    ns = {'__name__': 'e58_technical_check'}
    roles = {}
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        assert cell['outputs'] == [] and cell['execution_count'] is None
        source = ''.join(cell['source'])
        ast.parse(source)
        role = cell['metadata']['aes_multitrait_role']
        assert role not in roles
        roles[role] = source
        if role in execute:
            exec(compile(source, role, 'exec'), ns)
    assert len([c for c in notebook['cells'] if c['cell_type'] == 'markdown'
                and any(line.startswith('## ') for line in c['source'])
                and 'proses-' in ''.join(c['source'])]) == 24
    assert roles['run_cv'].count('run_e58_cv(') == 1
    assert roles['final_refit_test'].count('final_e58_test(') == 1
    assert "DEVICE = 'auto'" in roles['base_settings']
    assert 'drive.mount' not in '\n'.join(roles.values())
    assert 'optuna' not in roles['dependency_setup'].lower()
    assert 'e54_recipes' not in '\n'.join(roles.values())
    node = next(n for n in ast.parse(roles['prepare']).body
                if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id == 'E48_CONTROL_CFG')
    base = ast.literal_eval(node.value)
    parent = json.loads((ROOT/'eksperimen/03_tiga_input_multi_trait/output/checkpoints/E48.json').read_text())
    control = next(r['config'] for r in parent['candidate_configurations'] if r['candidate'] == 'E48_00_control')
    assert base == {k: v for k, v in control.items() if k != 'optuna_version'}
    print('PASS: schema, fingerprint, 24 sections, one S3 recipe, auto device, exact E48 control configuration.')
    return ns, base, roles


def run_checks(public_inputs=False):
    with tempfile.TemporaryDirectory(prefix='e58_technical_') as temporary:
        root = Path(temporary)
        os.environ['HF_HOME'] = str(root/'hf_cache')
        os.environ['MPLCONFIGDIR'] = str(root/'matplotlib_cache')
        ns, base, roles = load_definitions()
        torch, np = ns['torch'], ns['np']
        torch.set_num_threads(2)

        def raises(fn):
            try:
                fn()
            except (ValueError, RuntimeError, AssertionError):
                return
            raise AssertionError('Invalid data/cache/selection was accepted')

        if public_inputs:
            ns['INPUT_DIR'] = root/'inputs'
            ns['INPUT_DIR'].mkdir()
            ns['DATASET_PATH'] = ns['RUBRIC_PATH'] = ''
            exec(roles['download_inputs'], ns)
            data = ns['read_joint_data'](ns['dataset_path'], ns['DATASET_SHA256'])
            split = ns['make_joint_split'](data)
            assert split['split_sha256'] == '180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc'
            assert len(split['development']) == 2148 and len(split['test']) == 540
            texts = ns['rubric_excel_descriptors'](ns['rubric_path'].read_bytes())
            _, rubhash = ns['read_rubric_descriptors'](
                None, 'Rubrik guru unggahan; SHA256:'+ns['digest'](ns['rubric_path']), texts)
            assert rubhash == base['rubric_descriptors_sha256']
            bad = root/'tampered.xlsx'
            bad.write_bytes(b'wrong')
            raises(lambda: ns['e58_public_input'](str(bad), 'dataset.xlsx', 'unused', ns['DATASET_SHA256']))
            print('PASS: GitHub input SHA256, exact 2688-row data, locked E48 split/folds and rubric; tampering rejected.')

        class TinyEncoder(torch.nn.Module):
            def __init__(self, width=768):
                super().__init__()
                self.embedding = torch.nn.Embedding(256, width)
                self.scale = torch.nn.Parameter(torch.ones(width))
                self.dropout = torch.nn.Dropout(.15)
                self.config = SimpleNamespace(hidden_size=width, num_hidden_layers=4)

            def forward(self, input_ids, attention_mask=None, **kwargs):
                embedded = self.embedding(input_ids)
                mask = attention_mask.unsqueeze(-1)
                pooled = (embedded*mask).sum(1)/mask.sum(1)
                hidden = tuple(self.dropout(embedded + (i+1)*.1*pooled[:, None]*self.scale)
                               for i in range(4))
                return SimpleNamespace(last_hidden_state=hidden[-1], hidden_states=(embedded, *hidden))

        class TinyTokenizer:
            padding_side = 'right'

            def encode(self, text, add_special_tokens=False):
                values = [4 + int(hashlib.sha256(w.encode()).hexdigest()[:4], 16) % 250
                          for w in text.split()]
                return self.build_inputs_with_special_tokens(values) if add_special_tokens else values

            def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False, **kwargs):
                import re
                if isinstance(text, list):
                    return self.pad([{'input_ids': self.encode(t, True),
                                      'attention_mask': [1]*len(self.encode(t, True))} for t in text])
                result = {'input_ids': self.encode(text, add_special_tokens)}
                if return_offsets_mapping:
                    result['offset_mapping'] = [m.span() for m in re.finditer(r'\S+', text)]
                return result

            def num_special_tokens_to_add(self, pair=False):
                return 4 if pair else 2

            def build_inputs_with_special_tokens(self, first, second=None):
                if second is None:
                    return [0, *first, 2]
                return [0, *first, 2, 2, *second, 2]

            def pad(self, chunks, padding=True, return_tensors='pt'):
                width = max(len(c['input_ids']) for c in chunks)
                return {k: torch.tensor([c[k] + [1 if k == 'input_ids' else 0]*(width-len(c[k]))
                                         for c in chunks]) for k in ['input_ids', 'attention_mask']}

        def tiny_encoder(cfg, role):
            result = TinyEncoder(768 if role == 'roberta' else 1024)
            return result.requires_grad_(role == 'roberta')

        ns['encoder'] = tiny_encoder
        ns['tokenizer'] = lambda *args, **kwargs: TinyTokenizer()
        cfg = ns['config']({**base, 'device': 'auto', 'scenario': 'S3', 'candidate': 'E58_S3_Anchored_LRO_Org_Lang',
                            'output': str(root/'cache'), 'epochs': 1,
                            'effective_batch': 8, 'micro_batch': 1,
                            'roberta_max_length': 64, 'bge_max_length': 128,
                            'roberta_overlap': 4, 'bge_overlap': 4,
                            'context_max_tokens': 16, 'question_max_tokens': 8,
                            'lro_weight': .1, 'lro_epsilon': 1e-6,
                            'selection_criterion': 'minimum pooled normalized RMSE five outputs; E48 checkpoint rule'})
        rows, labels = [], []
        for student in range(7):
            for question in range(1, 11):
                rows.append({'row_id': f'fixture-{student}-{question}', 'student': f'fixture-{student}',
                             'school': 'fixture-school', 'response_number': str(question),
                             'question': f'Pertanyaan tema {question}', 'reference': f'Referensi pokok {question}',
                             'text': f'Jawaban murid {student} kalimat {question}',
                             'raw_text': f'Jawaban murid {student} kalimat {question}'})
                labels.append([1+(student+question)%4, 1+(student+question)%2,
                               1+(student+question//2)%2, 1+(student+question//3)%2])
        labels = np.asarray(labels, np.float32)
        bundle = ns['Bundle'](rows, labels, np.repeat(np.arange(7), 10), 'synthetic_fixture_only',
                              {'excluded_zero_answers': [], 'students_retained': 7})
        split = ns['make_joint_split'](bundle)
        cfg['development_indices'] = split['development']
        torch.manual_seed(12)
        bge = torch.nn.functional.normalize(torch.randn(70,1024),dim=1)
        rubric = torch.nn.functional.normalize(torch.randn(4, 1024), dim=1)

        # Same parameters/initialization/predictions as the actual E48 architecture.
        ns['seed_everything'](44)
        original = ns['FusionJoint'](tiny_encoder(cfg, 'roberta'), cfg, rubric)
        ns['seed_everything'](44)
        model = ns['make_joint_model'](cfg, rubric)
        assert set(dict(model.named_parameters())) == set(dict(original.named_parameters()))
        for name, value in original.state_dict().items():
            assert torch.equal(value, model.state_dict()[name]), name
        engine = ns['JointEngine'](model,bundle,bge,cfg)
        ids = split['folds'][0]['train'][:4]
        original_engine = ns['JointEngine'](original,bundle,bge,cfg,engine.tok)
        ns['seed_everything'](75)
        expected = original_engine.forward(ids)
        ns['seed_everything'](75)
        actual, specific, anchor = engine.forward(ids,return_lro=True)
        assert torch.equal(expected,actual)
        assert not anchor.requires_grad
        assert torch.allclose(anchor.norm(dim=-1),torch.ones(len(ids)),atol=1e-5)
        projection = model.lro_fixed_projection
        assert torch.allclose(projection@projection.T,torch.eye(64),atol=2e-6)
        assert 'lro_fixed_projection' not in dict(model.named_parameters())
        raises(lambda: engine.forward(split['test'][:1],return_lro=True))
        print('PASS: fixed orthonormal anchor, no added trainable parameters, exact E48 initialization/predictions; TEST LRO rejected.')

        # The local objective is orthogonal at zero and maximal when parallel;
        # a zero anchor/residual is rejected rather than accepted as a solution.
        shared=torch.zeros(3,64);shared[:,0]=1
        orth=torch.zeros(3,2,64);orth[:,:,1]=1
        zero,stats=ns['lro_objective'](shared[:,None,:]+orth,shared)
        assert zero.item()==0
        parallel,_=ns['lro_objective'](2*shared[:,None,:].expand(-1,2,-1),shared)
        assert torch.allclose(parallel,torch.tensor(1.))
        raises(lambda: ns['lro_objective'](orth,torch.zeros_like(shared)))
        raises(lambda: ns['lro_objective'](shared[:,None,:].expand(-1,2,-1),shared))
        leaf=torch.randn(3,2,64,requires_grad=True)
        detached_shared=shared.clone().requires_grad_()
        obj,_=ns['lro_objective'](leaf,detached_shared)
        obj.backward()
        assert leaf.grad.abs().sum()>0 and detached_shared.grad is None
        print('PASS: LRO geometry, finite nonzero gradients, stop-gradient shared, trivial zero branch/residual rejection.')

        # Only selected trait maps receive the direct penalty. Shared encoder and
        # BGE projection receive gradients through those real scoring maps.
        model.train();model.zero_grad(set_to_none=True)
        _,states,common=engine.forward(ids,return_lro=True)
        penalty,_=ns['lro_objective'](states,common)
        penalty.backward()
        grads={n:p.grad.detach().clone() for n,p in model.named_parameters() if p.grad is not None}
        assert any(n.startswith('roberta.') and g.abs().sum()>0 for n,g in grads.items())
        assert any(n.startswith('projection.') and g.abs().sum()>0 for n,g in grads.items())
        for trait in ['organisasi','kebahasaan']:
            assert grads['head.heads.'+trait+'.0.weight'].abs().sum()>0
        assert not any(n.startswith(('head.heads.isi.','head.heads.mekanik.','total_head.')) for n in grads)

        # Streaming backward equals retained autograd for the same microbatch
        # forward sequence, including dropout and an uneven final tail.
        weights=ns['organization_loss_weights'](bundle.y[split['folds'][0]['train'],1],1.2)
        weights=[r['bobot_loss'] for r in weights]
        for selected in [ids,ids[:1],ids[:3]]:
            model.zero_grad(set_to_none=True);ns['seed_everything'](101)
            direct=0
            for i in selected:
                prediction,states,common=engine.forward([i],return_lro=True)
                raw=torch.as_tensor(ns['raw_joint_targets'](bundle,[i]))
                target=(raw-torch.tensor(ns['JOINT_MIN']))/torch.tensor(ns['JOINT_SPAN'])
                base_loss,_,_=ns['joint_loss'](prediction,target,raw,cfg,weights)
                penalty,_=ns['lro_objective'](states,common)
                direct=direct+(base_loss+cfg['lro_weight']*penalty)/len(selected)
            direct.backward()
            direct_grads={n:p.grad.clone() for n,p in model.named_parameters() if p.grad is not None}
            direct_rng=torch.random.get_rng_state().clone()
            model.zero_grad(set_to_none=True);ns['seed_everything'](101)
            scaler=torch.amp.GradScaler('cuda',enabled=False)
            streamed,_,_=ns['e58_training_batch'](engine,selected,bundle,cfg,weights,torch.float32,False,scaler)
            assert torch.allclose(direct,streamed,rtol=1e-6,atol=1e-7)
            assert torch.equal(direct_rng,torch.random.get_rng_state())
            for name,parameter in model.named_parameters():
                if name in direct_grads:
                    assert torch.allclose(parameter.grad,direct_grads[name],rtol=3e-4,atol=2e-6),name
        del original,original_engine,model,engine,direct_grads,grads,direct,streamed
        print('PASS: direct target-only LRO gradients, encoder/projection gradient path; streaming effective-batch/dropout parity, singleton and uneven tails.')

        # Range scaling and no fake values for undefined correlations.
        r = ns['report_metric'](np.array([1., 4.]), np.array([1.3, 3.7]), 1, 4)
        assert abs(r['RMSE_raw']-.3) < 1e-12 and abs(r['RMSE']-.1) < 1e-12
        assert abs(r['MAE']-.1) < 1e-12
        ns['dump'](root/'null_metrics.json', {'undefined': float('nan')})
        assert json.loads((root/'null_metrics.json').read_text()) == {'undefined': None}

        # A true 5CV + 1refit + 1TEST path on small synthetic encoders, plus resume/export.
        training_calls, testing_calls = [], []
        fit = ns['train_joint']

        def counted_fit(*args, **kwargs):
            training_calls.append(1)
            return fit(*args, **kwargs)

        ns['train_joint'] = counted_fit
        predict = ns['JointEngine'].predict

        def counted_predict(self, indices):
            if list(indices) == split['test']:
                testing_calls.append(1)
            return predict(self, indices)

        ns['JointEngine'].predict = counted_predict
        output = root/'run'
        output.mkdir()
        result = ns['run_e58_cv'](bundle, split, bge, cfg, rubric, output)
        assert len(training_calls) == 5
        seal = ns['lock_e58'](result, split, output)
        values = ns['final_e58_test'](bundle, split, bge, result, rubric, output, seal)
        assert len(training_calls) == 6 and len(testing_calls) == 1
        again = ns['final_e58_test'](bundle, split, bge, result, rubric, output, seal)
        assert np.array_equal(values, again) and len(training_calls) == 6 and len(testing_calls) == 1
        ns['run_e58_cv'](bundle, split, bge, cfg, rubric, output)
        assert len(training_calls) == 6
        table4, table5, meta = ns['e58_report'](bundle, split, result, seal, output, values)
        assert len(table5['Riwayat CV']) == 5 and len(table5['Riwayat Refit']) == 1
        assert len(table5['Riwayat Testing']) == 1
        assert len(table4['Prediksi per Jawaban']) == len(bundle.rows)
        assert set(table4['Prediksi per Jawaban'].stage) == {'OOF', 'TEST'}
        archive = ns['package_e58_results'](table4, table5, meta, result, output)
        import zipfile
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None and len(z.namelist()) == 8
            assert len([n for n in z.namelist() if n.endswith('.xlsx')]) == 2
        calls = []
        fake_colab = ModuleType('google.colab')
        fake_colab.files = SimpleNamespace(download=lambda p: calls.append(p))
        old = sys.modules.get('google.colab')
        sys.modules['google.colab'] = fake_colab
        try:
            ns['download_e58_result'](archive)
        finally:
            if old is None:
                del sys.modules['google.colab']
            else:
                sys.modules['google.colab'] = old
        assert calls == [str(archive.resolve())]
        old_value = result['prediction'][0, 0]
        result['prediction'][0, 0] += .01
        raises(lambda: ns['verify_e58_seal'](result, split, output, seal))
        result['prediction'][0, 0] = old_value
        path = output/cfg['candidate']/'fold_1'/'validation.npz'
        saved = path.read_bytes()
        path.write_bytes(saved+b'changed')
        part = split['folds'][0]
        raises(lambda: ns['cached_fit'](path.parent, bundle, part['train'], part['validation'],
                                       bge, cfg, rubric, cfg['epochs'], cfg['seed']+1))
        print('PASS: synthetic 5CV+1refit+1TEST, EMA/checkpoint, resume without retraining, normalized Excel counts, ZIP CRC/hash, auto-download call, tamper rejection.')
        print('NOTE: these are CPU software checks using synthetic tiny encoders; no E58 research/GPU result is claimed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--public-inputs', action='store_true')
    args = parser.parse_args()
    run_checks(args.public_inputs)
