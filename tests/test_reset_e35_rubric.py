"""Synthetic rubric/model fixtures only, never teacher descriptors or AES results."""
import ast
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from test_reset_e33_trait_gate import ROOT, FOLDER, E31, namespace, cells, run_five_fold_fixture

E35 = FOLDER / 'AES_Reset_E35_S3_PerTrait_EMA_RubricAttention.ipynb'


def test_rubric_branch_preserves_control_initialization_and_learns():
    torch.set_num_threads(1)
    old, new = namespace(E31), namespace(E35)
    vectors = torch.nn.functional.normalize(torch.arange(4096).reshape(4, 1024).float() + 1, dim=1)
    torch.manual_seed(44)
    control = old['MultiTraitModel']('S3', nn.Embedding(10, 768)).eval()
    state = torch.random.get_rng_state()
    torch.manual_seed(44)
    model = new['MultiTraitModel']('S3', nn.Embedding(10, 768), rubric_vectors=vectors).eval()
    assert torch.equal(state, torch.random.get_rng_state())
    assert sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in control.parameters()) == 508160
    for name, value in control.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)
    fusion = torch.randn(2, 1024)
    tokens = torch.randn(3, 7, 768)
    mapping = torch.tensor([0, 0, 1])
    q = torch.tensor([[True, False, False, False, False, False, False]] * 3)
    a = torch.tensor([[False, False, True, True, False, False, False]] * 3)
    for i in range(4):
        expected = control.head.trait_state(fusion, tokens, q, a, mapping, i)
        actual = model.head.trait_state(fusion, tokens, q, a, mapping, i, vectors[i])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # Once the zero-initialized residual learns, queries/keys can learn too.
    with torch.no_grad():
        for layer in model.head.rubric_residuals:
            layer.weight.normal_(0, .01)
    loss = sum(model.head.trait_state(fusion, tokens, q, a, mapping, i, vectors[i]).square().mean()
               for i in range(4))
    loss.backward()
    for p in list(model.head.rubric_queries.parameters()) + list(model.head.rubric_key.parameters()) + list(model.head.rubric_residuals.parameters()):
        assert p.grad is not None and p.grad.abs().sum() > 0
    # Organisation has no prompt branch: excluded tokens cannot enter rubric pooling.
    expected = model.head.trait_state(fusion, tokens, q, a, mapping, 1, vectors[1])
    changed = tokens.clone(); changed[~a] += 1000
    actual = model.head.trait_state(fusion, changed, q, a, mapping, 1, vectors[1])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    bad = torch.zeros_like(a)
    with pytest.raises(ValueError, match='token jawaban'):
        model.head.trait_state(fusion, tokens, q, bad, mapping, 1, vectors[1])


def test_empty_rubric_rejected_and_text_identity_changes():
    ns = namespace(E35)
    source = cells(E35)
    exec(source['dataset_definitions'], ns)
    validation = source['rubric_validation'].split('RUBRIC_SAVED_PATH =')[0]
    exec(validation, ns)
    read = ns['read_rubric_descriptors']
    with pytest.raises(ValueError):
        read('', '', {})
    with pytest.raises(ValueError):
        read('', 'TECHNICAL FIXTURE', dict.fromkeys(['isi', 'organisasi', 'kebahasaan', 'mekanik'], ''))
    texts = {name: 'TECHNICAL FIXTURE ' + name for name, *_ in ns['TRAITS']}
    _, first = read('', 'TECHNICAL FIXTURE', texts)
    texts['isi'] += ' changed'
    _, second = read('', 'TECHNICAL FIXTURE', texts)
    assert first != second


def test_blank_colab_settings_prompt_once_and_reuse_private_drive(tmp_path):
    ns, source = namespace(E35), cells(E35)
    exec(source['dataset_definitions'], ns)
    exec(source['rubric_settings'], ns)
    prompts = []
    responses = iter(['TECHNICAL FIXTURE SOURCE', 'TECHNICAL FIXTURE isi', 'SELESAI',
                      'TECHNICAL FIXTURE organisasi', 'SELESAI',
                      'TECHNICAL FIXTURE kebahasaan line one', 'line two', 'SELESAI',
                      'TECHNICAL FIXTURE mekanik', 'SELESAI'])

    def ask(prompt):
        prompts.append(prompt)
        return next(responses)

    ns.update(IN_COLAB=True, DRIVE_MOUNT=tmp_path,
              sys=SimpleNamespace(modules={'google.colab': True}, stdin=None), input=ask)
    # Execute the exact cell that failed in the user's screenshot, with blank settings.
    exec(source['rubric_validation'], ns)
    first = ns['RUBRIC_DESCRIPTOR_SHA256']
    saved = tmp_path / 'MyDrive/AES/rubrics/Rubrik_AES_SemiFinal_E35.json'
    assert saved.exists()
    assert json.loads(saved.read_text())['traits']['kebahasaan'].endswith('line one\nline two')
    assert len(prompts) == 10
    exec(source['rubric_validation'], ns)
    assert len(prompts) == 10
    assert ns['RUBRIC_DESCRIPTOR_SHA256'] == first
    assert ns['RUBRIC_SOURCE'] == '' and all(v == '' for v in ns['RUBRIC_TEXTS'].values())
    # New explicit rubric input keeps the previous version and updates latest.
    changed = {**ns['rubric_texts'], 'isi': 'CHANGED TECHNICAL FIXTURE'}
    _, second = ns['resolve_rubric_input']('', 'TECHNICAL FIXTURE SOURCE', changed, saved)
    assert first != second
    assert len(list(saved.parent.glob('Rubrik_AES_SemiFinal_E35_*.json'))) == 2


def test_missing_noninteractive_rubric_still_fails_clearly(tmp_path):
    ns, source = namespace(E35), cells(E35)
    exec(source['dataset_definitions'], ns)
    exec(source['rubric_validation'].split('RUBRIC_SAVED_PATH =')[0], ns)
    ns['sys'] = SimpleNamespace(modules={}, stdin=SimpleNamespace(isatty=lambda: False))
    blank = {name: '' for name, *_ in ns['TRAITS']}
    with pytest.raises(ValueError, match='Rubrik belum tersedia'):
        ns['resolve_rubric_input']('', '', blank, tmp_path / 'missing.json')
    bad = tmp_path / 'bad.json'; bad.write_text('[]')
    with pytest.raises(ValueError, match='berupa objek'):
        ns['resolve_rubric_input'](bad, '', blank, tmp_path / 'latest.json')
    assert bad.read_text() == '[]'


def test_recipe_identity_and_clean_standalone_notebook():
    source, control = cells(E35), cells(E31)
    for role in ['definition:fit', 'definition:Engine', 'definition:make_split', 'metrics',
                 'hyperparameters', 'definition:optimizer_groups']:
        assert source[role] == control[role]
    order = list(source)
    assert order.index('rubric_validation') < order.index('prepare') < order.index('bge_execute') < order.index('fold_1')
    n = json.loads(E35.read_text());fp = n['metadata']['aes_standalone']['code_sha256'];code = []
    for c in n['cells']:
        if c['cell_type'] == 'code':
            ast.parse(c['source'])
            assert c['outputs'] == [] and c['execution_count'] is None
            code.append(c['source'].replace(fp, '__RESET_E35_CODE_SHA256__'))
    assert hashlib.sha256('\n'.join(code).encode()).hexdigest() == fp
    assert E35.read_bytes() == (ROOT / 'eksperimen/03_tiga_input_multi_trait/notebooks' / E35.name).read_bytes()


def test_five_fold_ema_cache_and_complete_export(tmp_path):
    run_five_fold_fixture(tmp_path, E35)


def test_rubric_embedding_cache_identity_and_corruption(tmp_path):
    ns, source = namespace(E35), cells(E35)
    for role in ['dataset_definitions', 'definition:bge_features']:
        exec(source[role], ns)
    calls = []

    class BGE(nn.Embedding):
        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(last_hidden_state=super().forward(input_ids))

    def encoder(cfg, role):
        calls.append(role)
        return BGE(8, 1024).requires_grad_(False)

    class Tokenizer:
        def __call__(self, texts, **kwargs):
            return {'input_ids': torch.tensor([[i+1, 2, 3] for i in range(len(texts))])}

    ns.update(encoder=encoder, tokenizer=lambda *args: Tokenizer(), device_name=lambda cfg: 'cpu', release=lambda: None)
    cfg = {'bge': {'checkpoint': 'TECHNICAL_FIXTURE_ONLY', 'revision': 'fixture'},
           'rubric_descriptors_sha256': 'fixture-A', 'output': str(tmp_path), 'bge_max_length': 8192}
    texts = {name: 'TECHNICAL_FIXTURE_ONLY ' + name for name, *_ in ns['TRAITS']}
    original = ns['rubric_bge_features'](texts, cfg, tmp_path)
    restored = ns['rubric_bge_features'](texts, cfg, tmp_path)
    torch.testing.assert_close(original, restored, rtol=0, atol=0)
    assert calls == ['bge']
    ns['rubric_bge_features'](texts, {**cfg, 'rubric_descriptors_sha256': 'fixture-B'}, tmp_path)
    assert calls == ['bge', 'bge']
    for path in (tmp_path / 'cache').glob('*.npz'):
        path.write_bytes(b'CORRUPTED TECHNICAL FIXTURE')
    with pytest.raises(ValueError, match='checksum'):
        ns['rubric_bge_features'](texts, cfg, tmp_path)
