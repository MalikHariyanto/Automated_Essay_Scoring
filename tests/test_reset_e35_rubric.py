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


def test_blank_colab_settings_upload_once_and_reuse_private_drive(tmp_path, monkeypatch):
    import sys
    from types import ModuleType
    ns, source = namespace(E35), cells(E35)
    exec(source['dataset_definitions'], ns)
    exec(source['rubric_settings'], ns)
    calls = []
    texts = {name: 'TECHNICAL FIXTURE ' + name for name, *_ in ns['TRAITS']}
    selected = {'rubrik_guru_fixture.json': json.dumps({'traits': texts}).encode()}

    def upload():
        calls.append(True)
        return selected

    module = ModuleType('google.colab')
    module.files = SimpleNamespace(upload=upload)
    monkeypatch.setitem(sys.modules, 'google.colab', module)
    ns.update(IN_COLAB=True, DRIVE_MOUNT=tmp_path)
    # Exact blank-settings cell uses files.upload, never asks for a document name.
    exec(source['rubric_validation'], ns)
    first = ns['RUBRIC_DESCRIPTOR_SHA256']
    saved = tmp_path / 'MyDrive/AES/rubrics/Rubrik_AES_SemiFinal_E35.json'
    assert saved.exists()
    record = json.loads(saved.read_text())
    assert record['traits'] == texts
    assert record['uploaded_file'] == 'rubrik_guru_fixture.json'
    assert 'rubrik_guru_fixture.json' in record['source']
    assert len(calls) == 1
    exec(source['rubric_validation'], ns)
    assert len(calls) == 1
    assert ns['RUBRIC_DESCRIPTOR_SHA256'] == first
    texts['isi'] = 'CHANGED TECHNICAL FIXTURE'
    selected['rubrik_guru_fixture.json'] = json.dumps({'traits': texts}).encode()
    ns['FORCE_RUBRIC_UPLOAD'] = True
    exec(source['rubric_validation'], ns)
    assert len(calls) == 2
    assert ns['RUBRIC_DESCRIPTOR_SHA256'] != first
    assert len(list(saved.parent.glob('Rubrik_AES_SemiFinal_E35_*.json'))) == 2
    assert len(list((saved.parent / 'uploads').glob('*/*.json'))) == 2
    assert 'SELESAI' not in source['rubric_validation']


def test_file_extractors_and_mapping_are_used_without_inventing_text(tmp_path):
    import io
    import zipfile
    from openpyxl import Workbook
    ns, source = namespace(E35), cells(E35)
    exec(source['dataset_definitions'], ns)
    exec(source['rubric_validation'].split('RUBRIC_SAVED_PATH =')[0], ns)
    original = 'Isi: TECHNICAL FIXTURE isi\nOrganisasi: TECHNICAL FIXTURE organisasi\nKebahasaan: TECHNICAL FIXTURE bahasa\nMekanik: TECHNICAL FIXTURE mekanik'
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w') as z:
        z.writestr('word/document.xml', '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>' + ''.join('<w:p><w:r><w:t>' + line + '</w:t></w:r></w:p>' for line in original.splitlines()) + '</w:body></w:document>')
    assert ns['rubric_file_text']('rubrik.docx', stream.getvalue()) == original
    book = Workbook(); sheet = book.active
    for line in original.splitlines():
        sheet.append(line.split(': '))
    xlsx = io.BytesIO(); book.save(xlsx)
    assert all(ns['split_rubric_sections'](ns['rubric_file_text']('rubrik.xlsx', xlsx.getvalue())).values())
    reviews = []

    def review(sections, extracted, filename):
        reviews.append(filename)
        assert extracted == original
        assert all(sections.values())
        return sections

    result, identity = ns['resolve_rubric_input']('', '', {}, tmp_path / 'latest.json',
        upload=lambda: {'../rubrik_fixture.txt': original.encode()}, review=review)
    assert reviews == ['rubrik_fixture.txt']
    assert result == ns['split_rubric_sections'](original)
    assert len(identity) == 64
    assert not (tmp_path / 'rubrik_fixture.txt').exists()
    with pytest.raises(ValueError, match='tepat satu'):
        ns['resolve_rubric_input']('', '', {}, tmp_path / 'absent.json', upload=lambda: {})


def test_missing_colab_and_invalid_file_fail_clearly(tmp_path):
    ns, source = namespace(E35), cells(E35)
    exec(source['dataset_definitions'], ns)
    exec(source['rubric_validation'].split('RUBRIC_SAVED_PATH =')[0], ns)
    ns['sys'] = SimpleNamespace(modules={})
    with pytest.raises(ValueError, match='Google Colab'):
        ns['resolve_rubric_input']('', '', {}, tmp_path / 'missing.json')
    bad = tmp_path / 'bad.json'; bad.write_text('[]')
    with pytest.raises(ValueError, match='berupa objek'):
        ns['resolve_rubric_input'](bad, '', {}, tmp_path / 'latest.json')
    assert bad.read_text() == '[]'


def test_pdf_text_and_scan_detection():
    import io
    pdf = pytest.importorskip('pypdf')
    from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject
    ns, source = namespace(E35), cells(E35)
    exec(source['rubric_validation'].split('RUBRIC_SAVED_PATH =')[0], ns)
    writer = pdf.PdfWriter(); page = writer.add_blank_page(width=300, height=300)
    font = DictionaryObject({NameObject('/Type'): NameObject('/Font'),
                             NameObject('/Subtype'): NameObject('/Type1'), NameObject('/BaseFont'): NameObject('/Helvetica')})
    page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({NameObject('/F1'): font})})
    content = DecodedStreamObject()
    content.set_data(b'BT /F1 12 Tf 20 250 Td (Isi: FIXTURE) Tj 0 -14 Td (Organisasi: FIXTURE) Tj 0 -14 Td (Kebahasaan: FIXTURE) Tj 0 -14 Td (Mekanik: FIXTURE) Tj ET')
    page[NameObject('/Contents')] = writer._add_object(content)
    stream = io.BytesIO(); writer.write(stream)
    extracted = ns['rubric_file_text']('rubrik_fixture.pdf', stream.getvalue())
    assert all(ns['split_rubric_sections'](extracted).values())
    blank = pdf.PdfWriter(); blank.add_blank_page(width=300, height=300)
    stream = io.BytesIO(); blank.write(stream)
    with pytest.raises(ValueError, match='scan'):
        ns['rubric_file_text']('blank_fixture.pdf', stream.getvalue())


def test_legacy_typed_cache_requires_file_upload(tmp_path):
    ns, source = namespace(E35), cells(E35)
    exec(source['dataset_definitions'], ns)
    exec(source['rubric_validation'].split('RUBRIC_SAVED_PATH =')[0], ns)
    texts = {name: 'TECHNICAL FIXTURE ' + name for name, *_ in ns['TRAITS']}
    saved = tmp_path / 'latest.json'
    saved.write_text(json.dumps({'source': 'OLD TYPED FIXTURE', 'traits': texts}))
    calls = []

    def upload():
        calls.append(True)
        return {'new_fixture.json': json.dumps({'traits': texts}).encode()}

    ns['resolve_rubric_input']('', '', {}, saved, upload=upload)
    assert calls == [True]
    assert json.loads(saved.read_text())['uploaded_file'] == 'new_fixture.json'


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
