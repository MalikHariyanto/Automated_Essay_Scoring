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
    assert ns['FORCE_RUBRIC_UPLOAD'] is True
    saved = tmp_path / 'MyDrive/AES/rubrics/Rubrik_AES_SemiFinal_E35.json'
    saved.parent.mkdir(parents=True)
    saved.write_text(json.dumps({'source': 'OLD TECHNICAL FIXTURE', 'traits': texts,
        'uploaded_file': 'old_fixture.json', 'uploaded_file_sha256': 'old-fixture',
        'parser_policy': 'rubrik_sheet_only_v2'}))
    # Exact blank-settings cell uses files.upload, never asks for a document name.
    exec(source['rubric_validation'], ns)
    first = ns['RUBRIC_DESCRIPTOR_SHA256']
    assert saved.exists()
    record = json.loads(saved.read_text())
    assert record['traits'] == texts
    assert record['uploaded_file'] == 'rubrik_guru_fixture.json'
    assert 'rubrik_guru_fixture.json' in record['source']
    assert len(calls) == 1
    ns['FORCE_RUBRIC_UPLOAD'] = False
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
    book = Workbook(); sheet = book.active; sheet.title = 'Rubrik'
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
                 'hyperparameters', 'definition:optimizer_groups', 'bge_execute']:
        assert source[role] == control[role]
    order = list(source)
    assert order.index('rubric_validation') < order.index('prepare') < order.index('bge_execute') < order.index('fold_1')
    assert order.index('bge_execute') < order.index('rubric_bge_execute') < order.index('fold_1')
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


def test_real_engine_transformer_four_layers_through_five_folds(tmp_path):
    run_five_fold_fixture(tmp_path, E35, real_engine=True)


def test_excel_rubric_only_never_imports_student_sheets(tmp_path):
    import io
    from openpyxl import Workbook
    ns, source = namespace(E35), cells(E35)
    exec(source['dataset_definitions'], ns)
    exec(source['rubric_validation'].split('RUBRIC_SAVED_PATH =')[0], ns)
    book = Workbook(); book.active.title = 'Jawaban'
    book.active.append(['PRIVATE STUDENT SENTINEL', 'PRIVATE SCORE SENTINEL'])
    sheet = book.create_sheet('Rubrik'); sheet.append(['Aspek', 'Skor', 'Deskriptor'])
    for i, label in enumerate(['1. ISI (Content)', '2. ORGANISASI/KOHERENSI',
                               '3. TATA BAHASA (Grammar)', '4. MEKANIK/EJAAN (Mechanics)']):
        sheet.append([label, 'maks. 4' if i == 0 else 'maks. 2', None])
        for score in reversed(range(5 if i == 0 else 3)):
            sheet.append([None, score, f'TECHNICAL CRITERION {i}-{score}'])
    sheet.append(['TOTAL PER SOAL', 10, 'NOT A TRAIT DESCRIPTOR'])
    book.create_sheet('Per Soal').append(['ANOTHER PRIVATE SENTINEL'])
    stream = io.BytesIO(); book.save(stream)
    texts, _ = ns['resolve_rubric_input']('', '', {}, tmp_path / 'latest.json',
        upload=lambda: {'fixture_original.xlsx': stream.getvalue()},
        review=lambda *args: pytest.fail('Structured Excel must not open a mapping form'))
    result = '\n'.join(texts.values())
    assert 'PRIVATE' not in result and 'NOT A TRAIT' not in result
    assert sum(text.count('TECHNICAL CRITERION') for text in texts.values()) == 14
    assert 'Skor 0:' in texts['isi']
    assert ns['rubric_file_text']('fixture.xlsx', stream.getvalue()).find('PRIVATE') == -1
    latest = tmp_path / 'latest.json'
    stale = json.loads(latest.read_text())
    stale['parser_policy'] = 'old_all_sheets_parser'
    stale['traits']['mekanik'] = 'PRIVATE STUDENT SENTINEL FROM STALE CACHE'
    latest.write_text(json.dumps(stale))
    migrated, _ = ns['resolve_rubric_input']('', '', {}, latest,
        upload=lambda: pytest.fail('Existing original file must be reprocessed without upload'),
        review=lambda *args: pytest.fail('Excel migration must not open a form'))
    assert migrated == texts
    assert json.loads(latest.read_text())['parser_policy'] == ns['RUBRIC_PARSER_POLICY']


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


def test_answer_bge_and_rubric_bge_cells_are_separate_and_keep_test_unencoded(tmp_path):
    import numpy as np
    ns, source = namespace(E35), cells(E35)
    exec(source['dataset_definitions'], ns)
    exec(source['definition:bge_features'], ns)
    bundle = ns['Bundle']([{'text': 'TECHNICAL FIXTURE'} for _ in range(8)],
                          np.ones((8, 4)), np.arange(8), 'fixture', {})

    def answer_bge(dev_bundle, cfg, output):
        assert len(dev_bundle.rows) == 6
        (output / 'bge_encoding.json').write_text(json.dumps({
            'reused': False, 'answer_tokens_uncovered': 0}))
        return torch.nn.functional.normalize(torch.ones(6, 1024), dim=1)

    seen = []

    def rubric_bge(texts, cfg, output):
        seen.append(True)
        return torch.nn.functional.normalize(torch.arange(4096).reshape(4, 1024).float()+1, dim=1)

    ns.update(bundle=bundle, manifest={'development': list(range(6))},
              cfg={'bge': {'checkpoint': 'TECHNICAL FIXTURE'}}, output=tmp_path,
              bge_features=answer_bge, rubric_bge_features=rubric_bge,
              rubric_texts={name: 'TECHNICAL FIXTURE' for name, *_ in ns['TRAITS']},
              model_stage_ready=lambda *args: True, display=lambda *args: None)
    exec(source['bge_execute'], ns)
    assert not seen and 'rubric_embeddings' not in ns
    assert torch.isfinite(ns['bge'][:6]).all() and torch.isnan(ns['bge'][6:]).all()
    exec(source['rubric_bge_execute'], ns)
    assert seen == [True]
    assert ns['rubric_embeddings'].shape == (4, 1024)
