"""Check the E48 continuation release against real pinned files and failure fixtures."""
import ast
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType,SimpleNamespace
from urllib.error import HTTPError,URLError
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import audit_e48_continuation as a
from build_e48_continuation_notebook import build,NAME,MARKER


def rejected(fn):
    try:fn()
    except (ValueError,AssertionError,RuntimeError):return
    raise AssertionError('Invalid fixture accepted')


def read_summary(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        summary=json.loads(z.read(path.stem+'/ringkasan.json'))
        manifest=json.loads(z.read(path.stem+'/manifest.json'))
        for r in manifest['files']:
            assert hashlib.sha256(z.read(path.stem+'/'+r['name'])).hexdigest()==r['sha256']
        assert len(z.namelist())==4
        return summary


def run():
    nb=build()
    import nbformat
    nbformat.validate(nbformat.from_dict(nb))
    fp=nb['metadata']['aes_audit']['code_sha256']
    code='\n'.join(''.join(c['source']).replace(fp,MARKER) for c in nb['cells'] if c['cell_type']=='code')
    assert hashlib.sha256(code.encode()).hexdigest()==fp
    roles={c['metadata']['aes_audit_role']:''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'}
    assert len([c for c in nb['cells'] if c['cell_type']=='markdown' and '## ' in ''.join(c['source'])])==11 # 10process + map
    for c in nb['cells']:
        if c['cell_type']=='code':
            ast.parse(''.join(c['source']));assert c['outputs']==[] and c['execution_count'] is None
    all_code='\n'.join(roles.values())
    for forbidden in ['import torch','import transformers','import tensorflow','import sentencepiece','import google.protobuf','drive.mount','files.upload','input(']:
        assert forbidden not in all_code,forbidden
    assert 'transformers==' not in roles['setup']
    print('PASS schema/fingerprint/native sections, no model/Protobuf/device prompt/Drive/upload/training.')

    with tempfile.TemporaryDirectory(prefix='e48_continuation_check_') as tmp:
        root=Path(tmp)
        def missing(url,path,expected):raise URLError('network fixture')
        b=a.ContinuationAudit(root/'blocked',fp,missing)
        b.step('INPUT_GITHUB',b.load_inputs);b.step('DATA',b.data)
        report=b.finalize();summary=read_summary(report)
        assert summary['status']=='BLOCKED_REQUIRES_ATTENTION'
        assert b.events[1]['status']=='SKIPPED_AFTER_BLOCKED_STAGE'
        assert not summary['new_model_inference']
        print('PASS missing primary inputs produce clearly BLOCKED ZIP, no undefined-stage chain.')

        content=b'valid public source fixture';digest=hashlib.sha256(content).hexdigest();calls=[]
        def opener(req,timeout):calls.append(req.full_url);return io.BytesIO(content)
        path=root/'download.bin'
        p,reused=a.fetch_checked('https://example.invalid/public',path,digest,opener)
        assert not reused and p.read_bytes()==content
        _,reused=a.fetch_checked('https://example.invalid/public',path,digest,opener)
        assert reused and len(calls)==1
        path.write_bytes(b'tampered')
        a.fetch_checked('https://example.invalid/public',path,digest,opener)
        assert path.read_bytes()==content and len(calls)==2
        rejected(lambda:a.fetch_checked('https://example.invalid/public',path,'0'*64,opener))
        assert not path.with_suffix('.bin.download').exists()
        print('PASS hash-validated download/reuse/repair, wrong bytes rejected and no partial file.')

        def inventory_fixture(kind):
            def op(req,timeout):
                if kind=='network':raise HTTPError(req.full_url,403,'fixture',{},None)
                if '/git/ref/' in req.full_url:return io.BytesIO(json.dumps({'object':{'sha':'a'*40}}).encode())
                paths=[] if kind!='found' else [{'path':'runs/E48_00_control/refit/model_final_ema.pt','type':'blob'}]
                return io.BytesIO(json.dumps({'tree':paths,'truncated':kind=='truncated'}).encode())
            return a.inspect_github_artifacts(op)
        assert inventory_fixture('missing')['status']=='PENDING_TRAINED_ARTIFACTS'
        assert inventory_fixture('network')['status']=='UNVERIFIED_GITHUB_INVENTORY'
        assert inventory_fixture('truncated')['status']=='UNVERIFIED_GITHUB_INVENTORY'
        assert inventory_fixture('found')['status']=='FOUND_REQUIRES_TRAINED_RUN_VALIDATION'
        print('PASS missing/network/partial/found artifact statuses distinguished; no weights loaded.')

        # Real pinned source files, no research model/encoder or private ZIP.
        audit=a.ContinuationAudit(root/'live',fp)
        for stage,fn in [('INPUT_GITHUB',audit.load_inputs),('DATA_RUBRIC',audit.data),('ARCHIVED_E48_RESULTS',audit.results),('STATIC_SOURCE',audit.source)]:audit.step(stage,fn)
        assert not audit.blocked,audit.events
        audit.step('TRAINED_ARTIFACT_INVENTORY',lambda:audit.inventory(lambda:inventory_fixture('missing')))
        report=audit.finalize();summary=read_summary(report)
        assert summary['status']=='COMPLETED_AVAILABLE_EVIDENCE_TRAINED_STAGE_PENDING'
        assert audit.facts['data']['retained']==2688 and audit.facts['results']['cv_epochs']==51
        assert abs(audit.facts['results']['macro_QWK_TEST']-.43455480688701215)<1e-12
        org=next(r for r in audit.tables['Kesalahan Biner Arsip'] if r['trait']=='organisasi' and r['stage']=='TEST')
        assert [org[k] for k in ['gold1_pred1','gold1_pred2','gold2_pred1','gold2_pred2']]==[12,19,25,484]
        # Corrupt archived support: the audit cannot silently continue as successful.
        original=json.loads(Path(audit.paths['summary']).read_text());bad=copy.deepcopy(original)
        bad['tables']['Recall per Skor'][0]['recall']=.1234567
        altered=root/'wrong-summary.json';altered.write_text(json.dumps(bad))
        rejected(lambda:a.audit_results({**audit.paths,'summary':altered},audit.facts['data'],audit.tables['Komposisi Skor']))
        bad=copy.deepcopy(original);bad['metadata']['split_sha256']='bad';altered.write_text(json.dumps(bad))
        rejected(lambda:a.audit_results({**audit.paths,'summary':altered},audit.facts['data'],audit.tables['Komposisi Skor']))
        print('PASS real dataset/rubric/source/E48 archive; fold/refit/loss/count consistency, four metrics, dual normalization and Excel/ZIP hashes; corrupted archive rejected.')

        # Notebook cell namespace is exercised, rather than only the Python module.
        ns={'__name__':'e48_continuation_notebook_check'}
        for role in ['imports_constants','io_helpers','controller','data_helpers','results_helpers','source_helpers','inventory_helpers','download_helper']:
            exec(compile(roles[role],role,'exec'),ns)
        nb_audit=ns['ContinuationAudit'](root/'notebook',fp)
        nb_audit.paths=audit.paths.copy()
        for stage,fn in [('DATA',nb_audit.data),('RESULTS',nb_audit.results),('SOURCE',nb_audit.source)]:nb_audit.step(stage,fn)
        nb_audit.step('INVENTORY',lambda:nb_audit.inventory(lambda:inventory_fixture('missing')))
        assert not nb_audit.blocked
        nb_zip=nb_audit.finalize();read_summary(nb_zip)
        calls=[];fake=ModuleType('google.colab');fake.files=SimpleNamespace(download=lambda p:calls.append(p));saved=sys.modules.get('google.colab');sys.modules['google.colab']=fake
        try:ns['download_audit_zip'](nb_zip)
        finally:
            if saved is None:sys.modules.pop('google.colab',None)
            else:sys.modules['google.colab']=saved
        assert calls==[str(nb_zip.resolve())]
        print('PASS embedded notebook definitions run end-to-end and Colab auto-download invoked once.')
        # Execute every code cell in the actual Run-all order, including setup,
        # downloads, gated stages, packaging and automatic download.
        native={'__name__':'e48_native_run_all'};native_download=[]
        fake.files=SimpleNamespace(download=lambda p:native_download.append(p))
        oldcwd=Path.cwd();work=root/'native_run_all';work.mkdir()
        saved=sys.modules.get('google.colab');sys.modules['google.colab']=fake
        try:
            os.chdir(work)
            for cell in nb['cells']:
                if cell['cell_type']=='code':
                    role=cell['metadata']['aes_audit_role']
                    exec(compile(''.join(cell['source']),role,'exec'),native)
        finally:
            os.chdir(oldcwd)
            if saved is None:sys.modules.pop('google.colab',None)
            else:sys.modules['google.colab']=saved
        result=read_summary(native['result_zip'])
        assert not native['audit'].blocked
        assert native_download==[str(native['result_zip'].resolve())]
        assert result['status']=='COMPLETED_AVAILABLE_EVIDENCE_TRAINED_STAGE_PENDING'
        assert result['facts']['data']['retained']==2688
        print('PASS complete notebook Run-all order with live pinned sources through Excel/ZIP/auto-download.')

    print('All technical checks passed. No trained-feature, new model, GPU or causal inference result claimed.')


if __name__=='__main__':run()
