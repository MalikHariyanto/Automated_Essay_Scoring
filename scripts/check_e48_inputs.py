"""Verify E48 automatic public inputs and private Drive/archive handling."""
import ast
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]


def check(archive_path):
    notebook=json.loads((ROOT/'notebooks/multitrait_reset/AES_Reset_E48_S3_Bayesian_MultiTrait_Total_GPU.ipynb').read_text())
    old=json.loads(subprocess.check_output(['git','show','db3f804:notebooks/multitrait_reset/AES_Reset_E48_S3_Bayesian_MultiTrait_Total_GPU.ipynb'],cwd=ROOT,text=True))
    def definitions(n):
        source='\n'.join(''.join(c['source']) for c in n['cells'] if c['cell_type']=='code')
        return {node.name:ast.dump(node) for node in ast.parse(source).body if isinstance(node,(ast.FunctionDef,ast.ClassDef))}
    prior,now=definitions(old),definitions(notebook)
    for name in ['FusionJoint','MultiTraitModel','train_joint','joint_loss','fit_contract','cached_fit',
                 'e48_optimizer_groups','search_recipe','e48_search','e48_seal','final_joint_test']:
        assert prior[name]==now[name],name
    training=old['metadata']['aes_standalone']['code_sha256']
    assert notebook['metadata']['aes_standalone']['training_code_sha256']==training
    imports=next(''.join(c['source']) for c in notebook['cells'] if c.get('metadata',{}).get('aes_multitrait_role')=='imports')
    assert 'E48_CODE_SHA256 = '+repr(training) in imports
    print('PASS model/loss/optimizer/search/fit/test AST unchanged and existing training/cache identity retained')
    source=next(''.join(c['source']) for c in notebook['cells'] if c.get('metadata',{}).get('aes_multitrait_role')=='e48_input_helpers')
    digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    uploads=[]
    def forbidden():
        raise AssertionError('Unexpected upload prompt')
    ns={'Path':Path,'hashlib':hashlib,'digest':digest,'files':SimpleNamespace(upload=forbidden)}
    exec(compile(source,'input_helpers','exec'),ns)
    def raises(fn):
        try:fn()
        except ValueError:return
        raise AssertionError('Invalid input accepted')
    base='https://raw.githubusercontent.com/MalikHariyanto/Automated_Essay_Scoring/8f1fd236b9b53dd08e0547914dc39bb1ab312e79/'
    with tempfile.TemporaryDirectory(prefix='e48_input_check_') as temp:
        root=Path(temp)/'AES/E48';inputs=root/'inputs';inputs.mkdir(parents=True)
        ns.update(INPUT_DIR=inputs,ROOT_DRIVE=root)
        for filename,relative in [('Dataset_AES_4Sekolah.xlsx','datasets/penelitian/Dataset_AES_4Sekolah.xlsx'),
                                  ('Rubrik_AES_Guru_E35.xlsx','eksperimen/03_tiga_input_multi_trait/rubrik/Rubrik_AES_Guru_E35.xlsx')]:
            expected=digest(ROOT/relative)
            path=ns['e48_public_input']('',filename,base+relative,expected)
            assert path.read_bytes()==(ROOT/relative).read_bytes()
            with patch.object(ns['urllib'].request,'urlopen',side_effect=AssertionError('Unexpected download')):
                assert ns['e48_public_input']('',filename,base+relative,expected)==path
            renamed=path.with_name('uploaded-'+filename);path.rename(renamed)
            assert ns['e48_public_input']('',filename,base+relative,expected)==renamed
            assert ns['e48_public_input'](str(renamed),filename,base+relative,expected)==renamed
        print('PASS real pinned GitHub downloads match repo SHA; cached/renamed files reuse without upload/network')
        raises(lambda:ns['e48_public_input'](str(inputs/'uploaded-Dataset_AES_4Sekolah.xlsx'),'x',base,'wrong'))
        (inputs/'bad.xlsx').write_bytes(b'corrupt')
        raises(lambda:ns['e48_public_input']('','bad.xlsx',base,'wrong'))
        # Failed network bytes may not be persisted as an accepted Excel.
        import io
        with patch.object(ns['urllib'].request,'urlopen',return_value=io.BytesIO(b'bad')):
            raises(lambda:ns['e48_public_input']('','download-bad.xlsx',base,'wrong'))
        assert not (inputs/'download-bad.xlsx').exists()
        oldrun=root.parent/'E47/runs/known';oldrun.mkdir(parents=True)
        archive=oldrun/'Hasil_AES_Reset_E47_04_05.zip';archive.write_bytes(archive_path.read_bytes())
        assert ns['e48_private_archive']('')==archive
        assert ns['e48_private_archive'](str(archive))==archive
        # Same bytes at two Drive paths are unambiguous.
        duplicate=inputs/archive.name;duplicate.write_bytes(archive.read_bytes())
        assert digest(ns['e48_private_archive'](''))==digest(archive)
        archive.unlink();duplicate.unlink()
        def upload():
            uploads.append(True)
            return {'user-renamed-result.zip':archive_path.read_bytes()}
        ns['files']=SimpleNamespace(upload=upload)
        ns['read_e47_archive']=lambda p: {'sha':digest(p)}
        chosen=ns['e48_private_archive']('');assert len(uploads)==1
        assert ns['e48_private_archive']('')==chosen and len(uploads)==1
        # Different private archives require explicit selection, never newest-file guessing.
        (oldrun/'Hasil_AES_Reset_E47_04_05.zip').write_bytes(b'different version')
        selected=ns['e48_private_archive']('');assert len(uploads)==2 and selected==chosen
        # Reject invalid uploaded archive before caching it.
        chosen.unlink();(oldrun/'Hasil_AES_Reset_E47_04_05.zip').unlink()
        ns['files']=SimpleNamespace(upload=lambda:{'bad.zip':b'bad'})
        ns['read_e47_archive']=lambda p: (_ for _ in ()).throw(ValueError('Invalid ZIP'))
        raises(lambda:ns['e48_private_archive'](''))
        assert not (inputs/'bad.zip').exists() and not (inputs/'.e47-upload-validation.zip').exists()
    print('PASS missing/ambiguous private archive prompts only as needed; one-time upload persists; invalid sources rejected')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--e47-zip',required=True,type=Path)
    check(parser.parse_args().e47_zip)
