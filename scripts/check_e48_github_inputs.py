"""Offline checks of missing/complete/corrupt GitHub artifact paths, no training."""
import hashlib
import io
import json
import tempfile
from pathlib import Path
import audit_e48_github_inputs as m


def blob(data):
    return hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()


def main():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        source = {'repository':m.E48_REPOSITORY, 'commit':'a'*40, 'paths':{'file.pt':blob(b'weights')}}
        requested = []
        def opener(request, timeout):
            requested.append(request.full_url)
            return io.BytesIO(b'weights')
        path = m.github_file(source,'file.pt',root/'download/file.pt',opener)
        assert path.read_bytes() == b'weights'
        m.github_file(source,'file.pt',path,lambda *a,**k:(_ for _ in ()).throw(AssertionError('Downloaded valid cache twice')))
        path.write_bytes(b'changed')
        m.github_file(source,'file.pt',path,opener)
        assert path.read_bytes() == b'weights' and len(requested)==2
        try:m.github_file(source,'../file.pt',path,opener)
        except ValueError:pass
        else:raise AssertionError('Traversal accepted')
        try:m.github_file(source,'file.pt',root/'corrupt',lambda *a,**k:io.BytesIO(b'bad'))
        except ValueError:pass
        else:raise AssertionError('Bad blob accepted')
        assert not (root/'corrupt').exists() and not (root/'corrupt.part').exists()
        payload=b'large-lfs-payload'
        pointer=('version https://git-lfs.github.com/spec/v1\noid sha256:'+hashlib.sha256(payload).hexdigest()+'\nsize '+str(len(payload))+'\n').encode()
        source['paths']['lfs.pt']=blob(pointer)
        def lfs_opener(request,timeout):
            return io.BytesIO(payload if 'media.githubusercontent.com' in request.full_url else pointer)
        assert m.github_file(source,'lfs.pt',root/'lfs.pt',lfs_opener).read_bytes()==payload
        def bad_lfs_opener(request,timeout):
            return io.BytesIO(b'wrong' if 'media.githubusercontent.com' in request.full_url else pointer)
        try:m.github_file(source,'lfs.pt',root/'bad-lfs.pt',bad_lfs_opener)
        except ValueError:pass
        else:raise AssertionError('Bad LFS accepted')

        def missing_tree(folder,ref):
            return {'repository':m.E48_REPOSITORY,'commit':'b'*40,'ref':ref,'paths':{'E48.json':'c'*40}}
        try:m.fetch_e48_github_run(root/'missing',tree_loader=missing_tree,downloader=lambda *a:(_ for _ in ()).throw(AssertionError('Downloaded weights before checking availability')))
        except m.GitHubE48Missing as exc:assert 'Excel bukan bobot' in str(exc)
        else:raise AssertionError('Missing weights accepted')
        assert json.loads((root/'missing/github_preflight.json').read_text())['status']=='not_ready'
        def broken_tree(folder,ref):raise OSError('network')
        try:m.fetch_e48_github_run(root/'offline',tree_loader=broken_tree)
        except m.GitHubE48Missing as exc:assert 'bukan bukti bobot tidak ada' in str(exc)
        else:raise AssertionError('Network failure ignored')

        # Complete synthetic repository, preserving the same selection-hash algorithm.
        seal={'selected_candidate':'E48_00_control','fixture':True}
        seal['sha256']=hashlib.sha256(json.dumps(seal,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        original_sha=m.E48_SELECTION_SHA;m.E48_SELECTION_SHA=seal['sha256']
        prefix='artifacts/E48/runs/original/'
        required=['selection_locked.json','split.json',m.E48_WEIGHT_SUFFIX,'E48_00_control/refit/complete.json']
        required += [f'E48_00_control/fold_{f}/{name}' for f in range(1,6) for name in ('validation.npz','complete.json')]
        contents={prefix+p:json.dumps(seal if p=='selection_locked.json' else {}).encode() for p in required}
        cache='artifacts/E48/shared_cache/cache/bge_three_inputs_fixture.npz'
        contents.update({cache:b'cache',cache.replace('.npz','.json'):b'{}'})
        def complete_tree(folder,ref):
            return {'repository':m.E48_REPOSITORY,'commit':'d'*40,'ref':ref,'paths':{p:blob(v) for p,v in contents.items()}}
        calls=[]
        def downloader(source,p,destination):
            calls.append(p);destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(contents[p]);return destination
        source,local_root,run=m.fetch_e48_github_run(root/'complete',complete_tree,downloader)
        assert all(p.endswith('.json') for p in calls)
        assert (run/'selection_locked.json').exists() and not (run/m.E48_WEIGHT_SUFFIX).exists()
        original_downloader=m.github_file;m.github_file=downloader
        try:
            before=len(calls)
            try:m.download_e48_payloads(source,local_root,run,'wrong-key')
            except m.GitHubE48Missing:pass
            else:raise AssertionError('Wrong feature cache accepted')
            assert len(calls)==before
            m.download_e48_payloads(source,local_root,run,'fixture')
            assert (run/m.E48_WEIGHT_SUFFIX).exists()
            assert (local_root/'shared_cache/cache'/Path(cache).name).read_bytes()==b'cache'
        finally:m.github_file=original_downloader
        # Two distinct historical payloads must not be chosen arbitrarily.
        def ambiguous_tree(folder,ref):
            tree=complete_tree(folder,ref)
            if ref==m.E48_SEARCH_REFS[1]:tree['paths'][prefix+m.E48_WEIGHT_SUFFIX]='e'*40
            return tree
        try:m.fetch_e48_github_run(root/'ambiguous',ambiguous_tree,downloader)
        except m.GitHubE48Missing as exc:assert 'berbeda' in str(exc)
        else:raise AssertionError('Ambiguous payload accepted')
        m.E48_SELECTION_SHA=original_sha
    print('PASS GitHub-only preflight: missing/network/complete/ambiguous runs; metadata before weights; exact cache key; pinned Git blobs; resumable downloads; rejected corruption/path traversal; LFS checksum/size. Offline fixtures only.')


if __name__=='__main__':main()
