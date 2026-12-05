"""Private output chunking reused from E60, separate research-B names."""
def reassembly_script_bgraph():
    return '''"""Put every numbered ZIP beside this script, then run: python gabungkan_hasil_bgraph.py"""
import hashlib,json,zipfile
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    folder=Path(__file__).resolve().parent
    candidates=sorted(folder.glob('RESEARCH_B_Upload_Part_*.zip'))
    if not candidates:raise RuntimeError('Put all RESEARCH_B_Upload_Part_*.zip beside this script.')
    with zipfile.ZipFile(candidates[0]) as z:
        manifest=json.loads(z.read('REASSEMBLY_MANIFEST.json'))
    name=manifest['original_name']
    if Path(name).name!=name:raise ValueError('Unsafe output name.')
    target=folder/name
    if target.exists():
        if sha(target)==manifest['original_sha256']:
            print('Already complete:',target);return
        raise RuntimeError('A different output already exists. Use a separate folder.')
    temporary=target.with_suffix('.reassembling')
    try:
        with temporary.open('wb') as output:
            for part in manifest['parts']:
                path=folder/part['file']
                if not path.is_file():raise RuntimeError('Missing part: '+part['file'])
                with zipfile.ZipFile(path) as z:
                    if json.loads(z.read('REASSEMBLY_MANIFEST.json'))!=manifest:
                        raise ValueError('Parts belong to different runs.')
                    h=hashlib.sha256();n=0
                    with z.open(part['payload']) as stream:
                        for block in iter(lambda:stream.read(1024*1024),b''):
                            h.update(block);n+=len(block);output.write(block)
                    if h.hexdigest()!=part['sha256'] or n!=part['bytes']:
                        raise ValueError('Corrupt part: '+part['file'])
        if temporary.stat().st_size!=manifest['original_bytes'] or sha(temporary)!=manifest['original_sha256']:
            raise ValueError('Reassembled archive size/checksum mismatch.')
        with zipfile.ZipFile(temporary) as z:
            if z.testzip() is not None:raise ValueError('Reassembled archive CRC mismatch.')
        temporary.replace(target)
    except BaseException:
        temporary.unlink(missing_ok=True);raise
    print('Complete, checksum verified:',target)

if __name__=='__main__':main()
'''

def split_bgraph_upload(archive_path, payload_limit=27_000_000, file_limit=30_000_000):
    """Balanced independent ZIP containers; payloads reassemble the original archive byte-for-byte."""
    source = Path(archive_path)
    if not source.is_file() or not zipfile.is_zipfile(source):
        raise ValueError('A complete verified results ZIP is required before partitioning.')
    if not 1 <= payload_limit < file_limit:
        raise ValueError('Payload must leave room for ZIP/manifest overhead.')
    if source.stat().st_size <= file_limit:
        return [source]
    folder = source.parent/'upload_parts'
    folder.mkdir(parents=True, exist_ok=True)
    total = source.stat().st_size
    n = math.ceil(total/payload_limit)
    base, remainder = divmod(total, n)
    parts = []
    with source.open('rb') as stream:
        for i in range(n):
            size = base+int(i < remainder)
            content = stream.read(size)
            if len(content) != size:
                raise ValueError('Archive changed while partitioning.')
            parts.append({'number': i+1, 'file': f'RESEARCH_B_Upload_Part_{i+1:03d}_of_{n:03d}.zip',
                'payload': f'payload_{i+1:03d}.bin', 'bytes': size,
                'sha256': hashlib.sha256(content).hexdigest()})
    manifest = {'format': 'bgraph-balanced-zip-containers-v1', 'original_name': source.name,
        'original_bytes': total, 'original_sha256': digest(source), 'file_limit_bytes': file_limit,
        'parts': parts, 'instructions': 'Upload ALL numbered ZIPs. Each is an independent ZIP containing a byte fragment. Extract the script from any part; place script beside ALL numbered ZIPs and run it to reconstruct the original archive. Do not open payload fragments with torch.load.'}
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2)
    script = reassembly_script_bgraph()
    result = []
    with source.open('rb') as stream:
        for part in parts:
            content = stream.read(part['bytes'])
            if hashlib.sha256(content).hexdigest() != part['sha256']:
                raise ValueError('Source archive changed between partition passes.')
            path = folder/part['file']
            reuse = False
            if path.exists():
                with zipfile.ZipFile(path) as z:
                    reuse = (json.loads(z.read('REASSEMBLY_MANIFEST.json')) == manifest
                             and hashlib.sha256(z.read(part['payload'])).hexdigest() == part['sha256'])
            if not reuse:
                pending = path.with_suffix('.pending.zip')
                with zipfile.ZipFile(pending, 'w', compression=zipfile.ZIP_STORED) as z:
                    z.writestr(part['payload'], content)
                    z.writestr('REASSEMBLY_MANIFEST.json', manifest_text)
                    z.writestr('gabungkan_hasil_bgraph.py', script)
                pending.replace(path)
            if path.stat().st_size > file_limit:
                raise ValueError('Part exceeds upload cap; reduce payload_limit before downloading.')
            with zipfile.ZipFile(path) as z:
                if z.testzip() is not None:
                    raise ValueError('Upload part CRC failed.')
            result.append(path)
    (folder/'gabungkan_hasil_bgraph.py').write_text(script, encoding='utf-8')
    dump(folder/'upload_manifest.json', manifest)
    print(f'Upload package: {n} balanced ZIPs; maximum {max(p.stat().st_size for p in result)/1e6:.2f} MB; cap 30 MB.')
    return result

def download_bgraph_result(paths):
    from IPython.display import FileLink
    paths = [Path(p).resolve() for p in paths]
    if any(not p.is_file() or p.stat().st_size > 30_000_000 for p in paths):
        raise ValueError('Download files must exist and be at most 30 MB each.')
    print('Unggah SEMUA bagian bernomor ke chat; jangan hanya bagian pertama.')
    for path in paths:
        print(path.name, '|', f'{path.stat().st_size/1e6:.2f} MB')
        display(FileLink(str(path)))
    try:
        from google.colab import files
    except ImportError:
        print('Di luar Colab: unduh melalui tautan/path di atas.')
    else:
        for path in paths:
            try:
                files.download(str(path))
            except Exception as error:
                print('Browser download gagal:', path.name, repr(error))
        print('Jika browser membatasi multiple downloads, izinkan unduhan atau klik tautan tiap bagian. Cell ini aman diulang tanpa training.')
