"""GitHub-only artifact preflight/downloader. Standard library; no model imports.

Repository refs are resolved once to immutable commits. Only an intact E48 run
with the historical seal is accepted. This module never publishes private files.
"""
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import Request, urlopen

E48_REPOSITORY = 'MalikHariyanto/Automated_Essay_Scoring'
E48_SEARCH_REFS = ('codex/e48-s3-bayesian', 'codex/aes-learning')
E48_SELECTION_SHA = '68426edb473ba6b5728798c4753b36586f293bfa5c05985c8db5c99dd2c1cba6'
E48_WEIGHT_SUFFIX = 'E48_00_control/refit/model_final_ema.pt'


class GitHubE48Missing(RuntimeError):
    """Required historical trained artifacts are absent, not a training failure."""


def github_tree(root, ref):
    folder = Path(root) / hashlib.sha256(ref.encode()).hexdigest()[:12]
    folder.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'GIT_TERMINAL_PROMPT': '0', 'GIT_LFS_SKIP_SMUDGE': '1'}
    def git(*args):
        return subprocess.check_output(
            ['git', '-c', 'credential.helper=', '-c', 'core.askPass=', *args],
            cwd=folder, env=env, stderr=subprocess.PIPE, timeout=180)
    if not (folder / '.git').exists():
        git('init', '-q')
        git('remote', 'add', 'origin', 'https://github.com/' + E48_REPOSITORY + '.git')
    git('fetch', '--quiet', '--depth=1', '--filter=blob:none', 'origin', 'refs/heads/' + ref)
    commit = git('rev-parse', 'FETCH_HEAD').decode().strip()
    if not re.fullmatch(r'[0-9a-f]{40}', commit):
        raise ValueError('Commit GitHub tidak valid.')
    paths = {}
    for record in git('ls-tree', '-rz', '--full-tree', commit).split(b'\0'):
        if not record:
            continue
        header, name = record.split(b'\t', 1)
        mode, kind, blob = header.decode().split()
        if kind == 'blob' and mode in ('100644', '100755'):
            paths[name.decode()] = blob
    return {'repository': E48_REPOSITORY, 'ref': ref, 'commit': commit, 'paths': paths}


def _git_blob(path):
    h = hashlib.sha1(b'blob ' + str(path.stat().st_size).encode() + b'\0')
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def github_file(source, relative, destination, opener=urlopen):
    """Stream pinned blob; verify Git object, or both LFS pointer and payload."""
    relative_path = PurePosixPath(relative)
    if relative_path.is_absolute() or '..' in relative_path.parts or relative not in source['paths']:
        raise ValueError('Path bukan blob yang terdaftar pada commit GitHub.')
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    proof_path = destination.with_name(destination.name + '.github.json')
    identity = {k: source[k] for k in ('repository', 'commit')}
    identity.update(path=relative, git_blob=source['paths'][relative])
    if destination.exists() and proof_path.exists():
        proof = json.loads(proof_path.read_text())
        if all(proof.get(k) == v for k, v in identity.items()) and proof.get('sha256') == _sha256(destination):
            return destination
    temporary = destination.with_name(destination.name + '.part')
    def download(url):
        try:
            with opener(Request(url, headers={'User-Agent': 'AES-E48-audit'}), timeout=120) as response, temporary.open('wb') as out:
                for block in iter(lambda: response.read(1024 * 1024), b''):
                    out.write(block)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    url_path = source['repository'] + '/' + source['commit'] + '/' + quote(relative, safe='/')
    try:
        download('https://raw.githubusercontent.com/' + url_path)
        if _git_blob(temporary) != source['paths'][relative]:
            raise ValueError('Git blob checksum berbeda: ' + relative)
        if temporary.stat().st_size < 1024:
            data = temporary.read_bytes()
            if data.startswith(b'version https://git-lfs.github.com/spec/v1\n'):
                match = re.fullmatch(rb'version https://git-lfs.github.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize ([0-9]+)\n?', data)
                if not match:
                    raise ValueError('Pointer Git LFS tidak valid: ' + relative)
                expected_hash, size = match.group(1).decode(), int(match.group(2))
                download('https://media.githubusercontent.com/media/' + url_path)
                if temporary.stat().st_size != size or _sha256(temporary) != expected_hash:
                    raise ValueError('Payload Git LFS checksum berbeda: ' + relative)
        temporary.replace(destination)
        proof_path.write_text(json.dumps({**identity, 'sha256': _sha256(destination)}, indent=2))
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def fetch_e48_github_run(root, tree_loader=github_tree, downloader=github_file):
    """Check small metadata/sidecars before weights; no Drive/upload fallback."""
    root = Path(root)
    checked, errors, candidates = [], [], []
    for ref in E48_SEARCH_REFS:
        try:
            source = tree_loader(root / 'git_metadata', ref)
        except (subprocess.SubprocessError, OSError) as exc:
            errors.append(ref + ': ' + type(exc).__name__)
            continue
        checked.append({'ref': ref, 'commit': source['commit']})
        print('GitHub:', ref, '@', source['commit'])
        for weight_path in sorted(source['paths']):
            if weight_path != E48_WEIGHT_SUFFIX and not weight_path.endswith('/' + E48_WEIGHT_SUFFIX):
                continue
            prefix = weight_path[:-len(E48_WEIGHT_SUFFIX)]
            required = ['selection_locked.json', 'split.json', 'E48_00_control/refit/complete.json', E48_WEIGHT_SUFFIX]
            required += [f'E48_00_control/fold_{f}/{name}' for f in range(1, 6) for name in ('validation.npz', 'complete.json')]
            missing = [p for p in required if prefix + p not in source['paths']]
            if missing:
                errors.append(ref + ': run tidak lengkap: ' + ', '.join(missing))
                continue
            # Do not fetch any model bytes until the historical selection is checked.
            staging = root / 'metadata' / source['commit'] / hashlib.sha256(prefix.encode()).hexdigest()[:12]
            seal_path = downloader(source, prefix + 'selection_locked.json', staging / 'selection_locked.json')
            seal = json.loads(seal_path.read_text())
            calculated = hashlib.sha256(json.dumps({k:v for k,v in seal.items() if k!='sha256'}, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
            if seal.get('sha256') != E48_SELECTION_SHA or calculated != E48_SELECTION_SHA:
                errors.append(ref + ': selection seal bukan E48 historis.')
                continue
            if not any(PurePosixPath(p).name.startswith('bge_three_inputs_') and p.endswith('.npz') and str(PurePosixPath(p).with_suffix('.json')) in source['paths'] for p in source['paths']):
                errors.append(ref + ': cache BGE asli + sidecar tidak tersedia.')
                continue
            candidates.append((source, prefix, required))
    status = {'checked': checked, 'details': errors, 'status': 'not_ready'}
    root.mkdir(parents=True, exist_ok=True)
    if not candidates:
        status['message'] = ('Audit representasi E48 belum dapat dijalankan dari GitHub: '
            'bobot model_final_ema.pt dan/atau artefak run pendukung belum tersedia lengkap. '
            'E48.json/Excel bukan bobot model. Tidak ada upload, mount Drive, atau training/CV otomatis.')
        if errors and len(checked) < len(E48_SEARCH_REFS):
            status['status'] = 'incomplete_verification'
            status['message'] = ('Tidak bisa memverifikasi kelengkapan artefak GitHub pada semua branch karena akses/jaringan gagal. '
                'Ini bukan bukti bobot tidak ada. Periksa koneksi lalu ulangi preflight; tidak ada training otomatis.')
        (root / 'github_preflight.json').write_text(json.dumps(status, ensure_ascii=False, indent=2))
        raise GitHubE48Missing(status['message'] + '\nBranch/commit yang diperiksa: ' + json.dumps(checked) + '\nDetail: ' + str(errors))
    # Duplicate copies across branches are fine only if all required Git blobs match.
    identities = {tuple(source['paths'][prefix + p] for p in required) for source,prefix,required in candidates}
    if len(identities) != 1:
        raise GitHubE48Missing('Ada beberapa run E48 dengan artefak berbeda. Audit dihentikan agar tidak memilih bobot sembarangan.')
    source, prefix, required = candidates[0]
    run = root / 'E48' / 'runs' / source['commit'][:12]
    # Small sidecars first; large data/checkpoint only after config/data/cache checks.
    for p in required:
        if p.endswith('.json'):
            downloader(source, prefix + p, run / p)
    source.update(run_prefix=prefix, required=required)
    status.update(status='metadata_ready', selected={'ref': source['ref'], 'commit': source['commit'], 'run_prefix': prefix})
    (root / 'github_preflight.json').write_text(json.dumps(status, ensure_ascii=False, indent=2))
    return source, root / 'E48', run


def download_e48_payloads(source, root, run, bge_key):
    """Fetch the exact frozen feature cache and required NPZ/EMA, not all caches."""
    filename = 'bge_three_inputs_' + bge_key + '.npz'
    matches = [p for p in source['paths'] if PurePosixPath(p).name == filename and str(PurePosixPath(p).with_suffix('.json')) in source['paths']]
    if not matches:
        raise GitHubE48Missing('Cache BGE untuk kontrak dataset E48 tidak tersedia di GitHub: ' + filename + '. Tidak ada regenerasi encoder atau training otomatis.')
    if len({(source['paths'][p],source['paths'][str(PurePosixPath(p).with_suffix('.json'))]) for p in matches}) != 1:
        raise GitHubE48Missing('Cache BGE dengan nama sama memiliki isi berbeda; tidak memilih otomatis.')
    cache_path = matches[0]
    local_cache = Path(root) / 'shared_cache' / 'cache' / filename
    for relative, local in [(cache_path, local_cache), (str(PurePosixPath(cache_path).with_suffix('.json')),local_cache.with_suffix('.json'))]:
        github_file(source, relative, local)
    for relative in source['required']:
        if not relative.endswith('.json'):
            github_file(source, source['run_prefix'] + relative, Path(run) / relative)
    print('Artefak terunduh dari commit:', source['commit'])
