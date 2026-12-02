"""E48 input acquisition only. Training/search/cache identity remain unchanged."""
import urllib.request


def e48_public_input(configured, filename, url, expected_sha, allow_custom=False):
    if configured:
        path = Path(configured)
        if not path.is_file() or path.suffix.lower() != '.xlsx':
            raise ValueError('Path Excel tidak sah: ' + str(path))
        if not allow_custom and digest(path) != expected_sha:
            raise ValueError('Checksum input tidak cocok: ' + filename)
        print('Pakai path pilihan:', path)
        return path
    target = INPUT_DIR / filename
    # Preserve an existing uploaded path when bytes match, including its cache identity.
    candidates = [target] + sorted(p for p in INPUT_DIR.glob('*.xlsx') if p != target)
    for path in candidates:
        if path.is_file() and digest(path) == expected_sha:
            print('Pakai file Drive terverifikasi:', path)
            return path
    if target.exists():
        raise ValueError('File Drive bernama ' + filename + ' berbeda checksum. Periksa atau isi path secara eksplisit.')
    print('Unduh otomatis dari GitHub:', filename, '\n', url)
    with urllib.request.urlopen(url, timeout=120) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != expected_sha:
        raise ValueError('Checksum unduhan GitHub tidak cocok: ' + filename)
    temporary = target.with_suffix('.download')
    temporary.write_bytes(content)
    temporary.replace(target)
    return target


def e48_private_archive(configured):
    if configured:
        path = Path(configured)
        if not path.is_file() or path.suffix.lower() != '.zip':
            raise ValueError('Path ZIP E47 tidak sah.')
        print('Pakai ZIP E47 dari path pilihan:', path)
        return path
    filename = 'Hasil_AES_Reset_E47_04_05.zip'
    # Search only experiment-specific directories, never the user's entire Drive.
    candidates = sorted(INPUT_DIR.glob('Hasil_AES_Reset_E47_04_05*.zip'))
    legacy_root = ROOT_DRIVE.parent / 'E47' / 'runs'
    if legacy_root.is_dir():
        candidates += sorted(legacy_root.glob('*/' + filename))
    unique = {}
    for path in candidates:
        if path.is_file():
            unique.setdefault(digest(path), path)
    if len(unique) == 1:
        path = next(iter(unique.values()))
        print('Pakai ZIP E47 yang sudah ada di Drive:', path)
        return path
    if len(unique) > 1:
        print('Ada beberapa ZIP E47 berbeda. Pilih yang sesuai melalui upload atau isi E47_RESULTS_PATH:')
        for path in unique.values():
            print(' -', path)
    else:
        print('ZIP E47 privat belum ditemukan di Drive. Upload sekali; berikutnya dipakai otomatis.')
    selected = files.upload()
    if len(selected) != 1:
        raise ValueError('Pilih tepat satu ZIP hasil E47.')
    name, content = next(iter(selected.items()))
    if Path(name).suffix.lower() != '.zip':
        raise ValueError('Input hasil E47 harus ZIP, bukan Excel.')
    # Validate before storing; do not replace an existing private archive with different bytes.
    temp = INPUT_DIR / '.e47-upload-validation.zip'
    temp.write_bytes(content)
    try:
        read_e47_archive(temp)
    finally:
        temp.unlink(missing_ok=True)
    path = INPUT_DIR / filename
    if path.exists() and path.read_bytes() != content:
        path = INPUT_DIR / (Path(filename).stem + '-' + hashlib.sha256(content).hexdigest()[:12] + '.zip')
    path.write_bytes(content)
    return path
