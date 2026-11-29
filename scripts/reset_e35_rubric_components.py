"""Source blocks embedded in the standalone E35 Colab notebook."""

SETTINGS = '''# Boleh dibiarkan kosong: Colab meminta rubrik pada pemakaian pertama.
# Rubrik tersimpan privat di Drive dan otomatis dibaca pada run berikutnya.
# Untuk mengganti: isi teks di bawah atau path JSON privat dengan source/traits.
RUBRIC_PATH = ''
RUBRIC_SOURCE = ''
RUBRIC_TEXTS = {'isi': '', 'organisasi': '', 'kebahasaan': '', 'mekanik': ''}
'''

VALIDATE = '''
def read_rubric_descriptors(path, source, texts):
    if path:
        record = json.loads(Path(path).read_text(encoding='utf-8'))
        if not isinstance(record, dict):
            raise ValueError('JSON rubrik harus berupa objek dengan source dan traits.')
        source, texts = record.get('source'), record.get('traits')
    names = [name for name, *_ in TRAITS]
    if not isinstance(source, str) or not source.strip():
        raise ValueError('Isi RUBRIC_SOURCE dengan asal pedoman penilaian guru asli.')
    if not isinstance(texts, dict) or set(texts) != set(names):
        raise ValueError('Rubrik harus memuat tepat isi, organisasi, kebahasaan, mekanik.')
    if any(not isinstance(texts[name], str) or not texts[name].strip() for name in names):
        raise ValueError('Deskriptor rubrik masih kosong. Isi teks guru asli pada cell Rubrik sebelum training.')
    # Preserve punctuation and capitalization. Normalize line endings and Unicode only.
    texts = {name: clean(texts[name]).strip() for name in names}
    if any(not value for value in texts.values()):
        raise ValueError('Deskriptor kosong setelah pembersihan karakter kontrol.')
    contract = {'source': source.strip(), 'traits': texts}
    identity = hashlib.sha256(json.dumps(contract, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return texts, identity


def resolve_rubric_input(path, source, texts, saved_path, ask=None):
    """Baca konfigurasi eksplisit, reuse Drive, atau minta teks asli sekali."""
    names = [name for name, *_ in TRAITS]
    if path:
        # Explicit files must validate; never overwrite/replace them after an error.
        return read_rubric_descriptors(path, source, texts)
    if not isinstance(texts, dict) or set(texts) != set(names):
        raise ValueError('RUBRIC_TEXTS harus memuat tepat empat nama trait.')
    if not isinstance(source, str) or any(not isinstance(v, str) for v in texts.values()):
        raise ValueError('Asal dan deskriptor rubrik harus berupa teks.')
    saved_path = Path(saved_path)
    manual = bool(source.strip()) or any(v.strip() for v in texts.values())
    if not manual and saved_path.is_file():
        result = read_rubric_descriptors(saved_path, '', {})
        print('Rubrik privat tersimpan dipakai ulang:', saved_path)
        return result
    texts = dict(texts)  # Do not mutate the editable settings cell.
    missing = not source.strip() or any(not v.strip() for v in texts.values())
    if missing:
        interactive = 'google.colab' in sys.modules or bool(getattr(sys.stdin, 'isatty', lambda: False)())
        if ask is None and not interactive:
            raise ValueError('Rubrik belum tersedia. Isi RUBRIC_SOURCE dan RUBRIC_TEXTS atau RUBRIC_PATH pada cell Rubrik.')
        ask = ask or input
        print('Pemakaian pertama E35: masukkan pedoman penilaian guru asli.')
        print('Yang diminta adalah kriteria rubrik, bukan jawaban siswa atau skor individual.')
        while not source.strip():
            source = ask('Asal rubrik (nama dokumen/pedoman guru): ').strip()
        for name in names:
            if texts[name].strip():
                continue
            print(f'Rubrik {name}: tempel teks asli, boleh beberapa baris.')
            print('Akhiri dengan mengetik SELESAI pada baris baru.')
            lines = []
            while True:
                line = ask(f'{name}> ')
                if line.strip() == 'SELESAI':
                    if any(part.strip() for part in lines):
                        break
                    print('Deskriptor belum terisi; tempel teks guru terlebih dahulu.')
                    continue
                lines.append(line)
            texts[name] = '\\n'.join(lines)
    texts, identity = read_rubric_descriptors('', source, texts)
    record = {'source': source.strip(), 'traits': texts}
    # Keep each version before updating the convenient latest configuration.
    version_path = saved_path.with_name(f'{saved_path.stem}_{identity}.json')
    dump(version_path, record)
    dump(saved_path, record)
    print('Rubrik tersimpan privat; versi berdasarkan hash:', version_path)
    return texts, identity


RUBRIC_SAVED_PATH = ((DRIVE_MOUNT / 'MyDrive' / 'AES' / 'rubrics') if IN_COLAB
                     else Path('private_inputs') / 'rubrics') / 'Rubrik_AES_SemiFinal_E35.json'
rubric_texts, RUBRIC_DESCRIPTOR_SHA256 = resolve_rubric_input(
    RUBRIC_PATH, RUBRIC_SOURCE, RUBRIC_TEXTS, RUBRIC_SAVED_PATH,
)
print('Rubrik empat trait terisi. SHA-256:', RUBRIC_DESCRIPTOR_SHA256)
print('Teks rubrik menjadi input tetap model; skor individual guru hanya menjadi target loss.')
'''

ENCODING = '''
def rubric_bge_features(texts, cfg, output):
    contract = {'rubric_sha256': cfg['rubric_descriptors_sha256'], 'model': cfg['bge'],
                'pooling': 'single_sequence_CLS_L2', 'maximum': cfg['bge_max_length']}
    key = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    cache = Path(cfg['output']) / 'cache' / f'rubric_bge_{key}.npz'
    proof_path = cache.with_suffix('.json')
    if cache.exists() and proof_path.exists():
        proof = json.loads(proof_path.read_text())
        if proof['contract'] != contract or proof['file_sha256'] != digest(cache):
            raise ValueError('Identitas/checksum cache rubrik tidak cocok.')
        with np.load(cache, allow_pickle=False) as data:
            values = data['features']
        reused = True
    else:
        device = device_name(cfg)
        model, tok = encoder(cfg, 'bge').to(device), tokenizer(cfg, 'bge')
        model.eval()
        ordered = [texts[name] for name, *_ in TRAITS]
        encoded = tok(ordered, padding=True, truncation=False, return_tensors='pt')
        if encoded['input_ids'].shape[1] > cfg['bge_max_length']:
            raise ValueError('Rubrik melebihi batas token BGE. Teks tidak dipotong diam-diam.')
        if any(p.requires_grad for p in model.parameters()):
            raise ValueError('BGE rubrik harus frozen.')
        with torch.no_grad():
            result = model(**{k: v.to(device) for k, v in encoded.items()})
            values = torch.nn.functional.normalize(result.last_hidden_state[:, 0].float(), dim=1).cpu().numpy()
        del model, tok, result
        release()
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, features=values)
        proof = {'contract': contract, 'shape': list(values.shape), 'frozen': True,
                 'file_sha256': digest(cache)}
        dump(proof_path, proof)
        reused = False
    if values.shape != (4, 1024) or not np.isfinite(values).all() or not np.allclose(
            np.linalg.norm(values, axis=1), 1, atol=1e-4):
        raise ValueError('Embedding rubrik tidak sah.')
    dump(Path(output) / 'rubric_encoding.json', {**proof, 'reused': reused})
    print('Embedding BGE rubrik siap: 4 × 1024, frozen; cache:', reused)
    return torch.from_numpy(values)
'''

INIT = '''
        # New parameters must not change E31's shared initialization/random stream.
        with torch.random.fork_rng(devices=[]):
            self.rubric_queries = nn.ModuleList([nn.Linear(1024, 64) for _ in TRAITS])
            self.rubric_key = nn.Linear(768, 64, bias=False)
            self.rubric_residuals = nn.ModuleList([nn.Linear(768, 64, bias=False) for _ in TRAITS])
        self.rubric_dropout = nn.Dropout(0.1)
        for layer in self.rubric_residuals:
            nn.init.zeros_(layer.weight)
'''

STATE = '''
        # Only answer tokens enter this new branch. Existing prompt attention stays.
        query = self.rubric_queries[index](rubric_vector).reshape(1, 1, 64)
        keys = self.rubric_key(tokens)
        logits = query.float() @ keys.float().transpose(1, 2) / 8
        if not answer_mask.any(dim=1).all():
            raise ValueError('Attention rubrik membutuhkan token jawaban pada setiap window.')
        weights = logits.masked_fill(~answer_mask[:, None, :], float('-inf')).softmax(-1)
        pooled = (weights.to(tokens.dtype) @ tokens).squeeze(1)
        context = mean_by_essay(pooled, mapping, len(fusion))
        state = state + self.rubric_residuals[index](self.rubric_dropout(context))
'''

REPORT = '''
def exact_match_tables(worksheets):
    predictions = worksheets['Prediksi OOF A B']
    per_trait, joint = [], []
    for choice, selected in predictions.groupby('pilihan', sort=True):
        partitions = [(str(fold), frame) for fold, frame in selected.groupby('fold', sort=True)]
        partitions.append(('OOF', selected))
        for fold, frame in partitions:
            correct_columns = []
            for name, *_ in TRAITS:
                labels = frame[f'{name}_label'].to_numpy()
                predicted = frame[f'{name}_prediksi_kategori'].to_numpy()
                correct = labels == predicted
                correct_columns.append(correct)
                recalls = [float(np.mean(predicted[labels == label] == label)) for label in np.unique(labels)]
                baseline = []
                for number, rows in frame.groupby('fold', sort=True):
                    training = manifest['folds'][int(number)-1]['train']
                    column = next(i for i, (trait, *_) in enumerate(TRAITS) if trait == name)
                    categories, counts = np.unique(bundle.y[training, column], return_counts=True)
                    majority = categories[counts.argmax()]
                    baseline.extend((rows[f'{name}_label'].to_numpy() == majority).tolist())
                per_trait.append({'pilihan': choice, 'fold': fold, 'trait': name, 'n': len(frame),
                                  'benar': int(correct.sum()), 'accuracy': float(correct.mean()),
                                  'balanced_accuracy': float(np.mean(recalls)),
                                  'baseline_majority_accuracy': float(np.mean(baseline))})
            all_correct = np.all(np.column_stack(correct_columns), axis=1)
            joint.append({'pilihan': choice, 'fold': fold, 'n': len(frame),
                          'empat_trait_benar': int(all_correct.sum()),
                          'accuracy_empat_trait': float(all_correct.mean())})
    return pd.DataFrame(per_trait), pd.DataFrame(joint)
'''
