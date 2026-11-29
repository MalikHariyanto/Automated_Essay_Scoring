"""Source blocks embedded in the standalone E35 Colab notebook."""

SETTINGS = """# Run all membuka tombol upload file rubrik di Colab pada pemakaian pertama.
# File dan pemetaan empat trait disimpan privat di Drive, lalu dipakai ulang.
FORCE_RUBRIC_UPLOAD = False  # True untuk mengganti file rubrik tersimpan.
RUBRIC_PATH = ''  # Opsional: path file rubrik yang sudah ada di Drive.
"""

VALIDATE = r'''
RUBRIC_PARSER_POLICY = 'rubrik_sheet_only_v2'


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


def rubric_file_text(filename, content):
    """Extract text locally; no model/LLM and no invented rubric criteria."""
    import io
    suffix = Path(filename).suffix.lower()
    if suffix == '.txt':
        return content.decode('utf-8-sig')
    if suffix == '.docx':
        import xml.etree.ElementTree as ET
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            root = ET.fromstring(archive.read('word/document.xml'))
        ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
        return '\n'.join(
            ''.join(t.text or '' for t in p.findall('.//w:t', ns))
            for p in root.findall('.//w:p', ns))
    if suffix == '.pdf':
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(content))
        text = '\n'.join(page.extract_text() or '' for page in reader.pages)
        if not text.strip():
            raise ValueError('PDF ini tidak memuat teks terbaca (mungkin scan). Unggah DOCX/TXT atau PDF dengan teks yang dapat disalin.')
        return text
    if suffix == '.xlsx':
        book = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        try:
            selected = [s for s in book if s.title.strip().casefold() == 'rubrik']
            if len(selected) != 1:
                raise ValueError('Excel rubrik harus memiliki satu sheet bernama Rubrik. Sheet jawaban/nilai tidak dibaca.')
            return '\n'.join('\t'.join(str(v) for v in row if v is not None)
                             for row in selected[0].values if any(v is not None for v in row))
        finally:
            book.close()
    raise ValueError('Unggah rubrik PDF teks, DOCX, XLSX, TXT, atau JSON; bukan workbook jawaban siswa.')


def split_rubric_sections(text):
    names = [name for name, *_ in TRAITS]
    sections = {name: [] for name in names}
    aliases = {'isi': 'isi', 'organisasi': 'organisasi', 'kebahasaan': 'kebahasaan',
               'tata bahasa': 'kebahasaan', 'tata_bahasa': 'kebahasaan', 'mekanik': 'mekanik'}
    heading = re.compile(r'^\s*(?:\d+[.)]?\s*)?(?:(?:aspek|dimensi)\s+)?'
                         r'(tata bahasa|tata_bahasa|kebahasaan|organisasi|mekanik|isi)\b', re.I)
    current = None
    for line in text.splitlines():
        if re.match(r'^\s*TOTAL\b', line, re.I):
            current = None
            continue
        match = heading.match(line)
        if match:
            current = aliases[match.group(1).lower()]
        if current is not None and line.strip():
            sections[current].append(line)
    return {name: '\n'.join(lines) for name, lines in sections.items()}


def rubric_excel_descriptors(content):
    """Read only Rubrik: Aspek/Skor/Deskriptor, including merged aspect headings."""
    import io
    book = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    names = [name for name, *_ in TRAITS]
    records = {name: [] for name in names}
    current, columns = None, None
    try:
        sheets = [s for s in book if s.title.strip().casefold() == 'rubrik']
        if len(sheets) != 1:
            raise ValueError('Gunakan Excel dengan satu sheet bernama Rubrik; jawaban dan nilai tidak dibaca.')
        for row in sheets[0].values:
            headers = {str(value).strip().casefold(): i for i, value in enumerate(row) if value is not None}
            if all(name in headers for name in ('aspek', 'skor', 'deskriptor')):
                columns = {key: headers[key] for key in ('aspek', 'skor', 'deskriptor')}
                continue
            if columns is None:
                continue
            def cell(name):
                i = columns[name]
                return row[i] if i < len(row) else None
            aspect = str(cell('aspek') or '').strip()
            if aspect.upper().startswith('TOTAL'):
                break
            if aspect:
                probe = split_rubric_sections(aspect)
                found = [name for name, value in probe.items() if value]
                if len(found) != 1:
                    raise ValueError('Nama aspek pada sheet Rubrik belum dikenali: '+aspect)
                current = found[0]
            score, descriptor = cell('skor'), cell('deskriptor')
            if descriptor is None or not str(descriptor).strip():
                continue
            if current is None:
                raise ValueError('Deskriptor pada Rubrik tidak mempunyai aspek.')
            try:
                numeric = float(score)
            except (TypeError, ValueError) as error:
                raise ValueError('Skor kategori pada sheet Rubrik harus numerik.') from error
            if not math.isfinite(numeric):
                raise ValueError('Skor rubrik harus berhingga.')
            records[current].append((numeric, str(descriptor).strip()))
    finally:
        book.close()
    if any(not records[name] for name in names):
        raise ValueError('Sheet Rubrik harus memiliki deskriptor untuk empat aspek.')
    print('Rubrik dibaca dari sheet Rubrik saja:', {name: len(records[name]) for name in names})
    return {name: name + '\n' + '\n'.join(f'Skor {score:g}: {text}' for score, text in records[name])
            for name in names}


def review_uploaded_rubric(sections, original, filename):
    """Colab form to check section mapping; filename is automatic."""
    from google.colab import output
    payload = json.dumps({'sections': sections, 'original': original, 'filename': filename}, ensure_ascii=True)
    script = """new Promise(resolve => {
      const data = PAYLOAD;
      const box = document.createElement('div');
      box.style.cssText = 'padding:18px;border:1px solid #888;border-radius:10px;max-width:900px';
      const title = document.createElement('h3');
      title.textContent = 'Rubrik dari file: ' + data.filename; box.appendChild(title);
      const note = document.createElement('p');
      note.textContent = 'Periksa pemisahan empat trait. Jika format dokumen belum terbaca otomatis, salin bagian terkait dari teks file di bawah ke kotak trait. Nama sumber diambil otomatis.';
      box.appendChild(note);
      const details = document.createElement('details');
      const summary = document.createElement('summary'); summary.textContent = 'Lihat teks asli hasil ekstraksi'; details.appendChild(summary);
      const original = document.createElement('pre'); original.textContent = data.original;
      original.style.cssText = 'white-space:pre-wrap;max-height:250px;overflow:auto'; details.appendChild(original); box.appendChild(details);
      const fields = {};
      for (const [name, text] of Object.entries(data.sections)) {
        const label = document.createElement('label'); label.textContent = name; label.style.display = 'block';
        const area = document.createElement('textarea'); area.value = text;
        area.style.cssText = 'width:100%;min-height:90px;display:block;margin:6px 0 14px';
        label.appendChild(area); box.appendChild(label); fields[name] = area;
      }
      const status = document.createElement('p'); box.appendChild(status);
      const button = document.createElement('button'); button.textContent = 'Gunakan rubrik dari file ini';
      button.onclick = () => {
        const values = Object.fromEntries(Object.entries(fields).map(([name, area]) => [name, area.value.trim()]));
        if (Object.values(values).some(text => !text)) {status.textContent = 'Lengkapi pemetaan empat trait dari teks file sebelum melanjutkan.'; return;}
        button.disabled = true; status.textContent = 'Rubrik dipakai. Proses Python dilanjutkan.'; resolve(values);
      };
      box.appendChild(button); document.body.appendChild(box);
    })""".replace('PAYLOAD', payload)
    return output.eval_js(script, timeout_sec=3600)


def resolve_rubric_input(path, source, texts, saved_path, upload=None, review=None, force_upload=False):
    """Default Colab path is files.upload; no terminal input for document names."""
    names = [name for name, *_ in TRAITS]
    saved_path = Path(saved_path)
    if not path and not force_upload and saved_path.is_file():
        saved = json.loads(saved_path.read_text(encoding='utf-8'))
        if isinstance(saved, dict) and saved.get('uploaded_file_sha256') and saved.get('parser_policy') == RUBRIC_PARSER_POLICY:
            result = read_rubric_descriptors(saved_path, '', {})
            print('Rubrik privat dari Drive dipakai ulang:', saved_path)
            print('Untuk mengganti file, set FORCE_RUBRIC_UPLOAD = True lalu jalankan ulang cell ini.')
            return result
        raw = saved_path.parent / 'uploads' / str(saved.get('uploaded_file_sha256', '')) / Path(str(saved.get('uploaded_file', ''))).name if isinstance(saved, dict) else None
        if raw is not None and raw.is_file():
            path = str(raw)
            print('Cache pembaca lama diperbarui dari file asli tersimpan; khusus Excel hanya sheet Rubrik.')
        else:
            print('Konfigurasi lama perlu file rubrik asli sekali untuk pembaca yang baru.')
    if path:
        filename = Path(path).name
        content = Path(path).read_bytes()
    else:
        if upload is None:
            if 'google.colab' not in sys.modules:
                raise ValueError('Buka notebook di Google Colab untuk upload rubrik, atau isi RUBRIC_PATH dengan file rubrik.')
            from google.colab import files
            upload = files.upload
        print('Unggah satu FILE RUBRIK guru (PDF teks/DOCX/XLSX/TXT/JSON), bukan dataset jawaban siswa.')
        selected = upload()
        if len(selected) != 1:
            raise ValueError('Pilih tepat satu file rubrik guru, lalu jalankan ulang cell upload.')
        original_name, content = next(iter(selected.items()))
        filename = Path(original_name.replace('\\', '/')).name
    if not filename or filename in ('.', '..'):
        raise ValueError('Nama file rubrik tidak sah.')
    file_sha = hashlib.sha256(content).hexdigest()
    source = f'File rubrik unggahan: {filename}; SHA-256: {file_sha}'
    if Path(filename).suffix.lower() == '.xlsx':
        texts = rubric_excel_descriptors(content)
    elif Path(filename).suffix.lower() == '.json':
        record = json.loads(content.decode('utf-8-sig'))
        if not isinstance(record, dict):
            raise ValueError('JSON rubrik harus berupa objek traits, atau objek empat nama trait.')
        texts = record.get('traits', record)
        if not isinstance(texts, dict) or set(texts) != set(names):
            raise ValueError('JSON harus memuat isi, organisasi, kebahasaan, mekanik.')
    else:
        original = rubric_file_text(filename, content)
        if not original.strip():
            raise ValueError('File rubrik tidak memuat teks yang dapat dibaca.')
        sections = split_rubric_sections(original)
        if review is None and 'google.colab' in sys.modules:
            review = review_uploaded_rubric
        if review is not None:
            texts = review(sections, original, filename)
        elif all(sections.values()):
            texts = sections
        else:
            raise ValueError('Pemisahan trait belum lengkap. Buka di Colab untuk memeriksa pemetaan dari teks file.')
    texts, identity = read_rubric_descriptors('', source, texts)
    record = {'source': source, 'traits': texts, 'uploaded_file': filename, 'uploaded_file_sha256': file_sha,
              'parser_policy': RUBRIC_PARSER_POLICY}
    original_path = saved_path.parent / 'uploads' / file_sha / filename
    original_path.parent.mkdir(parents=True, exist_ok=True)
    original_path.write_bytes(content)
    version_path = saved_path.with_name(f'{saved_path.stem}_{identity}.json')
    dump(version_path, record)
    dump(saved_path, record)
    print('File asli disimpan privat:', original_path)
    print('Pemetaan rubrik tersimpan:', saved_path)
    return texts, identity


RUBRIC_SAVED_PATH = ((DRIVE_MOUNT / 'MyDrive' / 'AES' / 'rubrics') if IN_COLAB
                     else Path('private_inputs') / 'rubrics') / 'Rubrik_AES_SemiFinal_E35.json'
rubric_texts, RUBRIC_DESCRIPTOR_SHA256 = resolve_rubric_input(
    RUBRIC_PATH, '', {name: '' for name, *_ in TRAITS}, RUBRIC_SAVED_PATH,
    force_upload=FORCE_RUBRIC_UPLOAD,
)
print('Rubrik empat trait siap. SHA-256:', RUBRIC_DESCRIPTOR_SHA256)
print('Teks dari file rubrik menjadi input tetap; skor individual guru hanya menjadi target loss.')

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
