"""OOF-only diagnostics for the two original E54 candidates. No model imports.

Local: python scripts/diagnose_e54_oof_per_question.py INPUT.zip --out /tmp/diag
Colab: run_colab() searches E54 Drive exports, then offers local ZIP upload.
Only aggregate tables are written; no IDs, texts or individual predictions.
"""
from pathlib import Path
import hashlib
import io
import json
import zipfile
import re
import unicodedata
import urllib.request
import numpy as np
import pandas as pd

TRAITS = ('isi', 'organisasi', 'kebahasaan', 'mekanik')
CANDIDATES = ('E54_00_control', 'E54_01_org_lang_ce')
DATASET_SHA = '9889f3e4046a87af89a2477648016fbf1ccb41051054cde45e55b152d4b341ad'
DATASET_URL = 'https://raw.githubusercontent.com/MalikHariyanto/Automated_Essay_Scoring/8f1fd236b9b53dd08e0547914dc39bb1ab312e79/datasets/penelitian/Dataset_AES_4Sekolah.xlsx'
SOURCE_SHA = '0fe6e114b209dc38a1d997043897192a374c263facea756639aae3d79896f331'

def read_oof(path):
    source = Path(path).read_bytes()
    with zipfile.ZipFile(io.BytesIO(source)) as arc:
        if arc.testzip() is not None:
            raise ValueError('ZIP rusak.')
        manifests = [n for n in arc.namelist() if n.endswith('/manifest.json')]
        if len(manifests) != 1:
            raise ValueError('Pilih ZIP hasil E54 asli yang memiliki manifest.json.')
        manifest = json.loads(arc.read(manifests[0])); workbooks = {}
        for entry in manifest['workbooks']:
            names = [n for n in arc.namelist() if n.rsplit('/', 1)[-1] == entry['file']]
            if len(names) != 1:
                raise ValueError('Workbook hilang atau duplikat dalam ZIP.')
            blob = arc.read(names[0])
            if len(blob) != entry['bytes'] or hashlib.sha256(blob).hexdigest() != entry['sha256']:
                raise ValueError('Checksum workbook tidak cocok: ' + entry['file'])
            workbooks[entry['file'][:2]] = blob
        metadata_frame = pd.read_excel(io.BytesIO(workbooks['04']), sheet_name='Info')
        metadata = dict(metadata_frame.itertuples(index=False, name=None))
        raw = pd.read_excel(io.BytesIO(workbooks['04']), sheet_name='Prediksi')
        # TEST rows are discarded here, before any diagnostic calculation.
        frame = raw.loc[raw['stage'].eq('OOF')].copy()
        split = pd.read_excel(io.BytesIO(workbooks['05']), sheet_name='Split')
        configs = pd.read_excel(io.BytesIO(workbooks['05']), sheet_name='Konfigurasi')
    if sorted(frame.scenario.unique()) != list(CANDIDATES):
        raise ValueError('ZIP harus berisi OOF kontrol dan kandidat CE E54; bukan E56.')
    if configs.set_index('candidate').org_lang_ce.to_dict() != dict(zip(CANDIDATES, [False, True])):
        raise ValueError('Konfigurasi kontrol/CE tidak sesuai E54.')
    if metadata.get('development_rows') != 2148:
        raise ValueError('Jumlah development berbeda dari acuan E54.')
    development = set(split.loc[split.bagian.eq('development'), 'id_jawaban'])
    required = ['id_jawaban', 'id_siswa', 'no_soal'] + [t + k for t in TRAITS for k in ['_guru', '_prediksi', '_kategori']]
    if not set(required).issubset(frame):
        raise ValueError('Kolom prediksi E54 tidak lengkap.')
    frame['soal'] = frame.no_soal.astype(str).str.strip().str.replace(r'\.0$', '', regex=True)
    paired = []
    for candidate in CANDIDATES:
        part = frame.loc[frame.scenario.eq(candidate)].sort_values('id_jawaban')
        if len(part) != 2148 or not part.id_jawaban.is_unique or set(part.id_jawaban) != development:
            raise ValueError('OOF tidak mencakup development tepat sekali.')
        paired.append(part)
        for j, trait in enumerate(TRAITS):
            low, high = 1, 4 if j == 0 else 2
            y, pred, cat = [part[trait + suffix].to_numpy() for suffix in ['_guru', '_prediksi', '_kategori']]
            if not np.isfinite(np.column_stack([y, pred, cat])).all():
                raise ValueError('Skor nonfinite.')
            if not np.isin(y, np.arange(low, high + 1)).all() or not ((pred >= low) & (pred <= high)).all():
                raise ValueError('Skor di luar rentang rubrik.')
            labels = np.arange(low, high + 1)
            expected = labels[np.abs(pred[:, None] - labels).argmin(1)]
            if not np.array_equal(cat, expected):
                raise ValueError('Kategori berbeda dari aturan asli, termasuk tie ke kategori lebih rendah.')
    columns = ['id_jawaban', 'id_siswa', 'soal'] + [t + '_guru' for t in TRAITS]
    pd.testing.assert_frame_equal(paired[0][columns].reset_index(drop=True), paired[1][columns].reset_index(drop=True), check_dtype=False)
    return frame, metadata, hashlib.sha256(source).hexdigest()

def add_context_versions(frame, dataset_path=None):
    path = Path(dataset_path) if dataset_path else Path('/tmp/e54_oof_diagnostic_input/Dataset_AES_4Sekolah.xlsx')
    if dataset_path is None and (not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != DATASET_SHA):
        print('Mengunduh dataset acuan GitHub untuk memeriksa versi soal...')
        with urllib.request.urlopen(DATASET_URL, timeout=90) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != DATASET_SHA:
            raise ValueError('Checksum dataset GitHub berbeda; pemeriksaan tidak dilewati.')
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix('.download'); pending.write_bytes(raw); pending.replace(path)
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != DATASET_SHA:
        raise ValueError('Dataset bukan versi GitHub acuan E54.')
    source = pd.read_excel(path, sheet_name='Sheet1', usecols=['ID_Jawaban', 'No_Soal', 'Pertanyaan', 'Kunci_Jawaban'])
    source['_key'] = source.ID_Jawaban.astype(str)
    if not source['_key'].is_unique:
        raise ValueError('ID dataset tidak unik.')
    def normalized(text, question=False):
        value = re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', str(text))).strip()
        # Only the numbering prefix is ignored for this diagnostic grouping.
        # Meaningful instructions remain; model inputs are never modified.
        if question:
            value = re.sub(r'^soal\s+\d+\.\s*', '', value, flags=re.I)
        return value.casefold()
    source['versi_soal'] = [hashlib.sha256(json.dumps([str(no), normalized(q, True), normalized(ref)], ensure_ascii=False).encode()).hexdigest()[:12]
                            for no, q, ref in source[['No_Soal', 'Pertanyaan', 'Kunci_Jawaban']].itertuples(index=False, name=None)]
    lookup = source.set_index('_key')
    keys = frame.id_jawaban.astype(str)
    if not keys.isin(lookup.index).all():
        raise ValueError('Jawaban OOF tidak cocok dengan ID dataset acuan.')
    original_numbers = lookup.loc[keys, 'No_Soal'].astype(str).str.replace(r'\.0$', '', regex=True).to_numpy()
    if not np.array_equal(original_numbers, frame.soal.to_numpy()):
        raise ValueError('Nomor soal ZIP berbeda dari dataset acuan.')
    frame = frame.copy(); frame['versi_soal'] = lookup.loc[keys, 'versi_soal'].to_numpy()
    return frame

def question_key(value):
    text = str(value)
    return (0, int(text)) if text.isdecimal() else (1, text)

def metric_row(part, trait):
    y = part[trait + '_guru'].to_numpy(); pred = part[trait + '_prediksi'].to_numpy(); cat = part[trait + '_kategori'].to_numpy()
    high = 4 if trait == 'isi' else 2; span = high - 1
    # Equivalent to quadratic-weighted kappa on equally spaced rubric categories.
    denominator = np.var(y) + np.var(cat) + (y.mean() - cat.mean()) ** 2
    qwk = float(1 - np.mean((y - cat) ** 2) / denominator) if denominator > 0 else np.nan
    present = np.unique(y); n1 = int((y == 1).sum()); n2 = int((y == 2).sum())
    error = pred - y; rmse = float(np.sqrt(np.mean(error ** 2)))
    row = dict(n=len(y), n_siswa=part.id_siswa.nunique(), n_kategori_guru=len(present),
               QWK=qwk, QWK_terdefinisi=bool(np.isfinite(qwk)),
               RMSE=rmse, NRMSE=rmse / span, MAE=float(abs(error).mean()), NMAE=float(abs(error).mean()) / span,
               bias_poin=float(error.mean()), bias_normalisasi=float(error.mean()) / span,
               benar=int((y == cat).sum()), accuracy=float((y == cat).mean()),
               majority_baseline=float(max((y == label).sum() for label in present) / len(y)),
               balanced_accuracy_present=float(np.mean([(cat[y == label] == label).mean() for label in present])),
               n_skor1=n1, recall_skor1=float((cat[y == 1] == 1).mean()) if n1 else np.nan,
               n_skor2=n2, recall_skor2=float((cat[y == 2] == 2).mean()) if n2 else np.nan)
    if high == 2:
        positives = y == 1
        # Score-1 detection uses negative continuous score, with average ranks for ties.
        ranks = pd.Series(-pred).rank(method='average').to_numpy()
        row['AUROC_skor1'] = float((ranks[positives].sum() - n1 * (n1 + 1) / 2) / (n1 * n2)) if n1 and n2 else np.nan
        for a in [1, 2]:
            for b in [1, 2]:
                row[f'guru{a}_pred{b}'] = int(((y == a) & (cat == b)).sum())
    else:
        row['AUROC_skor1'] = np.nan
    warnings = []
    if n1 == 0:
        warnings.append('Tidak ada label1: recall1/AUROC tidak terdefinisi')
    elif n1 < 20:
        warnings.append('Support label1 <20: baca jumlah absolut; jangan simpulkan dari koefisien saja')
    if len(present) == 1:
        warnings.append('Hanya satu kategori guru; interpretasi QWK/balanced accuracy terbatas')
    if not np.isfinite(qwk):
        warnings.append('QWK tidak terdefinisi; tidak diganti nol')
    row['catatan'] = '; '.join(warnings)
    return row

def analyze(path, dataset_path=None):
    frame, metadata, sha = read_oof(path)
    if metadata.get('dataset_sha256') != DATASET_SHA:
        raise ValueError('Hash dataset pada ZIP berbeda dari acuan.')
    frame = add_context_versions(frame, dataset_path)
    metrics, counts, matrices, summaries, pairs, version_rows = [], [], [], [], [], []
    for candidate in CANDIDATES:
        all_rows = frame.loc[frame.scenario.eq(candidate)]
        global_rows = [metric_row(all_rows, trait) for trait in TRAITS]
        summaries.append(dict(candidate=candidate, stage='OOF', n_answers=len(all_rows), n_trait_scores=4 * len(all_rows),
                              macro_QWK_4traits=float(np.mean([r['QWK'] for r in global_rows])),
                              normalized_RMSE_4traits=float(np.sqrt(np.mean([r['NRMSE'] ** 2 for r in global_rows]))),
                              correct_trait_scores=sum(r['benar'] for r in global_rows)))
        for soal in sorted(all_rows.soal.unique(), key=question_key):
            part = all_rows.loc[all_rows.soal.eq(soal)]
            for version, subset in part.groupby('versi_soal', sort=True):
                for trait in TRAITS:
                    version_rows.append(dict(candidate=candidate, soal=soal, versi_soal=version, trait=trait, **metric_row(subset, trait)))
            for trait in TRAITS:
                row = dict(candidate=candidate, soal=soal, n_versi_soal=part.versi_soal.nunique(), trait=trait, **metric_row(part, trait)); metrics.append(row)
                high = 4 if trait == 'isi' else 2; y = part[trait + '_guru']; cat = part[trait + '_kategori']
                for a in range(1, high + 1):
                    support = int((y == a).sum())
                    counts.append(dict(candidate=candidate, soal=soal, trait=trait, skor=a, n_guru=support,
                                       persen_guru=100 * support / len(part), n_prediksi=int((cat == a).sum()), persen_prediksi=100 * float((cat == a).mean())))
                    for b in range(1, high + 1):
                        value = int(((y == a) & (cat == b)).sum())
                        matrices.append(dict(candidate=candidate, soal=soal, trait=trait, guru=a, prediksi=b, n=value,
                                             support_guru=support, persen_dalam_skor_guru=100 * value / support if support else np.nan))
    metric_table = pd.DataFrame(metrics)
    first = metric_table.loc[metric_table.candidate.eq(CANDIDATES[0])].set_index(['soal', 'trait'])
    second = metric_table.loc[metric_table.candidate.eq(CANDIDATES[1])].set_index(['soal', 'trait'])
    differences = first[['n', 'n_skor1', 'n_skor2']].copy()
    for key in ['QWK', 'NRMSE', 'recall_skor1', 'AUROC_skor1', 'benar']:
        differences[key + '_kontrol'] = first[key]; differences[key + '_CE'] = second[key]
        differences['delta_' + key] = second[key] - first[key]
    control = frame.loc[frame.scenario.eq(CANDIDATES[0])].set_index('id_jawaban')
    ce = frame.loc[frame.scenario.eq(CANDIDATES[1])].set_index('id_jawaban').loc[control.index]
    for soal in sorted(control.soal.unique(), key=question_key):
        mask = control.soal.eq(soal)
        for trait in TRAITS:
            y = control.loc[mask, trait + '_guru'].to_numpy(); a = control.loc[mask, trait + '_kategori'].to_numpy() == y; b = ce.loc[mask, trait + '_kategori'].to_numpy() == y
            pairs.append(dict(soal=soal, trait=trait, n=len(y), keduanya_benar=int((a & b).sum()), hanya_CE_benar=int((~a & b).sum()),
                              hanya_kontrol_benar=int((a & ~b).sum()), keduanya_salah=int((~a & ~b).sum()),
                              label1_hanya_CE_benar=int(((y == 1) & ~a & b).sum()), label1_hanya_kontrol_benar=int(((y == 1) & a & ~b).sum())))
    info = pd.DataFrame([
        ('scope', 'OOF development E54 saja; tanpa training/refit, perubahan ambang, pemilihan treatment atau evaluasi TEST'),
        ('source_filename', Path(path).name), ('source_sha256', sha),
        ('same_as_uploaded_E54_bytes', sha == SOURCE_SHA),
        ('code', metadata.get('training_code_sha256', metadata.get('code'))),
        ('normalisasi', 'Isi /3; Organisasi, Kebahasaan, Mekanik /1'),
        ('dataset_sha256', DATASET_SHA), ('dataset_url', DATASET_URL),
        ('versi_soal', 'Hash konteks soal+referensi; prefix nomor Soal N. dan whitespace diabaikan hanya untuk pengelompokan diagnostik. Instruksi bermakna dipertahankan; input model tidak diubah.'),
        ('delta', 'CE minus kontrol; delta QWK/recall >0 naik, delta NRMSE >0 memburuk'),
        ('support', 'Support label1 <20 ditandai untuk kehati-hatian deskriptif; bukan ambang lulus penelitian'),
        ('ranking', 'AUROC label1 memakai -prediksi kontinu; hanya didefinisikan jika kedua label biner ada'),
        ('baseline', 'Majority baseline lokal per soal/trait; deskriptif, bukan model yang dipilih dari test'),
        ('privacy', 'Tidak mengekspor ID, teks, atau prediksi individual'),
    ], columns=['field', 'value'])
    tables = {'Info': info, 'Ringkasan OOF': pd.DataFrame(summaries), 'Metrik per Soal': metric_table,
              'Metrik per Versi': pd.DataFrame(version_rows),
              'Fokus Org Lang': metric_table.loc[metric_table.trait.isin(['organisasi', 'kebahasaan'])].copy(),
              'Skor per Soal': pd.DataFrame(counts), 'Confusion per Soal': pd.DataFrame(matrices),
              'CE minus Kontrol': differences.reset_index(), 'Pola Pasangan': pd.DataFrame(pairs)}
    return tables

def export_report(path, out, dataset_path=None):
    path = Path(path); original_sha = hashlib.sha256(path.read_bytes()).hexdigest(); tables = analyze(path, dataset_path)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    book = out / 'Diagnostik_OOF_E54_Per_Soal.xlsx'
    with pd.ExcelWriter(book, engine='openpyxl') as writer:
        for title, frame in tables.items():
            frame.to_excel(writer, sheet_name=title, index=False, na_rep='Tidak terdefinisi')
            ws = writer.sheets[title]; ws.freeze_panes = 'A2'; ws.auto_filter.ref = ws.dimensions
            for column in ws.columns:
                key = column[0].column_letter; ws.column_dimensions[key].width = min(55, max(16, len(str(column[0].value)) + 2))
            from openpyxl.styles import Alignment, Font, PatternFill
            for cell in ws[1]:
                cell.alignment = Alignment(wrap_text=True, vertical='center'); cell.font = Font(bold=True, color='FFFFFF'); cell.fill = PatternFill('solid', fgColor='244F49')
            ws.row_dimensions[1].height = 36
    summary = tables['Ringkasan OOF']
    note = ('DIAGNOSTIK OOF E54 PER SOAL\n\n' + summary.to_string(index=False) +
            '\n\nBuka Fokus Org Lang, Metrik per Soal, Skor per Soal, lalu CE minus Kontrol.\n'
            'QWK tidak terdefinisi dan support kecil ditandai; jangan isi nilai kosong dengan nol.\n'
            'Confusion berupa jumlah dan persen per baris skor guru. Delta = CE minus kontrol.\n'
            'Lihat n_versi_soal dan Metrik per Versi; nomor sama bisa berbeda instruksi.\n'
            'Laporan tidak menentukan treatment baru dan tidak melakukan tuning ambang/test.\n'
            'E56 yang masih berjalan tetap dilanjutkan di runtime asal.\n')
    archive = out / 'Diagnostik_OOF_E54_Per_Soal.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as arc:
        arc.write(book, book.name); arc.writestr('BACA_DULU.txt', note)
    with zipfile.ZipFile(archive) as arc:
        if arc.testzip() is not None:
            raise IOError('ZIP diagnostik gagal diverifikasi.')
    assert hashlib.sha256(path.read_bytes()).hexdigest() == original_sha, 'Source ZIP must remain unchanged.'
    return archive, tables

def run_colab():
    from google.colab import drive, files
    from IPython.display import display
    # All local names stay in this module/function, away from training variables.
    base = Path('/content/drive/MyDrive/AES/E54')
    if not Path('/content/drive/MyDrive').is_dir():
        print('Hubungkan Drive untuk membaca hasil E54 yang sudah selesai.')
        try:
            drive.mount('/content/drive')
        except Exception:
            print('Drive tidak tersedia; pilih ZIP E54 melalui upload berikut.')
    candidates = sorted(p for p in base.glob('runs/*/Hasil_AES_Reset_E54_04_05*.zip') if p.is_file())
    # Exact uploaded archive wins; never silently select another run by mtime.
    exact = [p for p in candidates if hashlib.sha256(p.read_bytes()).hexdigest() == SOURCE_SHA]
    if exact:
        chosen = exact[0]
    else:
        final = [p for p in candidates if '_CV_SELESAI' not in p.name]
        pool = final or candidates
        chosen = pool[0] if len(pool) == 1 else None
    if chosen is None:
        print('Pilih Hasil_AES_Reset_E54_04_05.zip. Beberapa run ditemukan atau file belum ada di Drive.')
        uploaded = files.upload()
        if len(uploaded) != 1:
            raise ValueError('Pilih tepat satu ZIP E54.')
        name, content = next(iter(uploaded.items()))
        chosen = Path('/content/e54_oof_diagnostic_input') / Path(name).name
        chosen.parent.mkdir(parents=True, exist_ok=True); chosen.write_bytes(content)
    print('Input:', chosen)
    archive, tables = export_report(chosen, '/content/e54_oof_diagnostic')
    display(tables['Ringkasan OOF'].round(6))
    display(tables['Fokus Org Lang'].round(6))
    print('Selesai. Tidak menjalankan training/refit. Hasil:', archive)
    print('Jika unduh otomatis tertahan: Files Colab → e54_oof_diagnostic → ZIP → Download.')
    files.download(str(archive))
    return str(archive)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('zip'); parser.add_argument('--out', default='/tmp/e54_oof_diagnostic'); parser.add_argument('--dataset', default=None)
    arguments = parser.parse_args(); artifact, data = export_report(arguments.zip, arguments.out, arguments.dataset)
    print(data['Ringkasan OOF'].to_string(index=False)); print(artifact)
