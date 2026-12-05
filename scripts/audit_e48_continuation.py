"""E48 continuation: verified archived results/data/source, without trained weights.

Only stdlib and openpyxl. No Torch/Transformers, model inference or training.
A missing trained checkpoint is a pending audit stage, not a fabricated result.
"""
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from collections import Counter
import ast
import hashlib
import io
import json
import math
import statistics
import time
import traceback
import zipfile

REPOSITORY = 'MalikHariyanto/Automated_Essay_Scoring'
E48_COMMIT = 'c09ccd3d0b588d9bece6ac0d664b231618bff4bd'
DATA_COMMIT = '8f1fd236b9b53dd08e0547914dc39bb1ab312e79'
CANDIDATE = 'E48_00_control'
EXPECTED_SPLIT = '180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc'
INPUTS = {
    'dataset': (DATA_COMMIT, 'datasets/penelitian/Dataset_AES_4Sekolah.xlsx', '9889f3e4046a87af89a2477648016fbf1ccb41051054cde45e55b152d4b341ad'),
    'rubric': (DATA_COMMIT, 'eksperimen/03_tiga_input_multi_trait/rubrik/Rubrik_AES_Guru_E35.xlsx', '5e36066dfa31d8b158bd54a14211046099ea752ef6f1156866f4c6a34ecf87e3'),
    'summary': (E48_COMMIT, 'eksperimen/03_tiga_input_multi_trait/output/checkpoints/E48.json', 'fdeb11ed2c0d70b9a323cdf4612f447c29f2a514766ac872a221025dc0d923b3'),
    'notebook': (E48_COMMIT, 'notebooks/multitrait_reset/AES_Reset_E48_S3_Bayesian_MultiTrait_Total_GPU.ipynb', '9b9a343c8067296310fc72f9dea7e5779950f3b2004568c50f7ae720646995be'),
}
TRAITS = {'isi': ('Skor_Isi', 1, 4, 4), 'organisasi': ('Skor_Organisasi', 1, 2, 2),
          'kebahasaan': ('Skor_Tata_Bahasa', 1, 2, 2), 'mekanik': ('Skor_Mekanik', 1, 2, 2)}
SEARCH_REFS = ('codex/e48-s3-bayesian', 'codex/aes-learning')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.pending')
    pending.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2))
    pending.replace(path)


def fetch_checked(url, destination, expected, opener=urlopen):
    destination = Path(destination)
    if destination.is_file() and sha256(destination) == expected:
        return destination, True
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_suffix(destination.suffix + '.download')
    try:
        with opener(Request(url, headers={'User-Agent': 'AES-E48-continuation'}), timeout=45) as response, pending.open('wb') as out:
            for chunk in iter(lambda: response.read(1024 * 1024), b''):
                out.write(chunk)
        if sha256(pending) != expected:
            raise ValueError('Checksum sumber berbeda: ' + destination.name)
        pending.replace(destination)
    finally:
        pending.unlink(missing_ok=True)
    return destination, False


def workbook_records(path, sheet):
    from openpyxl import load_workbook
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        if sheet not in book.sheetnames:
            raise ValueError('Sheet sumber hilang: ' + sheet)
        rows = iter(book[sheet].values)
        header = next(rows)
        return [dict(zip(header, row)) for row in rows if any(v is not None for v in row)]
    finally:
        book.close()


def audit_data(paths):
    rows = workbook_records(paths['dataset'], 'Sheet1')
    retained, excluded = [], []
    for row in rows:
        values = [row[col] for col, _, _, _ in TRAITS.values()]
        if any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or int(v) != v for v in values):
            raise ValueError('Label bukan integer finite; audit tidak mengoreksi skor.')
        if any(v == 0 for v in values):
            excluded.append(row)
            continue
        if any(not low <= v <= high for v, (_, low, high, _) in zip(values, TRAITS.values())):
            raise ValueError('Label di luar ruang skor aktif E48.')
        if sum(values) != row['Skor_Total']:
            raise ValueError('Subtotal sumber berbeda dari jumlah empat skor.')
        if any(not isinstance(row[k], str) or not row[k].strip() for k in ['Pertanyaan', 'Kunci_Jawaban', 'Jawaban']):
            raise ValueError('Tiga teks tidak lengkap.')
        retained.append(row)
    if (len(rows), len(retained), len(excluded), len({r['ID_Siswa'] for r in retained})) != (2690, 2688, 2, 269):
        raise ValueError('Cakupan data berbeda dari E48 yang dikunci.')
    keys = [(r['ID_Siswa'], r['No_Soal']) for r in retained]
    if len(keys) != len(set(keys)):
        raise ValueError('Kunci siswa/soal duplikat.')
    distribution = []
    for trait, (column, _, _, _) in TRAITS.items():
        for label, count in sorted(Counter(r[column] for r in retained).items()):
            distribution.append({'trait': trait, 'label': label, 'n': count, 'share': count / len(retained)})
    contexts = []
    for number in sorted({r['No_Soal'] for r in retained}):
        group = [r for r in retained if r['No_Soal'] == number]
        questions = {r['Pertanyaan'] for r in group}
        references = {r['Kunci_Jawaban'] for r in group}
        contexts.append({'no_soal': number, 'n': len(group), 'unique_questions': len(questions),
                         'unique_keys': len(references), 'question_word_min': min(len(t.split()) for t in questions),
                         'question_word_max': max(len(t.split()) for t in questions),
                         'note': 'Jumlah kata, bukan token; tidak mengulang audit tokenizer.'})
    rubric = workbook_records(paths['rubric'], 'Rubrik')
    levels = {name: sorted(int(r['Skor']) for r in rubric if r['Aspek'] == name) for name in TRAITS}
    if levels != {'isi': [0, 1, 2, 3, 4], 'organisasi': [0, 1, 2], 'kebahasaan': [0, 1, 2], 'mekanik': [0, 1, 2]}:
        raise ValueError('Rentang rubrik sumber berubah.')
    facts = {'before': len(rows), 'retained': len(retained), 'excluded_pending_zero': len(excluded),
             'students_retained': 269, 'rubric_levels': levels,
             'zero_note': 'Rubrik mengizinkan0; dua respons pending tetap dipisahkan seperti run E48, bukan relabel.'}
    return {'Komposisi Skor': distribution, 'Konsistensi Konteks': contexts,
            'Rubrik Sumber': rubric}, facts


def audit_results(paths, data_facts, distribution):
    archive = json.loads(Path(paths['summary']).read_text())
    metadata = archive['metadata']
    if metadata['split_sha256'] != EXPECTED_SPLIT or (metadata['development_rows'], metadata['test_rows']) != (2148, 540):
        raise ValueError('Metadata split arsip bukan E48.')
    selected = archive['tables']['Seleksi']
    if len(selected) != 1 or selected[0]['candidate'] != CANDIDATE or selected[0]['refit_epochs'] != 4:
        raise ValueError('Arsip bukan resep E48 kontrol/refit4 yang disepakati.')
    cfg = [r['config'] for r in archive['candidate_configurations'] if r['candidate'] == CANDIDATE]
    if len(cfg) != 1:
        raise ValueError('Konfigurasi kontrol ambigu.')
    cfg = cfg[0]
    metric_source = [r for r in archive['tables']['Metrik OOF dan Test'] if r['candidate'] == CANDIDATE and r['output'] in TRAITS]
    if len(metric_source) != 8 or len({(r['stage'], r['output']) for r in metric_source}) != 8:
        raise ValueError('Empat metrik per trait OOF/TEST tidak lengkap/duplikat.')
    metrics = []
    for r in metric_source:
        if r['stage'] not in ('OOF', 'TEST') or r['n'] != (2148 if r['stage'] == 'OOF' else 540):
            raise ValueError('Stage/ukuran evaluasi arsip tidak cocok.')
        _, low, high, full_span = TRAITS[r['output']]
        if not all(isinstance(r[k], (int, float)) and math.isfinite(r[k]) for k in ['RMSE', 'Pearson', 'QWK', 'AC2']):
            raise ValueError('Metrik utama tidak finite.')
        if not 0 <= r['correct_category_count'] <= r['n'] or r['RMSE'] < 0:
            raise ValueError('Hitungan/metrik tidak sah.')
        metrics.append({'stage': r['stage'], 'trait': r['output'], 'n': r['n'], 'RMSE_raw': r['RMSE'],
                        'Pearson': r['Pearson'], 'QWK': r['QWK'], 'Gwet_AC2': r['AC2'],
                        'NRMSE_rubrik_penuh': r['RMSE'] / full_span,
                        'NRMSE_aktif_run': r['RMSE'] / (high-low),
                        'correct': r['correct_category_count'],
                        'provenance': 'ARCHIVED_E48_AGGREGATE; bukan inferensi/perhitungan ulang prediksi'})
    lookup = {(r['stage'], r['trait']): r for r in metrics}
    gaps = []
    for trait in TRAITS:
        a, b = lookup['OOF', trait], lookup['TEST', trait]
        gaps.append({'trait': trait, 'QWK_OOF': a['QWK'], 'QWK_TEST': b['QWK'],
                     'delta_TEST_minus_OOF': b['QWK']-a['QWK'], 'RMSE_OOF_raw': a['RMSE_raw'],
                     'RMSE_TEST_raw': b['RMSE_raw'], 'note': 'Deskriptif; bukan bukti sebab/fitur atau pemilihan treatment.'})
    recalls = [r for r in archive['tables']['Recall per Skor'] if r['candidate'] == CANDIDATE and r['output'] in TRAITS]
    if len({(r['stage'],r['output'],r['label']) for r in recalls}) != len(recalls):
        raise ValueError('Rekap kelas arsip duplikat.')
    counts = {}
    for trait in TRAITS:
        for stage in ('OOF','TEST'):
            rr = [r for r in recalls if r['output'] == trait and r['stage'] == stage]
            expected_labels = set(range(TRAITS[trait][1],TRAITS[trait][2]+1))
            if {r['label'] for r in rr} != expected_labels or sum(r['support'] for r in rr) != lookup[stage,trait]['n']:
                raise ValueError('Support kategori arsip tidak konsisten.')
            for r in rr:
                product = r['support'] * r['recall']
                if abs(product-round(product)) > 1e-6:
                    raise ValueError('Recall arsip tidak menghasilkan hitungan integer.')
                counts[stage,trait,r['label']] = (r['support'],round(product))
            if sum(counts[stage,trait,l][1] for l in expected_labels) != lookup[stage,trait]['correct']:
                raise ValueError('Jumlah tepat tidak cocok dengan rekap kelas.')
        for row in [r for r in distribution if r['trait'] == trait]:
            if counts['OOF',trait,row['label']][0]+counts['TEST',trait,row['label']][0] != row['n']:
                raise ValueError('Support OOF+TEST berbeda dari label sumber.')
    binary = []
    for trait in ('organisasi','kebahasaan','mekanik'):
        for stage in ('OOF','TEST'):
            n1,c1=counts[stage,trait,1];n2,c2=counts[stage,trait,2]
            binary.append({'stage':stage,'trait':trait,'gold1_pred1':c1,'gold1_pred2':n1-c1,
                           'gold2_pred1':n2-c2,'gold2_pred2':c2,
                           'note':'Direkonstruksi dari support×recall arsip; tidak ada pencocokan ID/prediksi individual.'})
    history = [r for r in archive['tables']['Riwayat CV'] if r['candidate'] == CANDIDATE]
    folds = []
    for f in range(1,6):
        hh = sorted([r for r in history if r['fold'] == f],key=lambda r:r['epoch'])
        if not hh or [r['epoch'] for r in hh] != list(range(1,len(hh)+1)):
            raise ValueError('Riwayat epoch fold tidak utuh.')
        for r in hh:
            expected = (r['trait_loss']+cfg['total_loss_weight']*r['subtotal_loss'])/(1+cfg['total_loss_weight'])
            if not math.isclose(r['loss'],expected,rel_tol=3e-6,abs_tol=2e-7):
                raise ValueError('Komposisi loss dasar arsip berbeda.')
        best = min(hh,key=lambda r:r['validation_normalized_RMSE_5outputs'])
        if len(hh) != cfg['epochs'] and len(hh)-best['epoch'] != cfg['early_stopping_patience']:
            raise ValueError('Early stopping tidak cocok arsip.')
        folds.append({'fold':f,'epochs':len(hh),'best_epoch':best['epoch'],
                      'best_validation_NRMSE5':best['validation_normalized_RMSE_5outputs'],
                      'note':'Best epoch dari riwayat arsip; tidak memuat bobot fold.'})
    if math.ceil(statistics.median(r['best_epoch'] for r in folds)) != selected[0]['refit_epochs']:
        raise ValueError('Epoch refit arsip tidak cocok median CV.')
    facts={'candidate':CANDIDATE,'split_sha256':EXPECTED_SPLIT,'cv_epochs':len(history),
           'refit_epochs_archived':4,'new_training':False,'new_inference':False,
           'macro_QWK_OOF':statistics.mean(r['QWK'] for r in metrics if r['stage']=='OOF'),
           'macro_QWK_TEST':statistics.mean(r['QWK'] for r in metrics if r['stage']=='TEST'),
           'scope':'audit konsistensi/agregat arsip; bukan verifikasi ulang metrik dari prediksi individual'}
    return {'Metrik Utama Arsip':metrics,'Gap OOF TEST':gaps,'Kesalahan Biner Arsip':binary,
            'Riwayat CV Arsip':history,'Checkpoint CV Arsip':folds,
            'Konfigurasi E48':[{'parameter':k,'value':v} for k,v in cfg.items()]},facts


def audit_source(path):
    notebook=json.loads(Path(path).read_text())
    if notebook['metadata']['aes_standalone']['training_code_sha256'] != 'b5a26666ba7cdb11c190ee832f556e74be3ec06ccb7fe8043b48c6c9c5f66be0':
        raise ValueError('Identitas source training E48 berbeda.')
    found={}
    for cell in notebook['cells']:
        if cell['cell_type']!='code':continue
        for node in ast.parse(''.join(cell['source'])).body:
            if isinstance(node,(ast.FunctionDef,ast.ClassDef)):
                found[node.name]=node
    required={'contexts_from_bundle','pair_content_windows','paired_pretrained_values','PromptAwareHeads',
              'MultiTraitModel','joint_loss','JointEngine','cached_fit'}
    if not required.issubset(found):raise ValueError('Definisi jalur source E48 tidak lengkap.')
    engine=found['JointEngine']
    forward=next(n for n in engine.body if isinstance(n,ast.FunctionDef) and n.name=='forward')
    teacher_access=[n for n in ast.walk(forward) if isinstance(n,ast.Attribute) and n.attr=='y']
    if teacher_access:raise ValueError('Jalur forward perlu pemeriksaan manual: akses atribut y.')
    return [
        {'path':'Tiga input','fact':'Soal+kunci+jawaban disusun bersama melalui context/window asli.', 'evidence':'contexts_from_bundle / pair_content_windows'},
        {'path':'RoBERTa','fact':'Encoder fine-tuning, ScalarMix pertrait, CLS dan token attention.', 'evidence':'MultiTraitModel'},
        {'path':'BGE','fact':'Frozen feature extractor; mean CLS window dan L2; projection1024→256.', 'evidence':'paired_pretrained_values / MultiTraitModel'},
        {'path':'Concat','fact':'CLS768 + proyeksiBGE256 →1024 pertrait.', 'evidence':'MultiTraitModel.forward'},
        {'path':'Rubrik','fact':'Satu embedding pertrait untuk queryattention; kontribusi trained belum diukur.', 'evidence':'PromptAwareHeads.trait_state'},
        {'path':'Head','fact':'Softmax kategori→expectedscore; empat trait dan subtotal tambahan.', 'evidence':'PromptAwareHeads.finish / FusionJoint'},
        {'path':'Label','fact':'Tidak ditemukan akses .y pada fungsi engine.forward yang dipindai; label dipakai loss.', 'evidence':'JointEngine.forward / joint_loss'},
        {'path':'Batas','fact':'Pemeriksaan source bukan replay bobot/aktivasi atau bukti kualitas fitur.', 'evidence':'STATIC_SOURCE_AUDIT_ONLY'},
    ]


def inspect_github_artifacts(opener=urlopen):
    """Small REST metadata only, no git clone, model/cache payload or auth input."""
    checked=[];failures=[]
    for ref in SEARCH_REFS:
        try:
            url='https://api.github.com/repos/'+REPOSITORY+'/git/ref/heads/'+quote(ref,safe='/')
            with opener(Request(url,headers={'User-Agent':'AES-E48-continuation','Accept':'application/vnd.github+json'}),timeout=20) as response:
                commit=json.load(response)['object']['sha']
            if len(commit)!=40 or any(c not in '0123456789abcdef' for c in commit):raise ValueError('Commit tidak sah.')
            url='https://api.github.com/repos/'+REPOSITORY+'/git/trees/'+commit+'?recursive=1'
            with opener(Request(url,headers={'User-Agent':'AES-E48-continuation'}),timeout=20) as response:
                tree=json.load(response)
            if tree.get('truncated'):raise ValueError('Tree terpotong; ketersediaan tidak dapat dipastikan.')
            paths=[r['path'] for r in tree['tree'] if r['type']=='blob']
            weights=[p for p in paths if p.endswith('E48_00_control/refit/model_final_ema.pt')]
            checked.append({'ref':ref,'commit':commit,'matching_refit_weight_paths':weights,
                            'interpretation':'FOUND_NOT_VALIDATED' if weights else 'WEIGHT_NOT_FOUND_IN_THIS_REF'})
        except Exception as error:
            failures.append({'ref':ref,'error_type':type(error).__name__,
                             'message':'Verifikasi akses/inventory gagal; bukan bukti bobot tidak ada.'})
    if failures:status='UNVERIFIED_GITHUB_INVENTORY'
    elif any(r['matching_refit_weight_paths'] for r in checked):status='FOUND_REQUIRES_TRAINED_RUN_VALIDATION'
    else:status='PENDING_TRAINED_ARTIFACTS'
    return {'status':status,'checked':checked,'failures':failures,'trained_inference_executed':False,
            'note':'Hanya dua branch yang disebut diperiksa. Tidak mengunduh/menjalankan bobot; hasil aktivasi tetap belum tersedia.'}


class ContinuationAudit:
    def __init__(self, root, code_sha, downloader=fetch_checked):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.code_sha=code_sha;self.downloader=downloader;self.paths={};self.tables={};self.facts={};self.events=[];self.blocked=False

    def step(self, name, function):
        if self.blocked:
            self.events.append({'stage':name,'status':'SKIPPED_AFTER_BLOCKED_STAGE'});self.save_checkpoint();return
        try:
            function()
            self.events.append({'stage':name,'status':'COMPLETE'})
        except Exception as error:
            self.blocked=True
            self.events.append({'stage':name,'status':'BLOCKED','error_type':type(error).__name__,
                                'message':str(error),'traceback_private':traceback.format_exc()})
            print('Audit terhenti pada',name,':',type(error).__name__,str(error))
            print('Laporan status tetap dibuat; tahap gagal tidak dinyatakan berhasil.')
        self.save_checkpoint()

    def save_checkpoint(self):
        dump(self.root/'audit_checkpoint.json',{'code_sha256':self.code_sha,'events':self.events,
             'sources':{k:sha256(p) for k,p in self.paths.items()},'blocked':self.blocked})

    def load_inputs(self):
        inventory=[]
        for key,(commit,relative,expected) in INPUTS.items():
            url='https://raw.githubusercontent.com/'+REPOSITORY+'/'+commit+'/'+relative
            path,reused=self.downloader(url,self.root/'inputs'/Path(relative).name,expected)
            self.paths[key]=path;inventory.append({'input':key,'commit':commit,'relative_path':relative,
                'sha256':sha256(path),'reused':reused})
        self.tables['Sumber GitHub']=inventory
        print('Empat input GitHub terverifikasi; tidak ada model download.')

    def data(self):
        tables,facts=audit_data(self.paths);self.tables.update(tables);self.facts['data']=facts
        print('Data terverifikasi:',facts['retained'],'jawaban; rubrik sumber tetap.')

    def results(self):
        tables,facts=audit_results(self.paths,self.facts['data'],self.tables['Komposisi Skor']);self.tables.update(tables);self.facts['results']=facts
        print('Arsip kontrol E48, history dan metrik utama terverifikasi; tidak ada inferensi baru.')

    def source(self):
        self.tables['Jalur Source']=audit_source(self.paths['notebook'])

    def inventory(self, inspector=None):
        inspector = inspector or inspect_github_artifacts
        facts=inspector();self.facts['trained_stage']=facts
        self.tables['Ketersediaan Bobot']=facts['checked']+facts['failures']
        print('Status tahap bobot:',facts['status'])

    def finalize(self):
        from openpyxl import Workbook,load_workbook
        self.tables['Status Tahap']=[{k:v for k,v in r.items() if k!='traceback_private'} for r in self.events]
        self.tables['Kelanjutan Audit']=[
            {'stage':'Token dan coverage','status':'PREVIOUSLY_COMPLETED_NOT_RERUN','finding':'2688jawaban; soal/kunci terpotong0, tokenjawaban hilang0 pada kedua tokenizer.',
             'source':'ZIP audit token terdahulu SHA256 bc73140feb6194cfa968f459c5de0a7e7d15b7575a4af5f53c2f3942fc06a622; konteks hasil terverifikasi sebelumnya, bukan dihitung ulang notebook ini.'},
            {'stage':'Data/source/agregat E48','status':'BLOCKED' if self.blocked else 'COMPLETED_FROM_PINNED_GITHUB',
             'finding':'Audit ini tidak menghasilkan prediksi/model terlatih baru.'},
            {'stage':'Aktivasi dan intervensi trained E48','status':'PENDING_NOT_EXECUTED',
             'finding':'Memerlukan bobot refit/cache/sidecar asli; E48.json bukan state_dict. Tidak ada fallback pretrained/random/training.'}]
        self.tables['Batas Interpretasi']=[{'note':s} for s in [
            'Empat metrik utama adalah RMSE/Pearson/QWK/GwetAC2 dari arsip. Nilai bukan evaluasi ulang prediksi individual.',
            'NRMSE rubrikpenuh dan skalaaktif dipisahkan. Mengganti pembagi bukan perbaikan model atau checkpoint.',
            'OOF/TEST historis tetap terpisah; tidak memilih treatment/ambang dari TEST.',
            'Tidak ada training/CV/refit/TEST/tokenizer/encoder baru; tidak membuat E59 atau mengubah label/rubrik.',
            'Tidak mengklaim norm/attention/kontribusi dua encoder terlatih tanpa bobot yang benar.',
            'Hasil baru adalah diagnosis arsip/source. Bila bobot kelak ada, audit refit in-sample berbeda dari OOF/generalization.',
            'Gagal jaringan/inventory bukan bukti artefak tidak ada. Hanya refs yang tercatat diperiksa.',
            'Laporan lokal; tidak memublikasikan data/bobot atau prediksi privat.']]
        report=self.root/'laporan';report.mkdir(exist_ok=True)
        workbook=report/'Audit_E48_Lanjutan.xlsx';pending=workbook.with_suffix('.pending.xlsx')
        wb=Workbook();wb.remove(wb.active)
        def scalar(v):
            if isinstance(v,(dict,list,tuple)):v=json.dumps(v,ensure_ascii=False,allow_nan=False)
            if isinstance(v,str):
                if len(v)>32000:v=v[:31970]+' [dipotong; lihat JSON]'
                if v.startswith(('=','+','-','@')):v="'"+v
            return v
        for name,rows in self.tables.items():
            ws=wb.create_sheet(name[:31]);columns=list(dict.fromkeys(k for r in rows for k in r))
            if not columns:columns=['status'];rows=[{'status':'Tidak ada baris.'}]
            ws.append(columns)
            for row in rows:ws.append([scalar(row.get(c)) for c in columns])
            ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
            for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=24
        wb.save(pending);wb.close();pending.replace(workbook)
        check=load_workbook(workbook,read_only=True,data_only=False)
        try:
            for name,rows in self.tables.items():
                assert check[name[:31]].max_row==max(len(rows),1)+1,'Workbook tidak lengkap: '+name
        finally:check.close()
        status='BLOCKED_REQUIRES_ATTENTION' if self.blocked else 'COMPLETED_AVAILABLE_EVIDENCE_TRAINED_STAGE_PENDING'
        summary={'status':status,'code_sha256':self.code_sha,'events':self.events,'facts':self.facts,
                 'new_training':False,'new_model_inference':False,'individual_predictions_verified':False}
        dump(report/'ringkasan.json',summary);dump(report/'audit_checkpoint.json',json.loads((self.root/'audit_checkpoint.json').read_text()))
        manifest={'status':status,'files':[{'name':p.name,'sha256':sha256(p),'bytes':p.stat().st_size} for p in sorted(report.iterdir()) if p.name!='manifest.json']}
        dump(report/'manifest.json',manifest)
        target=self.root/'Audit_E48_Lanjutan_GitHub.zip';temporary=target.with_suffix('.pending.zip')
        with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(report.iterdir()):z.write(p,target.stem+'/'+p.name)
        with zipfile.ZipFile(temporary) as z:
            assert z.testzip() is None
            for r in manifest['files']:
                assert hashlib.sha256(z.read(target.stem+'/'+r['name'])).hexdigest()==r['sha256']
        temporary.replace(target);self.save_checkpoint()
        print('Status hasil:',status);print('ZIP laporan:',target)
        return target


def download_audit_zip(path):
    path=Path(path).resolve()
    if not path.is_file() or not zipfile.is_zipfile(path):raise ValueError('ZIP audit belum siap.')
    try:
        from google.colab import files
    except ImportError:
        print('Di luar Colab, ambil ZIP dari:',path)
    else:
        try:files.download(str(path))
        except Exception as error:print('Browser belum menerima download:',type(error).__name__,'; ZIP tetap ada di',path)
