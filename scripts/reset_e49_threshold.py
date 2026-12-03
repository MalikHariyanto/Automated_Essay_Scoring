"""CPU-only category threshold calibration. No encoder training or raw-score changes."""
import io
import warnings
import zipfile

BINARY_TRAITS = ['organisasi', 'kebahasaan', 'mekanik']
FOUR_TRAITS = ['isi'] + BINARY_TRAITS
E48_TRAINING_CODE = 'b5a26666ba7cdb11c190ee832f556e74be3ec06ccb7fe8043b48c6c9c5f66be0'
EXPECTED_SPLIT = '180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc'


def read_e48_archive(path):
    """Read manifests/config/split and selected OOF only. TEST is deferred until locked."""
    with zipfile.ZipFile(path) as archive:
        if sum(x.file_size for x in archive.infolist()) > 100_000_000:
            raise ValueError('ZIP terlalu besar; pilih hasil 04/05 E48 asli.')
        def member(name):
            choices = [n for n in archive.namelist() if Path(n).name == name]
            if len(choices) != 1:
                raise ValueError('File ZIP hilang/duplikat: ' + name)
            return archive.read(choices[0])
        manifest = json.loads(member('manifest.json'))
        books = {}
        for record in manifest['workbooks']:
            if record['file'] not in ('04_Prediksi_dan_Evaluasi.xlsx', '05_Riwayat_Pelatihan.xlsx'):
                continue
            data = member(record['file'])
            if len(data) != record['bytes'] or hashlib.sha256(data).hexdigest() != record['sha256']:
                raise ValueError('Workbook tidak cocok manifest E48.')
            books[record['file']] = data
    if len(books) != 2:
        raise ValueError('Kedua workbook E48 harus tersedia.')
    info = pd.read_excel(io.BytesIO(books['05_Riwayat_Pelatihan.xlsx']), sheet_name='Info')
    selection = pd.read_excel(io.BytesIO(books['05_Riwayat_Pelatihan.xlsx']), sheet_name='Seleksi')
    configs = pd.read_excel(io.BytesIO(books['05_Riwayat_Pelatihan.xlsx']), sheet_name='Konfigurasi')
    split = pd.read_excel(io.BytesIO(books['05_Riwayat_Pelatihan.xlsx']), sheet_name='Split')
    trials = pd.read_excel(io.BytesIO(books['05_Riwayat_Pelatihan.xlsx']), sheet_name='HPO Trials')
    info = dict(info.values)
    if info.get('experiment') != 'E48_S3_Bayesian_JointTraitTotal' or info.get('training_code_sha256', info.get('code')) != E48_TRAINING_CODE:
        raise ValueError('Bukan hasil E48 dengan kode training acuan.')
    if info.get('split_sha256') != EXPECTED_SPLIT or len(selection) != 1:
        raise ValueError('Split/seleksi E48 tidak sesuai.')
    selected = str(selection.iloc[0].candidate)
    if selected != str(trials.sort_values(['normalized_RMSE_5outputs', 'trial']).iloc[0].candidate):
        raise ValueError('Seleksi E48 bukan minimum objective development.')
    cfgs = configs[configs.candidate == selected]
    if len(cfgs) != 1:
        raise ValueError('Konfigurasi model terpilih hilang/duplikat.')
    workbook = load_workbook(io.BytesIO(books['04_Prediksi_dan_Evaluasi.xlsx']), read_only=True, data_only=True)
    try:
        if dict(list(workbook['Info'].values)[1:]) != info:
            raise ValueError('Info workbook04/05 berbeda.')
        rows = iter(workbook['Prediksi'].values); header = next(rows)
        stage_i, candidate_i = header.index('stage'), header.index('scenario')
        data = [r for r in rows if r[stage_i] == 'OOF' and r[candidate_i] == selected]
    finally:
        workbook.close()
    return {'info': info, 'candidate': selected, 'OOF_objective': float(selection.iloc[0].objective),
            'cfg': cfgs.iloc[0].dropna().to_dict(),
            'split': split, 'oof': pd.DataFrame(data, columns=header),
            'archive_sha256': digest(path), 'workbook04_sha256': hashlib.sha256(books['04_Prediksi_dan_Evaluasi.xlsx']).hexdigest()}


def validate_reference(reference, bundle, rubric_hash):
    if reference['info']['dataset_sha256'] != bundle.source_sha256:
        raise ValueError('Dataset tidak sama dengan E48.')
    if reference['cfg']['rubric_descriptors_sha256'] != rubric_hash:
        raise ValueError('Rubrik tidak sama dengan E48.')
    split = reference['split']
    if len(split) != len(bundle.rows) or split.id_jawaban.duplicated().any():
        raise ValueError('Jumlah/ID split tidak sah.')
    if split.groupby('id_siswa').bagian.nunique().max() != 1 or split.groupby('group').bagian.nunique().max() != 1:
        raise ValueError('Kelompok/siswa melintasi development-test.')
    actual_split = make_joint_split(bundle)
    if actual_split['split_sha256'] != reference['info']['split_sha256']:
        raise ValueError('Hash split tidak dapat direproduksi.')
    saved = split.set_index('id_jawaban')
    expected_test = set(actual_split['test'])
    for i, row in enumerate(bundle.rows):
        if row['row_id'] not in saved.index:
            raise ValueError('ID dataset hilang dari split.')
        r = saved.loc[row['row_id']]
        if r.id_siswa != row['student'] or int(r.group) != int(bundle.groups[i]) or r.bagian != ('test' if i in expected_test else 'development'):
            raise ValueError('Keanggotaan split berbeda.')
    ordered = validate_prediction_frame(reference['oof'], bundle, actual_split['development'], reference['candidate'], 'OOF')
    actual = ordered[[n+'_guru' for n in FOUR_TRAITS+['subtotal']]].to_numpy(float)
    predicted = ordered[[n+'_prediksi' for n in FOUR_TRAITS+['subtotal']]].to_numpy(float)
    objective = float(np.sqrt(np.mean(((actual-predicted)/np.array([3,1,1,1,6]))**2)))
    if not np.isclose(objective, reference['OOF_objective'], rtol=2e-6):
        raise ValueError('Prediksi OOF tidak cocok dengan objective model terpilih E48.')
    return actual_split


def validate_prediction_frame(frame, bundle, indices, candidate, stage):
    expected_ids = [bundle.rows[i]['row_id'] for i in indices]
    if len(frame) != len(indices) or frame.id_jawaban.duplicated().any() or set(frame.id_jawaban) != set(expected_ids):
        raise ValueError('Prediksi harus mencakup setiap ID tepat sekali.')
    if set(frame.stage) != {stage} or set(frame.scenario) != {candidate}:
        raise ValueError('Tahap atau model prediksi berbeda.')
    ordered = frame.set_index('id_jawaban').loc[expected_ids].reset_index()
    if ordered.id_siswa.tolist() != [bundle.rows[i]['student'] for i in indices]:
        raise ValueError('ID siswa pada prediksi berbeda.')
    actual = raw_joint_targets(bundle, indices)
    y = ordered[[n+'_guru' for n in FOUR_TRAITS+['subtotal']]].to_numpy(float)
    if not np.array_equal(y, actual):
        raise ValueError('Skor guru prediksi berbeda dari dataset sumber.')
    for name, low, high in [('isi',1,4), ('organisasi',1,2), ('kebahasaan',1,2), ('mekanik',1,2), ('subtotal',4,10)]:
        values = ordered[name+'_prediksi'].to_numpy(float)
        if not np.isfinite(values).all() or np.any(values < low-1e-6) or np.any(values > high+1e-6):
            raise ValueError('Prediksi mentah tidak sah.')
        np.testing.assert_array_equal(nearest_category(values, low, high), ordered[name+'_kategori'])
    return ordered


def nearest_category(values, low, high):
    cats = np.arange(low, high+1)
    return cats[np.abs(np.asarray(values)[:,None] - cats).argmin(axis=1)]


def binary_category(values, threshold):
    # Keep score-scale convention: exact tie at the threshold belongs to score1.
    return np.where(np.asarray(values) <= threshold, 1, 2)


def category_metrics(y, category, low, high):
    y, category = np.asarray(y), np.asarray(category)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qwk = cohen_kappa_score(y, category, labels=list(range(low,high+1)), weights='quadratic')
    present = np.unique(y)
    return {'QWK': float(qwk) if np.isfinite(qwk) else None,
            'AC2': gwet_ac2(y, category, list(range(low,high+1))) if len(y)>1 else None,
            'accuracy_category': float(np.mean(y==category)), 'correct_count': int(np.sum(y==category)),
            'balanced_accuracy': float(np.mean([np.mean(category[y==k]==k) for k in present])),
            'recall_1': float(np.mean(category[y==1]==1)) if np.any(y==1) else None,
            'recall_2': float(np.mean(category[y==2]==2)) if np.any(y==2) else None}


def fit_thresholds(oof, grid):
    if set(oof.stage) != {'OOF'}:
        raise ValueError('Pemilihan ambang hanya boleh memakai OOF development.')
    grid = sorted(set(float(x) for x in grid))
    if 1.5 not in grid or any(not np.isfinite(t) or not 1 < t < 2 for t in grid):
        raise ValueError('Grid harus antara1dan2 dan mencakup kontrol1,50.')
    selected, search = [], []
    for trait in BINARY_TRAITS:
        y = oof[trait+'_guru'].to_numpy(float); p = oof[trait+'_prediksi'].to_numpy(float)
        if set(np.unique(y)) != {1.,2.}:
            raise ValueError('Kedua kelas harus muncul di data fitting ambang.')
        rows = []
        for t in grid:
            rows.append({'trait': trait, 'threshold': t, **category_metrics(y,binary_category(p,t),1,2)})
        # Objective chosen in advance: QWK; no extra recall/accuracy tuning from test.
        best = min(rows, key=lambda r: (-r['QWK'] if r['QWK'] is not None else float('inf'),
                                       abs(r['threshold']-1.5), r['threshold']))
        selected.append(best); search.extend(rows)
    return pd.DataFrame(selected), pd.DataFrame(search)


def lock_thresholds(reference, selected, grid, rubric_hash, output):
    seal = {'experiment': 'E49_S3_ThresholdCalibration', 'code': E49_CODE_SHA256,
            'parent_archive_sha256': reference['archive_sha256'],
            'dataset_sha256': reference['info']['dataset_sha256'], 'rubric_sha256': rubric_hash,
            'parent_model': reference['candidate'], 'split_sha256': reference['info']['split_sha256'],
            'OOF_content_sha256': identity(reference['oof'].sort_values('id_jawaban').to_dict('records')),
            'grid': [float(t) for t in grid], 'thresholds': dict(zip(selected.trait,selected.threshold)),
            'criterion': 'maximum per-trait OOF QWK; ties closest to1.50 then lower threshold',
            'rule': 'raw_score <= threshold -> 1; otherwise 2',
            'raw_scores_changed': False, 'independent_calibration_validation': False,
            'test_previously_inspected': True}
    seal['sha256'] = identity(seal)
    path = Path(output)/'thresholds_locked.json'; path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and json.loads(path.read_text()) != seal:
        raise ValueError('Ambang tersimpan berbeda. Jangan mengganti setelah melihat test.')
    temp = path.with_suffix('.tmp');temp.write_text(json.dumps(seal,ensure_ascii=False,indent=2,allow_nan=False));temp.replace(path)
    return seal


def verify_seal(seal, output, archive_path):
    disk = json.loads((Path(output)/'thresholds_locked.json').read_text())
    without_hash = {k:v for k,v in disk.items() if k!='sha256'}
    if disk != seal or identity(without_hash) != disk['sha256'] or disk['code'] != E49_CODE_SHA256:
        raise ValueError('Artefak ambang berubah; evaluasi ditolak.')
    if digest(archive_path) != seal['parent_archive_sha256']:
        raise ValueError('ZIP E48 berubah setelah fitting ambang.')
    return disk


def load_test_after_lock(reference, bundle, split, seal, output, archive_path):
    verify_seal(seal,output,archive_path)
    with zipfile.ZipFile(archive_path) as archive:
        choices=[n for n in archive.namelist() if Path(n).name=='04_Prediksi_dan_Evaluasi.xlsx']
        if len(choices)!=1:raise ValueError('Workbook04 ambigu.')
        raw=archive.read(choices[0])
    if hashlib.sha256(raw).hexdigest()!=reference['workbook04_sha256']:
        raise ValueError('Workbook04 berubah.')
    book=load_workbook(io.BytesIO(raw),read_only=True,data_only=True)
    try:
        rows=iter(book['Prediksi'].values);header=next(rows);st=header.index('stage');sc=header.index('scenario')
        values=[r for r in rows if r[st]=='TEST' and r[sc]==reference['candidate']]
    finally:book.close()
    return validate_prediction_frame(pd.DataFrame(values,columns=header),bundle,split['test'],reference['candidate'],'TEST')


def apply_thresholds(frame, seal):
    """Also accepts label-free E48 new-prediction tables. No encoder is executed."""
    out=frame.copy(deep=True)
    for trait in FOUR_TRAITS:
        column=trait+'_prediksi'
        if column not in out or not np.isfinite(out[column].to_numpy(float)).all():
            raise ValueError('Masukkan prediksi mentah E48 untuk keempat trait.')
        values=out[column].to_numpy(float);low,high=(1,4) if trait=='isi' else (1,2)
        if np.any(values<low-1e-6) or np.any(values>high+1e-6):raise ValueError('Prediksi di luar rubrik.')
        out[trait+'_kategori_default']=nearest_category(values,low,high)
        out[trait+'_kategori_kalibrasi']=(binary_category(values,seal['thresholds'][trait]) if trait in BINARY_TRAITS
                                         else out[trait+'_kategori_default'].to_numpy())
        if trait+'_guru' in out:
            out[trait+'_benar_default']=out[trait+'_kategori_default']==out[trait+'_guru']
            out[trait+'_benar_kalibrasi']=out[trait+'_kategori_kalibrasi']==out[trait+'_guru']
    return out


def evaluate_frame(frame, seal, stage):
    annotated=apply_thresholds(frame,seal);metrics=[];recall=[];confusions=[];summaries=[]
    for variant,suffix in [('DEFAULT_1_50','default'),('KALIBRASI','kalibrasi')]:
        for trait in FOUR_TRAITS:
            y=annotated[trait+'_guru'].to_numpy(float);p=annotated[trait+'_prediksi'].to_numpy(float)
            c=annotated[trait+'_kategori_'+suffix].to_numpy();low,high=(1,4) if trait=='isi' else (1,2)
            metrics.append({'stage':stage,'variant':variant,'trait':trait,'n':len(y),
                'RMSE_raw':float(np.sqrt(np.mean((y-p)**2))),'Pearson_raw':float(np.corrcoef(y,p)[0,1]) if np.ptp(y)>0 and np.ptp(p)>0 else None,
                **category_metrics(y,c,low,high)})
            for label in range(low,high+1):
                mask=y==label
                recall.append({'stage':stage,'variant':variant,'trait':trait,'label':label,
                    'support':int(mask.sum()),'recall':float(np.mean(c[mask]==label)) if mask.any() else None})
            if trait in BINARY_TRAITS:
                confusions.append({'stage':stage,'variant':variant,'trait':trait,
                    **{f'guru_{a}_pred_{b}':int(np.sum((y==a)&(c==b))) for a in (1,2) for b in (1,2)}})
        for scope,traits in [('FOUR_TRAITS',FOUR_TRAITS),('THREE_BINARY',BINARY_TRAITS)]:
            subset=[r for r in metrics if r['variant']==variant and r['trait'] in traits]
            correct=annotated[[t+'_benar_'+suffix for t in traits]].to_numpy(bool)
            summaries.append({'stage':stage,'variant':variant,'scope':scope,'n_answers':len(annotated),
                              'n_trait_scores':int(correct.size),'correct_trait_scores':int(correct.sum()),
                              'accuracy_mean_traits':float(correct.mean()),'joint_correct_answers':int(correct.all(1).sum()),
                              'macro_QWK':float(np.mean([r['QWK'] for r in subset if r['QWK'] is not None])),
                              'macro_balanced_accuracy':float(np.mean([r['balanced_accuracy'] for r in subset]))})
    m=pd.DataFrame(metrics)
    # Changes to categorical decisions must not masquerade as raw-score improvement.
    before=m[m.variant=='DEFAULT_1_50'].set_index('trait');after=m[m.variant=='KALIBRASI'].set_index('trait')
    pd.testing.assert_frame_equal(before[['RMSE_raw','Pearson_raw']],after[['RMSE_raw','Pearson_raw']])
    return {'metrics':m,'recall':pd.DataFrame(recall),'confusion':pd.DataFrame(confusions),
            'summary':pd.DataFrame(summaries),'predictions':annotated}


def export_e49(reference, seal, selected, search, oof_eval, test_eval, output):
    phases=[oof_eval]+([test_eval] if test_eval is not None else [])
    tables04={'Metrik Per Trait':pd.concat([x['metrics'] for x in phases],ignore_index=True),
              'Ringkasan':pd.concat([x['summary'] for x in phases],ignore_index=True),
              'Recall per Skor':pd.concat([x['recall'] for x in phases],ignore_index=True),
              'Confusion Biner':pd.concat([x['confusion'] for x in phases],ignore_index=True),
              'Prediksi OOF Fit':oof_eval['predictions']}
    if test_eval is not None:tables04['Prediksi Test']=test_eval['predictions']
    tables05={'Ambang Terpilih':selected,'Grid OOF Fit':search,
              'Konfigurasi Model Sumber':pd.DataFrame([{'field':k,'value':v} for k,v in reference['cfg'].items()]),
              'Split':reference['split']}
    meta={'experiment':'E49_S3_ThresholdCalibration','code':E49_CODE_SHA256,
          'parent_E48_training_code':E48_TRAINING_CODE,'parent_model':reference['candidate'],
          'dataset_sha256':seal['dataset_sha256'],'rubric_sha256':seal['rubric_sha256'],
          'split_sha256':seal['split_sha256'],'source_archive_sha256':seal['parent_archive_sha256'],
          'thresholds':seal['thresholds'],'selection_sha256':seal['sha256'],
          'encoder_training_performed':False,'raw_scores_changed':False,
          'RMSE_Pearson_unchanged':True,'Isi_subtotal_total100_unchanged':True,
          'OOF_is_calibrator_fit_data':True,'independent_calibration_validation':False,
          'test_previously_inspected_in_research':True,'test_used_for_threshold_selection':False,
          'claim_scope':'posthoc development fit and exploratory reused E48 holdout',
          'test_evaluated':test_eval is not None}
    path=Path(output)/('Hasil_AES_Reset_E49_04_05.zip' if test_eval is not None else 'Hasil_AES_Reset_E49_OOF_Fit.zip')
    export_excel_zip(path,{'04_Prediksi_dan_Evaluasi':tables04,'05_Kalibrasi_Ambang':tables05},meta)
    return path
