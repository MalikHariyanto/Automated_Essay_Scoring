"""Verify CPU calibration, locked provenance, and unchanged raw model scores."""
import argparse,ast,hashlib,json,tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def check(path):
    import nbformat
    p=ROOT/'notebooks/multitrait_reset/AES_Reset_E49_S3_Kalibrasi_Ambang_CPU.ipynb'
    n=json.loads(p.read_text());nbformat.validate(nbformat.from_dict(n));sha=n['metadata']['aes_standalone']['code_sha256']
    canonical='\n'.join(''.join(c['source']).replace(sha,'__E49_CODE_SHA256__') for c in n['cells'] if c['cell_type']=='code')
    assert hashlib.sha256(canonical.encode()).hexdigest()==sha
    assert p.read_bytes()==(ROOT/'eksperimen/03_tiga_input_multi_trait/notebooks'/p.name).read_bytes()
    ns={'__name__':'e49_check'}
    for c in n['cells']:
        if c['cell_type']=='code':
            assert c['outputs']==[] and c['execution_count'] is None
            source=''.join(c['source']);compile(source,c['id'],'exec')
            assert not any(isinstance(x,(ast.Import,ast.ImportFrom)) and 'torch' in ast.unparse(x) for x in ast.walk(ast.parse(source)))
            if c['metadata']['aes_multitrait_role'] in ['imports','source_support','reference_helpers','threshold_helpers','report_helpers','input_helpers']:
                exec(compile(source,c['id'],'exec'),ns)
    pd,np=ns['pd'],ns['np']
    print('PASS native notebook/schema/fingerprint/mirror, no saved output or Torch import')
    reference=ns['read_e48_archive'](path)
    assert reference['candidate']=='E48_00_control' and len(reference['oof'])==2148 and set(reference['oof'].stage)=={'OOF'}
    dataset=ROOT/'datasets/penelitian/Dataset_AES_4Sekolah.xlsx'
    rubric=ROOT/'eksperimen/03_tiga_input_multi_trait/rubrik/Rubrik_AES_Guru_E35.xlsx'
    bundle=ns['read_joint_data'](dataset,ns['digest'](dataset))
    text=ns['rubric_excel_descriptors'](rubric.read_bytes())
    _,rubric_hash=ns['read_rubric_descriptors'](None,'Rubrik guru unggahan; SHA256:'+ns['digest'](rubric),text)
    split=ns['validate_reference'](reference,bundle,rubric_hash)
    oof=ns['validate_prediction_frame'](reference['oof'],bundle,split['development'],reference['candidate'],'OOF');reference['oof']=oof
    def raises(fn):
        try:fn()
        except (ValueError,AssertionError,KeyError):return
        raise AssertionError('Invalid data/seal accepted')
    raises(lambda:ns['validate_reference'](reference,bundle,'wrongrubric'))
    wrong_objective={**reference,'OOF_objective':.999}
    raises(lambda:ns['validate_reference'](wrong_objective,bundle,rubric_hash))
    altered=oof.copy();altered.loc[0,'isi_guru']=1 if altered.loc[0,'isi_guru']!=1 else 2
    raises(lambda:ns['validate_prediction_frame'](altered,bundle,split['development'],reference['candidate'],'OOF'))
    duplicate=pd.concat([oof.iloc[:-1],oof.iloc[:1]],ignore_index=True)
    raises(lambda:ns['validate_prediction_frame'](duplicate,bundle,split['development'],reference['candidate'],'OOF'))
    grid=[round(i/100,2) for i in range(101,200)]
    selected,search=ns['fit_thresholds'](oof,grid)
    assert len(selected)==3 and len(search)==297
    for row in selected.itertuples():
        all_rows=search[search.trait==row.trait];assert np.isclose(row.QWK,all_rows.QWK.max())
        ties=all_rows[all_rows.QWK==row.QWK]
        expected=min(ties.threshold,key=lambda t:(abs(t-1.5),t));assert row.threshold==expected
    # Nearest rounding equivalence, exact tie, and no arbitrary threshold movement.
    np.testing.assert_array_equal(ns['binary_category'](np.array([1.49,1.5,1.51]),1.5),[1,1,2])
    toy=pd.DataFrame({'stage':['OOF']*4,**{n+'_guru':[1,1,2,2] for n in ns['BINARY_TRAITS']},
                       **{n+'_prediksi':[1.1,1.2,1.8,1.9] for n in ns['BINARY_TRAITS']}})
    ss,_=ns['fit_thresholds'](toy,grid);assert (ss.threshold==1.5).all()
    bad=toy.copy();bad.stage='TEST';raises(lambda:ns['fit_thresholds'](bad,grid))
    raises(lambda:ns['fit_thresholds'](toy,[1.4,1.6]))
    print('PASS real E48 manifest/dataset/rubric/selected-model/split/OOF identities; invalid inputs rejected; full 297-point grid and tie policy')
    # Input UI: same cached public assets and correct E48 Drive lookup, no upload prompt.
    from types import SimpleNamespace
    with tempfile.TemporaryDirectory(prefix='e49_inputs_') as tmp:
        root=Path(tmp)/'AES/E49';inputs=root/'inputs';inputs.mkdir(parents=True)
        ns.update(ROOT_DRIVE=root,INPUT_DIR=inputs,files=SimpleNamespace(upload=lambda: (_ for _ in ()).throw(AssertionError('Unexpected upload'))))
        cached=inputs/'Dataset_AES_4Sekolah.xlsx';cached.write_bytes(dataset.read_bytes())
        assert ns['e49_public_input']('',cached.name,'https://invalid.example',ns['digest'](cached))==cached
        legacy=root.parent/'E48/runs/one';legacy.mkdir(parents=True)
        existing=legacy/'Hasil_AES_Reset_E48_04_05.zip';existing.write_bytes(path.read_bytes())
        assert ns['e49_private_archive']('')==existing
    print('PASS E49 public input cache and private E48 Drive lookup without upload')

    with tempfile.TemporaryDirectory(prefix='e49_check_') as tmp:
        out=Path(tmp)
        seal=ns['lock_thresholds'](reference,selected,grid,rubric_hash,out)
        assert ns['lock_thresholds'](reference,selected,grid,rubric_hash,out)==seal
        # Fitting output remains identical independently of any later test evaluation.
        before_json=(out/'thresholds_locked.json').read_bytes()
        test=ns['load_test_after_lock'](reference,bundle,split,seal,out,path)
        assert len(test)==540
        oe=ns['evaluate_frame'](oof,seal,'OOF_CALIBRATOR_FIT');te=ns['evaluate_frame'](test,seal,'TEST_EXPLORATORY')
        for frame,result in [(oof,oe),(test,te)]:
            for name in ['isi','organisasi','kebahasaan','mekanik','subtotal']:
                np.testing.assert_array_equal(frame[name+'_prediksi'],result['predictions'][name+'_prediksi'])
            np.testing.assert_array_equal(frame.subtotal_jumlah_trait,result['predictions'].subtotal_jumlah_trait)
            np.testing.assert_array_equal(frame.isi_kategori,result['predictions'].isi_kategori_kalibrasi)
            assert (result['metrics'].groupby('trait').RMSE_raw.nunique()==1).all()
            assert (result['metrics'].groupby('trait').Pearson_raw.nunique()==1).all()
        assert (out/'thresholds_locked.json').read_bytes()==before_json
        new=test[['isi_prediksi','organisasi_prediksi','kebahasaan_prediksi','mekanik_prediksi']].head(3)
        applied=ns['apply_thresholds'](new,seal)
        assert len(applied)==3 and not any(k.endswith('_guru') for k in applied)
        for col in new:np.testing.assert_array_equal(new[col],applied[col])
        # Prove failed seal blocks test access and no silent overwrite occurs.
        changed=dict(seal);changed['thresholds']={**seal['thresholds'],'organisasi':1.99}
        raises(lambda:ns['load_test_after_lock'](reference,bundle,split,changed,out,path))
        changed_selection=selected.copy();changed_selection.loc[0,'threshold']=1.99
        raises(lambda:ns['lock_thresholds'](reference,changed_selection,grid,rubric_hash,out))
        altered_seal=json.loads(before_json);altered_seal['thresholds']['organisasi']=1.99
        (out/'thresholds_locked.json').write_text(json.dumps(altered_seal))
        raises(lambda:ns['verify_seal'](seal,out,path))
        (out/'thresholds_locked.json').write_bytes(before_json)
        z=ns['export_e49'](reference,seal,selected,search,oe,te,out)
        with ns['zipfile'].ZipFile(z) as archive:
            member=next(x for x in archive.namelist() if Path(x).name=='manifest.json')
            manifest=json.loads(archive.read(member))
            assert len(manifest['workbooks'])==2
            for wb in manifest['workbooks']:
                name=next(x for x in archive.namelist() if Path(x).name==wb['file']);data=archive.read(name)
                assert hashlib.sha256(data).hexdigest()==wb['sha256'] and len(data)==wb['bytes']
                book=ns['load_workbook'](ns['io'].BytesIO(data),read_only=True,data_only=True)
                info=dict(list(book['Info'].values)[1:]);assert info['raw_scores_changed'] is False and info['independent_calibration_validation'] is False
                for sheet in book:
                    assert all(cell.data_type!='f' for row in sheet.iter_rows() for cell in row)
                book.close()
        # No test input means the provisional export genuinely contains fitting-only rows.
        zfit=ns['export_e49'](reference,seal,selected,search,oe,None,out)
        assert zfit!=z and zfit.is_file()
    print('PASS locked-before-test artifact, repeatability/tamper rejection; raw scores/RMSE/Pearson/Isi/subtotals unchanged; label-free application; workbook ZIP read-back')
    print('CPU integration check on existing E48 predictions. No encoder training; no independent new holdout claim.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--e48-zip',required=True,type=Path)
    check(parser.parse_args().e48_zip)
