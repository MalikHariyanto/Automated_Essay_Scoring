"""Section templates for the native final E48 notebook. No training runs on import."""

# %% 02 · Dataset dan validasi label
def download_inputs(folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    paths={}
    for name,record in INPUT_FILES.items():
        path=folder/record['file']
        if not path.exists():
            url=f'https://raw.githubusercontent.com/MalikHariyanto/Automated_Essay_Scoring/{INPUT_COMMIT}/skripsi_final/input/{record["file"]}'
            with urllib.request.urlopen(url,timeout=90) as response:content=response.read()
            pending=path.with_suffix('.pending');pending.write_bytes(content)
            if digest(pending)!=record['sha256']:raise ValueError('Versi input tidak cocok: '+name)
            pending.replace(path)
        if digest(path)!=record['sha256']:raise ValueError('Input berubah: '+name)
        paths[name]=path
    return paths

def validate_dataset(path):
    # Sumber asli tidak diedit. Dua label nol hanya dipisahkan dari analisis.
    bundle=read_joint_data(path,INPUT_FILES['dataset']['sha256'])
    book=load_workbook(path,read_only=True,data_only=True)
    values=iter(book['Sheet1'].values);headers=next(values)
    original=[dict(zip(headers,row)) for row in values if any(v is not None for v in row)]
    book.close()
    excluded=[]
    for row in original:
        if any(row[column]==0 for _,column,_,_ in TRAITS):
            excluded.append({'ID_Jawaban':row['ID_Jawaban'],'ID_Siswa':row['ID_Siswa'],'No_Soal':row['No_Soal'],
                **{name:row[column] for name,column,_,_ in TRAITS},
                'Soal':row['Pertanyaan'],'Kunci_Jawaban':row['Kunci_Jawaban'],'Jawaban':row['Jawaban'],
                'Status sumber':row.get('Status_Penilaian'),
                'Alasan':'Skor nol belum terverifikasi untuk kategori aktif penelitian; tidak diubah atau diimputasi.'})
    source_counts=Counter(row['ID_Siswa'] for row in original)
    valid_counts=Counter(row['student'] for row in bundle.rows)
    bundle.summary.update(excluded_records=excluded,
        source_answers_per_student=dict(Counter(source_counts.values())),
        analyzed_answers_per_student=dict(Counter(valid_counts.values())),
        exclusion_policy='Pemeriksaan kategori label sebelum split; bukan pemilihan berdasarkan performa model.')
    return bundle

# %% 04 · Contoh penyusunan input
def show_input_example(bundle,cfg,tok):
    row=bundle.rows[0]
    windows,mapping,details=pair_batch_windows([row['text']],[(row['question'],row['reference'])],
        tok,'cpu',cfg['roberta_max_length'],cfg['roberta_overlap'],cfg)
    print('Urutan input: [soal + kunci jawaban] kemudian jawaban siswa.')
    print('Contoh satu jawaban:',len(mapping),'window; bentuk token:',tuple(windows['input_ids'].shape))
    print('Skor guru disimpan sebagai target, bukan token input.')

# %% 07 · Empat metrik dan pelatihan
def four_metrics(actual,predicted,low,high):
    actual=np.asarray(actual,dtype=float);predicted=np.asarray(predicted,dtype=float)
    categories=category_values(predicted,low,high)
    # RMSE dihitung setelah skor guru dan prediksi dipetakan ke rentang rubrik0–1.
    rmse=float(np.sqrt(np.mean(((actual-predicted)/(high-low))**2)))
    pearson=float(np.corrcoef(actual,predicted)[0,1]) if len(actual)>1 and np.ptp(actual)>0 and np.ptp(predicted)>0 else None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qwk=cohen_kappa_score(actual,categories,labels=list(range(low,high+1)),weights='quadratic')
    return {'RMSE':rmse,'Pearson':pearson,'QWK':float(qwk) if np.isfinite(qwk) else None,
        'Gwet AC2':gwet_ac2(actual,categories,list(range(low,high+1))) if len(actual)>1 else None}

def evaluation_table(actual,predicted):
    return pd.DataFrame([{'Dimensi':name.capitalize(),**four_metrics(actual[:,j],predicted[:,j],int(low),int(low+span))}
        for j,(name,low,span) in enumerate(zip(OUTPUT_NAMES,JOINT_MIN,JOINT_SPAN))])

def metric_records(table):
    # Metrik yang tidak terdefinisi disimpan sebagai null, bukan angka0 atau NaN.
    return [{k:None if pd.isna(v) else v for k,v in row.items()} for row in table.to_dict('records')]

def show_result(actual,prediction,title):
    table=evaluation_table(actual,prediction)
    print(title);display(table.iloc[:4].round(6).fillna('NA'))
    values=table.iloc[:4][METRICS]
    means={name:float(values[name].mean()) if values[name].notna().all() else None for name in METRICS}
    print('Rata-rata empat dimensi:',{k:None if v is None else round(v,6) for k,v in means.items()})

def fit_identity(cfg,training,validation,epochs,seed):
    return identity({'code':CODE_SHA256,'cfg':cfg,'train':list(map(int,training)),
        'validation':None if validation is None else list(map(int,validation)),'epochs':epochs,'seed':seed})

def cached_training(folder,bundle,training,validation,bge,cfg,rubric,epochs,seed):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    contract=fit_identity(cfg,training,validation,epochs,seed)
    marker=folder/'complete.json'
    if marker.exists():
        record=json.loads(marker.read_text())
        if record['contract']!=contract:raise ValueError('Konfigurasi cache berbeda; gunakan folder hasil baru.')
        for name,expected in record['files'].items():
            if digest(folder/name)!=expected:raise ValueError('File hasil tidak cocok: '+name)
        p=None if validation is None else np.load(folder/'validation.npz',allow_pickle=False)['prediction']
        return p,record['info']
    state,prediction,info=train_joint(bundle,training,validation,bge,cfg,rubric,epochs,seed)
    names=[]
    online=info.pop('online_last')
    np.savez_compressed(folder/'train_online_last.npz',**online);names.append('train_online_last.npz')
    if validation is None:
        torch.save({'state_dict':state,'cfg':cfg,'code':CODE_SHA256,'inference_weights':'ema'},folder/'model_final_refit.pt')
        names.append('model_final_refit.pt')
    else:
        np.savez_compressed(folder/'validation.npz',prediction=prediction);names.append('validation.npz')
    dump(marker,{'contract':contract,'files':{n:digest(folder/n) for n in names},'info':info})
    return prediction,info

def run_cross_validation(bundle,split,bge,cfg,rubric,output):
    folds=[]
    for number,part in enumerate(split['folds'],1):
        print(f'\nS3 — RoBERTa + BGE-M3 | CV fold {number}/5')
        print('TRAIN:',len(part['train']),'| VALIDATION:',len(part['validation']))
        prediction,info=cached_training(Path(output)/f'fold_{number}',bundle,part['train'],part['validation'],
            bge,{**cfg,'stage':'CV'},rubric,cfg['epochs'],cfg['seed']+number)
        show_result(raw_joint_targets(bundle,part['validation']),prediction,f'Fold {number} selesai | Best epoch: {info["best_epoch"]}')
        folds.append({'fold':number,'indices':part['validation'],'prediction':prediction,'info':info})
    indices=np.concatenate([f['indices'] for f in folds]);prediction=np.concatenate([f['prediction'] for f in folds])
    if sorted(indices.tolist())!=sorted(split['development']):raise ValueError('OOF harus mencakup development tepat sekali.')
    result={'folds':folds,'indices':indices,'prediction':prediction,'refit_epochs':int(math.ceil(np.median([f['info']['best_epoch'] for f in folds])))}
    np.savez_compressed(Path(output)/'oof_predictions.npz',indices=indices,prediction=prediction)
    seal={'code':CODE_SHA256,'cfg':cfg,'split_sha256':split['split_sha256'],'refit_epochs':result['refit_epochs'],
        'oof_sha256':digest(Path(output)/'oof_predictions.npz'),'test_used_for_selection':False,
        'criterion':'Minimum RMSE gabungan lima keluaran pada skala aktif rubrik; aturan E48 dipertahankan.'}
    dump(Path(output)/'selection_locked.json',seal)
    return result

# %% 08 · Refit model final
def load_final_model(folder,cfg,rubric):
    marker=json.loads((Path(folder)/'complete.json').read_text())
    path=Path(folder)/'model_final_refit.pt'
    if digest(path)!=marker['files'][path.name]:raise ValueError('Bobot final berubah.')
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if payload['code']!=CODE_SHA256 or payload['inference_weights']!='ema':raise ValueError('Checkpoint bukan model final notebook ini.')
    model=make_joint_model(cfg,rubric);model.load_state_dict(payload['state_dict'],strict=True)
    return model.to(device_name(cfg))

def evaluate_saved_model(stage,indices,bundle,bge,cfg,rubric,output):
    output=Path(output);folder=output/'refit'
    model_path=folder/'model_final_refit.pt'
    contract=identity({'code':CODE_SHA256,'selection':digest(output/'selection_locked.json'),
        'weights':digest(model_path),'stage':stage,'indices':list(map(int,indices))})
    cache=output/(stage.lower()+'.npz');proof=cache.with_suffix('.json')
    if proof.exists():
        record=json.loads(proof.read_text())
        if record['contract']!=contract or digest(cache)!=record['sha256']:raise ValueError('Prediksi tersimpan berbeda dari model/data.')
        return np.load(cache,allow_pickle=False)['prediction']
    started=time.monotonic();model=load_final_model(folder,cfg,rubric)
    engine=JointEngine(model,bundle,bge,cfg)
    prediction=engine.predict(indices)
    if prediction.shape!=(len(indices),5) or not np.isfinite(prediction).all():raise ValueError('Keluaran model tidak valid.')
    np.savez_compressed(cache,indices=indices,prediction=prediction)
    dump(proof,{'contract':contract,'sha256':digest(cache),'stage':stage,'n':len(indices),
        'seconds':time.monotonic()-started,'test_used_for_selection':False,'model_sha256':digest(model_path)})
    del engine,model;release()
    return prediction

# %% 10 · Laporan penelitian
def check_report_inputs(split,cfg,result,train_prediction,test_prediction,output):
    output=Path(output);selection=json.loads((output/'selection_locked.json').read_text())
    if selection['code']!=CODE_SHA256 or selection['cfg']!=cfg or selection['split_sha256']!=split['split_sha256']:
        raise ValueError('Konfigurasi laporan berbeda dari pemilihan model.')
    if digest(output/'oof_predictions.npz')!=selection['oof_sha256']:raise ValueError('File OOF berubah.')
    for file,indices,prediction in [('oof_predictions.npz',result['indices'],result['prediction']),
        ('train_model_final.npz',split['development'],train_prediction),('test.npz',split['test'],test_prediction)]:
        with np.load(output/file,allow_pickle=False) as data:
            if not np.array_equal(data['indices'],indices) or not np.array_equal(data['prediction'],prediction):
                raise ValueError('Prediksi laporan tidak cocok dengan hasil tersimpan: '+file)
        if prediction.shape!=(len(indices),5) or not np.isfinite(prediction).all():raise ValueError('Prediksi tidak valid.')
    for folder in [output/f'fold_{i}' for i in range(1,6)]+[output/'refit']:
        record=json.loads((folder/'complete.json').read_text())
        for name,expected in record['files'].items():
            if digest(folder/name)!=expected:raise ValueError('Hasil fit berubah: '+name)

def frame_predictions(bundle,indices,prediction,stage):
    actual=raw_joint_targets(bundle,indices);rows=[]
    for k,index in enumerate(indices):
        source=bundle.rows[int(index)]
        row={'Tahap':stage,'ID_Jawaban':source['row_id'],'ID_Siswa':source['student'],'Sekolah':source['school'],
            'No_Soal':source['response_number'],'Soal':source['question'],'Kunci_Jawaban':source['reference'],'Jawaban':source['raw_text']}
        correct=[]
        for j,(name,low,span) in enumerate(zip(OUTPUT_NAMES,JOINT_MIN,JOINT_SPAN)):
            score=float(prediction[k,j]);gold=float(actual[k,j]);category=int(category_values([score],int(low),int(low+span))[0])
            good=category==gold
            row.update({name+'_guru':gold,name+'_prediksi':score,name+'_kategori':category,
                name+'_error':abs(score-gold),name+'_benar':good})
            if j<4:correct.append(good)
        row['Jumlah_trait_benar']=sum(correct);row['Empat_trait_benar']=all(correct)
        row['subtotal_jumlah_trait']=float(prediction[k,:4].sum());rows.append(row)
    return pd.DataFrame(rows)

def write_workbook(path,tables):
    from openpyxl.utils import get_column_letter
    book=Workbook();book.remove(book.active)
    for title,table in tables.items():
        ws=book.create_sheet(title);frame=table if isinstance(table,pd.DataFrame) else pd.DataFrame(table)
        ws.append(list(frame.columns))
        for values in frame.itertuples(index=False,name=None):
            safe=[]
            for v in values:
                if isinstance(v,(dict,list,tuple)):v=json.dumps(v,ensure_ascii=False,allow_nan=False)
                if isinstance(v,np.generic):v=v.item()
                if isinstance(v,float) and not math.isfinite(v):v=None
                if isinstance(v,str):
                    v=re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F]','',v)
                    if len(v)>32767:raise ValueError('Teks terlalu panjang untuk Excel; tidak dipotong diam-diam.')
                    if v.startswith(('=','+','-','@')):v="'"+v
                safe.append(v)
            ws.append(safe)
        headers={str(c.value):c.column for c in ws[1]}
        for c in ws[1]:c.font=Font(bold=True,color='FFFFFF');c.fill=PatternFill('solid',fgColor='365A51')
        ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
        for name,col in headers.items():
            ws.column_dimensions[get_column_letter(col)].width=55 if name in ['Soal','Kunci_Jawaban','Jawaban','Penjelasan','Nilai'] else 23
            for cells in ws.iter_rows(min_row=2,min_col=col,max_col=col):
                cell=cells[0]
                if name in METRICS or name in ['Rata-rata','SD'] or any(name.startswith(m+' ') for m in METRICS):cell.number_format='0.000000'
                if name.endswith('(%)'):cell.number_format='0.00"%"'
                if name in ['Soal','Kunci_Jawaban','Jawaban','Penjelasan']:cell.alignment=Alignment(wrap_text=True,vertical='top')
        # Sheet pengecualian juga berisi Jawaban, tetapi tidak memiliki prediksi model.
        if 'Jawaban' in headers and all(
            name+suffix in headers
            for name in OUTPUT_NAMES[:4]
            for suffix in ['_prediksi','_kategori','_error','_benar']
        ):
            for cells in ws.iter_rows(min_row=2):
                wrong=False
                for name in OUTPUT_NAMES[:4]:
                    if cells[headers[name+'_benar']-1].value is False:
                        wrong=True
                        for suffix in ['_prediksi','_kategori','_error','_benar']:
                            c=cells[headers[name+suffix]-1];c.font=Font(bold=True,color='A02E2E');c.fill=PatternFill('solid',fgColor='F9E7E5')
                if wrong:cells[headers['Jawaban']-1].font=Font(bold=True,color='A02E2E')
        for field,color in [('Skor trait benar','E4F1E8'),('Skor trait salah','F9E7E5')]:
            if field in headers:
                for cells in ws.iter_rows(min_row=2,min_col=headers[field],max_col=headers[field]):cells[0].fill=PatternFill('solid',fgColor=color)
    book.save(path);book.close()

def curve_svg(result,refit,path,kind='RMSE'):
    fits=[(f'CV fold {f["fold"]}',f['info']['history']) for f in result['folds']]+[('REFIT',refit['history'])]
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="850"><rect width="1100" height="850" fill="#f6f9f7"/>',
      f'<text x="30" y="30" font-size="18">{kind} — TRAIN online (hijau), VALIDATION (biru)</text>']
    for number,(title,hist) in enumerate(fits):
        x=30+(number%2)*540;y=65+(number//2)*255
        def get_value(h,validation):
            if kind=='RMSE':return h.get('validation_RMSE_log' if validation else 'train_RMSE_log')
            if kind=='Loss':return None if validation else h['loss']
            records=h.get('validation_metrics' if validation else 'train_metrics',[])[:4]
            values=[r[kind] for r in records if r[kind] is not None]
            return sum(values)/len(values) if len(values)==4 else None
        lower=-1 if kind in ['Pearson','QWK','Gwet AC2'] else 0
        upper=max([get_value(h,False) for h in hist]+[1.]) if kind=='Loss' else 1
        out.append(f'<text x="{x}" y="{y}" font-size="15">{title} | sumbu {lower}–{upper:.2f}</text>')
        for validation,color in [(False,'#37856b'),(True,'#5776a1')]:
            points=' '.join(f'{x+i*470/max(1,len(hist)-1):.2f},{y+215-(float(get_value(h,validation))-lower)*190/(upper-lower):.2f}' for i,h in enumerate(hist) if get_value(h,validation) is not None)
            if points:out.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
    Path(path).write_text(''.join(out)+'</svg>',encoding='utf-8')

def export_report(bundle,split,bge,rubric,cfg,result,refit,train_final,test_prediction,output):
    check_report_inputs(split,cfg,result,train_final,test_prediction,output)
    output=Path(output);folder=output/'reports';folder.mkdir(exist_ok=True)
    summaries=[];metrics=[];counts=[];frames=[];per_question=[];student_totals=[]
    stages=[('OOF',result['indices'],result['prediction']),('TEST',split['test'],test_prediction),
        ('TRAIN_MODEL_FINAL',split['development'],train_final)]
    for stage,indices,prediction in stages:
        actual=raw_joint_targets(bundle,indices)
        frame=frame_predictions(bundle,indices,prediction,stage);frames.append(frame)
        table=evaluation_table(actual,prediction);table.insert(0,'Tahap',stage);metrics.append(table)
        vals=table.iloc[:4][METRICS]
        summaries.append({'Tahap':stage,**{m:float(vals[m].mean()) if vals[m].notna().all() else None for m in METRICS}})
        n=len(frame);yes=int(frame['Jumlah_trait_benar'].sum());joint=int(frame['Empat_trait_benar'].sum())
        counts.append({'Tahap':stage,'Jumlah jawaban':n,'Jumlah skor trait':4*n,'Skor trait benar':yes,'Skor trait salah':4*n-yes,
            'Skor trait benar (%)':100*yes/(4*n),'Skor trait salah (%)':100*(4*n-yes)/(4*n),
            'Jawaban empat trait benar':joint,'Jawaban minimal satu salah':n-joint,'Empat trait benar (%)':100*joint/n})
        for q in sorted(frame.No_Soal.unique(),key=int):
            positions=np.flatnonzero(frame.No_Soal.to_numpy()==q);t=evaluation_table(actual[positions],prediction[positions]).iloc[:4]
            for row in t.to_dict('records'):per_question.append({'Tahap':stage,'Soal':q,'Jumlah jawaban':len(positions),**row})
        if stage in ['OOF','TEST']:
            for student,group in frame.groupby('ID_Siswa',sort=False):
                complete=len(group)==10 and set(group.No_Soal.astype(str))==set(map(str,range(1,11)))
                student_totals.append({'Tahap':stage,'ID_Siswa':student,'Jumlah jawaban dianalisis':len(group),'Lengkap 10 soal':complete,
                    'Total guru':float(group.subtotal_guru.sum()) if complete else None,
                    'Total prediksi head':float(group.subtotal_prediksi.sum()) if complete else None,
                    'Total penjumlahan trait':float(group.subtotal_jumlah_trait.sum()) if complete else None})
    pred=pd.concat(frames[:2],ignore_index=True)
    # Semua jawaban asli tetap terwakili: record yang dikecualikan dicatat terpisah.
    guide=pd.DataFrame([
        ('RMSE','Dihitung pada skor rubrik0–1. Rentang Isi3, Organisasi/Kebahasaan/Mekanik1, subtotal6. Bukan akurasi.'),
        ('Koefisien','Pearson, QWK dan Gwet AC2 memakai rumus asli; negatif sah dan NA berarti tidak terdefinisi.'),
        ('CV dan OOF','CV mean±SD dihitung per fold; OOF dihitung dari gabungan prediksi validation. Keduanya berbeda.'),
        ('TRAIN online','Prediksi selama training sebelum update; bukan hasil satu checkpoint tetap.'),
        ('TRAIN model final','Inferensi model EMA final pada development; in-sample, bukan bukti generalisasi.'),
        ('TEST','Satu evaluasi final. Holdout historis telah digunakan dalam pengembangan; hasil eksploratif.'),
        ('Subtotal','Head subtotal dan jumlah empat trait adalah keluaran tambahan; tidak masuk rata-rata empat trait.'),
        ('Kategori','Prediksi dibulatkan ke kategori rubrik terdekat; tepat di tengah memilih kategori lebih rendah.'),
        ('Penyaringan','Dataset asli2690 jawaban tetap disimpan. Dua skor nol belum terverifikasi dipisahkan dari analisis; bukan jawaban hilang.'),
        ('Rubrik sumber','File rubrik arsip memuat deskriptor0. Input rubrik E48 dipertahankan; kategori aktif analisis tetap1–4/1–2.'),
        ('Warna','Prediksi salah dan teks jawaban terkait dibold merah. Semua jawaban salah tetap disertakan.')],columns=['Bagian','Penjelasan'])
    online=np.load(output/'refit'/'train_online_last.npz',allow_pickle=False)
    online_frame=frame_predictions(bundle,online['indices'],online['prediction'],'TRAIN_ONLINE_AKHIR')
    tables04={'Panduan Baca':guide,'Ringkasan Utama':pd.DataFrame(summaries),'Empat Metrik':pd.concat(metrics,ignore_index=True),
        'Jumlah Prediksi Benar':pd.DataFrame(counts),'Prediksi per Jawaban':pred,'TRAIN Model Final':frames[2],
        'TRAIN Online Akhir':online_frame,'Metrik per Soal':pd.DataFrame(per_question),'Total Siswa':pd.DataFrame(student_totals),
        'Pengecualian Label':pd.DataFrame(bundle.summary['excluded_records']),
        'Baseline Historis':pd.DataFrame(BASELINE_HISTORY)}
    excluded_rows=[]
    for r in bundle.summary['excluded_records']:
        excluded_rows.append({'Tahap':'DIKECUALIKAN_LABEL','ID_Jawaban':r['ID_Jawaban'],'ID_Siswa':r['ID_Siswa'],
            'No_Soal':str(r['No_Soal']),'Soal':r.get('Soal'),'Kunci_Jawaban':r.get('Kunci_Jawaban'),'Jawaban':r.get('Jawaban'),
            **{name+'_guru':r.get(name) for name,_,_,_ in TRAITS},'Alasan':r['Alasan']})
    tables04['Semua Jawaban']=pd.concat([pred,pd.DataFrame(excluded_rows)],ignore_index=True)
    total_metrics=[]
    total_frame=pd.DataFrame(student_totals)
    for stage,group in total_frame[total_frame['Lengkap 10 soal']].groupby('Tahap',sort=False):
        for column in ['Total prediksi head','Total penjumlahan trait']:
            total_metrics.append({'Tahap':stage,'Keluaran':column,'Jumlah siswa lengkap':len(group),
                **four_metrics(group['Total guru'].to_numpy(),group[column].to_numpy(),40,100)})
    tables04['Metrik Total Siswa']=pd.DataFrame(total_metrics)
    history=[];training_metrics=[];validation_metrics=[];folds=[];cv_metric_values=defaultdict(list);weight_rows=[]
    for f in result['folds']:
        info=f['info'];folds.append({'Fold':f['fold'],'Best epoch':info['best_epoch'],'Epoch dijalankan':info['epochs_completed'],'Durasi detik':info['seconds']})
        actual=raw_joint_targets(bundle,f['indices']);table=evaluation_table(actual,f['prediction']).iloc[:4]
        for row in table.to_dict('records'):
            for metric in METRICS:
                if row[metric] is not None and pd.notna(row[metric]):cv_metric_values[(row['Dimensi'],metric)].append(row[metric])
        for h in info['history']:
            history.append({'Fold':f['fold'],**{k:v for k,v in h.items() if k not in ['train_metrics','validation_metrics']}})
            training_metrics.extend({'Fold':f['fold'],'Epoch':h['epoch'],**r} for r in h['train_metrics'])
            validation_metrics.extend({'Fold':f['fold'],'Epoch':h['epoch'],**r} for r in h['validation_metrics'])
        weight_rows.extend({'Tahap':'CV','Fold':f['fold'],**r} for r in info['organization_weights'])
    cv_summary=[]
    for name,_,_,_ in TRAITS:
        row={'Dimensi':name.capitalize()}
        for metric in METRICS:
            values=cv_metric_values[(name.capitalize(),metric)]
            row[metric+' rata-rata']=float(np.mean(values)) if values else None
            row[metric+' SD']=float(np.std(values,ddof=1)) if len(values)>1 else None
            if len(values)!=5:row[metric+' fold terdefinisi']=len(values)
        cv_summary.append(row)
    weight_rows.extend({'Tahap':'REFIT','Fold':None,**r} for r in refit['organization_weights'])
    refit_history=[{k:v for k,v in h.items() if k!='train_metrics'} for h in refit['history']]
    training_metrics.extend({'Fold':'REFIT','Epoch':h['epoch'],**r} for h in refit['history'] for r in h['train_metrics'])
    splitrows=[{'ID_Jawaban':bundle.rows[i]['row_id'],'ID_Siswa':bundle.rows[i]['student'],'Kelompok':int(bundle.groups[i]),
        'Tahap':'DEVELOPMENT' if i in set(split['development']) else 'TEST'} for i in range(len(bundle.rows))]
    testproof=json.loads((output/'test.json').read_text())
    tables05={'Panduan Baca':guide,'Ringkasan Lima Fold':pd.DataFrame(folds),'CV Mean SD':pd.DataFrame(cv_summary),
        'Riwayat CV':pd.DataFrame(history),'Riwayat Refit':pd.DataFrame(refit_history),'Metrik TRAIN Online':pd.DataFrame(training_metrics),
        'Metrik VALIDATION':pd.DataFrame(validation_metrics),'Riwayat TEST':pd.DataFrame([testproof]),
        'Bobot Loss TRAIN':pd.DataFrame(weight_rows),'Konfigurasi':pd.DataFrame([{'Pengaturan':k,'Nilai':v} for k,v in cfg.items()]),
        'Split':pd.DataFrame(splitrows),'Pemilihan Model':pd.DataFrame([json.loads((output/'selection_locked.json').read_text())]),
        'Rubrik':pd.DataFrame([{'Dimensi':name,'Deskriptor':cfg['rubric_texts'][name]} for name,_,_,_ in TRAITS])}
    scenario_settings=pd.DataFrame([
        {'Skenario':'S1','Asal':'Transfer hasil HPO S3 E17E Trial60','LR encoder':1.640743321580258e-5,'LR head':3.345252006826264e-5,'Weight decay':.03,'Warmup ratio':.10,'Dropout head':.30,'Bobot loss subtotal':.25,'Dilatih notebook ini':False},
        {'Skenario':'S2','Asal':'Transfer hasil HPO S3 E17E Trial60','LR encoder':None,'LR head':3.345252006826264e-5,'Weight decay':.03,'Warmup ratio':.10,'Dropout head':.30,'Bobot loss subtotal':.25,'Dilatih notebook ini':False},
        {'Skenario':'S3','Asal':'Kontrol terpilih pada pencarian E48','LR encoder':cfg['s3_encoder_lr'],'LR head':cfg['s3_mlp_lr'],'Weight decay':cfg['weight_decay'],'Warmup ratio':cfg['warmup_ratio'],'Dropout head':cfg['s3_mlp_dropout'],'Bobot loss subtotal':cfg['total_loss_weight'],'Dilatih notebook ini':True}])
    tables05['Parameter Skenario']=scenario_settings
    write_workbook(folder/'04_Prediksi_dan_Evaluasi.xlsx',tables04);write_workbook(folder/'05_Riwayat_Pelatihan.xlsx',tables05)
    curve_svg(result,refit,folder/'Kurva_Training_Validasi.svg')
    for kind in ['Loss','Pearson','QWK','Gwet AC2']:curve_svg(result,refit,folder/('Kurva_'+kind.replace(' ','_')+'.svg'),kind)
    dump(folder/'summary.json',{'source':bundle.summary,'metrics':summaries,'counts':counts,'code':CODE_SHA256,
        'parent':'E48_00_control','rerun_not_identical_results_guaranteed':True,'selection_rule_unchanged':True})
    dump(folder/'configuration.json',cfg);dump(folder/'split.json',split)
    np.savez_compressed(folder/'frozen_bge_for_audit.npz',features=bge.numpy(),rubric=rubric.numpy(),row_ids=np.array([r['row_id'] for r in bundle.rows]))
    for name in ['oof_predictions.npz','selection_locked.json','test.npz','test.json','train_model_final.npz','train_model_final.json']:
        shutil.copyfile(output/name,folder/name)
    for i in range(1,6):shutil.copyfile(output/f'fold_{i}'/'complete.json',folder/f'cv_fold_{i}_complete.json')
    shutil.copyfile(output/'refit'/'complete.json',folder/'refit_complete.json')
    shutil.copyfile(output/'refit'/'train_online_last.npz',folder/'train_online_last.npz')
    # The full backup includes weights; downloadable reports omit weights in the next section.
    shutil.copyfile(output/'refit'/'model_final_refit.pt',folder/'model_final_refit.pt')
    files=sorted(p for p in folder.iterdir() if p.is_file() and p.name not in ['manifest.json','AES_Final_Backup.zip'])
    manifest={'experiment':'E48_FINAL','code':CODE_SHA256,'files':[{'file':p.name,'bytes':p.stat().st_size,'sha256':digest(p)} for p in files]}
    dump(folder/'manifest.json',manifest)
    archive=folder/'AES_Final_Backup.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files+[folder/'manifest.json']:z.write(p,p.name,compress_type=zipfile.ZIP_STORED if p.suffix=='.pt' else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:raise ValueError('Paket hasil rusak.')
        for rec in manifest['files']:
            with z.open(rec['file']) as stream:
                h=hashlib.sha256()
                for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
            if h.hexdigest()!=rec['sha256']:raise ValueError('Isi hasil berbeda dari manifest.')
    print('Laporan selesai:',folder)
    return archive

# %% 12 · Prediksi jawaban baru
def predict_answer(question,reference,answer,bge_cfg,rubric,output):
    if not all(isinstance(t,str) and t.strip() for t in [question,reference,answer]):raise ValueError('Isi soal, kunci dan jawaban siswa.')
    row={'row_id':'PREDIKSI_BARU','student':'PREDIKSI_BARU','school':'','response_number':'1',
        'question':clean(question),'reference':clean(reference),'text':clean(answer),'raw_text':answer}
    bundle=Bundle([row],np.zeros((1,4),np.float32),np.array([0]),'INFERENCE_ONLY',{})
    features=bge_features(bundle,bge_cfg,output)
    model=load_final_model(Path(output)/'refit',bge_cfg,rubric);engine=JointEngine(model,bundle,features,bge_cfg)
    p=engine.predict([0])[0]
    result=[{'Dimensi':name.capitalize(),'Prediksi':float(p[i]),'Kategori':int(category_values([p[i]],int(low),int(low+span))[0])}
        for i,(name,low,span) in enumerate(zip(OUTPUT_NAMES,JOINT_MIN,JOINT_SPAN))]
    del engine,model;release()
    return pd.DataFrame(result)
