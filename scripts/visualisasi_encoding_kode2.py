"""Visual inspection of existing Kode2 checkpoints; no training or model updates."""
import gc
import hashlib
import json
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import extract_kode2_embedding_readonly as core

INPUT_PIN = 'c52626e674486bf8503bd6486774cd79a6dffd5c'
INPUT_BASE = f'https://raw.githubusercontent.com/MalikHariyanto/Automated_Essay_Scoring/{INPUT_PIN}/skripsi_final/input/'
RUBRIC_SHA = '5e36066dfa31d8b158bd54a14211046099ea752ef6f1156866f4c6a34ecf87e3'
EXPORT_VERSION = 'encoding-visual-kode2-v2-four-columns'
TRAIT_LABELS = ['Isi', 'Organisasi', 'Kebahasaan', 'Mekanik']


def github_inputs(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, checksum in [('Dataset_AES.xlsx', core.EXPECTED_DATASET_SHA), ('Rubrik_AES.xlsx', RUBRIC_SHA)]:
        path = folder/name
        if not path.exists():
            print('Mengambil dari GitHub:', name, flush=True)
            with urllib.request.urlopen(INPUT_BASE+name, timeout=120) as response:
                raw = response.read()
            if hashlib.sha256(raw).hexdigest() != checksum:
                raise ValueError('Checksum input GitHub berbeda: '+name)
            path.write_bytes(raw)
        if core.digest(path) != checksum:
            raise ValueError('Input lokal berubah: '+name)
    return folder/'Dataset_AES.xlsx'


def choose_student(bundle, artifacts, student_number=1):
    """Same selection rule as the app demo: first sorted complete TEST student."""
    if type(student_number) is not int or student_number < 1:
        raise ValueError('NOMOR_SISWA harus integer mulai 1.')
    split = artifacts['S1']['split']
    if split['row_ids'] != [r['row_id'] for r in bundle.rows]:
        raise ValueError('Urutan dataset tidak sesuai checkpoint.')
    groups = defaultdict(list)
    for i in split['test']:
        groups[bundle.rows[i]['student']].append(i)
    eligible = []
    for student in sorted(groups):
        indices = sorted(groups[student], key=lambda i: int(bundle.rows[i]['response_number']))
        if len(indices) == 10 and [int(bundle.rows[i]['response_number']) for i in indices] == list(range(1, 11)):
            eligible.append(indices)
    if student_number > len(eligible):
        raise ValueError(f'Hanya {len(eligible)} siswa uji yang mempunyai 10 jawaban lengkap.')
    print('Dipilih satu siswa uji dengan 10 jawaban, tanpa memilih berdasarkan skor.', flush=True)
    print('Status: inspeksi representasi TEST historis, bukan evaluasi independen baru.', flush=True)
    return eligible[student_number-1]


def cached_reference(record, index, points):
    """Compare to a verified old TEST cache only if the complete contract exists."""
    folder = record['folder']
    path, proof, selection = folder/'test.npz', folder/'test.json', folder/'selection_locked.json'
    if not all(p.is_file() for p in (path, proof, selection)):
        return {'status': 'REFERENSI_LAMA_TIDAK_TERSEDIA', 'delta': None}
    info = core.load_json(proof)
    if core.digest(path) != info.get('sha256'):
        raise ValueError('Checksum cache TEST lama berubah.')
    with np.load(path, allow_pickle=False) as cache:
        indices = cache['indices'].astype(int)
        contract = core.identity({'code': core.CODE_SHA256, 'selection': core.digest(selection),
                                  'weights': record['model_sha256'], 'stage': 'TEST', 'indices': indices.tolist()})
        if info.get('contract') != contract:
            raise ValueError('Cache TEST lama berasal dari kontrak berbeda.')
        found = np.flatnonzero(indices == index)
        if len(found) != 1:
            raise ValueError('Contoh tidak ditemukan tepat sekali pada cache TEST.')
        old = cache['prediction'][found[0]]
    same = np.allclose(points, old, atol=1e-4, rtol=1e-5)
    return {'status': 'COCOK' if same else 'PERBEDAAN_PERLU_DIPERIKSA',
            'delta': float(np.max(np.abs(points-old))), 'prediction': old.tolist()}


def capture_one(model, engine, scenario, record, bundle, index, verify_plain=False):
    """Hooks observe the original modules. They never replace a forward result."""
    recorder = core.ForwardRecorder()
    token_data, parts, mix_rows = {}, {}, []
    roles = ('roberta',) if scenario == 'S1' else ('bge',) if scenario == 'S2' else ('roberta', 'bge')
    tracked = list(model.parameters())+list(model.buffers())
    if engine.frozen_bge is not None:
        tracked += list(engine.frozen_bge.parameters())+list(engine.frozen_bge.buffers())
    versions = [x._version for x in tracked]
    try:
        with torch.no_grad():
            for role in roles:
                tok = engine.tok if role == 'roberta' else engine.bge_tok
                backbone = model.roberta if role == 'roberta' else engine.frozen_bge
                backbone.eval()
                recorder.hook(backbone.get_input_embeddings(), role+'_token_embedding')
                recorder.hook(backbone, role+'_token_last_hidden', select=lambda out: out.hidden_states[-1])
                row = bundle.rows[index]
                windows, mapping, details = core.pair_batch_windows(
                    [row['text']], [(row['question'], row['reference'])], tok, str(engine.device),
                    record['cfg'][role+'_max_length'], record['cfg'][role+'_overlap'], record['cfg'])
                token_data[role] = {'input_ids': windows['input_ids'].cpu().numpy(),
                                    'attention_mask': windows['attention_mask'].cpu().numpy(),
                                    'mapping': mapping.cpu().numpy(), 'details': details,
                                    'tokens': [tok.convert_ids_to_tokens(x.tolist()) for x in windows['input_ids'].cpu()]}
                del windows, mapping
                parts[role] = engine.pooled_role([index], role)
                pooling = model.roberta_pooling if role == 'roberta' else model.bge_pooling
                for trait, *_ in core.TRAITS:
                    mix = pooling.scalar_mix[trait]
                    for layer, weight in enumerate(mix.weights().detach().cpu().tolist(), 1):
                        mix_rows.append([scenario, role, trait, layer, weight, float(mix.gamma.detach().cpu())])
            core.install_head_hooks(model, recorder)
            kwargs = {role+'_parts': value for role, value in parts.items()}
            normalized = model(**kwargs).float().cpu().numpy()[0]
            vectors = core.head_vectors(recorder, parts)
            token_arrays = {}
            for role, data in token_data.items():
                for suffix in ('token_embedding', 'token_last_hidden'):
                    array = np.concatenate(recorder.values[role+'_'+suffix], axis=0)
                    if array.shape[:2] != data['input_ids'].shape:
                        raise ValueError('Jumlah token dan embedding tidak cocok.')
                    token_arrays[role+'_'+suffix] = array
            recorder.close()
            # Repeat only the head on identical captured pooled inputs, without hooks.
            plain = model(**kwargs).float().cpu().numpy()[0]
            if not np.allclose(normalized, plain, atol=1e-6, rtol=1e-5):
                raise ValueError('Prediksi head berubah karena proses capture.')
            # First answer also checks the whole original engine without hooks.
            whole_delta = None
            if verify_plain:
                standard = engine.forward([index]).float().cpu().numpy()[0]
                whole_delta = float(np.max(np.abs(standard-normalized)))
                if not np.allclose(normalized, standard, atol=1e-5, rtol=1e-5):
                    raise ValueError('Ekstraksi berbeda dari forward engine asli.')
        if any(t._version != v for t,v in zip(tracked, versions)):
            raise RuntimeError('Parameter/buffer berubah saat ekstraksi.')
        if not np.isfinite(normalized).all():
            raise ValueError('Prediksi nonfinite.')
        points = normalized*core.JOINT_SPAN+core.JOINT_MIN
        if scenario == 'S3':
            vectors['S3_residual_added'] = vectors['S3_fusion_features']-vectors['S3_concat_base']
        return {'scenario': scenario, 'vectors': vectors, 'tokens': token_data, 'token_arrays': token_arrays,
                'normalized': normalized, 'points': points, 'scalar_mix': mix_rows,
                'reference': cached_reference(record, index, points),
                'metadata': {'model_sha256': record['model_sha256'], 'config_sha256': record['config_sha256'],
                             'device': str(engine.device), 'whole_engine_max_delta': whole_delta,
                             'head_hook_parity': True, 'parameters_unchanged': True,
                             'alpha': float(model.fusion.alpha.detach().cpu()) if hasattr(model,'fusion') else None,
                             'encoder_revisions': {r: record['cfg'][r] for r in roles}}}
    finally:
        recorder.close()


def make_figure(array, row_labels, title, path, subtitle='', dims=32, component_indices=None):
    """Actual signed values, shared symmetric color scale within this figure only."""
    shown = np.asarray(array)[:, :dims]
    if not shown.size or not np.isfinite(shown).all():
        raise ValueError('Heatmap harus memakai matriks finite yang tidak kosong.')
    limit = float(np.max(np.abs(shown))) or 1.0
    fig, ax = plt.subplots(figsize=(12, max(3.4, 0.28*len(row_labels)+1.8)), layout='constrained')
    im = ax.imshow(shown, aspect='auto', cmap='RdBu_r', vmin=-limit, vmax=limit)
    ax.set_yticks(range(len(row_labels)), row_labels, fontsize=9)
    tick = list(range(0, shown.shape[1], 4))
    ax.set_xticks(tick, [f'd{component_indices[i] if component_indices is not None else i}' for i in tick])
    ax.set_xlabel('Indeks komponen vektor (mulai 0)')
    ax.set_title(title+'\n'+subtitle, loc='left', fontsize=12, pad=12)
    fig.colorbar(im, ax=ax, label='Nilai komponen aktual')
    fig.savefig(path.with_suffix('.png'), dpi=300)
    fig.savefig(path.with_suffix('.svg'))
    plt.close(fig)


def plots(result, folder, question):
    folder.mkdir(parents=True, exist_ok=True)
    scenario = result['scenario']
    for role, tokens in result['tokens'].items():
        positions = np.flatnonzero(tokens['attention_mask'][0])[:20]
        labels = [f"{i}: {tokens['tokens'][0][i]}" for i in positions]
        make_figure(result['token_arrays'][role+'_token_last_hidden'][0, positions], labels,
                    f'{scenario} - {role} - encoding kontekstual token', folder/f'{scenario}_{role}_Encoding_Token',
                    f'Soal {question}; window pertama, maks.20 token x 32 komponen. Vektor lengkap ada di NPZ.')
    stage = {'S1':'roberta_norm','S2':'bge_norm','S3':'S3_fusion_features'}[scenario]
    make_figure(result['vectors'][stage][0], TRAIT_LABELS,
                f'{scenario} - fitur masukan empat head', folder/f'{scenario}_Fitur_Empat_Trait',
                f'{stage}; preview 32 komponen dari {result["vectors"][stage].shape[-1]} komponen per trait.')
    if scenario == 'S3':
        base = result['vectors']['S3_concat_base'][0]
        delta = result['vectors']['S3_residual_added'][0]
        fused = result['vectors']['S3_fusion_features'][0]
        # Include both branches: first 16 RoBERTa and first 16 projected BGE components.
        positions = np.r_[np.arange(16), np.arange(768,784)]
        compare = np.concatenate([base[:,positions],delta[:,positions],fused[:,positions]])
        labels = [stage+' / '+trait for stage in ['Concat dasar','Residual ditambahkan','Fitur akhir'] for trait in TRAIT_LABELS]
        make_figure(compare, labels, 'S3 - concat, residual LMF, dan fitur akhir', folder/'S3_Tahap_Fusion',
                    '16 komponen RoBERTa dan 16 proyeksi BGE. Satu skala warna untuk tiga tahap.',component_indices=positions)
        fig,ax=plt.subplots(figsize=(12,3.8));ax.axis('off')
        boxes=[(.14,.65,'RoBERTa\n768 komponen'),(.14,.2,'BGE-M3\n1024 → proyeksi 256'),
               (.47,.65,'Concat\n1024 komponen'),(.47,.2,'Interaksi LMF\n1024 komponen'),
               (.79,.44,'Concat + α × LMF\nEmpat head → empat skor')]
        for x,y,label in boxes:ax.text(x,y,label,ha='center',va='center',transform=ax.transAxes,
                                       bbox=dict(boxstyle='round,pad=.7',fc='#eef6f1',ec='#337565'),fontsize=11)
        for xy,xytext in [((.36,.65),(.25,.65)),((.36,.60),(.25,.25)),((.36,.24),(.25,.6)),((.36,.2),(.25,.2)),((.66,.48),(.58,.65)),((.66,.40),(.58,.2))]:
            ax.annotate('',xy=xy,xytext=xytext,xycoords='axes fraction',arrowprops=dict(arrowstyle='->',color='#337565'))
        ax.set_title(f'S3 Residual LMF - α checkpoint = {result["metadata"]["alpha"]:.8g}',loc='left',pad=15)
        fig.savefig(folder/'Alur_Fusion_S3.png',dpi=300,bbox_inches='tight')
        fig.savefig(folder/'Alur_Fusion_S3.svg',bbox_inches='tight');plt.close(fig)


def save_example(result, index, folder):
    folder.mkdir(parents=True, exist_ok=True)
    arrays = dict(result['vectors'])
    arrays.update(result['token_arrays'])
    for role,data in result['tokens'].items():
        for key in ['input_ids','attention_mask','mapping']: arrays[role+'_'+key]=data[key]
    path=folder/f"{result['scenario']}_Soal_{index+1:02d}.npz"
    np.savez_compressed(path,**arrays)
    with np.load(path,allow_pickle=False) as saved:
        if not all(np.array_equal(saved[k],v) for k,v in arrays.items()):
            raise ValueError('Vektor berubah saat penyimpanan NPZ.')
    return path


def vector_cell(vector, trait, stage):
    """Nine significant digits preserve a float32 vector on text roundtrip."""
    values=np.asarray(vector)
    if values.ndim!=1 or values.dtype!=np.float32 or not np.isfinite(values).all():
        raise ValueError('Vektor Excel harus float32 finite satu dimensi.')
    numbers=[format(float(value),'.9g') for value in values]
    if not np.array_equal(np.asarray([float(s) for s in numbers],dtype=np.float32),values):
        raise ValueError('Presisi teks tidak cukup untuk menyimpan vektor.')
    text=f'{trait} | {len(values)} komponen | {stage}\n['+', '.join(numbers)+']'
    if len(text)>32767:
        raise ValueError('Vektor melebihi kapasitas satu sel Excel.')
    return text


def run_visual_export(run_root, output, scenario_folders=None, student_number=1, hf_sources=None, source_pin=None):
    run_root,output=Path(run_root),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    # Optional HF source expects the same original reports/refit layout under a prefix.
    overrides=dict(scenario_folders or {})
    for scenario,source in (hf_sources or {}).items():
        if scenario not in core.SCENARIOS:raise ValueError('Skenario HF tidak dikenal.')
        from huggingface_hub import hf_hub_download
        import os, shutil
        token=os.environ.get('HF_TOKEN')
        if not token:
            try:
                from google.colab import userdata
                token=userdata.get('HF_TOKEN')
            except Exception:pass
        destination=output/'artefak_hf'/scenario
        for name in ['reports/configuration.json','reports/split.json','refit/complete.json','refit/model_final_refit.pt']:
            filename='/'.join(x for x in [source.get('prefix','').strip('/'),name] if x)
            downloaded=hf_hub_download(source['repo_id'],filename,revision=source.get('revision','main'),token=token)
            target=destination/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(downloaded,target)
        overrides[scenario]=str(destination)
    artifacts=core.discover_artifacts(run_root,overrides)
    bundle=core.read_joint_data(github_inputs(output/'input'),core.EXPECTED_DATASET_SHA)
    indices=choose_student(bundle,artifacts,student_number)
    overview=[];token_rows=[];previews=[];vector_rows=[];predictions=[];mixes=[];checks=[];texts=[];metadata={}
    main_vectors={}
    for ordinal,index in enumerate(indices,1):
        row=bundle.rows[index]
        texts.append([ordinal,'SISWA_UJI_DEMO',row['question'],row['reference'],row['raw_text']])
    for scenario in core.SCENARIOS:
        started=time.monotonic();record=artifacts[scenario]
        print(f'\n{scenario}: memuat checkpoint sekali untuk 10 jawaban…',flush=True)
        model=core.load_extraction_model(record).eval().requires_grad_(False)
        if scenario=='S3' and not hasattr(model,'fusion'):
            raise ValueError('Checkpoint S3 tidak mempunyai modul Residual LMF.')
        engine=core.JointEngine(model,bundle,None,record['cfg'])
        try:
            for ordinal,index in enumerate(indices,1):
                print(f'{scenario} | contoh {ordinal}/10 | soal {bundle.rows[index]["response_number"]}',flush=True)
                result=capture_one(model,engine,scenario,record,bundle,index,verify_plain=ordinal==1)
                save_example(result,ordinal-1,output/'Vektor_Lengkap')
                stage={'S1':'roberta_norm','S2':'bge_norm','S3':'S3_fusion_features'}[scenario]
                for trait,label in enumerate(TRAIT_LABELS):
                    main_vectors[ordinal,trait,scenario]=vector_cell(result['vectors'][stage][0,trait],label,stage)
                for stage,array in result['vectors'].items():
                    for t,label in enumerate(TRAIT_LABELS):
                        v=array[0,t]
                        overview.append([scenario,ordinal,label,stage,len(v),float(np.linalg.norm(v))])
                        vector_rows.append([scenario,ordinal,label,stage,len(v),*v[:32].tolist()])
                for role,data in result['tokens'].items():
                    detail=data['details'][0]
                    for window,ids in enumerate(data['input_ids']):
                        valid=np.flatnonzero(data['attention_mask'][window])
                        for rank,pos in enumerate(valid):
                            segment=detail['segments'][window][rank]
                            token=data['tokens'][window][pos]
                            token_rows.append([scenario,ordinal,role,window,int(pos),int(ids[pos]),token,segment])
                            if ordinal==1 and rank<20:
                                for suffix in ['token_embedding','token_last_hidden']:
                                    previews.append([scenario,ordinal,role,window,int(pos),token,suffix,
                                                     *result['token_arrays'][role+'_'+suffix][window,pos,:32].tolist()])
                for t,(trait,_,lo,hi) in enumerate(core.TRAITS):
                    pred=float(result['points'][t]);category=int(core.category_values([pred],lo,hi)[0])
                    predictions.append([scenario,ordinal,TRAIT_LABELS[t],float(bundle.y[index,t]),pred,category])
                mixes.extend([[ordinal,*r] for r in result['scalar_mix']])
                checks.append([scenario,ordinal,'LULUS',result['metadata']['whole_engine_max_delta'],
                               result['reference']['status'],result['reference']['delta']])
                metadata[f'{scenario}_soal_{ordinal}']=result['metadata']
                if ordinal==1:plots(result,output/'Gambar',bundle.rows[index]['response_number'])
                del result
            print(f'{scenario}: selesai dalam {time.monotonic()-started:.1f} detik.',flush=True)
        finally:
            del engine,model
            if hasattr(core,'_FROZEN_BGE_SERVICE'):del core._FROZEN_BGE_SERVICE
            gc.collect();core.release()
    main_rows=[]
    for ordinal,index in enumerate(indices,1):
        row=bundle.rows[index]
        for trait,label in enumerate(TRAIT_LABELS):
            combined=(f'Soal {row["response_number"]} | Trait {label}\n\n'
                      f'SOAL\n{row["question"]}\n\nKUNCI JAWABAN\n{row["reference"]}\n\n'
                      f'JAWABAN SISWA\n{row["raw_text"]}')
            main_rows.append([combined,*[main_vectors[ordinal,trait,s] for s in core.SCENARIOS]])
    guide=[['Tujuan','Inspeksi encoding 10 jawaban siswa yang sama pada checkpoint final S1/S2/S3.'],
           ['Teks dan Embedding','Sheet pertama: satu kolom soal+kunci+jawaban dan tiga kolom vektor lengkap S1/S2/S3.'],
           ['Baris per trait','Satu jawaban memakai empat baris: Isi, Organisasi, Kebahasaan dan Mekanik. Sepuluh jawaban menjadi 40 baris.'],
           ['Presisi vektor utama','Semua 768/1024 komponen float32 disimpan sebagai teks sembilan digit signifikan; roundtrip diperiksa identik.'],
           ['Tahap vektor utama','Fitur yang masuk head: S1 roberta_norm, S2 bge_norm, S3 S3_fusion_features. Bukan skor atau lookup token mentah.'],
           ['Asal contoh','Siswa TEST historis lengkap yang diurutkan berdasarkan ID; tidak dipilih berdasarkan skor.'],
           ['Status','Inspeksi representasi; bukan OOF, evaluasi independen baru, atau training.'],
           ['Token Vektor','Contoh pertama: 20 token valid pertama per window dan 32 komponen.'],
           ['Fitur per Trait','Preview 32 komponen. Nilai lengkap setiap tahap, token, dan semua jawaban ada di NPZ.'],
           ['Encoding','token_embedding adalah lookup sebelum transformer; token_last_hidden sudah kontekstual.'],
           ['Heatmap','Warna menampilkan nilai aktual; skala warna antar gambar dapat berbeda.'],
           ['Fusion S3','Concat dasar ditambah residual LMF. Alpha berasal dari checkpoint.'],
           ['Interpretasi','Nomor komponen antar encoder tidak dijamin bermakna sama. Norma besar bukan kualitas lebih baik.'],
           ['Verifikasi','Head tanpa hook diperiksa untuk setiap jawaban; engine penuh tanpa hook untuk jawaban pertama tiap skenario.'],
           ['Prediksi lama','Referensi TEST lama hanya dibandingkan jika file dan kontraknya tersedia.'],
           ['Privasi','Output berisi teks jawaban asli. Simpan privat, jangan otomatis unggah hasil ke GitHub.']]
    core.write_readable_excel(output/'Hasil_Encoding.xlsx',[
        ('Teks dan Embedding',['Soal, Kunci, dan Jawaban Siswa','Embedding S1','Embedding S2','Embedding S3'],main_rows),
        ('Cara Baca',['Bagian','Penjelasan'],guide),
        ('Contoh Jawaban',['Nomor soal','ID demo','Soal','Kunci','Jawaban'],texts),
        ('Ringkasan',['Skenario','Nomor soal','Trait','Tahap representasi','Dimensi','Norma L2'],overview),
        ('Tokenisasi',['Skenario','Nomor soal','Encoder','Window','Posisi','ID token','Token','Segmen'],token_rows),
        ('Token Vektor',['Skenario','Nomor soal','Encoder','Window','Posisi','Token','Tahap representasi',*[f'd{i}' for i in range(32)]],previews),
        ('Fitur per Trait',['Skenario','Nomor soal','Trait','Tahap representasi','Dimensi lengkap',*[f'd{i}' for i in range(32)]],vector_rows),
        ('Prediksi',['Skenario','Nomor soal','Trait','Skor guru','Prediksi kontinu','Kategori model'],predictions),
        ('ScalarMix',['Nomor soal','Skenario','Encoder','Trait','Urutan layer','Bobot softmax','Gamma'],mixes),
        ('Verifikasi',['Skenario','Nomor soal','Parameter dan parity head','Delta engine contoh pertama','Referensi TEST lama','Delta lama poin'],checks)])
    # The original writer keeps text literal. Format the ten source answers for reading.
    book=core.load_workbook(output/'Hasil_Encoding.xlsx')
    main_sheet=book['Teks dan Embedding']
    main_sheet.column_dimensions['A'].width=75
    for column in ['B','C','D']:main_sheet.column_dimensions[column].width=60
    for row in main_sheet.iter_rows(min_row=2):
        main_sheet.row_dimensions[row[0].row].height=160
        for cell in row:
            cell.alignment=core.Alignment(wrap_text=True,vertical='top')
            cell.font=core.Font(name='Consolas' if cell.column>1 else 'Calibri',size=9 if cell.column>1 else 10)
    sheet=book['Contoh Jawaban']
    for column in ['C','D','E']:sheet.column_dimensions[column].width=65
    for row in sheet.iter_rows(min_row=2):
        sheet.row_dimensions[row[0].row].height=110
        for cell in row:cell.alignment=core.Alignment(wrap_text=True,vertical='top')
    book.save(output/'Hasil_Encoding.xlsx');book.close()
    metadata.update({'export_version':EXPORT_VERSION,'dataset_sha256':core.EXPECTED_DATASET_SHA,
                     'rubric_sha256':RUBRIC_SHA,'split_sha256':core.EXPECTED_SPLIT_SHA,
                     'scope':'INSPECTION_EXISTING_TEST_STUDENT','training_performed':False,
                     'student_number':student_number,'number_of_answers':len(indices),
                     'torch':torch.__version__,'numpy':np.__version__, 'github_code_pin':source_pin,
                     'training_code_sha256':core.CODE_SHA256,'exporter_sha256':core.digest(__file__),
                     'extractor_sha256':core.digest(core.__file__)})
    (output/'Metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
    (output/'Panduan_Membaca.txt').write_text('\n\n'.join(k+'\n'+v for k,v in guide),encoding='utf-8')
    paths=[output/'Hasil_Encoding.xlsx',output/'Metadata.json',output/'Panduan_Membaca.txt']
    paths+=sorted((output/'Gambar').glob('*'))+sorted((output/'Vektor_Lengkap').glob('*.npz'))
    manifest={str(p.relative_to(output)):{'bytes':p.stat().st_size,'sha256':core.digest(p)} for p in paths}
    manifest_path=output/'Manifest.json';manifest_path.write_text(json.dumps(manifest,indent=2))
    archive_path=output/'Contoh_Encoding_AES.zip'
    with zipfile.ZipFile(archive_path,'w',zipfile.ZIP_DEFLATED) as archive:
        for p in [*paths,manifest_path]:archive.write(p,str(p.relative_to(output)))
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:raise ValueError('ZIP gagal diverifikasi.')
    print('\nSelesai. Satu ZIP berisi Excel, PNG/SVG, vektor NPZ lengkap dan metadata.',flush=True)
    return archive_path
