"""Generate an isolated native ST5 from the frozen ST4 source, with CORN and portable reports."""
import ast,hashlib,json,re
from pathlib import Path
from build_st1_single_rubric_notebook import SETUP
ROOT=Path(__file__).resolve().parents[1]
NAME='AES_ST5_S3_CORN_Ordinal_GPU.ipynb'

HEAD='''class CornHead(nn.Module):
    """Independent conditional logits; feature extractor initialization remains ST4."""
    def __init__(self,previous_linear,num_classes=11):
        super().__init__()
        if num_classes!=11:raise ValueError('Rubrik0–10 diperlukan.')
        # Local RNG avoids changing dropout/feature initialization RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42005)
            layer=nn.Linear(previous_linear.in_features,num_classes-1)
        self.weight=nn.Parameter(layer.weight.detach().clone())
        self.bias=nn.Parameter(layer.bias.detach().clone())
    def forward(self,x):return torch.nn.functional.linear(x,self.weight,self.bias)

'''
LOSS='''def corn_loss_parts(logits,teacher,cfg):
    levels=ordinal_levels(teacher,cfg).to(logits.device)
    if logits.shape!=levels.shape:raise ValueError('Bentuk logit ordinal salah.')
    y=torch.as_tensor(teacher,device=logits.device).reshape(-1)
    cuts=torch.arange(10,device=logits.device)
    eligible=y[:,None]>(cuts[None,:]-1)
    bce=torch.nn.functional.binary_cross_entropy_with_logits(logits.float(),levels,reduction='none')
    return (bce*eligible).sum(),eligible.sum()

def corn_loss(logits,teacher,cfg):
    numerator,denominator=corn_loss_parts(logits,teacher,cfg)
    return numerator/denominator.clamp_min(1)

def corn_tails(logits):
    # P(Y>k)=product_{j<=k} P(Y>j | Y>j-1).
    return torch.cumprod(torch.sigmoid(logits.float()),dim=1)

'''

PACK='''# %% 16 · ZIP laporan mandiri dan bobot terpisah
def package_st5_results(archive_path,file_limit=30_000_000):
    archive_path=Path(archive_path);folder=archive_path.parent/'portable_output';folder.mkdir(exist_ok=True)
    # Reports contain complete files, never fragments of a master ZIP.
    with zipfile.ZipFile(archive_path) as z:
        names=[n for n in z.namelist() if not n.endswith('.pt')]
        manifest=json.loads(z.read('manifest.json'))
        manifest['files']=[x for x in manifest['files'] if not x['file'].endswith('.pt')]
        manifest['scope']='reports only; trained weights stored separately'
        blobs={n:z.read(n) for n in names if n!='manifest.json'}
    blobs['manifest.json']=json.dumps(manifest,ensure_ascii=False,indent=2).encode()
    paths=[];current={};budget=file_limit-100_000
    def save_report(items,index):
        p=folder/f'ST5_Report_{index:03d}.zip'
        recs=[{'file':n,'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()} for n,b in items.items()]
        with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED) as z:
            for n,b in items.items():z.writestr(n,b)
            z.writestr('PACKAGE_MANIFEST.json',json.dumps(recs,indent=2))
        with zipfile.ZipFile(p) as z:
            if z.testzip() is not None:raise ValueError('Report CRC gagal.')
            for r in recs:
                if hashlib.sha256(z.read(r['file'])).hexdigest()!=r['sha256']:raise ValueError('Report SHA gagal.')
        if p.stat().st_size>file_limit:raise ValueError('Report melebihi batas.')
        return p
    for name,blob in blobs.items():
        if len(blob)>budget:raise ValueError('Satu file laporan terlalu besar; pisahkan tabel/file utuh sebelum download.')
        if sum(map(len,current.values()))+len(blob)>budget:
            paths.append(save_report(current,len(paths)+1));current={}
        current[name]=blob
    if current:paths.append(save_report(current,len(paths)+1))
    # Standard .pt files hold cloned tensor pieces, not raw master-ZIP byte fragments.
    payload=torch.load(archive_path.parent/'model_final_refit.pt',map_location='cpu',weights_only=True)
    state=payload['state_dict'];metadata={k:v for k,v in payload.items() if k!='state_dict'}
    cap=min(24_000_000,file_limit-200_000);records=[];chunks={};size=0
    def flush():
        nonlocal chunks,size
        if not chunks:return
        number=len(records)+1;p=folder/f'ST5_Weights_{number:03d}.zip'
        pt=folder/'tensor_chunks.pt';torch.save(chunks,pt)
        rec={'file':p.name,'payload_sha256':digest(pt),'chunks':[]}
        for key,value in chunks.items():
            name,offset=key.rsplit('::',1)
            rec['chunks'].append({'key':key,'tensor':name,'offset':int(offset),'numel':value.numel(),
              'sha256':hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()})
        with zipfile.ZipFile(p,'w',zipfile.ZIP_STORED) as z:z.write(pt,'tensor_chunks.pt');z.writestr('PACKAGE_MANIFEST.json',json.dumps(rec,indent=2))
        pt.unlink()
        if p.stat().st_size>file_limit:raise ValueError('Weight package exceeds cap.')
        with zipfile.ZipFile(p) as z:
            if z.testzip() is not None:raise ValueError('Weights CRC gagal.')
        records.append(rec);paths.append(p);chunks={};size=0
    tensors=[]
    for name,t in state.items():
        flat=t.detach().cpu().contiguous().reshape(-1);stride=max(1,cap//max(1,t.element_size()))
        tensors.append({'name':name,'shape':list(t.shape),'dtype':str(t.dtype),'numel':t.numel(),
          'sha256':hashlib.sha256(flat.view(torch.uint8).numpy().tobytes()).hexdigest()})
        for start in range(0,max(1,flat.numel()),stride):
            value=flat[start:start+stride].clone();nb=value.numel()*value.element_size()
            if chunks and size+nb>cap:flush()
            chunks[f'{name}::{start}']=value;size+=nb
    flush()
    index={'tensors':tensors,'packages':records,'metadata':metadata,'original_file_sha256':digest(archive_path.parent/'model_final_refit.pt')}
    # Small companion ZIP contains index and executable reconstruction instructions.
    p=folder/'ST5_Weights_Index.zip'
    helper=RECONSTRUCT_ST5
    with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED) as z:z.writestr('WEIGHTS_INDEX.json',json.dumps(index,indent=2));z.writestr('reconstruct_st5.py',helper)
    paths.append(p);print('Laporan/bobot:',folder);return paths

def download_st5_result(paths):
    from google.colab import files
    import ipywidgets as widgets
    paths=[Path(p) for p in paths]
    for p in paths:print(p.name,round(p.stat().st_size/1e6,2),'MB',str(p))
    options=widgets.Dropdown(options=[(p.name,str(p)) for p in paths],description='File:')
    button=widgets.Button(description='Download file terpilih')
    button.on_click(lambda _:files.download(options.value))
    display(widgets.VBox([options,button]))
    print('Satu klik satu download. Laporan dapat dibaca tanpa bobot. Fallback: panel Files → portable_output → Download.')
    files.download(str(next(p for p in paths if p.name.startswith('ST5_Report_'))))
'''

RECONSTRUCT='''import io,json,hashlib,zipfile
from pathlib import Path
import torch
root=Path(__file__).resolve().parent
index=json.loads((root/'WEIGHTS_INDEX.json').read_text());pieces={}
for rec in index['packages']:
    with zipfile.ZipFile(root/rec['file']) as z:
        assert z.testzip() is None
        b=z.read('tensor_chunks.pt');assert hashlib.sha256(b).hexdigest()==rec['payload_sha256']
        part=torch.load(io.BytesIO(b),map_location='cpu',weights_only=True)
    assert set(part)=={x['key'] for x in rec['chunks']}
    for c in rec['chunks']:
        t=part[c['key']];assert t.numel()==c['numel']
        assert hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()==c['sha256']
        pieces.setdefault(c['tensor'],[]).append((c['offset'],t))
state={}
for rec in index['tensors']:
    parts=sorted(pieces.pop(rec['name']));position=0
    for start,t in parts:assert start==position;position+=t.numel()
    assert position==rec['numel']
    t=torch.cat([v for _,v in parts]).reshape(rec['shape']);assert str(t.dtype)==rec['dtype']
    assert hashlib.sha256(t.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()==rec['sha256']
    state[rec['name']]=t
assert not pieces
torch.save({**index['metadata'],'state_dict':state},root/'model_final_refit.pt')
(root/'RECONSTRUCTION_PROOF.json').write_text(json.dumps({'tensor_hashes_verified':True,'note':'torch.save file bytes may differ; tensor values verified'},indent=2))
print('Verified all tensors; reconstructed model_final_refit.pt')
'''

def build():
    src=(ROOT/'scripts/single_rubric_st4.py').read_text().split('# %% 16')[0]
    src=src.replace('ST4','ST5').replace('st4','st5').replace('CORAL','CORN').replace('CoralHead','CornHead').replace('coral','corn')
    src=re.sub(r"CODE_SHA256 = '[a-f0-9]{64}'","CODE_SHA256 = '__CODE_SHA256__'",src)
    src=src[:src.index('class CornHead')]+HEAD+src[src.index('class SingleScoreModel'):]
    src=src.replace("CORN_shared_rank_ordered_biases","CORN_independent_conditional_logits")
    src=src.replace("CORN_BCE_sum_thresholds","CORN_conditional_BCE_global_eligible_mean")
    src=src.replace('torch.sigmoid(raw).cpu().numpy()','corn_tails(raw).cpu().numpy()')
    src=src.replace('torch.sigmoid(logits.detach()).sum(1)/10','corn_tails(logits.detach()).sum(1)/10')
    a=src.index('def corn_loss(');b=src.index('def seed_everything',a);src=src[:a]+LOSS+src[b:]
    src=src.replace('model.train();loss_sum=0.;sse_sum=0.;','model.train();loss_sum=0.;eligible_sum=0;sse_sum=0.;')
    src=src.replace("batch=order[start:start+cfg['effective_batch']];optimizer.zero_grad(set_to_none=True)","batch=order[start:start+cfg['effective_batch']];optimizer.zero_grad(set_to_none=True)\n            batch_denominator=int(np.minimum(bundle.y[batch]+1,10).sum())")
    src=src.replace('logits=engine.forward(ids).float();loss=corn_loss(logits,teacher,cfg)','logits=engine.forward(ids).float();numerator,denominator=corn_loss_parts(logits,teacher,cfg);loss=numerator/batch_denominator')
    src=src.replace('scaler.scale(loss*len(ids)/len(batch)).backward();loss_sum+=float(loss.detach())*len(ids)','scaler.scale(loss).backward();loss_sum+=float(numerator.detach());eligible_sum+=int(denominator)')
    src=src.replace('loss_sum/min(start+len(batch),len(order))','loss_sum/max(1,eligible_sum)').replace("'train_online_CORN_BCE':loss_sum/len(training)","'train_online_CORN_BCE':loss_sum/max(1,eligible_sum)")
    src=src.replace('model.train();loss_sum=0.;eligible_sum=0;sse_sum=0.;','model.train();loss_sum=0.;eligible_sum=0;sse_sum=0.;online_y=[];online_p=[];')
    src=src.replace('sse_sum+=float(((normalized_score-teacher/10)**2).sum())','sse_sum+=float(((normalized_score-teacher/10)**2).sum())\n                online_y.extend(teacher.detach().cpu().tolist());online_p.extend((normalized_score*10).cpu().tolist())')
    src=src.replace("if validation is not None:\n            prediction=engine.predict(validation)","row['train_online_metrics']=score_metrics(online_y,online_p,cfg)\n        if validation is not None:\n            prediction=engine.predict(validation)")
    src=src.replace("'corn_biases':model.head[3].biases().detach().cpu().tolist(),'corn_gap_values':torch.nn.functional.softplus(model.head[3].gap_raw).detach().cpu().tolist(),","'corn_biases':model.head[3].bias.detach().cpu().tolist(),")
    src=src.replace('model.head[3].rank_weight','model.head[3].weight')
    src=src.replace("if np.any(np.diff(result['training']['corn_biases'])>1e-7):raise ValueError('Bias ordinal tidak berurutan.')","if len(result['training']['corn_biases'])!=10:raise ValueError('Head harus10conditional logits.')")
    src=src.replace('CORN BCE sum thresholds; no MSE term','CORN conditional BCE eligible-pair mean; no MSE term')
    src=src.replace('Loss=sum BCE10threshold perjawaban, lalu mean jawaban.','Loss=sum BCE pada pasangan jawaban/batas eligible, dibagi jumlah pasangan eligible batch efektif.')
    src=src.replace('Shared rank + bias berurutan melalui positive softplus gaps; bias awal1..0,1 seperti penulis. Reparameterisasi urutan merupakan adaptasi lokal.','Sepuluh conditional logits independen; cumulative product menghasilkan tail probabilities monoton. Bias tidak harus berurutan.')
    src=src.replace('CORN BCE sum10thresholds, tidak dibatasi0–1','CORN conditional BCE eligible-pair mean, tidak dibatasi0–1')
    src=src.replace('Simpan SEMUA bagian ZIP bernomor.','Laporan mandiri; bobot terpisah dan satu download per klik.')
    src=src.replace("'corn_paper':'https://doi.org/10.1016/j.patrec.2020.11.008'","'corn_paper':'Shi, Cao, Raschka (2021), arXiv:2111.08851, https://arxiv.org/abs/2111.08851'")
    src=src.replace("'adaptations':['ordered positive gaps','expected-score decoder']","'adaptations':['independent linear conditional head with local RNG initialization','expected-score decoder','effective-batch eligible denominator']")
    # Two user-facing workbooks; retain full original table coverage.
    needle="book.save(workbook);book.close()"
    src=src.replace(needle,needle+"\n    workbook_save(root/'04_Prediksi_dan_Evaluasi.xlsx',tables)\n    workbook_save(root/'05_Riwayat_Pelatihan.xlsx',{k:v for k,v in tables.items() if k in ['Panduan','CV Mean SD','CV Tiap Fold','History CV','History Refit','Learning Rate','Threshold CORN','Rubrik Existing','Split','Konfigurasi','Seleksi']})")
    src=src.replace('paths=[workbook,features,',"paths=[root/'04_Prediksi_dan_Evaluasi.xlsx',root/'05_Riwayat_Pelatihan.xlsx',workbook,features,")
    src=src.replace("return {'Panduan':guide,", "return {'Riwayat Training Metrik':table_rows([{'stage':stage,'fold':number,'epoch':h['epoch'],**h['train_online_metrics']} for stage,number,fit in [('CV',f['fold'],f['training']) for f in report['folds']]+[('REFIT',None,report['refit']['training'])] for h in fit['history']]),\n            'Riwayat Validasi Metrik':table_rows([{'fold':f['fold'],'epoch':h['epoch'],**h['validation']} for f in report['folds'] for h in f['training']['history']]),\n            'Riwayat Testing':table_rows([{'stage':'TEST_FINAL_ONCE',**report['test']['metrics']}]),'Panduan':guide,")
    src=src.replace("'Panduan','CV Mean SD','CV Tiap Fold','History CV','History Refit','Learning Rate','Threshold CORN','Rubrik Existing','Split','Konfigurasi','Seleksi'", "'Panduan','CV Mean SD','CV Tiap Fold','History CV','History Refit','Learning Rate','Threshold CORN','Rubrik Existing','Split','Konfigurasi','Seleksi','Riwayat Training Metrik','Riwayat Validasi Metrik','Riwayat Testing'")
    src+=PACK+'\nRECONSTRUCT_ST5='+repr(RECONSTRUCT)+'\n'
    path=ROOT/'scripts/single_rubric_st5.py';path.write_text(src)
    cells=[]
    def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(True)})
    def code(s):ast.parse(s);cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.rstrip().splitlines(True)})
    md('''# ST5 · S3 CORN ordinal

Satu S3, lima CV baru → refit → satu TEST. Parent ST4; satu treatment head/loss CORN menggantikan shared-rank CORAL. Encoder, concat, LR, batch8/micro1, normalization, minimum validation RMSE, seed dan scheduler ST2 tetap. Target SATU subtotal guru0–10, bukan empat output trait. Data/rubrik otomatis GitHub pinned, split2148/540 sama. Dua nol pending tetap dikecualikan tanpa relabel.

CORN belajar P(Y>k | Y>k−1) hanya dari TRAIN dengan Y>k−1. Tail P(Y>k) adalah cumulative product conditional probabilities. Prediksi desimal=sum tails, fixed sebelum TEST. Head independen Linear256→10, +2304parameter dibanding ST4; initialization RNG lokal42005 adalah adaptasi proyek. Tidak memakai skor guru sebagai input. Loss conditional BCE dibagi jumlah pasangan eligible seluruh batch efektif8; micro1 tidak menormalisasi sendiri.

RMSE/MAE utama raw/10; raw0–10 ikut disimpan. QWK/Pearson/AC2 koefisien asli, nilai negatif sah. CVmean±SD berbeda dari pooledOOF. TRAIN in-sample dan TRAINonline diberi label. Holdout historis eksploratif, belum bukti gain ST5. S1/S2 tetap historis.

Output: Excel04/05, workbook lengkap, grafik, probabilitas tail dan konfigurasi dalam ZIP laporan mandiri≤30MB. Bobot tensor terpisah≤30MB/paket. Satu laporan auto-download; file lainnya satu klik satu download. Kemasan boleh diulang tanpa training. Simpan output privat, jangan upload hasil siswa ke GitHub.
''')
    md('## Setup');code(SETUP.replace('st1_core','st5_core').replace(r'\\n',r'\n'))
    code("import importlib.util\nif importlib.util.find_spec('ipywidgets') is None:\n    __import__('subprocess').check_call([__import__('sys').executable,'-m','pip','install','--quiet','ipywidgets>=8,<9'])")
    for chunk in re.split(r'^# %% ',src,flags=re.M)[1:]:
        title,body=chunk.split('\n',1);md('## '+title);lines=body.splitlines(True);buffer=[]
        for n in ast.parse(body).body:
            start=min([n.lineno]+[d.lineno for d in getattr(n,'decorator_list',[])])-1;segment=''.join(lines[start:n.end_lineno])
            if isinstance(n,(ast.FunctionDef,ast.ClassDef)):
                if buffer:code('\n'.join(buffer));buffer=[]
                md('### `'+n.name+'`');code(segment)
            else:buffer.append(segment)
        if buffer:code('\n'.join(buffer))
    md('## 17 · Input GitHub otomatis');code("""ROOT=(Path('/content') if Path('/content').is_dir() else Path.cwd())/EXPERIMENT
ROOT.mkdir(parents=True,exist_ok=True)
paths=download_inputs(ROOT)
bundle=read_data(paths['dataset'])
rubric_records,rubric_text=read_rubric(paths['rubric'])
scenario_cfg={**CFG,'scenario':'S3'}
split=make_split(bundle,scenario_cfg)
if split['split_sha256']!=HISTORICAL_S3_ST2['split_sha256']:raise ValueError('Split berubah.')
print('DATA:',len(bundle.rows),'TRAIN/development:',len(split['development']),'TEST:',len(split['test']))
""")
    md('## 18 · Tokenizer dan BGE frozen');code("""tokens={role:tokenizer(scenario_cfg,role) for role in ['roberta','bge']}
coverage_preflight=preflight(bundle,scenario_cfg,tokens)
dump(ROOT/'preflight_coverage.json',coverage_preflight)
bge,rubric_bge,bge_coverage=prepare_features(bundle,rubric_text,scenario_cfg,ROOT,tokens['bge'])
RUN_DIR=ROOT/('S3_'+identity(make_contract(bundle,bge,rubric_bge,scenario_cfg,split))[:16])
""")
    md('## 19 · Lima CV → refit → TEST');code("""report=run_training(bundle,bge,rubric_bge,scenario_cfg,tokens['roberta'],split,RUN_DIR)
print_cv_summary(report)
display(pd.DataFrame([{'stage':stage,**{k:report[key]['metrics'][k] for k in MAIN_METRICS}} for stage,key in [('OOF','oof'),('TEST','test'),('TRAIN_REFIT_IN_SAMPLE','train_refit')]]))
""")
    md('## 20 · Export dan paket laporan/bobot');code("""archive=export_results(report,bundle,split,scenario_cfg,rubric_records,bge_coverage,bge,rubric_bge,RUN_DIR)
upload_paths=package_st5_results(archive)
""")
    md('## 21 · Download satu file per klik · aman diulang');code('download_st5_result(upload_paths)')
    md('## 22 · Opsional prediksi baru');code("""NEW_QUESTION=''
NEW_REFERENCE=''
NEW_ANSWER=''
if all(x.strip() for x in [NEW_QUESTION,NEW_REFERENCE,NEW_ANSWER]):
    display(pd.DataFrame([predict_new_answer(NEW_QUESTION,NEW_REFERENCE,NEW_ANSWER,scenario_cfg,RUN_DIR,tokens,rubric_text)]))
else:print('Prediksi baru opsional dilewati. Hasil evaluasi sudah selesai.')
""")
    md('''## Rujukan dan adaptasi
Shi, Cao, Raschka (2021), *Deep Neural Networks for Rank-Consistent Ordinal Regression Based on Conditional Probabilities*, [arXiv:2111.08851](https://arxiv.org/abs/2111.08851). Tahun/preprint sesuai README penulis; penyebutan2022/venuePRL sebelumnya belum terverifikasi dan tidak dipakai sebagai klaim indeks. Source author [coral-pytorch commit9129c609](https://github.com/Raschka-research-group/coral-pytorch/tree/9129c609d25de5bfcaf2ee10eec934049abee596), losses.py dan dataset.py ditelaah. Paper asal nonAES; bukan bukti gain AES. FullPDF belum diverifikasi pada implementasi ini. Loss mengikuti conditional eligible-set objective dan decoder memakai cumulative product. Source losses.py pada commit itu memiliki ekspresi log_sigmoid(logits) seluruh matriks di dalam task loop; kode ini memakai masked per-task BCE yang sesuai objective dan diverifikasi rumus/gradien, tidak menyalin baris bermasalah. Expected-score decoding menggantikan count(tail>.5) helper penulis, ditetapkan sebelum TEST. Head initialization dan preservation RNG lokal adalah adaptasi proyek. Tidak menjamin QWK meningkat.
''')
    canonical='\n\n'.join(''.join(c['source']).rstrip() for c in cells if c['cell_type']=='code');fingerprint=hashlib.sha256(canonical.encode()).hexdigest()
    path.write_text(src.replace('__CODE_SHA256__',fingerprint))
    for i,c in enumerate(cells):
        c['id']=f'st5-{i:03d}'
        if c['cell_type']=='code':c['source']=[s.replace('__CODE_SHA256__',fingerprint) for s in c['source']]
    nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python3','language':'python','name':'python3'},'language_info':{'name':'python'},'colab':{'name':NAME},'aes':{'experiment':'ST5_S3_CORN_Ordinal','code_sha256':fingerprint,'scenarios':['S3'],'cv_fits':5,'refit_fits':1,'test_evaluations':1}},'nbformat':4,'nbformat_minor':5}
    for parent in ['notebooks/single_trait_latest','eksperimen/02_tiga_input_single_trait/notebooks']:(ROOT/parent/NAME).write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
    print('Built',len(cells),'cells',fingerprint)

if __name__=='__main__':build()
