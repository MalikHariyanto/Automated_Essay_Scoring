"""Build a standalone, process-sectioned S1/S2/S3 notebook. No remote runtime worker."""
import ast,hashlib,json,re
from pathlib import Path
from build_st1_single_rubric_notebook import SETUP
ROOT=Path(__file__).resolve().parents[1]
INTRO='''# ST2 · S1 / S2 / S3 · Satu subtotal guru per essay

Versi pembanding dari ST1. **Target tetap Skor_Total per jawaban, 0–10**, yaitu jumlah empat aspek guru. Bukan nilai per siswa atau label holistik independen.

| Skenario | Representasi utama | Dukungan rubrik existing | Yang dilatih |
|---|---|---|---|
| S1 | RoBERTa → ScalarMix4 + gamma → BiGRU64/arah → co-attention respons–referensi → masked mean768 | Deskriptor di-encode RoBERTa pretrained frozen768 → query attention token jawaban → residual | RoBERTa, sequence/pooling, rubric path, MLP768→256→1 |
| S2 | BGE-M3 frozen1024 → projection256 | Deskriptor BGE frozen1024 mengondisikan feature256 via tanh/product/residual | Projection, rubric conditioning, MLP256→256→1; encoder BGE frozen |
| S3 | RoBERTa768 + BGE projected256 → concat1024 | Query BGE rubric pada token RoBERTa, residual; mengikuti S3 ST1 | RoBERTa, fusion/sequence/rubric path, MLP1024→256→1; encoder BGE frozen |

S1 tidak memakai BGE dan S2 tidak memakai RoBERTa saat scoring. Semua 14 deskriptor rubrik existing dipakai tanpa memilih level berdasarkan gold siswa. Ini pembandingan resep encoder/readout, **bukan ablasi encoder dengan seluruh head dan conditioning identik**. Rubrik menjadi informasi pendukung; skor guru hanya target loss/evaluasi. Inklusi rubrik tidak otomatis membuktikan manfaatnya.

**Input utama sama:** Pertanyaan, Kunci_Jawaban, Jawaban. Dataset terbaru dari branch data yang diverifikasi: commit8f1fd236, SHA256 terpin. Sebanyak 2.690 jawaban sumber, 2.688 jawaban aktif dan 269 siswa. Dua nol pending tetap dipisahkan seperti E48, ditampilkan dalam laporan tanpa prediksi. Nol bukan selalu invalid dan kategori0 belum diuji.

**Protokol sama:** split siswa+duplikat identik E48, 2.148 development / 540 TEST. Tiap skenario menjalankan **5-fold CV + satu refit + satu TEST**: total 15 fold, 3 refit, 3 TEST. Tidak ada sweep, seed loop atau beberapa treatment tiap skenario. Epoch refit=ceil median bestepochCV; early stopping minimum VALIDATION RMSE/patience 5. TEST tidak menentukan konfigurasi. Pertanyaan tetap sama; bukan cross-prompt dan holdout historis eksploratif.

**Resep training:** maksimal 25 epoch; seed 42 dengan offsetfit sama antar skenario; batch efektif 8 / microbatch 1; RoBERTa LR 5e-6, komponen lain 1e-4, AdamW/wd0,01/warmup10%,clip1; dropout MLP 0,1; MSE target0–1 dari skala rubrik penuh0–10. AMP dan perangkat otomatis, tanpa prompt/cell inisiasiCPU/GPU. Gradient checkpointing untuk memori. Fitur BGE dan rubrik dihitung sekali lalu direuse.

**Cara membaca metrik:** CVutama=mean±SD dari metrik masing-masing fold, bukan jumlahbenar/N. PooledOOF ditampilkan terpisah, karena RMSE/Pearson/QWK/AC2 tidak sama dengan meanfold. TEST dihitung sendiri per skenario. Macro tiga skenario hanya deskripsi rata-rata metode, bukan performa suatu model/ensemble. RMSE/MAE raw dan NRMSE/NMAE(span10) ditampilkan; diagnostic spanaktif6 terpisah. QWK/Pearson/AC2tidakdibagirentang.

**Tepat dan toleransi:** tepatkategori berarti kategori bulat sama dengan gold; tie0,5ke bawah sesuai kontrakST1. Dalam toleransi berarti |prediksi raw−guru|≤**0,7 poin**, inklusif dan ditetapkan sebelumrun. **±0,7 adalah usulan operasional pengguna, bukan standar paper yang sudah terbukti.** Sumber resmi HiFTS/CFMS-34 memakai skala 0–10 dan evaluatorQWK/MSE, tanpa aturan±0,7 yang terverifikasi; full PDF belum dibaca. Toleransi tidak mengubah label, empatmetrik utama, early stopping atau pemilihan model. Sensitivitas±0,5/±1 disimpan terpisah.

**Run all di runtime baru.** Gunakan runtime terpisah dari audit multi-trait/ST1. Kode native dibagi per proses, bukan worker tersembunyi. Model/tokenizerHF dikunci revisi; dataset/rubrik otomatisGitHub. Fast tokenizer BGE memakaiJSONlangsung agar tidak memanggil converterSentencePiece/Protobuf.

**Output satu ZIP privat:** Excel berformat, laporan HTML interaktif, grafik SVG history, JSON kontrak/split/sumber/prediksi dan bobot refit ketiga skenario (ZIP bisa sekitar 1 GB). Daftar seluruh essay mencakup OOF + TEST dengan tahap jelas; bukan metrik generalisasi gabungan. Baris salah kategori dibold merah, jumlah benar/salah dan toleransi beserta persen ditampilkan. Highlight mengikuti hasil nyata. Teks jawaban/bobot/prediksi tidak diunggah GitHub.

Completed fold/refit/TEST dapat direuse dengan hash pada runtime yang sama; fit yang terputus diulang. Reset runtime menghapuscache lokal. Cell unduh bisa diulang tanpa training. Jangan menutup runtime sebelumZIP tersimpan.
'''
DETAILS={
'01':'Konfigurasi tiga skenario, target, dataset dan toleransi terlihat di sini. Tidak ada DEVICE yang perlu diisi. Toleransi tidak dipakai memilih epoch.',
'02':'Dua sumber GitHub terpin diunduh otomatis. SHA256 diperiksa, penulisan atomik, cache salah tidak dipakai.',
'03':'Window/mask/ScalarMix/BiGRU/co-attention dan metrik berasal dari E43 single-trait. Definisi belum menjalankan training.',
'04':'Skor_Total diverifikasi sebagai jumlah empat skor guru, lalu menjadi SATU y. Gold tidak masuk fitur. Dua nol pending dipisahkan tanpa relabel.',
'05':'Pemisahan siswa/duplikat hanya memakai kelompok, bukan skor. Hash split wajib samaE48. CV meliputi seluruh development, terpisahTEST.',
'06':'Preflight encoding/offset/mask dan cakupan semua jawaban sebelum training berat. BGE membaca tokenizerJSON langsung, tanpa converterProtobuf.',
'07':'BGE frozen untuk tiga teks dan rubrik. Cacheterhash dipakai bersamaS2/S3; tidak dihitung ulang per fold. S1 tidak menerima fiturBGE dalam forward.',
'08':'Cabang S1/S2/S3 benar-benar terpisah. S3 mempertahankan jalur ST1; S2 hanya melatih readout di atas frozenfeatures.',
'09':'Metrik raw/normalisasi, tepatkategori dan toleransi didefinisikan terpisah. Prediksi raw tidak diubah agar tampak benar.',
'10':'SATU fit fold/refit. Progressbar batch, TRAINloss/RMSE_online, VALIDATIONloss/RMSE/QWK, bestepoch, patience, update dan AMPskips terlihat.',
'11':'Prosedur tiap skenario:5CV → selectionlock →1refit →1TEST. Completedresults direuse jika hashcocok; ekspor tidak mengulang TEST.',
'12':'Gate memeriksa ID/label/tahap, metrik, statuskategori/toleransi, bestepoch/refit, konfigurasi dan hashbobot sebelum menerima hasil.',
'13':'Rubrik S1 berasal dari RoBERTa frozen. CVsummary menghitung mean danSD per metrik lima fold; undefined tidak diisi0.',
'14':'Laporan menyediakan meanCV, pooledOOF, TEST, TRAINinsample, seluruh essay, confusion, toleransi danhistory. Bold menandai salahkategori, bukan mengubah angka.',
'15':'Tiga skenario harus lengkap dan lolos gate sebelum ZIP. Semua file dan bobotrefit dicek hash/CRC. Auto-download dapatdiulang.'}
RUNTIME={
'02':"""ROOT=(Path('/content') if Path('/content').is_dir() else Path.cwd())/EXPERIMENT
ROOT.mkdir(parents=True,exist_ok=True)
paths=download_inputs(ROOT)
print('Workspace:',ROOT)
""",
'04':"""bundle=read_data(paths['dataset'])
rubric_records,rubric_text=read_rubric(paths['rubric'])
print('DATA READY | sumber:',bundle.summary['before'],'| aktif:',len(bundle.rows),'| siswa:',bundle.summary['students'],'| excluded:',len(bundle.summary['excluded']))
print('X: Pertanyaan + Kunci_Jawaban + Jawaban | y: Skor_Total per essay0–10 | rubrik existing fixed support')
""",
'05':"""split=make_split(bundle,CFG)
if split['split_sha256']!='180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc':
    raise ValueError('Split berbeda dari E48. Audit sebelum training.')
dump(ROOT/'split.json',split)
print('SPLIT LOCKED | development:',len(split['development']),'| TEST:',len(split['test']))
print('CV validation rows:',[len(f['validation']) for f in split['folds']])
""",
'06':"""tokens={role:tokenizer(CFG,role) for role in ['roberta','bge']}
coverage_preflight=preflight(bundle,CFG,tokens)
dump(ROOT/'preflight_coverage.json',coverage_preflight)
""",
'07':"""bge,rubric_bge,bge_coverage=prepare_features(bundle,rubric_text,CFG,ROOT,tokens['bge'])
print('BGE CACHE READY | answers:',tuple(bge.shape),'| rubric:',tuple(rubric_bge.shape))
""",
'13':"""rubric_roberta=prepare_roberta_rubric(rubric_text,CFG,ROOT,tokens['roberta'])
print('S1 RUBRIC READY | RoBERTa frozen:',tuple(rubric_roberta.shape))
COMPARISON_DIR=ROOT/('run_'+identity({'cfg':CFG,'code':CODE_SHA256,'split':split['split_sha256']})[:16])
reports={};run_dirs={}
"""}
FUNCTION_NOTES={
'cv_metric_summary':'Setiap fold sudah memiliki nilai metrik. Fungsi ini menghitung mean dan SD sampel dari nilai-nilai tersebut, bukan dari jumlah benar.',
'run_training':'Menjalankan satu skenario. Skenario lain dipanggil dalam cell terpisah di bawah agar statusnya jelas.',
'fit':'Mengoptimalkan satu fold/refit. TRAIN online dan VALIDATION checkpoint dibedakan; early stopping hanya membaca VALIDATION.',
'build_tables':'Menyusun angka laporan dari prediksi yang telah disimpan. Tidak melakukan forward atau memilih skenario dari TEST.',
'workbook_save':'Format Excel: salahkategori boldmerah, persentase jelas, header/filter/freeze dan tekswrap. Mayoritas ditentukan dari hitungan.',
'render_html_report':'Laporan belajar offline dengan filter skenario/tahap/status, pencarian teks, pagination dan history. Teks siswa di-escape, bukan dijalankan sebagai HTML.',
'all_essay_predictions':'Satu daftar seluruh2690essay:2688OOF/TEST dengan labeltahap, dua pendingtanpaprediksi. Tidak mencampur tahap menjadi metrik generalisasi.'}

def build():
    source=ROOT/'scripts/single_rubric_st2.py';src=source.read_text()
    src=re.sub(r"CODE_SHA256 = '[a-f0-9]{64}'","CODE_SHA256 = '__CODE_SHA256__'",src)
    cells=[]
    def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(True)})
    def code(s):
        ast.parse(s);cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.rstrip().splitlines(True)})
    md(INTRO);md('## 00 · Setup pustaka\n\nPertahankan Torch/CUDA dan pustaka numerik runtime. Jalankan notebook baru ini dari atas.');code(SETUP)
    for chunk in re.split(r'^# %% ',src,flags=re.M)[1:]:
        title,body=chunk.split('\n',1);number=title[:2]
        shown=title
        if number=='14':shown='17'+title[2:]
        if number=='15':shown='18'+title[2:]
        md('## '+shown+'\n\n'+DETAILS[number])
        # Keep function/class cells native and small across all larger sections.
        tree=ast.parse(body);lines=body.splitlines(True)
        if number in ['03','08','10','11','12','13','14','15']:
            buffer=[]
            for node in tree.body:
                start=min([node.lineno]+[x.lineno for x in getattr(node,'decorator_list',[])])-1
                segment=''.join(lines[start:node.end_lineno])
                if isinstance(node,(ast.FunctionDef,ast.ClassDef)):
                    if buffer:code('\n'.join(buffer));buffer=[]
                    md('### `'+node.name+'`\n\n'+FUNCTION_NOTES.get(node.name,'Definisi pendukung untuk tahap ini. Menjalankan cell definisi belum menjalankan training.'))
                    code(segment)
                else:buffer.append(segment)
            if buffer:code('\n'.join(buffer))
        else:code(body)
        if number in RUNTIME:code(RUNTIME[number])
        if number=='13':
            for index,scenario in enumerate(['S1','S2','S3'],14):
                md(f'## {index:02d} · Run {scenario}: 5-fold CV → refit → TEST\n\nIni resep {scenario} saja. Progress epoch, loss, RMSE, early stopping dan hasil tahap dicetak. Dataset dan split sama untuk ketiga skenario.')
                rv='rubric_roberta' if scenario=='S1' else 'rubric_bge'
                code(f"""scenario='{scenario}'
scenario_cfg={{**CFG,'scenario':scenario}}
run_dirs[scenario]=COMPARISON_DIR/scenario
reports[scenario]=run_training(bundle,bge,{rv},scenario_cfg,tokens['roberta'],split,run_dirs[scenario])
print_cv_summary(reports[scenario])
print_stage_summary(scenario,'POOLED OOF',reports[scenario]['oof']['metrics'],scenario_cfg)
print_stage_summary(scenario,'TEST',reports[scenario]['test']['metrics'],scenario_cfg)
""")
    md('## 19 · Perbandingan dan ZIP lengkap\n\nCV mean±SD dihitung dari metrik tiapfold. TEST tiapmodel tetap sendiri. Tidak memilih atau melatih ulang model berdasarkan hasilTEST.')
    code("""validate_comparison(reports,bundle,split,CFG,run_dirs)
for scenario in SCENARIOS:print_cv_summary(reports[scenario])
summary_rows=[]
for s in SCENARIOS:
    values=reports[s]['test']['metrics'];n=values['n']
    summary_rows.append({'scenario':s,'RMSE':fmt(values['RMSE']),'NRMSE':f"{values['NRMSE_full_rubric']:.2%}",
                         'Pearson':fmt(values['Pearson']),'QWK':fmt(values['QWK']),'AC2':fmt(values['AC2']),
                         'tepat_kategori':f"{values['exact_rounded']}/{n} ({values['exact_rounded_fraction']:.1%})",
                         'dalam_toleransi':f"{values['within_tolerance_count']}/{n} ({values['within_tolerance_fraction']:.1%})"})
print(pd.DataFrame(summary_rows).to_string(index=False))
archive=export_comparison(reports,bundle,split,CFG,rubric_records,bge_coverage,COMPARISON_DIR,run_dirs)
print('Buka Laporan_ST2.html dari ZIP untuk ringkasan, filter jawaban, highlight dan history.')
""")
    md('## 20 · Auto-download / unduh ulang\n\nJika browser menahanunduhan, ulangi hanya cell ini. Tidak memanggil training, CV, refit atau TEST.')
    code('auto_download(archive)')
    md('''## Rujukan dan batas interpretasi

Resep dasar mengikuti E43 single-trait proyek. Rujukan fondasi: Transformer(Vaswani2017), RoBERTa(Liu2019), ScalarMix/ELMo(Peters2018), BGE-M3(Chen2024). Hyperparameter adalah pilihan proyek, bukan optimum universal paper.

Skala0–10 dapat diverifikasi di [dataset resmiCFMS-34](https://github.com/Atiyahsama/HiFTS/blob/933489269eb9dbf5f6f00f8e8be6ba0ccebc3dbb/CFMS-34/README.md): dua skor0–5dijumlah. [Evaluator resmiHiFTS](https://github.com/Atiyahsama/HiFTS/blob/933489269eb9dbf5f6f00f8e8be6ba0ccebc3dbb/hifts/metrics.py) memakaiQWK/MSE. Repo menyebut paperYang/Lee/Zhao/Wu, FindingsEMNLP2026; fullPDFbelumterakses dan tidakadaindeks/kuartilyangdiklaim. Sumber ini **tidak membenarkan ambang0,7**. Ambang0,7di notebook merupakan pilihan operasionalpengguna dan ukuran tambahan, bukan exactcorrectness atau kriteriapemilihanmodel.

Jangan membandingkan langsung E43lama(data300,target0–100) dengan ST2(data2688,targetsubtotal0–10), atau QWKsubtotal dengan macroQWKempatdimensi. S3bukanotomatispemenang; jumlah benar/salah, mayoritas danhighlight mengikuti hasil nyata. ST2tidakmenggantikan target Organisasi/Kebahasaanmulti-trait.
''')
    normalized='\n\n'.join(''.join(c['source']).rstrip() for c in cells if c['cell_type']=='code')
    fingerprint=hashlib.sha256(normalized.encode()).hexdigest()
    for i,c in enumerate(cells):
        c['id']=f'st2-{i:03d}'
        if c['cell_type']=='code':c['source']=[x.replace('__CODE_SHA256__',fingerprint) for x in c['source']]
    source.write_text(src.replace('__CODE_SHA256__',fingerprint))
    nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python3','language':'python','name':'python3'},
         'language_info':{'name':'python'},'colab':{'name':'AES_ST2_S1_S2_S3_Subtotal_Rubrik_Learnable.ipynb'},
         'aes':{'experiment':'ST2_S1_S2_S3_Subtotal_Rubrik','code_sha256':fingerprint,'scenarios':['S1','S2','S3'],'tolerance_points':.7}},'nbformat':4,'nbformat_minor':5}
    blob=json.dumps(nb,ensure_ascii=False,indent=1)+'\n'
    for rel in ['notebooks/single_trait_latest/AES_ST2_S1_S2_S3_Subtotal_Rubrik_Learnable.ipynb',
                'eksperimen/02_tiga_input_single_trait/notebooks/AES_ST2_S1_S2_S3_Subtotal_Rubrik_Learnable.ipynb']:
        p=ROOT/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(blob)
    print('Built',len(cells),'cells; codeSHA',fingerprint)
if __name__=='__main__':build()
