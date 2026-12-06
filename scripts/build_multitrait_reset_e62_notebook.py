"""Build native E62: E61 parent + one Org/Lang graph treatment, independent report ZIP."""
import ast,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
NAME='AES_Reset_E62_S3_E61_Trait_GAT_Org_Lang.ipynb'
INTRO='''# E62 · Satu S3 · E61 + graph residual Organisasi/Kebahasaan

**Hipotesis:** mempertahankan jalur E61 yang sudah berguna, sambil menambah pertukaran fitur terpelajar melalui graph kecil, dapat membantu Organisasi dan Kebahasaan pada jawaban baru. Ini pilot yang harus diuji, bukan kesimpulan audit bahwa graph pasti meningkatkan QWK. Target dua trait ≥0,50 belum dijamin.

**Satu treatment:** empat hidden state trait (masing-masing64) menjadi empat node; dua additive GAT layer (4 head lalu1 head), self-loops dan ReLU. Dua readout residual64→64 khusus Organisasi/Kebahasaan berawal0. Tambahan **16.768 parameter**, tanpa forward encoder tambahan. Relasi lama, prompt attention, rubrik, concat RoBERTa+BGE, ScalarMix dan head subtotal tetap. Tidak ada skor guru yang masuk graph/forward. Semua trait masih berbagi parameter; training tidak menjamin hasil Organisasi lama tetap identik.

**Landasan dan riwayat:** [Li & Ng, Graph-Based Multi-Trait Essay Scoring, EMNLP2025](https://aclanthology.org/2025.emnlp-main.1691/), [source penulis](https://github.com/samlee946/GAT-AES/tree/95d052f7c92d6a0c4a006a693e2e51ebcaee6f80). Source/README ditelaah; fullPDF dan indeks belum diverifikasi. Adaptasi lokal bukan replikasi penuh: penulis juga memakai embedding/feature nodes dan fitur Inggris. Modul lokal melanjutkan pilot Research B yang belum dilatih. Keluarga relasi lama E4/E9/E33/E34 diakui; bukan klaim hipotesis intertrait baru. Graph empat node ini bukan graph urutan kalimat. Complete graph dua layer menambah transformasi, bukan informasi node baru.

**Resep/protokol:** satu S3, lima CV + satu refit + satu TEST. Inisialisasi pretrained baru sesuai resep, bukan melanjutkan bobot yang dipilih dari TEST E61. Loss, LR, EMA, seed dan split E61 tetap; refit ceil(median best epoch) dengan horizon scheduler maksimum CV25. Checkpoint tetap minimum pooled NRMSE5 aktif; patience5. Tidak menumpuk CE/SIL/LRO/PCGrad/exemplar atau melatih kontrol kedua. Warmup dapat mulai LR0. TRAIN online bukan evaluasi satu checkpoint akhir; VALIDATION EMA terpisah.

**Input:** dataset/rubrik otomatis GitHub commit8f1fd236 + SHA terverifikasi. Tiga teks tetap soal, kunci dan jawaban siswa. Protokol aktif E61 2690→2688, dua record0 berflag konfirmasi dipisahkan tanpa relabel. Filter nol adalah kebijakan kategori aktif, bukan berarti nol sah tidak boleh dilatih. Memasukkan nol membutuhkan versi dataset/protokol terpisah agar perubahan graph dapat diisolasi. Perangkat dideteksi otomatis; tidak ada cell/prompt inisiasi CPU/GPU.

**Evaluasi:** RMSE/MAE raw dan NRMSE/NMAE rubrik penuh4/2/2/2, subtotal10/Total100100; diagnostic rentang aktif3/1/1/1 disimpan terpisah. QWK/Pearson/GwetAC2 tidak dibagi rentang. CV mean±SD dihitung dari metrik tiapfold, pooledOOF terpisah. Tepat berarti kategori sama dengan guru, tanpa toleransi0,7. Macro metrik adalah mean metrik empat trait, bukan correct/N. TEST lama eksploratif karena sudah berulang diperiksa.

**Output belajar:** Excel04 prediksi tiap esai + teks/ID privat, raw/kategori/skor guru/error, benar–salah–persen, empat trait benar bersamaan, confusion/recall/per-soal/total. Error dan teks esai terkait dibold merah. Excel05 history loss/RMSE/NRMSE/QWK TRAINonline dan VALIDATIONEMA/refit/TEST, best epoch/early stopping/LR, mean±SD CV, split dan graph diagnostics. Loss tambahan graph tidak ada; RMS/entropy/norm graph hanya diagnosis, bukan bukti semantik atau improvement.

**ZIP mandiri:** `E62_Report_Lengkap.zip` langsung berisi Excel, history, grafik, JSON/NPZ/split dan frozenBGE kecil; tidak perlu menggabungkan bobot untuk analisis. Jika melebihi30MB, file laporan **utuh** dikelompokkan ke ZIP laporan terpisah. ZIP laporan pertama auto-download; tombol satu-file tersedia untuk sisanya. Bobot terpisah sebagai ZIP tensor bernomor≤30MB, dipilih satu per satu agar tidak memicu antrean20unduhan. Setiap ZIP bobot berisi `.pt` standar, manifest dan script penggabung, bukan pecahan `.bin` dari ZIP laporan. Penggabungan memverifikasi nilai/dtype/shape tiap tensor; SHA file `.pt` baru bisa berbeda karena container torch.save. Full ZIP asli dan bobot asli tetap tersimpan di runtime. Semua output siswa privat; jangan upload ke GitHub publik. Cell packaging/download aman diulang tanpa training. Simpan file sebelum runtime berakhir.
'''

def build():
 parent=json.loads((ROOT/'notebooks/multitrait_reset/AES_Reset_E61_S3_E48_Refit_Horizon_Parity.ipynb').read_text());fp0=parent['metadata']['aes_standalone']['code_sha256'];marker='__E62_NOTEBOOK_CODE_SHA256__'
 source=(ROOT/'scripts/reset_e62_trait_graph.py').read_text();defs={n.name:ast.get_source_segment(source,n) for n in ast.parse(source).body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
 maps={'normalized_metrics':['report_metric','metric_table','e62_quality'],'training_batch':['e62_training_batch'],'training_loop':['train_joint'],'fit_cache':['fit_contract','cached_fit'],'cv_function':['run_e62_cv'],'selection_lock_helpers':['lock_e62','verify_e62_seal'],'final_test_helper':['final_e62_test'],'joint_model':['make_joint_model'],'evaluation_tables':['enriched_predictions','recall_confusion','cv_metric_summary_e62','scheduler_comparison_e62','e62_report'],'zip_helper':['style_e62_workbook','package_e62_results'],'upload_parts_helper':['reconstruct_e62_weights','package_e62_weights','prepare_e62_deliverables','download_e62_deliverables','e62_weights_script']}
 cells=[]
 for original in parent['cells']:
  c={k:v for k,v in original.items() if k!='id'};s=''.join(c['source']).replace(fp0,marker).replace('e61','e62').replace('E61','E62').replace('E62_S3_E48_Refit_Horizon_Parity','E62_S3_E61_Trait_GAT_Org_Lang')
  if c['cell_type']=='markdown':
   if not cells:s=INTRO
   else:
    s=s.replace('Satu resep S3 E48','Satu resep S3 E61 + graph').replace('Model S3 tanpa modul tambahan','Graph residual Org/Lang').replace('Model tetap FusionJoint E48.','Graph dua layer dengan residual awal nol; jalur lama tetap.').replace('Tidak menambah parameter atau jalur baru.','Head E61 dipertahankan; graph didefinisikan pada section berikut.').replace('Pembagian ≤30 MB dan auto-download','ZIP laporan mandiri dan bobot terpisah').replace('Semua bagian bernomor dibutuhkan untuk merekonstruksi hasil besar.','Laporan dapat dibaca sendiri. Bobot tensor terpisah diunduh satu per satu.').replace('Membagi hasil menjadi ZIP','Membungkus laporan dan bobot')
  else:
   role=c['metadata']['aes_multitrait_role']
   if role=='joint_model':cells.append({'cell_type':'code','metadata':{'aes_multitrait_role':'trait_graph'},'source':('\n\n'.join(defs[n] for n in ['DenseTraitGAT','GraphResidualHeads','GraphFusionJoint'])+'\n').splitlines(True),'outputs':[],'execution_count':None})
   if role in maps:s='\n\n'.join(defs[n] for n in maps[role])+'\n'
   if role=='automatic_download':s="download_packages=prepare_e62_deliverables(result_zip)\ndownload_e62_deliverables(download_packages)\n"
   if role=='prepare':
    s=s.replace("'refit_scheduler_policy':'preserve maximum CV horizon',","'refit_scheduler_policy':'preserve maximum CV horizon',\n    'graph_width':64,'graph_heads':[4,1],'graph_targets':['organisasi','kebahasaan'],'graph_new_parameters':16768,")
    s=s.replace("'treatment':'refit scheduler horizon parity'","'treatment':'E61 + two-layer trait graph residual for Org/Lang'")
   if role=='data_definitions':s=s.replace('User explicitly authorized excluding ANSWERS with zero, not entire students.','E61 active-data protocol excludes zero records; this is not a status-based filter.')
   if role=='package_results':s=s.replace("print('ZIP terverifikasi:',result_zip)","print('Full ZIP lokal terverifikasi; laporan mandiri dibuat pada section berikut:',result_zip)")
   ast.parse(s);c['outputs']=[];c['execution_count']=None
  c['source']=s.rstrip().splitlines(True)
  if c['source']:c['source'][-1]=c['source'][-1].rstrip()+'\n'
  cells.append(c)
 fp=hashlib.sha256('\n'.join(''.join(c['source']) for c in cells if c['cell_type']=='code').encode()).hexdigest()
 for i,c in enumerate(cells):c['id']=f'e62-{i:03d}';c['source']=[v.replace(marker,fp) for v in c['source']]
 nb={'cells':cells,'nbformat':4,'nbformat_minor':5,'metadata':{'colab':{'name':NAME},'kernelspec':{'display_name':'Python3','language':'python','name':'python3'},'aes_standalone':{'experiment':'E62','code_sha256':fp,'recipes_count':1,'parent':'E61','device':'auto','treatment':'two-layer trait graph residual Org/Lang','new_trainable_parameters':16768,'paper_exact_replication':False,'upload_file_limit_bytes':30_000_000,'report_packaging':'independent ZIP with whole files','weights_packaging':'tensor shards in independent ZIPs; tensor-identical reconstruction'}}}
 blob=json.dumps(nb,ensure_ascii=False,indent=1)+'\n'
 for folder in ['notebooks/multitrait_reset','eksperimen/03_tiga_input_multi_trait/notebooks']:(ROOT/folder/NAME).write_text(blob)
 print(NAME,'cells',len(cells),'codeSHA',fp)
 return nb
if __name__=='__main__':build()
