"""Build the public aggregate research-B workbook; no student rows or model weights."""
import json,math,hashlib
from pathlib import Path
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill,Alignment,Border,Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table,TableStyleInfo
from openpyxl.chart import LineChart,BarChart,Reference
HERE=Path(__file__).resolve().parent
NAME='Observasi_Mendalam_Org_Lang_Research_B_2026-12-06.xlsx'
INK='24443D';SAGE='E5EFE8';TEAL='52796F';BLUE='E7EEF6';CREAM='FAF8F2';GOLD='F7EBCB';RED='F7DDDB';WHITE='FFFFFF'

def main():
 d=json.loads((HERE/'evidence_review.json').read_text());w=Workbook();cover=w.active;cover.title='00_Peta_Baca';sheets=[]
 def table(title,rows,columns=None):
  ws=w.create_sheet(title);sheets.append(ws)
  if not rows:rows=[{'Status':'Tidak ada data yang diverifikasi.'}]
  columns=columns or list(dict.fromkeys(k for r in rows for k in r))
  ws.append(columns)
  for r in rows:
   values=[]
   for k in columns:
    v=r.get(k)
    if isinstance(v,(dict,list,tuple)):v=json.dumps(v,ensure_ascii=False,sort_keys=True)
    if isinstance(v,float) and not math.isfinite(v):v=None
    values.append(v)
   ws.append(values)
  ws.freeze_panes='B2';ws.auto_filter.ref=ws.dimensions;ws.sheet_view.showGridLines=False
  ws.sheet_properties.pageSetUpPr.fitToPage=True;ws.page_setup.orientation='landscape';ws.page_setup.paperSize=ws.PAPERSIZE_A3;ws.page_setup.fitToWidth=1;ws.page_setup.fitToHeight=0;ws.print_title_rows='1:1'
  for c in ws[1]:c.font=Font(name='Aptos',bold=True,color=WHITE,size=11);c.fill=PatternFill('solid',fgColor=TEAL);c.alignment=Alignment(wrap_text=True,vertical='center')
  ws.row_dimensions[1].height=38
  for row in ws.iter_rows(min_row=2):
   long=False
   for cell in row:
    cell.font=Font(name='Aptos',size=10,color=INK);cell.alignment=Alignment(vertical='top',wrap_text=True)
    if cell.row%2==0:cell.fill=PatternFill('solid',fgColor=CREAM)
    if isinstance(cell.value,float):cell.number_format='0.000000'
    if isinstance(cell.value,str):
     cell.data_type='s' # Never execute a source title/string as an Excel formula.
     long |= len(cell.value)>110
     if cell.value.startswith(('https://','http://')):
      cell.hyperlink=cell.value;cell.font=Font(name='Aptos',size=10,color='33699A',underline='single')
     if cell.value.startswith(('CONFIRMED','RECOMPUTED','PASS','SOURCE_CHECKED')):cell.fill=PatternFill('solid',fgColor=SAGE)
     if cell.value.startswith(('UNAVAILABLE','FAILED','EXCLUDED')):cell.fill=PatternFill('solid',fgColor=RED)
     if 'NOT_RESEARCH_RESULT' in cell.value or cell.value.startswith(('HYPOTHESIS','LIMITATION','ANALYTIC')):cell.fill=PatternFill('solid',fgColor=GOLD)
   ws.row_dimensions[row[0].row].height=112 if long else 58
  for i,key in enumerate(columns,1):
   vals=[str(ws.cell(r,i).value or '') for r in range(1,min(ws.max_row+1,80))];longest=max(map(len,vals))
   width=15 if longest<18 else (24 if longest<45 else (42 if longest<150 else 62))
   if any(x in key.lower() for x in ['url','source','sumber','commit','sha']):width=48
   if key in ['ID','Run','Tahun','Year','Status','Trait','trait','epoch','fold']:width=18
   ws.column_dimensions[get_column_letter(i)].width=width
  tab=Table(displayName=f'ReviewB{len(sheets):02d}',ref=ws.dimensions)
  tab.tableStyleInfo=TableStyleInfo(name='TableStyleMedium4',showRowStripes=True,showColumnStripes=False)
  ws.add_table(tab)
  return ws
 table('01_Diagnosis',d['diagnoses'])
 table('02_Paper_Didalami',d['papers'])
 table('03_Screening_Paper',d['screening'])
 table('04_Kode_Penulis',d['code_reviews'])
 stats=d['data_diagnostics']
 table('05_OOF_Diskriminasi',[r for r in stats if r['topic'] in ('OOF summary','OOF binary confidence')])
 table('06_Persoal_Persekolah',[r for r in stats if r['topic'] in ('OOF by prompt','OOF by school')])
 longrows=[]
 for r in stats:
  if r['topic'] in ('OOF summary','OOF binary confidence','OOF by prompt','OOF by school','Group bootstrap uncertainty'):continue
  context='; '.join(f'{k}={r[k]}' for k in ('trait','scope','trait_a','trait_b','label','minimum_sentences') if k in r)
  for key,value in r.items():
   if key in ('topic','trait','scope','trait_a','trait_b','label','minimum_sentences','limitation'):continue
   longrows.append({'Diagnosis':r['topic'],'Konteks':context,'Ukuran':key,'Nilai':value,'Batas':r.get('limitation','Development/OOF diagnosis; not new training or causal proof.')})
 table('07_Data_dan_Matematika',longrows)
 table('08_Interval_QWK',[r for r in stats if r['topic']=='Group bootstrap uncertainty'])
 table('09_LR_Analitis',d['schedule_math'])
 table('10_LR_Arsip',d['schedule_archived'])
 table('11_Riwayat_E1_E56',d['history'])
 table('12_Status_E48_E60',d['recent_results'])
 hyper=[]
 def hp(source,param,value,provenance,function,limit):hyper.append({'Sumber':source,'Parameter':param,'Nilai':value,'Provenance':provenance,'Fungsi':function,'Batas':limit})
 for key,val,meaning in [('layers',2,'Dua transformasi pesan graph'),('heads','4→1','Empat head pada lapis pertama, satu head pada lapis akhir'),('width',64,'Dimensi state trait E48 dipertahankan'),('graph_dropout',0,'Tanpa tambahan konsumsi RNG/dropout baru'),('graph_readout_init',0,'Prediksi awal sama E48'),('graph_new_parameters',16768,'Dua lapis + dua residual readout'),('graph_parameter_LR',.0001,'Ikut kelompok head E48')]:
  hp('Research_B_GAT',key,val,'Pilihan adaptasi lokal; bukan optimum paper',meaning,'Belum ada hasil pretrained; jangan menyamakan seluruh model dengan GAT-AES')
 for key,val,meaning in [('epochs',25,'Batas maksimum, bukan selalu dijalankan'),('patience',5,'Henti saat NRMSE5 tidak membaik'),('refit_epochs','ceil median best CV epochs','Dipilih sebelum TEST'),('effective_batch',8,'Jawaban per optimizer step'),('micro_batch',1,'Batas forward untuk memori'),('encoder_LR',.000005,'Fine-tuning RoBERTa'),('projection_head_LR',.0001,'Proyeksi dan head trainable'),('rubric_LR',.00003,'Query/key/residual rubrik'),('weight_decay',.01,'Regularisasi AdamW'),('warmup_ratio',.10,'Transisi LR awal'),('EMA_max_decay',.99,'Rata-rata bobot evaluasi'),('total_loss_weight',.50,'Supervisi subtotal tambahan'),('Org_class1_ratio',1.2,'Bobot kelas1 organisasi dari TRAIN'),('RoBERTa_max_length',512,'Panjang urutan token, bukan dimensi embedding'),('BGE_max_length',1024,'Panjang urutan token BGE'),('overlap',128,'Overlap token window'),('context_budget',192,'Anggaran soal+kunci'),('question_budget',64,'Bagian soal dalam konteks'),('ScalarMix_layers',4,'Campuran layer terlatih per trait'),('BGE_projection',256,'Dimensi fitur hasil proyeksi'),('seed',44,'Seed dasar E48; offset per fold tetap')]:
  hp('E48 / graph baseline unchanged',key,val,'Konfigurasi kontrol E48 terpin',meaning,'Satu treatment graph; jangan menumpuk perubahan lain')
 for key,val,origin in [('GNN_num_layers',2,'Default and README'),('GNN_num_heads',4,'argparse default'),('GNN_hidden_size',512,'README command override; default64'),('GNN_dropout',.1,'Default/README'),('batch_size',16,'README command'),('epochs',15,'README command'),('task_lr',.00003,'README command'),('seed',1337,'README command'),('threshold',.2,'README feature-selection threshold, NOT category rounding')]:
  hp('Author GAT-AES',key,val,origin,'Lihat source penulis terpin','Command/default values are not verified as complete paper optimum')
 for key,val in [('w_lr',.025),('gamma',.01),('max_norm',1.)]:hp('Author FAMO',key,val,'famo.py official defaults','Adaptive task weighting','Secondary option only; not used by delivered graph code')
 table('13_Hyperparameter',hyper)
 norms=[
 {'Komponen':'Loss target E48','Basis':'Isi1–4→span3; Org/Lang/Mek1–2→span1; subtotal4–10→span6','Status':'Tetap','Makna':'Pertahankan objective untuk eksperimen graph; rawrangeIsi tidak otomatis mendominasi'},
 {'Komponen':'NRMSE utama laporan','Basis':'Rubrik penuh0–4/0–2/0–2/0–2, span4/2/2/2','Status':'Tetap','Makna':'Perbandingan error lintas trait; bukan akurasi kategori'},
 {'Komponen':'NRMSE aktif','Basis':'3/1/1/1','Status':'Diagnostic terpisah','Makna':'Basis checkpointE48; jangan dicampur nilai fullrubrik'},
 {'Komponen':'RMSE/MAE raw','Basis':'Poin skor asli','Status':'Tetap tersedia','Makna':'Org0.247414raw→NRMSEfull0.123707, bukan model yang membaik'},
 {'Komponen':'QWK/Pearson/AC2','Basis':'Koefisien asli','Status':'Tidak dibagi rentang','Makna':'QWK−1..1;0.9tidak dijamin hanya karenaakurasimayoritas tinggi'},
 {'Komponen':'CV mean±SD','Basis':'Metrik per fold, mean tanpa bobot; sampleSDddof1','Status':'Terpisah dari pooledOOF','Makna':'NonlinearQWK tidak sama denganQWK pasanganOOFgabungan'},
 {'Komponen':'BGE L2','Basis':'Unit norm per vektor setelah meanwindowCLS','Status':'Existing; bukan normalisasi teacher','Makna':'Tidak fit statistik label seluruhdata'},
 {'Komponen':'LayerNorm','Basis':'Fitur tiap contoh pada RoBERTa/proyeksi','Status':'Existing','Makna':'Bukan scaler train+TESTglobal; bukan jaminan kualitas representasi'},
 {'Komponen':'ScalarMix','Basis':'Bobot campuran layer + gamma trainable','Status':'Existing','Makna':'Agregasi representasi; bukan optimizer'},
 {'Komponen':'Graph attention softmax','Basis':'Sumber pesan masuk tiap node/head','Status':'Tambahan graph','Makna':'Probabilitas aliran pesan, bukan confidence nilai atau penjelasan kausal'},
 {'Komponen':'Kategori pembulatan','Basis':'Nearest valid teacher category; tie policy inheritedE48','Status':'Tidak berubah','Makna':'Toleransi0.7ST2 tidak dibawa ke multi-trait ini'},
 {'Komponen':'Sumber index journal','Basis':'Year/category-specific SJR evidence, article-level scope separate','Status':'Inherited/not universally verified','Makna':'Konferensi ACL bukan otomatis Q1jurnal'}]
 table('14_Normalisasi',norms)
 plan=[
 {'Urutan':1,'Tahap':'Baca diagnosis dan batas','Aksi':'Pisahkan fakta yang terukur dari dugaan sebab. Tidak ada satu bug fatal encoder/concat yang terbukti.','Bukti':'Sheet01,05–10','Output':'Prioritas beralasan, bukan janji QWK'},
 {'Urutan':2,'Tahap':'Inventaris percobaan lama','Aksi':'Jangan mengulang CE/gate/MoE/LRO/SIL/fiturpermukaan/kalibrasi sebagai keluarga baru. E60 tetap jalan terpisah.','Bukti':'Sheet11–12 dan scan75source','Output':'Tidak bentrok dengan chat lain'},
 {'Urutan':3,'Tahap':'Pilot protokol terpisah','Aksi':'Prioritas bila menjalankan studi: notebook Schedule_Consistent_Refit. Hanya horizon scheduler refit disamakan dengan CV; arsitektur tidak berubah. Ini mekanisme E17D/E17E lama pada konteks E48 baru, bukan teknologi baru.','Bukti':'Source + ratesarsip + formulaHF; uji kode terpisah','Output':'Satu S3/5CV/refit/TEST; hasil belum ada. OOF seharusnya sama secara protokol, bukan sinyal improvement baru.'},
 {'Urutan':4,'Tahap':'Kandidat graph terpisah','Aksi':'Graph residual dua lapis untuk Org/Lang tersedia sebagai opsi selanjutnya, tanpa schedulefix/loss/LR/sampler baru. Jangan jalankan kedua notebook otomatis/maraton.','Bukti':'GAT-AES2025 metadata+source; perbedaanadaptasi eksplisit','Output':'Kode graph siap, tetapi bukan replikasi/hasil improvement atau paperkuartil terverifikasi'},
 {'Urutan':5,'Tahap':'Preflight asli','Aksi':'Input otomatisGitHub/SHA/split/rubrik; tokenizerJSON langsung; perangkat otomatis.','Bukti':'Uji teknis input nyata dan splitE48','Output':'2688jawaban; tidak ada upload/manualpath'},
 {'Urutan':6,'Tahap':'Training lima fold','Aksi':'SatuS3; maksimal25epoch/patience5; catat weightedMSE/NRMSE/OrgLangQWK/EMA/graphnorm/entropy.','Bukti':'Same E48 protocol, graph only','Output':'OOF tiap jawaban sekali + history; tanpaTEST selamafit'},
 {'Urutan':7,'Tahap':'Evaluasi development','Aksi':'Untuk graph, bandingkan OOF tiap trait pada fold/ID sama. Untuk schedule-only, CV tidak berubah: OOF untuk cek reproduksi, bukan mengharapkan gain. Nested development refit diperlukan jika ingin memilih beberapa jadwal tanpa TEST.','Bukti':'Bedakan efek representasi dan efek refit','Output':'Tidak memilih horizon/ambang dari TEST; horizon25 ditetapkan dari kontrak CV lama'},
 {'Urutan':8,'Tahap':'Kunci','Aksi':'Konfigurasi dan ceilmedianepoch dikunci sebelumTEST; tidak ada sweep otomatis.','Bukti':'Sealselection + SHAOOF','Output':'Traceable fixed recipe'},
 {'Urutan':9,'Tahap':'Refit dan satuTEST','Aksi':'Satu refit dan satu evaluasi holdout historis. Ini tetap eksploratif karenaTESTsudahseringdibaca.','Bukti':'Cached refit/TEST diverifikasi','Output':'Tidak memilihwinner/threshold dariTEST'},
 {'Urutan':10,'Tahap':'Audit manfaat','Aksi':'Lihat perubahan error kategori dan empatmetrik pertrait; residualaktif saja bukan keberhasilan.','Bukti':'QWK/NRMSE/CI dan false1/false2 diagnostics','Output':'Terima hanya dukungan empiris, atau laporkan negatif'},
 {'Urutan':11,'Tahap':'Simpan semua artefak','Aksi':'Unduh semuaZIPpart≤30MB; bobot/cacheBGE/OOF/split ikut outputprivat.','Bukti':'CRC/hash dan reconstructordicek','Output':'Audit representasi berikutnya tidak terhambat bobothilang'},
 {'Urutan':12,'Tahap':'Jika graph tidak membaik','Aksi':'Jangan menumpuk teknologi. Pilih audit gradient nyata atau GECIndonesia/GAPS setelah sumbermetode/indeks tersedia.','Bukti':'BatasNash/FAMO/GAPS','Output':'Next hypothesis berbasis bukti baru'}]
 table('15_Plan_Terpilih',plan)
 priorities=[
 {'Prioritas':'P0 protokol','Opsi':'CV-refit LR contract','Bukti':'Perbedaan source dan history terkonfirmasi; audit dan notebook Schedule-only siap','Kebaruan':'Sudah pernah E17D/E17E; bukan keluarga baru','Biaya':'Audit tanpa training; pilot lengkap tetap 5CV/refit/TEST karena OOFprivat tidak diGitHub','Keputusan':'Prioritas studi protokol. Tidak menjamin naikQWK; jangan campur graph atau pilih horizon dariTEST'},
 {'Prioritas':'P1 pilot teknis','Opsi':'Two-layer GAT residual Org/Lang','Bukti':'DirectAES2025 authorcode+technicalchecks','Kebaruan':'GraphConv tidak ditemukan dalam75source tersedia; relationattentionlama tetap diakui','Biaya':'16768parameter, noextraencoderforward','Keputusan':'Kode siap; QWKbelumada, indeks/fullPDFbelumverified'},
 {'Prioritas':'P2 bukti dulu','Opsi':'Task-gradient audit','Bukti':'Nashfullpaper+multitasksourcecoupling','Kebaruan':'Actualparameter-gradientinspection belum ditemukan','Biaya':'Memerlukan trainedweights danVJP; bisa mahal','Keputusan':'Jangan menyimpulkan konflik dari confusion saja'},
 {'Prioritas':'P2 literatur','Opsi':'GAPS original vs corrected view','Bukti':'DirectgrammarAES2025abstract','Kebaruan':'Berbeda E43surfacefeatures','Biaya':'GECIndonesia+duaview berpotensimahal','Keputusan':'Belum siap fullmethod/IndonesianGECverified'},
 {'Prioritas':'P2 literatur','Opsi':'AGRAA rubric subspaces','Bukti':'Directshortanswer/essayBEA2026abstract','Kebaruan':'Bukan E59levelpooling/E58genericorthogonality','Biaya':'Metode/ablation/implbelumtersedia','Keputusan':'Tidak membuat kode dari abstrak saja'},
 {'Prioritas':'P3 bersyarat','Opsi':'FAMO','Bukti':'Officialoptimizer source, not AES','Kebaruan':'Belum ditemukan keluarga dynamicgradientbalance','Biaya':'Postupdateloss+microbatchreplay','Keputusan':'Uji setelah bukti gradient/underoptimization; tidak dibundel'},
 {'Prioritas':'P3 bersyarat','Opsi':'COrE/CASE corruption','Bukti':'DirectOrgArabic/English dataabstract','Kebaruan':'Tidak identik sentenceBiGRU','Biaya':'Validasi labelkonstruksi danbahasa','Keputusan':'Jangan membuat score1sintetis tanpa dasar rubrik'},
 {'Prioritas':'Bukan opsi baru','Opsi':'CE/kelasweight/threshold/gate','Bukti':'E5–E59history','Kebaruan':'Sudah diuji','Biaya':'Berulang danberisikoTESToverfit','Keputusan':'Tidak disarankan sebagai hipotesis baru'},
 {'Prioritas':'Dihentikan user','Opsi':'TeacherLLM/GroupDRO/TF-IDF','Bukti':'Instruksi pengguna/serahterima','Kebaruan':'Tidak relevan dengan izin','Biaya':'Tidak dihitung','Keputusan':'Tidak digunakan dalam kode'}]
 table('16_Matriks_Prioritas',priorities)
 table('17_Indeks_dan_Batas',d['index_inherited'])
 table('18_Jejak_Akses',d['source_access'])
 table('19_Scan_Source_Lama',d['history_source_rescan'])
 tests=[
 ('Schema/fingerprint','PASS','72cell native; codeSHA tercatat; noDrive/upload/manualdevice'),
 ('Original E48 controls','PASS','Konfigurasi kontrol sama dengan JSONE48; input asliGitHub SHA dan split sama'),
 ('DenseGAT reference','PASS','Loop incomingtarget-source explicit matchesvectorizedequations; permutationequivariance'),
 ('Initial model parity','PASS','Every oldparameter/RNG/dropoutforward matchesE48bit-for-bit'),
 ('Optimizer routing','PASS','Oldgroups/LRunchanged;16768newparameters go toheadLR1e-4'),
 ('Learnability','PASS','Zero-readouts firstupdate; allnewparameters getnonzerogradients afterreadouts move'),
 ('Target scoping','PASS','Graphfinish directlychangesOrg/Langonly; sharedtrainingcanstillaffectothers'),
 ('Protocol pipeline','PASS','5CV+1refit+1TESTonrandomencoder70answerfixture'),
 ('Cache integrity','PASS','Completedfold/refit/TESTreusewithoutnewfit/test; mutatedOOFsealrejected'),
 ('Report normalization','PASS','Raw/NRMSEfull/activeindependent arithmetic; CVmeanSD32rows'),
 ('Workbook output','PASS','Readbackcounts/bolderrors/teachertextstyle; privateoutputnotpublished'),
 ('Output archive','PASS','ZIPCRC/hash includesEMAstate/BGEcache/OOF/split/seals'),
 ('Partition/reassemble','PASS','Smallerfixtureuploadcap exercised; reassembledmasterSHAidentical'),
 ('Native execution order','PASS','Allnativecells throughsimulatedColabdownload; fixtures replacemodels/data/epochsonly'),
 ('Live schedule audit','PASS','PinnedGitHubSHA+sourceAST+bestepochs7/8/4/3/4; no training'),
 ('Real pretrained GPU','NOT_RUN','HFnetworkblocked here; no claimed researchperformance or guaranteedruntime'),
 ('Actual feature ablation','NOT_RUN','E48trainedweights unavailable in checked refs'),
 ('Improvement claim','NOT_PROVEN','No researchBOrg/LangQWK exists yet; syntheticmetrics not in workbook as researchresults')]
 tests.append(('Schedule-only standalone','PASS','Arsitektur E48 asli, nol parameter baru; native5CV/refit/TEST/download. Fit satu epoch dengan horizon tiga epoch mempertahankan LRakhirnonzero; tidak ada graph. Hasil pretrained belum ada.'))
 table('20_Verifikasi_Kode',[{'Uji':a,'Status':b,'Cakupan_dan_batas':c} for a,b,c in tests])
 branch='codex/research-orglang-b-20261206';base='https://github.com/MalikHariyanto/Automated_Essay_Scoring/blob/'+branch+'/research/orglang_b_20261206/'
 files=['AES_Research_B_S3_E48_Schedule_Consistent_Refit.ipynb','AES_Research_B_S3_E48_Trait_GAT_Org_Lang.ipynb','build_protocol_notebook.py','check_protocol_candidate.py','graph_model.py','runtime_support.py','build_notebook.py','check_candidate.py','audit_schedule.py','upload_parts.py','evidence_review.json','build_review_workbook.py']
 table('21_Artefak',[{'File':f,'Fungsi':('Buka Colab / satuS3pilot' if f.endswith('.ipynb') else 'Source/reproducibility/verification'),'GitHub':base+f,'Status':'Public source only; no private student outputs'} for f in files])
 ws=w.create_sheet('22_Grafik');ws.sheet_view.showGridLines=False
 ws.append(['Epoch','CV horizon25','Refit horizon4','Refit horizon25 counterfactual'])
 for epoch in range(5):
  row=[epoch]
  for recipe in ['CV control','E48 refit','Fixed-horizon diagnostic']:row.append(next(r['encoder_LR'] for r in d['schedule_math'] if r['recipe']==recipe and r['epoch']==epoch))
  ws.append(row)
 chart=LineChart();chart.title='Kontrak learning rate: beda horizon, bukan hasil QWK';chart.y_axis.title='LR encoder';chart.x_axis.title='Epoch';chart.add_data(Reference(ws,min_col=2,max_col=4,min_row=1,max_row=6),titles_from_data=True);chart.set_categories(Reference(ws,min_col=1,min_row=2,max_row=6));chart.width=24;chart.height=11;ws.add_chart(chart,'F2')
 ws['A10']='Trait';ws['B10']='OOF QWK';ws['C10']='TEST QWK'
 for i,(name,oof,test) in enumerate([('Isi',.481300,.522346),('Organisasi',.486437,.309824),('Kebahasaan',.520858,.377567),('Mekanik',.598492,.528482)],11):ws.cell(i,1,name);ws.cell(i,2,oof);ws.cell(i,3,test)
 chart2=BarChart();chart2.title='E48: tiap trait, OOF dan TEST tetap terpisah';chart2.y_axis.title='QWK';chart2.add_data(Reference(ws,min_col=2,max_col=3,min_row=10,max_row=14),titles_from_data=True);chart2.set_categories(Reference(ws,min_col=1,min_row=11,max_row=14));chart2.width=24;chart2.height=11;ws.add_chart(chart2,'F24')
 ws['A17']='Counterfactual LR bukan training baru. QWK berasal arsip E48, bukan ResearchB.';ws.merge_cells('A17:D20');ws['A17'].alignment=Alignment(wrap_text=True,vertical='top')
 for col in ('A','B','C','D'):ws.column_dimensions[col].width=26
 fresh=[]
 for r in d['sjr_fresh']:
  row=dict(r)
  row['Source_URL']=d['sjr_snapshot']['url']
  row['Snapshot_SHA256']=d['sjr_snapshot']['sha256']
  row['Batas']='Mirror SJR venue/year/category, bukan verifikasi langsung artikel Scopus. PMLR bukan JMLR; LREC conference bukan jurnal Language Resources and Evaluation; kuartil2025 bukan otomatis2026.'
  fresh.append(row)
 for query in ('EMNLP exact family','Findings exact family'):
  fresh.append({'query':query,'title':'No exact match in queried2023–2025snapshot','Batas':'Tidak ditemukan pada query mirror ini tidak membuktikan venue/artikel tidak terindeks Scopus. GAT-AES tetap belum dinyatakan lolos standar kuartil.','Source_URL':d['sjr_snapshot']['url'],'Snapshot_SHA256':d['sjr_snapshot']['sha256']})
 table('23_Verifikasi_SJR_Baru',fresh)
 # Cover navigation and truthful completion summary.
 cover.sheet_view.showGridLines=False;cover.merge_cells('A1:F2');cover['A1']='OBSERVASI MENDALAM ORGANISASI & KEBAHASAAN · RESEARCH B';cover['A1'].font=Font(name='Aptos Display',size=21,bold=True,color=INK);cover['A1'].fill=PatternFill('solid',fgColor=SAGE);cover['A1'].alignment=Alignment(wrap_text=True,vertical='center');cover.row_dimensions[1].height=34;cover.row_dimensions[2].height=30
 summaries=[
 ('Tanggal','6 Desember 2026 · Asia/Bangkok'),('Scope','Review independenB; branch/folder terpisah. Bukan pencarian seluruh paper dunia atau klaim semua fullPDF terbaca.'),
 ('Cakupan',f"{d['counts']['publisher_essay_metadata_screened']}metadata/abstrak AES disaring; {d['counts']['deep_review_entries']}entry telaah berlapis; {d['counts']['code_review_files']}file kode dibahas;{d['counts']['historical_sources_read']}/75sourcehistoris berhasil di-scan ulang."),
 ('Temuan terkuat','Input tidak terpotong; exactduplicates OOF tidak menunjukkan kontradiksi. Ada confidentminorityerrors dan penyempitan skor; sebab encoder/fusion belum terbukti.'),
 ('Temuan protokol','CVscheduler25epoch vs refit4epoch; archivedLR padaepoch4≈4.67e-6 vs0. Perbedaan nyata, bukan bukti kausal. FixedhorizonpernahE17D/E17E.'),
 ('Kode siap','Dua opsi standalone terpisah:1)E48 Schedule-only, nolparameterbaru;2)E48+graphresidualOrg/Lang,16768parameter. Masing-masing satuS3/5CV/refit/TEST. Bukan satu notebook multiskenario atau otomatismaraton.'),
 ('Literatur','GAT-AESdirectAESsource dibaca; fullPDFACL/arXivblocked. NashMTLfullPDF resmi tersedia dan metode/hasil ditelaah. Scope setiap paper tercatat.'),
 ('Standar indeks','KandidatGAT belum dinyatakan lolos ScopusQ1–Q3/SINTA1–2. Conference bukan otomatiskuartil. Ini pilotteknis, bukan paperinti skripsi yang disahkan.'),
 ('SJR diperiksa ulang','Snapshot mirror49MB/768391baris, maksimumtahun2025. HPO2023/JMLR2022/ELLIPSE2023Q1terkonfirmasi pada venue; PMLR/ACL/COLINGproceedings berisi tanda-, bukan Q1jurnal. Sheet23 memuat bukti dan batas.'),
 ('Tidak dibundel','Tidak menambahkan CE/weightbaru/FAMO/schedulefix/LLM/E59/E60kegraphpilot. Dataset/rubrik/skor tetap.'),
 ('KodeSHA256 graph',d['candidate_code_sha256']),('KodeSHA256 protokol',d['protocol_code_sha256']),('Batas studi protokol',d['protocol_warning']),('Privasi','Workbook hanya agregat, bibliografi dan kode. Tidak memuat teks/ID/prediksi individual atau bobot siswa.'),
 ('Urutan baca','01Diagnosis →09/10LR →02Paper →16Prioritas →15Plan →20Uji →21Artefak. Screening/access bukan klaimfullpaperread.')]
 row=4
 for label,text in summaries:
  cover.cell(row,1,label);cover.merge_cells(start_row=row,start_column=2,end_row=row,end_column=6);c=cover.cell(row,2,text);c.alignment=Alignment(wrap_text=True,vertical='top');c.font=Font(name='Aptos',size=11,color=INK);cover.cell(row,1).font=Font(name='Aptos',bold=True,color=TEAL);cover.row_dimensions[row].height=48 if len(text)>160 else 34;row+=1
 row+=2;cover.cell(row,1,'NAVIGASI SHEET').font=Font(name='Aptos',bold=True,size=13,color=INK)
 for s in w.worksheets[1:]:
  row+=1;c=cover.cell(row,1,s.title);c.hyperlink=f"#'{s.title}'!A1";c.font=Font(name='Aptos',size=11,color='33699A',underline='single');cover.merge_cells(start_row=row,start_column=2,end_row=row,end_column=6);cover.cell(row,2,f'{s.max_row-1} baris data; baca kolom status/cakupan sebelum mengutip.');cover.row_dimensions[row].height=22
 cover.column_dimensions['A'].width=28
 for col in ['B','C','D','E','F']:cover.column_dimensions[col].width=22
 cover.freeze_panes='B4'
 w.properties.creator='AES Research B';w.properties.title='Deep evidence review Organization and Language';w.properties.description='Bounded literature/source review and aggregate diagnostics; no pretrained improvement claims.'
 path=HERE/NAME;w.save(path);w.close()
 # Read back, validate source counts and absence of formulas/private student fields.
 check=load_workbook(path,data_only=False,read_only=True)
 assert check['02_Paper_Didalami'].max_row-1==d['counts']['deep_review_entries']
 assert check['03_Screening_Paper'].max_row-1==d['counts']['publisher_essay_metadata_screened']
 for sheet in check:
  for cells in sheet:
   for cell in cells:
    assert cell.data_type!='f','Unexpected formula/source injection'
 check.close();print(path.name,len(w.sheetnames),'sheets',path.stat().st_size,'bytes',hashlib.sha256(path.read_bytes()).hexdigest())
if __name__=='__main__':main()
