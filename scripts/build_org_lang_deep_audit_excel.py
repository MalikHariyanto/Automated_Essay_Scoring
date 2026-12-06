"""Build the public aggregate-only deep AES audit workbook. No student text/IDs or model training."""
import hashlib,json,math,re,zipfile
from collections import defaultdict
from pathlib import Path
from statistics import mean,stdev
from openpyxl import Workbook,load_workbook
from openpyxl.chart import BarChart,LineChart,Reference
from openpyxl.styles import Alignment,Border,Font,PatternFill,Side
from openpyxl.utils import get_column_letter
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'docs/skripsi/bukti/audit_org_lang_deep'
OUTPUT=DATA/'Audit_Mendalam_Organisasi_Kebahasaan_2026-12-06.xlsx'
REPO='https://github.com/MalikHariyanto/Automated_Essay_Scoring'
BRANCH='codex/audit-org-lang-deep'
DARK='203F3B';GREEN='DCEBDD';BLUE='E8F0F7';AMBER='FFF2D6';RED='F9E6E3';GRAY='F1F3F2'
LABELS={'id':'ID','area':'Lini audit','status':'Status bukti','evidence':'Bukti yang tersedia','interpretation':'Makna untuk penelitian','not_proven':'Yang belum terbukti','recommended_action':'Tindakan berikutnya','source':'Rujukan bukti','priority':'Prioritas','title':'Judul','authors':'Penulis','year':'Tahun','venue':'Venue/penerbit','scope':'Lingkup','evidence_level':'Kedalaman akses/baca','index_status':'Status indeks / kuartil','year_filter':'Batas tahun','abstract_excerpt':'Cuplikan abstrak untuk screening','screening_note':'Batas screening','task_scope':'Tugas/dataset','mechanism':'Mekanisme','reported_result_and_source':'Hasil dan asal angka','reported_Org_QWK':'QWK Organisasi dilaporkan','reported_Lang_QWK':'QWK Language dilaporkan','reading_evidence':'Bukti yang dibaca','author_repository':'Repo penulis','source_commit':'Commit sumber','critical_source_files':'File kritis / bagian paper','local_experiment_relation':'Hubungan eksperimen lokal','decision':'Keputusan telaah','transfer_limit':'Batas transfer','paper_URL':'Link paper','code_URL':'Link kode','plan':'Rencana','change':'Perubahan yang diuji','not_changed':'Yang dipertahankan','hypothesis':'Hipotesis','success_criteria':'Ukuran hasil','falsification':'Kapan penjelasan ditolak','novelty':'Riwayat / kebaruan','stage':'Tahap','trait':'Trait','question':'No. soal','experiment':'Eksperimen','evidence':'Bukti','protocol_note':'Catatan protokol','correct':'Prediksi tepat','N':'Jumlah','n':'Jumlah','NRMSE_full':'NRMSE rubrik penuh','RMSE_raw':'RMSE raw','source_URL':'Link sumber','status_historical':'Status pada register lama','status_current_note':'Status / batas terkini','parent':'Fondasi','family':'Keluarga ide','metric_points':'Snapshot metrik historis','source_variants':'Jumlah varian source','phase':'Fase','epoch':'Epoch','score':'Skor guru','proportion':'Proporsi','entropy_bits':'Entropi (bit)','field':'Butir','value':'Isi','warning':'Batas interpretasi','url':'URL','error':'Hasil akses / error','collection':'Koleksi','sha256':'SHA256','bytes':'Ukuran byte','repo':'Repositori','path':'File sumber','file_count':'File yang diakses','query':'Kueri pencarian','total_count':'Hasil pencarian dilaporkan','items':'Kandidat hasil','action':'Tindak lanjut','CI_lower':'CI95% bawah','CI_upper':'CI95% atas','groups':'Connected groups','draws':'Resamples','undefined_draws':'Resamples undefined','defined_folds':'Fold terdefinisi','SD':'SD sampel','mean':'Mean antar-fold','metric':'Metrik','basis':'Basis hitung'}
def read(name):return json.loads((DATA/name).read_text())
def val(x):
 if isinstance(x,(dict,list,tuple)):x=json.dumps(x,ensure_ascii=False)
 if isinstance(x,float) and not math.isfinite(x):return None
 if isinstance(x,str) and len(x)>32767:raise ValueError('Excel cell would truncate; split the source field.')
 return x

def add_table(book,name,rows,columns=None,color='5E897C'):
 ws=book.create_sheet(name);ws.sheet_properties.tabColor=color
 if columns is None:columns=list(dict.fromkeys(k for r in rows for k in r))
 if not columns:columns=['field','value']
 ws.append([LABELS.get(k,k) for k in columns]);ws.row_dimensions[1].height=44
 widths={}
 for j,key in enumerate(columns,1):
  if key in ['id','year','priority','stage','trait','experiment','score','phase','epoch','N','n','correct','defined_folds']:width=16 if key!='year' else 9
  elif 'URL' in key or key in ['url','sha256','source_commit']:width=40
  elif key in ['title','evidence','interpretation','not_proven','recommended_action','mechanism','reported_result_and_source','transfer_limit','hypothesis','change','falsification','success_criteria','plan','decision','critical_source_files','protocol_note','status_current_note']:width=56
  elif key in ['authors','venue','scope','task_scope','reading_evidence','index_status','evidence_level','source','abstract_excerpt']:width=46
  else:width=24
  widths[key]=width;ws.column_dimensions[get_column_letter(j)].width=width
 for i,row in enumerate(rows,2):
  values=[val(row.get(k)) for k in columns];ws.append(values);height=32
  for j,(key,value) in enumerate(zip(columns,values),1):
   cell=ws.cell(i,j);cell.alignment=Alignment(wrap_text=True,vertical='top');cell.font=Font(name='Calibri',size=11,color='263B38')
   cell.fill=PatternFill('solid',fgColor='FFFFFF' if i%2==0 else 'F5F8F5')
   if isinstance(value,str):
    cell.data_type='s'
    # Hyperlinks only for full trusted source URLs, never formulas.
    if value.startswith(('https://github.com/','https://aclanthology.org/','https://doi.org/','https://raw.githubusercontent.com/','https://api.crossref.org/','https://www.scopus.com/')):
     cell.hyperlink=value;cell.font=Font(name='Calibri',size=11,color='276790',underline='single')
    lines=max(value.count('\n')+1,math.ceil(len(value)/max(12,widths[key]-3)))
    height=max(height,min(240,14*lines+12))
   if isinstance(value,(float,int)) and not isinstance(value,bool):
    if key in ['NRMSE_full','proportion','accuracy','minority_recall','minority_precision','score1_recall','score2_false_positive_rate','one_sentence_fraction','fraction_ge_1_9'] or (key in ['mean','SD'] and str(row.get('metric','')).startswith(('NRMSE','NMAE'))):cell.number_format='0.00%'
    elif isinstance(value,float):cell.number_format='0.0000'
   if key in ['status','evidence_level','reading_evidence'] and isinstance(value,str):
    shade=GREEN if value.startswith('TERVERIFIKASI') else RED if 'BELUM TERUKUR' in value or 'TIDAK TERSEDIA' in value else AMBER if 'Metadata' in value or 'abstract' in value.lower() else BLUE
    cell.fill=PatternFill('solid',fgColor=shade)
   if key=='priority' and value=='P0':cell.fill=PatternFill('solid',fgColor=RED);cell.font=Font(bold=True,color=DARK)
  ws.row_dimensions[i].height=height
 for cell in ws[1]:cell.fill=PatternFill('solid',fgColor=DARK);cell.font=Font(name='Calibri',bold=True,color='FFFFFF',size=11);cell.alignment=Alignment(wrap_text=True,vertical='center')
 ws.freeze_panes='C2' if len(columns)>4 else 'B2';ws.auto_filter.ref=ws.dimensions
 ws.sheet_view.zoomScale=80;ws.print_options.horizontalCentered=True;ws.sheet_properties.pageSetUpPr.fitToPage=True;ws.page_setup.orientation='landscape';ws.page_setup.paperSize=ws.PAPERSIZE_A3;ws.page_setup.fitToWidth=1;ws.page_setup.fitToHeight=0;ws.print_title_rows='1:1'
 return ws

def build():
 findings=read('findings.json');screen=read('literature_screening.json');reviews=read('deep_paper_reviews.json');data=read('data_audit_aggregates.json');conditional=read('conditional_audit.json');qa=read('code_qa.json');metrics=read('recent_experiment_metrics.json');inventory=read('author_source_inventory.json')
 book=Workbook();front=book.active;front.title='00_Mulai_di_Sini';front.sheet_properties.tabColor='214A40';front.sheet_view.zoomScale=90
 front.column_dimensions['A'].width=8;front.column_dimensions['B'].width=38;front.column_dimensions['C'].width=108;front.column_dimensions['D'].width=22
 front.merge_cells('B2:D2');front['B2']='AUDIT MENDALAM · ORGANISASI & KEBAHASAAN';front['B2'].font=Font(name='Calibri',size=20,bold=True,color=DARK);front.row_dimensions[2].height=38
 intro=[('Tanggal','6 Desember 2026 · Asia/Bangkok'),('Masalah penelitian','Penilaian esai manual berpotensi subjektif; penelitian menawarkan AES multi-trait. S1/S2/S3 adalah rancangan solusi/pembanding, bukan definisi masalah.'),('Pertanyaan audit','Mengapa skor Organisasi dan Kebahasaan sulit membaik, dan perubahan apa yang paling layak diuji berdasarkan bukti?'),('Kesimpulan utama','Belum ada penyebab tunggal yang terbukti. Bukti kuat: minoritas terkonsentrasi, error skor1, perubahan profil kasus rendah, dan perbedaan LR antara CV/refit. Aktivasi/gradien model terlatih masih belum tersedia.'),('Keputusan kode','E61 menguji pemulihan paritas horizon refit, satu S3 E48. Bukan metode baru: E17D pernah melakukannya. CV parity diuji bit-identik pada fixture.'),('Koordinasi lintas chat','Research B Schedule_Consistent_Refit sudah menguji perubahan horizon yang searah. Pilih satu implementasi; jangan jalankan keduanya sebagai hipotesis berbeda. E61 bukan metode baru.'),('Cakupan literatur',f'{len(screen)} judul/abstrak dari metadata resmi ACL; 57 koleksi dicoba, 50 dapat diakses. {len(reviews)} telaah terarah dengan kedalaman berbeda; 3 fullPDF pengguna. Bukan systematic review atau klaim seluruh literatur dunia telah habis.'),('Cakupan kode',f'15 repositori primer dicoba; {sum(bool(r.get("sha")) for r in inventory)} dapat diakses, {sum(len(r.get("source_files",[])) for r in inventory)} file source/README/config diambil. Akses tidak otomatis berarti seluruh file direproduksi; file kritis ditandai.'),('Indeks & rentang tahun','Inti2022–2026;2021 sebagai fondasi/batas rentang. Kuartil jurnal tidak ditempelkan ke konferensi/workshop. Status Scopus/SINTA/kuartil yang belum terverifikasi ditandai, tidak dikarang.'),('Cara membaca','Mulai dari 01_Temuan → 02_Rencana → 03_Paper_Telaah. Gunakan filter ID/prioritas. Tabel lengkap metadata ada di04_Paper_Screening; statistik/code checks di sheet berikutnya.'),('Batas penting','TEST lama eksploratif karena berulang diperiksa. OOF E48 post-HPO bukan nested estimate. CI bootstrap conditional pada prediksi tetap, bukan ketidakpastian training/seed.'),('Privasi','Hanya agregat publik: tanpa nama, email, ID siswa/jawaban, teks jawaban, prediksi individual, embedding atau bobot model.'),('Kode E61',REPO+'/blob/'+BRANCH+'/'+qa['E61_notebook']),('Fingerprint E61',qa['code_sha256']),('Status verifikasi',qa['test_status']+' · fixture sintetis; efektivitas penelitian belum diukur.')]
 for i,(label,text) in enumerate(intro,4):
  front.cell(i,2,label);front.cell(i,3,text);front.cell(i,2).font=Font(name='Calibri',bold=True,color=DARK,size=11);front.cell(i,3).font=Font(name='Calibri',size=11,color='263B38');front.cell(i,3).alignment=Alignment(wrap_text=True,vertical='top');front.row_dimensions[i].height=max(32,min(82,14*math.ceil(len(text)/96)+12))
  if text.startswith('https://'):front.cell(i,3).hyperlink=text;front.cell(i,3).font=Font(color='276790',underline='single')
 front.freeze_panes='C4'
 sheets=[]
 sheets.append(add_table(book,'01_Temuan',findings,['id','priority','area','status','evidence','interpretation','not_proven','recommended_action','source']))
 sheets.append(add_table(book,'02_Rencana',read('evidence_plan.json'),['priority','plan','hypothesis','evidence','change','not_changed','success_criteria','falsification','status','novelty']))
 sheets.append(add_table(book,'03_Paper_Telaah',reviews,['id','title','year','task_scope','mechanism','reported_result_and_source','reported_Org_QWK','reported_Lang_QWK','reading_evidence','local_experiment_relation','decision','transfer_limit','paper_URL','code_URL']))
 sheets.append(add_table(book,'04_Paper_Screening',screen,['id','title','authors','year','venue','scope','evidence_level','index_status','year_filter','DOI','URL','abstract_excerpt','screening_note']))
 files=[{'repo':r['repo'],'source_commit':r.get('sha'),'path':f['path'],'sha256':f.get('sha256'),'bytes':f.get('bytes'),'URL':'https://github.com/'+r['repo']+'/blob/'+r['sha']+'/'+f['path'],'status':'Diakses; kedalaman telaah kritis lihat03_Paper_Telaah'} for r in inventory if r.get('sha') for f in r['source_files']]
 files.extend({'repo':r['repo'],'status':'TIDAK TERSEDIA','error':r.get('error')} for r in inventory if not r.get('sha'))
 sheets.append(add_table(book,'05_Kode_Penulis',files,['repo','source_commit','path','bytes','sha256','URL','status','error']))
 sheets.append(add_table(book,'06_Metrik_Run',metrics,['experiment','stage','trait','QWK','RMSE_raw','NRMSE_full','correct','N','evidence','protocol_note']))
 sheets.append(add_table(book,'07_Distribusi_Skor',data['distribution']))
 sheets.append(add_table(book,'08_Support_Per_Soal',data['per_question_support']))
 sheets.append(add_table(book,'09_CI_Cluster',data['confidence_intervals']))
 sheets.append(add_table(book,'10_Shift_Panjang',conditional['length_shift']))
 sheets.append(add_table(book,'11_Error_Strata_Panjang',conditional['length_strata']))
 sheets.append(add_table(book,'12_Kelompok_Minoritas',conditional['minority_clusters']))
 sheets.append(add_table(book,'13_Margin_Prediksi',data['margins']))
 sheets.append(add_table(book,'14_LR_CV_Refit',data['lr_horizons']))
 sheets.append(add_table(book,'15_Registry_69',read('hypothesis_registry_summary.json'),['id','family','parent','change','status_historical','status_current_note','source_URL','source_commit','metric_points','source_variants']))
 sheets.append(add_table(book,'16_Log_Pencarian',read('search_log.json'),['query','total_count','items','error']))
 sheets.append(add_table(book,'17_Log_Akses',read('source_access.json')+read('direct_access_limits.json')))
 sheets.append(add_table(book,'18_QA_Kode',[{'field':k,'value':v} for k,v in qa.items()]))
 limits=[{'area':'Kelengkapan literatur','status':'Terbatas akses','evidence':'132 judul/abstrak, bukan132fullPDF. FullPDFutama3. Repossource14/15.','not_proven':'Tidak mengklaim semua paper di semua penerbit telah ditemukan atau studi tinjauan sistematis.'},{'area':'Model terlatih','status':'Tidak tersedia','evidence':'Bobot finalEMA E59 tidak diunggah; aktivasi/gradien tidak dapat direkonstruksi dari prediksi.','not_proven':'Concat/encoder/rubricattention bukan penyebab terverifikasi.'},{'area':'Kode kandidat','status':'Fixture teruji','evidence':'E61 CV parity, refitLR, cache, export, parts≤30MB, semua nativecells lulus.','not_proven':'Belum menjalankan pretrained/GPU di Cloud atau membuktikanQWK0,50.'},{'area':'Indeks','status':'Tidak semua terverifikasi','evidence':'Akses Scopus/Crossref/PDF langsung ditolak403; tidak dibypass. Metadata resmi/README/source danPDFunggahan dipakai.','not_proven':'Tidak menyebut konferensi sebagai jurnalQ1, atau statusindeks2026 yang tidak diobservasi.'},{'area':'Rater','status':'Tidak terukur','evidence':'Data double-rating/reliabilitas guru tidak tersedia.','not_proven':'Tidak dapat menentukan ceiling atau mengganti skor guru dengan AI.'},{'area':'CI dan post-selection','status':'Conditional','evidence':'Bootstrap connectedgroups fixedpredictions; OOFpostHPO danTESTeksploratif.','not_proven':'Tidak mencakup randomseed/retraining/HPO uncertainty; p-valueKSnaive hanya diagnostic.'}]
 sheets.append(add_table(book,'19_Batas_Audit',limits))
 definitions=[{'field':'Multi-trait vs holistik','value':'Ditentukan target penilaian: beberapa dimensi versus satu skor. Bukan ditentukan modern/tua modelnya. Penelitian ini tetap empat trait.'},{'field':'RMSE raw','value':'Akar rata-rata kuadrat selisih prediksi desimal dan skor guru dalam satuan skor trait.'},{'field':'NRMSE rubrik penuh','value':'RMSE/(maksimum−minimum)rubrikpenuh. Isi0–4→4; traitlain0–2→2. Kategoriaktifpositif tetap dicatat terpisah.'},{'field':'QWK','value':'Agreement kategori setelah pembulatan, dikoreksi peluang. Binarytrait quadraticweightedkappa setara unweightedCohen kappa; tidak dibagi rentang.'},{'field':'CV mean±SD','value':'Hitungmetrik tiapfold secaraindependen, rata-rataaritmetika + SDsampel. Bukan hitungQWKdarirata-rataprediksi atau correct/N.'},{'field':'Pooled OOF','value':'Hitungmetrik dari semua prediksi out-of-fold yang digabung. Nilainya dapat berbeda dari meanCV, terlebih sesudah pemilihan HPO.'},{'field':'Horizon vs durasi','value':'Durasi: epoch yang benar-benar dilatih. Horizon: jumlah steps yang digunakan rumusLR. Refit dapat berhenti4epoch denganhorizon25.'},{'field':'TRAIN online','value':'Prediksi sebelum tiapupdate saatmodelberubah; bukan evaluasi satu checkpoint akhir pada seluruhTRAIN.'},{'field':'Sumber angka paper','value':'Angka yang dikutip dari tabel pembanding paper lain diberi labelsekunder; tidak dinyatakan sebagai replikasi original.'},{'field':'Status kode','value':'Source dapat diakses tidak sama dengan fullreplication, fullPDFdibaca, atau hasilpenelitian meningkat.'}]
 sheets.append(add_table(book,'20_Definisi',definitions))
 sheets.append(add_table(book,'21_Profil_Data',[{'field':k,'value':v} for k,v in data['summary'].items()]))
 sheets.append(add_table(book,'22_Korelasi_Trait',conditional['label_correlation']))
 sheets.append(add_table(book,'23_Kasus_Discordant',conditional['cross_trait']))
 cv=[]
 for trait in ['isi','organisasi','kebahasaan','mekanik']:
  part=[r for r in data['fold_metrics'] if r['trait']==trait]
  for metric in ['QWK','RMSE_raw','NRMSE_full','accuracy','minority_recall','minority_precision','score1_AUROC','score1_AUPRC']:
   values=[r[metric] for r in part if r.get(metric) is not None]
   cv.append({'trait':trait,'metric':metric,'mean':mean(values) if values else None,'SD':stdev(values) if len(values)>1 else None,'defined_folds':len(values),'basis':'E48 original chosen OOF predictions; separately computed fold metrics; no new fit'})
 sheets.append(add_table(book,'24_CV_MeanSD_E48',cv))
 sheets.append(add_table(book,'29_Rubrik_dan_Task',read('benchmark_alignment.json')))
 sheets.append(add_table(book,'30_Support_Batch',read('batch_label_support.json')))
 sheets.append(add_table(book,'27_Kode_Followup',read('followup_source_checks.json')))
 sheets.append(add_table(book,'28_Provenance_PDF',read('full_pdf_provenance.json')))
 sheets.append(add_table(book,'25_Perubahan_Prediksi',read('prediction_drift.json')))
 chartrows=[]
 for exp in ['E48','E57','E58','E59']:
  d={r['trait']:r['QWK'] for r in metrics if r['experiment']==exp and r['stage']=='TEST'}
  chartrows.append({'experiment':exp,'Organisasi':d['organisasi'],'Kebahasaan':d['kebahasaan'],'Target':.5})
 chartws=add_table(book,'26_Data_Grafik',chartrows,['experiment','Organisasi','Kebahasaan','Target'])
 bar=BarChart();bar.title='TEST: dua trait sasaran';bar.y_axis.title='QWK';bar.x_axis.title='Eksperimen';bar.y_axis.scaling.min=0;bar.y_axis.scaling.max=.65;bar.width=25;bar.height=10;bar.add_data(Reference(chartws,min_col=2,max_col=3,min_row=1,max_row=5),titles_from_data=True);bar.set_categories(Reference(chartws,min_col=1,min_row=2,max_row=5))
 line=LineChart();line.add_data(Reference(chartws,min_col=4,min_row=1,max_row=5),titles_from_data=True);line.set_categories(Reference(chartws,min_col=1,min_row=2,max_row=5));line.series[0].graphicalProperties.line.solidFill='A54A3F';line.series[0].graphicalProperties.line.dashStyle='dash';bar+=line;front.add_chart(bar,'B21')
 # Navigation links below dashboard chart; filter names remain stable.
 front.cell(43,2,'Navigasi sheet').font=Font(bold=True,color=DARK,size=14)
 for i,ws in enumerate(sheets,45):front.cell(i,2,ws.title);front.cell(i,2).hyperlink="#'"+ws.title+"'!A1";front.cell(i,2).font=Font(color='276790',underline='single')
 book._sheets.sort(key=lambda ws:ws.title)
 book.properties.title='Audit Mendalam Organisasi dan Kebahasaan AES';book.properties.subject='Evidence-ranked audit; public aggregates only';book.properties.creator='AES research audit';book.properties.description=f'{len(screen)} metadata records, {len(reviews)} targeted reviews, {len(findings)} findings; no individual student data.'
 OUTPUT.parent.mkdir(parents=True,exist_ok=True);temp=OUTPUT.with_suffix('.pending.xlsx');book.save(temp);book.close();temp.replace(OUTPUT)
 with zipfile.ZipFile(OUTPUT) as archive:assert archive.testzip() is None
 checked=load_workbook(OUTPUT,read_only=True,data_only=True)
 assert checked['01_Temuan'].max_row==len(findings)+1 and checked['04_Paper_Screening'].max_row==133 and checked['03_Paper_Telaah'].max_row==len(reviews)+1
 assert checked['15_Registry_69'].max_row==70 and checked['24_CV_MeanSD_E48'].max_row==33
 counts={w.title:{'rows':w.max_row-1,'columns':w.max_column} for w in checked};checked.close()
 result={'file':OUTPUT.name,'sha256':hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),'bytes':OUTPUT.stat().st_size,'sheets':counts,'research_training_performed':False,'individual_student_data_included':False}
 (DATA/'workbook_manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({'file':str(OUTPUT),'bytes':result['bytes'],'sheets':len(counts),'sha256':result['sha256']},ensure_ascii=False))
 return OUTPUT
if __name__=='__main__':build()
