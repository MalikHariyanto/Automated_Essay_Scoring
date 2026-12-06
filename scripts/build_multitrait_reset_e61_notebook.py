"""Native E61 protocol-parity notebook; no research training during build."""
import ast,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
NAME='AES_Reset_E61_S3_E48_Refit_Horizon_Parity.ipynb'
MARKER='__E61_NOTEBOOK_CODE_SHA256__'
INTRO='''# E61 · S3 E48 · Menjaga horizon scheduler saat refit

**Hipotesis protokol:** perbedaan lintasan learning rate antara CV dan refit dapat ikut menyebabkan skor TEST tertinggal dari OOF. E48 menjalankan CV dengan horizon maksimum 25 epoch, lalu menghitung ulang seluruh jadwal menjadi sekitar empat epoch saat refit. E61 tetap berhenti pada jumlah epoch refit dari median CV, tetapi menghitung learning rate dengan horizon 25 epoch yang sama.

**Bukti kode, bukan janji hasil:** dengan batch8, CV1718 jawaban pada akhir epoch4 masih mempunyai sekitar93,32% LR dasar. Refit2148 jawaban dengan horizon4 mencapai LR0 pada akhir epoch4. Horizon25 menghasilkan sekitar93,33% LR dasar pada titik yang sama. Ini membuktikan perbedaan jadwal, **belum membuktikan penyebab utama atau QWK akan meningkat**. Mengubah horizon saat refit bukan selalu bug; E61 menguji kesetaraan resep yang dipilih saat CV. E17D pernah menjaga horizon25 pada data lama: ini pemulihan protokol yang perlu diuji pada E48, bukan hipotesis/metode baru atau replikasi paper.

**Koordinasi lintas chat:** notebook Research B `Schedule_Consistent_Refit` yang sudah dipublikasikan menguji perubahan horizon yang searah. Pilih salah satu implementasi untuk menjalankan studi ini; jangan menjalankan keduanya sebagai hipotesis berbeda. E61 menyediakan pemeriksaan diferensial terhadap CV E48 dan progress manual yang menjaga urutan DataLoader.

**Satu perubahan, satu S3:** arsitektur E48_00_control, tiga input, empat trait + head subtotal, concat RoBERTa/BGE, ScalarMix, prompt/rubric attention, EMA, weighted MSE Organisasi1,2 dan subtotalλ0,50 tetap. Tidak menambahkan exemplar matching E60, SIL, LRO, CE atau bobot kelas baru. Tidak ada dua kontrol/sweep/multi-seed. Lima CV fold + satu refit + satu TEST. Pada CV, rumus scheduler sama seperti E48. Yang berubah hanya horizon pada refit; durasi refit tetap ceil(median best epoch CV).

**Landasan:** [implementasi scheduler Transformers4.48.3](https://github.com/huggingface/transformers/blob/v4.48.3/src/transformers/optimization.py) menjelaskan LR sebagai fungsi jumlah warmup dan total training steps. Angka25 berasal dari resep E48, bukan angka optimal dari paper. Audit literatur, data dan kode lengkap disediakan di workbook terpisah. Tidak mengklaim paper AES tertentu membuktikan perbaikan ini atau indeks/kuartil yang belum diverifikasi.

**Run all:** section berurutan, dataset/rubrik GitHub terpin dan SHA sama E48, perangkat otomatis tanpa cell/prompt pengaturan CPU/GPU. Model pretrained yang sama; BGE frozen dihitung sekali/cache. Tokenizer BGE membaca JSON langsung tanpa mengganti Protobuf/SentencePiece. Progress batch menampilkan loss/updates/AMP skips. TRAIN online, VALIDATION EMA, early stopping patience5, best epoch dan LR dicatat. Completed fold/refit/TEST dapat direuse jika kontrak/hash cocok; fit terputus diulang. Jangan menganggap CPU akan cepat untuk fine-tuning encoder besar.

**Evaluasi:** minimum pooled NRMSE5 aktif sebagai checkpoint tetap E48. RMSE/MAE raw dan NRMSE/NMAE rubrik penuh4/2/2/2 dilaporkan terpisah; subtotal10 dan Total100100. QWK/Pearson/AC2 tidak dibagi rentang. CV mean±SD dari metrik tiap fold, pooled OOF dan TEST terpisah. Benar berarti kategori pembulatan tepat sesuai guru, tanpa toleransi0,7. Dua jawaban nol pending tetap dipisahkan tanpa relabel. TEST lama telah berulang diperiksa sehingga hasilnya eksploratif, bukan konfirmasi independen baru. Sasaran QWK Organisasi/Kebahasaan0,50 belum dijamin.

**Hasil:** Excel04/05, prediksi per jawaban dan teks, benar/salah/persen dan empat trait tepat, confusion/recall, metrik per soal, CV mean±SD, history TRAIN online/VALIDATION EMA/refit/TEST, tabel horizon dan LR, grafik, konfigurasi/seal/hash, bobot EMA refit, split, frozenBGE dan OOF mentah. Prediksi salah dibold merah; teks jawaban terkait dibold. Semua hasil privat. Jika ZIPmaster>30.000.000byte, file dibagi hampir merata menjadi ZIP bernomor dengan setiap file≤30MB; semuanya memicu auto-download. **Unggah seluruh bagian bernomor.** Manifest dan script penggabung memverifikasi rekonstruksi identikSHA256. Cell unduh aman diulang tanpa training. Izinkan multiple downloads browser dan simpan semua bagian sebelum menutup runtime.
'''
TITLES=['Dependensi','Import dan identitas','Satu resep S3 E48','Input otomatis GitHub','Dataset dan rubrik existing','Split dan konfigurasi terkunci','Tiga input dan window mask','Encoder dan cache','BGE frozen tiga input','Embedding rubrik E48','ScalarMix per trait','Head dan fusion E48','Model S3 tanpa modul tambahan','Engine, EMA dan optimizer','Metrik dan normalisasi','Objective E48 tetap','Training dan horizon scheduler','Cache fit selesai','Lima fold CV satu S3','Kunci OOF dan durasi refit','Refit dengan horizon CV lalu satu TEST','Laporan dan perbandingan LR','Excel, grafik, bobot dan ZIP','Pembagian ≤30 MB dan auto-download']
NOTES=['Pertahankan Torch/numerik runtime; setup text-only.','Kode berjalan pada kernel notebook yang sama.','Tidak ada pencarian hyperparameter atau pengaturan perangkat manual.','Checksum dan commit sama dengan E48.','Skor guru tetap target; rubrik existing menentukan skala/deskriptor.','Kelompok siswa/duplikat tidak menyeberang split.','Pertanyaan, kunci jawaban dan jawaban siswa tetap dicakup.','Tokenizer BGE JSON langsung, tanpa converter.','Cache frozen BGE tidak membaca label.','Empat embedding rubrik gabungan E48 tetap.','Empat ScalarMix tetap.','Tidak menambah parameter atau jalur baru.','Model tetap FusionJoint E48.','EMA/optimizer/kelompok LR lama tetap.','Raw/full-rubric/active diagnostics dipisahkan.','Weighted MSE dan subtotalλ0,50 tetap.','Actual epoch budget berbeda dari horizon scheduler. CV tidak berubah; refit memakai horizon maksimum CV.','Kontrak code/data/config menjaga reuse.','Lima partisi CV bukan lima skenario.','Kunci sebelum membuka TEST; refit ceil(median best epoch).','Satu refit dengan durasi pendek dan horizon tetap, lalu satu TEST.','Tabel Scheduler Refit vs CV menampilkan LR aktual tiap kelompok.','Excel dibaca ulang dan checksum/CRC diperiksa.','Semua bagian bernomor dibutuhkan untuk merekonstruksi hasil besar.']

def build():
 parent=json.loads((ROOT/'notebooks/multitrait_reset/AES_Reset_E60_S3_E48_Learned_Exemplar_Matching_Org_Lang.ipynb').read_text())
 fp0=parent['metadata']['aes_standalone']['code_sha256']
 roles={c['metadata'].get('aes_multitrait_role'):''.join(c['source']).replace(fp0,MARKER).replace('e60','e61').replace('E60','E61') for c in parent['cells'] if c['cell_type']=='code'}
 s=(ROOT/'scripts/reset_e61_refit_horizon.py').read_text();defs={n.name:ast.get_source_segment(s,n) for n in ast.parse(s).body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
 cells=[]
 def md(x):cells.append({'cell_type':'markdown','metadata':{},'source':x.splitlines(True)})
 def code(role,x):
  x=x.rstrip()+'\n';ast.parse(x);cells.append({'cell_type':'code','metadata':{'aes_multitrait_role':role},'source':x.splitlines(True),'outputs':[],'execution_count':None})
 def section(i):md(f'<a id="proses-{i:02}"></a>\n## {i:02} · {TITLES[i-1]}\n\n{NOTES[i-1]}')
 def old(role):code(role,roles[role])
 def helpers(role,names):code(role,'\n\n'.join(defs[n] for n in names))
 md(INTRO);md('### Peta proses\n\n'+'\n'.join(f'- [{i:02} · {t}](#proses-{i:02})' for i,t in enumerate(TITLES,1)))
 section(1);old('dependency_setup');section(2);old('imports');section(3);code('base_settings',roles['base_settings'].replace('reset_e61_s3_level_contrast','reset_e61_s3_refit_horizon_parity'))
 code('e61_settings',"""ROOT_RUNS=Path('/content/AES/E61') if Path('/content').exists() else Path.cwd()/'AES_E61'
INPUT_DIR=ROOT_RUNS/'inputs';INPUT_DIR.mkdir(parents=True,exist_ok=True)
DATASET_PATH=''
RUBRIC_PATH=''
E61_CRITERION='minimum pooled NRMSE5 ACTIVE ranges; unchanged E48 checkpoint rule'
""");old('serialization')
 section(4);old('input_helper');old('download_inputs')
 section(5);old('data_definitions');old('rubric_definitions');code('read_inputs',roles['read_inputs'].split('bundle.summary.update')[0].rstrip())
 section(6);old('split_definitions')
 prepare=roles['prepare'].replace('E61_S3_Learned_Exemplar_Matching','E61_S3_E48_Refit_Horizon_Parity')
 a=prepare.index("    'exemplar_per_level'");b=prepare.index("    'runtime_versions'",a)
 prepare=prepare[:a]+"    'rubric_texts':rubric_texts,'refit_scheduler_policy':'preserve maximum CV horizon',\n    'selection_criterion':E61_CRITERION,\n"+prepare[b:]
 prepare=prepare.replace("'treatment':'learned TRAIN-exemplar matching'","'treatment':'refit scheduler horizon parity'")
 code('prepare',prepare)
 section(7);old('paired_tokenization');section(8);old('encoder_helpers')
 section(9);helpers('audit_bge_helper',['persist_bge_for_audit']);old('frozen_features')
 section(10);old('rubric_embedding_helper');old('rubric_features');section(11);old('scalar_mix')
 section(12)
 for role in ['trait_heads','base_model','fusion_e48']:old(role)
 section(13);helpers('joint_model',['make_joint_model'])
 section(14)
 for role in ['engine','ema_and_optimizer','e48_optimizer']:old(role)
 section(15);old('base_metrics');helpers('normalized_metrics',['report_metric','metric_table','e61_quality'])
 section(16);md('```text\nLoss = (weighted_trait_MSE + 0.50 × subtotal_MSE) / 1.50\n```\nTidak ada loss tambahan atau label baru.')
 section(17);helpers('training_batch',['e61_training_batch']);helpers('training_loop',['train_joint'])
 section(18);helpers('fit_cache',['fit_contract','cached_fit'])
 section(19);helpers('cv_function',['run_e61_cv']);old('run_cv')
 section(20);helpers('selection_lock_helpers',['lock_e61','verify_e61_seal']);old('lock_selection')
 section(21);helpers('final_test_helper',['final_e61_test']);old('final_refit_test')
 section(22);old('excel_helpers');old('prediction_helpers')
 helpers('evaluation_tables',['enriched_predictions','recall_confusion','cv_metric_summary_e61','scheduler_comparison_e61','e61_report']);old('build_reports')
 section(23);helpers('zip_helper',['style_e61_workbook','package_e61_results']);old('package_results')
 section(24);helpers('upload_parts_helper',['reassembly_script_e61','split_e61_upload','download_e61_result']);old('automatic_download')
 fp=hashlib.sha256('\n'.join(''.join(c['source']) for c in cells if c['cell_type']=='code').encode()).hexdigest()
 for i,c in enumerate(cells):c['id']=f'e61-{i:03d}';c['source']=[v.replace(MARKER,fp) for v in c['source']]
 nb={'cells':cells,'nbformat':4,'nbformat_minor':5,'metadata':{'colab':{'name':NAME},'kernelspec':{'display_name':'Python3','language':'python','name':'python3'},'aes_standalone':{'experiment':'E61','code_sha256':fp,'recipes_count':1,'device':'auto','treatment':'refit scheduler horizon parity','new_trainable_parameters':0,'paper_exact_replication':False,'upload_file_limit_bytes':30_000_000}}}
 blob=json.dumps(nb,ensure_ascii=False,indent=1)+'\n'
 for folder in ['notebooks/multitrait_reset','eksperimen/03_tiga_input_multi_trait/notebooks']:(ROOT/folder/NAME).write_text(blob)
 print(NAME,'cells',len(cells),'codeSHA',fp);return nb
if __name__=='__main__':build()
