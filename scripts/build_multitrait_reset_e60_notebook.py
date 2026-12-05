"""Build one native-cell E60 S3 notebook. No pretrained training during build."""
import ast, hashlib, json, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
NAME = 'AES_Reset_E60_S3_E48_Learned_Exemplar_Matching_Org_Lang.ipynb'
MARKER = '__E60_NOTEBOOK_CODE_SHA256__'
INTRO = '# E60 · E48 S3 + learned exemplar matching\n\n**Hipotesis:** contoh jawaban siswa yang sudah diberi skor guru membantu model membedakan Organisasi dan Kebahasaan skor 1 versus 2. Contoh dipilih terpisah per dimensi: jawaban dengan Organisasi 2 belum tentu memiliki Kebahasaan 2. Ini hipotesis yang diuji, bukan jaminan QWK mencapai 0,50.\n\n**Alur model:** tiga teks → RoBERTa dan BGE-M3 → concat E48 → head setiap trait. Khusus Organisasi/Kebahasaan, model juga membandingkan jawaban dengan maksimal tiga contoh TRAIN untuk skor 1 dan tiga contoh untuk skor 2. BGE frozen memilih contoh yang mirip, lalu modul yang dilatih mempelajari perbedaan kualitas. Contoh tetap tersedia saat inference; mekanisme ini berbeda dari tambahan ranking loss E58 atau kontras deskripsi rubrik E59.\n\n**Cara membandingkan:** fusion jawaban 1024→64 dan BGE contoh 1024→64. Pasangan [query, reference, |query−reference|, query×reference] berukuran 256 masuk Linear→GELU→64. Hasil dirata-ratakan dalam masing-masing level; [level 1, level 2, selisihnya] berukuran 192 diproyeksikan ke 64 dan ditambahkan sebelum GELU head target. Dua residual akhir dimulai dari nol sehingga prediksi dan RNG awal identik dengan E48. Ada **319.872 parameter tambahan**, mengikuti LR head E48 sebesar 1e-4. Tidak ada koefisien loss tambahan. BGE contoh memakai cache; encoder tidak dijalankan ulang untuk setiap contoh di setiap batch.\n\n**Pencegahan kebocoran:** referensi hanya dari TRAIN fold, soal harus sama, dan kelompok siswa/duplikat harus berbeda dari query. TRAIN juga mengecualikan dirinya sendiri dan seluruh connected group. Bank hanya membaca skor guru referensi TRAIN; skor guru query dipakai untuk loss/evaluasi, bukan input forward atau pemilih contoh. Tidak mengambil referensi dari validation/TEST atau soal lain. Jika satu level tidak tersedia, residual trait itu dinonaktifkan dan dicatat. Jumlah contoh per level yang seimbang tidak mengubah jumlah jawaban TRAIN atau bobot loss.\n\n**Bukti dan batas literatur:** probe eksploratif development-only pada fitur BGE E59 menghasilkan mean CV QWK kNN5 soal sama sebesar 0,2641 untuk Organisasi dan 0,2790 untuk Kebahasaan. Itu bukan hasil E60 atau pembanding S3 baru. Kemiripan biasa belum cukup; learned matching juga belum tentu berhasil. **Ini pilot adaptasi lokal, bukan replikasi paper tertentu. Dukungan full paper dan indeks untuk mekanisme persis ini belum terverifikasi.** Jangan mengutip TRATES, DPRE, atau SICTS sebagai bukti mereka telah menguji bank contoh ini.\n\n**Satu resep S3:** fondasi E48_00_control + satu modul ini; lima CV fold yang sama + satu refit + satu TEST. Tidak ada kontrol kedua, sweep, atau multi-seed. Data, rubrik, revision encoder, seed, LR parameter lama, ScalarMix, prompt/rubric attention, EMA, weighted MSE Organisasi 1,2 dan subtotal λ=0,50 dipertahankan. Checkpoint memakai minimum NRMSE5 pada rentang aktif E48 dan early stopping patience 5. Refit memakai ceil(median best epoch). Dua jawaban nol pending tetap dipisahkan tanpa relabel. TEST lama adalah holdout eksploratif yang sudah berulang diperiksa. Encoder bersama tetap dapat mengubah prediksi trait lain setelah training.\n\n**Run all dan status:** setiap section berjalan langsung pada kernel notebook. Dataset/rubrik diunduh otomatis dari GitHub dengan commit dan SHA terkunci. Perangkat otomatis, tanpa cell/prompt pengaturan CPU/GPU. Progress batch menampilkan loss, optimizer updates dan AMP skips. Log epoch membedakan TRAIN online dari VALIDATION EMA, best epoch dan early stopping. Encoding BGE hanya sekali dan memakai cache; proses dapat lama pada runtime CPU. Tokenizer BGE membaca JSON langsung tanpa mengganti Protobuf/SentencePiece. Completed fold/refit/TEST dapat dipakai kembali jika kontrak/hash cocok; fit terputus diulang. Reset runtime menghapus cache lokal.\n\n**Metrik yang setara:** RMSE/MAE raw dan NRMSE/NMAE dilaporkan terpisah. Normalisasi utama memakai rentang penuh rubrik 4/2/2/2, subtotal 10 dan Total100 100. Diagnostic rentang aktif 3/1/1/1/6/60 tetap terpisah. QWK/Pearson/AC2 tidak dibagi rentang. CV mean±SD dihitung dari metrik setiap fold; pooled OOF dan TEST terpisah. Prediksi benar berarti kategori pembulatan sesuai skor guru, bukan toleransi 0,7. Akurasi dan target yang belum tercapai tetap dilaporkan apa adanya.\n\n**Isi hasil:** Excel04/05; prediksi 2.688 jawaban OOF/TEST dengan label tahap; dua nol pending tanpa prediksi; jumlah benar/salah/persen dan empat trait tepat sekaligus; confusion/recall; CV mean±SD; history TRAIN online, VALIDATION EMA, refit dan TEST; grafik; diagnostik kontribusi dan audit referensi; konfigurasi/seal/hash; bobot EMA refit; frozen BGE; split dan OOF mentah. Kesalahan per trait dibold merah dan teks jawaban terkait dibold. Highlight mayoritas mengikuti hasil aktual.\n\n**Semua file dapat diunggah ke chat:** ZIP master tetap disimpan lokal. Jika ukurannya di atas **30.000.000 byte**, notebook membaginya menjadi ZIP bernomor dengan ukuran hampir sama, sekitar maksimal 27 MB payload ditambah metadata, dan setiap file wajib ≤30 MB. Semua bagian memicu auto-download. **Unggah SEMUA ZIP bernomor**, bukan hanya bagian pertama. Tiap bagian merupakan ZIP valid yang berisi fragmen byte, manifest dan script penggabung. Fragmen bukan file Torch mandiri. Script menggabungkan kembali ZIP asli dengan verifikasi SHA256, termasuk bobot model besar. Jika browser membatasi multiple downloads, izinkan atau klik tautan tiap bagian. Cell unduh aman diulang tanpa training. Simpan semua unduhan sebelum menutup runtime.\n'
TITLES = ['Dependensi','Import dan identitas','Satu resep E48 + exemplar matching','Input otomatis GitHub',
'Dataset dan rubrik existing','Split dan konfigurasi terkunci','Window tiga input dan mask','Encoder dan cache',
'BGE frozen tiga input','Embedding rubrik E48','ScalarMix E48','Head dan fusion E48',
'Bank TRAIN dan learned comparator','Engine, EMA dan optimizer','Metrik dan normalisasi',
'Objective E48 tetap','Training history dan early stopping','Cache fit selesai','Lima fold satu S3',
'Kunci OOF dan epoch refit','Satu refit dan TEST','Laporan dan audit referensi',
'Excel, grafik, bobot dan ZIP','Pecah merata ≤30 MB dan auto-download']
NOTES = ['Pertahankan Torch dan pustaka numerik runtime; setup hanya untuk teks.', 'Import berjalan pada kernel yang sama, tanpa remote worker.', 'Satu resep tetap: maksimal tiga contoh per level dan per trait. Tidak ada sweep.', 'Input GitHub otomatis memakai commit dan checksum yang sama dengan E48.', 'Skor guru query tetap target. Skor referensi TRAIN digunakan untuk membagi bank menurut level.', 'Siswa/duplikat tidak menyeberang split. Bank setiap fold hanya berisi TRAIN.', 'Pertanyaan, kunci jawaban, dan jawaban siswa tetap dicakup seperti E48.', 'Tokenizer BGE membaca JSON langsung tanpa converter SentencePiece.', 'Fitur frozen dihitung sekali; contoh tidak di-encode ulang pada setiap batch.', 'Empat embedding rubrik gabungan E48 tetap digunakan. Tidak menambahkan kontras level E59.', 'Empat ScalarMix per trait dipertahankan.', 'Fondasi dan nama parameter E48 dipertahankan.', 'Contoh berasal dari soal sama dan kelompok berbeda. Pair comparator mempelajari perbandingan; level kosong menonaktifkan residual.', 'Bank tetap aktif saat validation/TEST. EMA merata-ratakan bobot model, bukan isi bank.', 'Error raw dan normalisasi rubrik penuh dibedakan dari NRMSE5 aktif untuk pemilihan checkpoint.', 'Weighted trait MSE dan subtotal λ=0,50 tetap. Tidak menambahkan SIL, LRO, atau CE.', 'TRAIN online dan VALIDATION EMA ditampilkan terpisah, dengan progress batch, best epoch, patience dan LR.', 'Cache memiliki kontrak/hash. Bobot disimpan setelah refit selesai, bukan setiap epoch.', 'Lima partisi CV bukan lima skenario S3.', 'Konfigurasi, OOF dan epoch refit dikunci sebelum membuka TEST.', 'Refit memakai epoch tetap, lalu satu TEST. Hasil TEST tidak memilih model.', 'Mean±SD tiap fold, pooled OOF/TEST terpisah, prediksi per jawaban dan audit referensi TRAIN.', 'Excel dibaca ulang dan checksum/CRC diperiksa sebelum download. Hasil bersifat privat.', 'ZIP master besar dibagi merata. Unggah semua ZIP bernomor; manifest dan script penggabung ada di tiap bagian.']

def build():
    parent = json.loads((ROOT/'notebooks/multitrait_reset/AES_Reset_E59_S3_E48_Rubric_Level_Contrast_Org_Lang.ipynb').read_text())
    roles = {c['metadata'].get('aes_multitrait_role'):''.join(c['source']) for c in parent['cells'] if c['cell_type']=='code'}
    fp0 = parent['metadata']['aes_standalone']['code_sha256']
    roles = {k:v.replace(fp0,MARKER).replace('e59','e60').replace('E59','E60') for k,v in roles.items()}
    source = (ROOT/'scripts/reset_e60_exemplar.py').read_text()
    defs = {n.name:ast.get_source_segment(source,n) for n in ast.parse(source).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    cells=[]
    def md(s): cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(True)})
    def code(role,s):
        s=s.rstrip()+'\n';ast.parse(s)
        cells.append({'cell_type':'code','metadata':{'aes_multitrait_role':role},'source':s.splitlines(True),'outputs':[],'execution_count':None})
    def section(i):md(f'<a id="proses-{i:02}"></a>\n## {i:02} · {TITLES[i-1]}\n\n{NOTES[i-1]}')
    def old(role):code(role,roles[role])
    def helpers(role,names):code(role,'\n\n'.join(defs[n] for n in names))
    md(INTRO);md('### Peta proses\n\n'+'\n'.join(f'- [{i:02} · {t}](#proses-{i:02})' for i,t in enumerate(TITLES,1)))
    section(1);code('dependency_setup',roles['dependency_setup'].replace("'matplotlib>=3.7,<4'","'matplotlib>=3.7,<4', 'tqdm>=4.66,<5'"))
    section(2);code('imports',roles['imports']+'\nfrom tqdm.auto import tqdm\n')
    section(3);old('base_settings')
    code('e60_settings',"""ROOT_RUNS=Path('/content/AES/E60') if Path('/content').exists() else Path.cwd()/'AES_E60'
INPUT_DIR=ROOT_RUNS/'inputs';INPUT_DIR.mkdir(parents=True,exist_ok=True)
DATASET_PATH=''
RUBRIC_PATH=''
E60_CRITERION='minimum pooled NRMSE5 ACTIVE ranges; unchanged E48 checkpoint rule'
EXEMPLAR_PER_LEVEL=3  # Fixed local pilot choice; not an optimal value claimed from a paper.
""")
    old('serialization')
    section(4);old('input_helper');old('download_inputs')
    section(5);old('data_definitions');old('rubric_definitions')
    code('read_inputs',roles['read_inputs'].split('level_records,')[0].rstrip()+"\nbundle.summary.update(query_teacher_scores_are_not_model_inputs=True, TRAIN_reference_scores_partition_exemplar_bank=True)\n")
    section(6);old('split_definitions')
    prepare=roles['prepare'].replace("'E60_S3_Rubric_Level_Contrast'","'E60_S3_Learned_Exemplar_Matching'")
    a=prepare.index("    'level_descriptor_records'");b=prepare.index("    'runtime_versions'",a)
    prepare=prepare[:a]+"    'exemplar_per_level':EXEMPLAR_PER_LEVEL,'exemplar_policy':'same_question_different_group_train_only_v1',\n    'exemplar_targets':['organisasi','kebahasaan'],'rubric_texts':rubric_texts,'selection_criterion':E60_CRITERION,\n"+prepare[b:]
    prepare=prepare.replace("'treatment':'rubric level2-minus-level1'","'treatment':'learned TRAIN-exemplar matching'")
    code('prepare',prepare)
    section(7);old('paired_tokenization')
    section(8)
    enc=roles['encoder_helpers'].replace("for index, (text,context) in enumerate(zip(bundle.texts,contexts_from_bundle(bundle))):", "for index, (text,context) in enumerate(tqdm(zip(bundle.texts,contexts_from_bundle(bundle)),total=len(bundle.rows),desc='BGE frozen encoding')):")
    code('encoder_helpers',enc)
    section(9);helpers('audit_bge_helper',['persist_bge_for_audit'])
    code('frozen_features',roles['frozen_features']+"\nBASE_CFG['frozen_bge_sha256']=digest(output/'frozen_bge_for_audit.npz')\ndump(output/'configuration.json',BASE_CFG)\n")
    section(10);old('rubric_embedding_helper');code('rubric_features',roles['rubric_features'].split('level_vectors=')[0].rstrip())
    section(11);old('scalar_mix')
    section(12)
    for role in ['trait_heads','base_model','fusion_e48']:old(role)
    section(13);helpers('exemplar_bank',['ExemplarBank']);helpers('exemplar_matcher',['ExemplarMatcher'])
    helpers('exemplar_model',['ExemplarHeads','ExemplarFusionJoint','make_joint_model'])
    section(14);old('engine');helpers('exemplar_engine',['ExemplarEngine'])
    code('ema_and_optimizer',roles['ema_and_optimizer'].replace(",'head.level_residuals.'",'').replace(", 'head.level_residuals.'",''))
    old('e48_optimizer')
    section(15);old('base_metrics');helpers('normalized_metrics',['report_metric','metric_table','e60_quality'])
    section(16);md('```text\nLoss = (weighted_trait_MSE + 0.50 × subtotal_MSE) / 1.50\n```\nExemplar matching mengubah fitur head, bukan aturan skor/label/loss.')
    section(17);helpers('training_batch',['e60_training_batch']);helpers('training_loop',['train_joint'])
    section(18);helpers('fit_cache',['fit_contract','cached_fit'])
    section(19);helpers('cv_function',['run_e60_cv']);old('run_cv')
    section(20);helpers('selection_lock_helpers',['lock_e60','verify_e60_seal']);old('lock_selection')
    section(21);helpers('final_test_helper',['final_e60_test']);old('final_refit_test')
    section(22)
    for role in ['excel_helpers','prediction_helpers']:old(role)
    helpers('evaluation_tables',['enriched_predictions','recall_confusion','cv_metric_summary_e60','exemplar_audit_table','e60_report']);old('build_reports')
    section(23);helpers('zip_helper',['style_e60_workbook','package_e60_results']);old('package_results')
    section(24);helpers('upload_parts_helper',['reassembly_script_e60','split_e60_upload','download_e60_result'])
    code('automatic_download',"upload_paths=split_e60_upload(result_zip)\ndownload_e60_result(upload_paths)")
    fp=hashlib.sha256('\n'.join(''.join(c['source']) for c in cells if c['cell_type']=='code').encode()).hexdigest()
    for i,c in enumerate(cells):c['id']=f'e60-{i:03}';c['source']=[s.replace(MARKER,fp) for s in c['source']]
    nb={'cells':cells,'nbformat':4,'nbformat_minor':5,'metadata':{'colab':{'name':NAME},
      'kernelspec':{'display_name':'Python3','language':'python','name':'python3'},
      'aes_standalone':{'experiment':'E60','code_sha256':fp,'recipes_count':1,'device':'auto',
      'treatment':'learned TRAIN-exemplar matching Org/Lang','new_trainable_parameters':319872,
      'additional_loss_coefficient':None,'paper_exact_replication':False,'upload_file_limit_bytes':30_000_000}}}
    blob=json.dumps(nb,ensure_ascii=False,indent=1)+'\n'
    for folder in ['notebooks/multitrait_reset','eksperimen/03_tiga_input_multi_trait/notebooks']:(ROOT/folder/NAME).write_text(blob)
    print(NAME,'cells',len(cells),'codeSHA',fp)
    return nb
if __name__=='__main__':build()
