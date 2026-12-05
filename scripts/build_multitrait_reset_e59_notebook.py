"""E59 rubric-level contrast pilot: standalone E48-based single S3, no training on build."""
import ast,hashlib,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
NAME='AES_Reset_E59_S3_E48_Rubric_Level_Contrast_Org_Lang.ipynb'
MARKER='__E59_NOTEBOOK_CODE_SHA256__'
INTRO='''# E59 · E48 S3 + kontras rubrik level 1–2 · Organisasi/Kebahasaan

**Hipotesis lokal:** bukti jawaban yang diperoleh dari deskriptor skor 1 dan 2 secara terpisah, lalu dikontraskan, dapat membantu model membedakan kedua kategori Organisasi/Kebahasaan. Ini hipotesis yang diuji, bukan penyebab error yang sudah terbukti.

**Hasil audit:** dari kesalahan OOF guru1→prediksi2, sebanyak **57/95 Organisasi** dan **79/125 Kebahasaan** justru mendapat prediksi ≥1,9. E49 sudah menguji ambang: QWK Organisasi TEST0,310→0,255 dan Kebahasaan0,378→0,435. E59 tidak mengulang kalibrasi sebagai hipotesis baru.

**Perubahan dari E35–39/E48:** embedding gabungan seluruh level rubrik per trait tetap dipakai. E59 menambah empat embedding dari deskriptor existing: Organisasi1/2 dan Kebahasaan1/2. Dua query membaca token jawaban melalui Q/K rubrik E48 yang sama. Konteks(level2)−konteks(level1) → Linear768→64 → ditambahkan sebelum GELU/dropout head target. Dua residual dimulai dari nol, total **98.304 parameter baru**, dengan LR mengikuti kelompok rubrik E48. Tidak ada koefisien loss tambahan, aturan skor baru, teacher LLM, atau skor gold siswa sebagai input.

**Fondasi tetap E48_00_control:** concat RoBERTa+BGE, ScalarMix per trait, prompt/rubric attention, EMA, weighted MSE Organisasi1,2 dan subtotal λ0,50. Data, split, rentang aktif, LR, dropout, seed, checkpoint dan refit dipertahankan. **Satu resep S3: 5CV + satu refit + satu TEST**, tanpa kontrol kedua/sweep/multi-seed. Prediksi dan RNG awal identik E48 karena residual baru nol dan inisialisasi menjaga RNG. Setelah training, encoder bersama tetap dapat mengubah prediksi trait lain.

**Landasan dan batas literatur:** TRATES (Eltanbouly, Albatarni & Elsayed, Findings ACL2025) memakai rubrik untuk membentuk fitur spesifik trait. [Paper](https://aclanthology.org/2025.findings-acl.1054/) · [repo resmi](https://github.com/Sohaila-se/TRATES). Yang diverifikasi di sini adalah README repo; full PDF dan indeks/kuartil belum diverifikasi. TRATES menggunakan LLM; **paper itu tidak diklaim telah menguji kontras level encoder ini**. E59 merupakan adaptasi/hipotesis proyek baru dengan dukungan umum rubric-assisted AES, bukan reproduksi atau treatment yang manfaatnya telah terbukti. Tidak mengaktifkan LLM yang sebelumnya dihentikan.

**Run all:** dataset/rubrik otomatis dari GitHub terpin, model/tokenizer HF revisi asli; perangkat otomatis tanpa cell/prompt inisiasi CPU/GPU. BGE fast tokenizer membaca JSON langsung tanpa converter Protobuf/SentencePiece. Deskriptor0 tetap ada pada rubrik gabungan; output aktif tetap1–4/1–2 seperti E48 karena dua respons nol pending masih dipisahkan. Tidak relabel.

**Metrik setara:** NRMSE/NMAE utama memakai rentang rubrik penuh **4/2/2/2**, subtotal10 dan Total100100. Raw dan diagnostic rentang aktif3/1/1/1/6/60 disimpan terpisah. QWK/Pearson/AC2 tidak dibagi rentang; kategori agreement tetap aktif E48 agar sepadan. Checkpoint tetap minimum NRMSE5 **aktif** seperti E48; jangan mengganti selection setelah melihat TEST. CV mean±SD dihitung dari metrik masing-masing fold; pooled OOF dan TEST terpisah. QWK Organisasi/Kebahasaan≥0,50 dan macro4≥0,60 adalah sasaran, bukan jaminan. Toleransi0,7 tidak dipakai sebagai kebenaran.

**Output satu ZIP privat:** Excel04/05 dengan history TRAIN online/VALIDATION EMA/refit/TEST, metrik dan prediksi per jawaban/trait, benar/salah/persen dan empat trait tepat sekaligus, confusion, diagnostik kontras, CV mean±SD, grafik, konfigurasi/seal/hash, serta **bobot EMA refit, fitur BGE yang dipakai, OOF mentah dan split** untuk audit lanjutan. Kesalahan prediksi dibold merah; highlight mayoritas mengikuti hasil. Bobot membuat ZIP berukuran ratusan MB. Cell unduh dapat diulang tanpa training. Completed fold/refit/TEST direuse dengan pemeriksaan hash; fit yang terputus diulang. Reset Colab menghapus cache lokal. Simpan ZIP sebelum menutup sesi.
'''

TITLES=['Dependensi','Import dan identitas','Satu resep E48 + kontras level','Input otomatis GitHub',
'Dataset dan deskriptor existing','Split dan konfigurasi terkunci','Window/mask tiga teks',
'Encoder dan cache','BGE frozen tiga input','Embedding gabungan dan level1–2',
'ScalarMix E48','Head dan fusion E48','Dua konteks rubrik yang dikontraskan',
'Engine, EMA dan optimizer','Metrik utama dan basis normalisasi','Objective E48 tetap',
'Training dan CV history','Cache fit selesai','Lima fold satu S3','Kunci epoch refit',
'Satu refit dan TEST','Laporan dan CV mean SD','Excel, grafik, bobot dan ZIP','Auto-download']
NOTES=[
'Pertahankan Torch/CUDA/numerik runtime; setup text-only. Tidak memasang Optuna atau paketProtobuf/SentencePiece.',
'Kode native berjalan pada kernel notebook yang sama. Tidak menjalankan worker remote.',
'Hanya satuS3 E59. Tidak ada koefisien regularisasi baru atau pemilihan perangkat manual.',
'Commit dan SHA256 dataset/rubrik samaE48. File rusak tidak direuse.',
'Skor guru hanya target. Rubrik yang sama dibaca, bukan ditulis ulang. Dua nol pending tetap dipisahkan.',
'Kelompok siswa/duplikat tidak menyeberang. Fold/TEST harus samaE48.',
'Pertanyaan+kunci+jawaban sepertiE48; hanya tokenjawaban masuk contrastattention.',
'RoBERTa fine-tuned danBGEfrozen. TokenizerBGEJSONmenghindari converterSentencePiece.',
'Satu cache BGE tiga teks dipakai seluruh fold, tidak membaca label.',
'Gabunganempatembeddings E48 tetap; tambahan empatembeddings dari deskriptorOrg/Lang1/2 existing. Tidak memotong teks diam-diam.',
'Empat ScalarMix pertrait tetap. Tidak menambah encoder/view baru.',
'Parameter/init/forward lama menjadi fondasi. Nama parameter lama dan kelompokLR dipertahankan.',
'GunakanQ/Krubrik yang sama untuk level1dan2, kontras dua weightedpooling, residualbaru0→belajar. Bukanmengubah ambang atau gold.',
'Perangkat otomatis, EMA dan optimizerE48. Parameter residualbaru masukLRrubrik, parameter lama tetap kelompok asal.',
'Errorraw, normalisasi rubrikpenuh dan skalaaktif dibedakan. QWK/Pearson/AC2 tidakdibagirentang.',
'WeightedMSEdanauxsubtotalE48 tetap persis. Tidak adaCE/LRO/SIL baru.',
'TRAINmetrics online sebelum update, bukan evaluasi satu checkpoint pada seluruhTRAIN. Early stopping minimumNRMSE5aktif tetap.',
'Simpan fit yang selesai; jangan menulismodel tiapepoch. Hash/kontrakberubahditolak.',
'SatuCVloop lima partisi. ValidationpredictionsOOF dikumpulkan setiapjawaban tepatsekali.',
'Kunci OOF/config dan ceilmedianbestepoch sebelum membukaTEST.',
'Refit fixedepoch, kemudian satuTEST. Jalur kontras yang dipelajari tetap aktif saat inferensi.',
'Empatmetrikutama pertrait, CVmeanSD, pooledOOF/TESTterpisah, hitunganbenarsalah, deskriptor dan normkontras.',
'Readback Excel/hash/CRC wajib lulus; bobotEMArefit/split ikutZIP agar dapatdiaudit kemudian.',
'Cellunduh dapatdiulang tanpa CV/refit/TESTulang jika browser menahan download.'
]

def build():
    parent=json.loads((ROOT/'notebooks/multitrait_reset/AES_Reset_E58_S3_E48_Anchored_LRO_Org_Lang.ipynb').read_text())
    roles={c['metadata'].get('aes_multitrait_role'):''.join(c['source']) for c in parent['cells'] if c['cell_type']=='code'}
    source=(ROOT/'scripts/reset_e59_level_contrast.py').read_text()
    defs={n.name:ast.get_source_segment(source,n) for n in ast.parse(source).body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
    orig=json.loads((ROOT/'notebooks/multitrait_reset/AES_Reset_E48_S3_Bayesian_MultiTrait_Total_GPU.ipynb').read_text())
    origsource='\n'.join(''.join(c['source']) for c in orig['cells'] if c['cell_type']=='code')
    origdefs={n.name:ast.get_source_segment(origsource,n) for n in ast.parse(origsource).body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
    cells=[]
    def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(True)})
    def code(role,s):
        s=s.rstrip()+'\n';ast.parse(s)
        cells.append({'cell_type':'code','metadata':{'aes_multitrait_role':role},'source':s.splitlines(True),'outputs':[],'execution_count':None})
    def section(i):md(f'<a id="proses-{i:02d}"></a>\n## {i:02d} · {TITLES[i-1]}\n\n{NOTES[i-1]}')
    def helpers(role,names):code(role,'\n\n'.join(defs[n] for n in names))
    md(INTRO);md('### Peta proses\n\n'+'\n'.join(f'- [{i:02} · {t}](#proses-{i:02})' for i,t in enumerate(TITLES,1)))
    section(1);code('dependency_setup',roles['dependency_setup'].replace('aes58_native','aes59_native'))
    section(2);imports=roles['imports'].replace(parent['metadata']['aes_standalone']['code_sha256'],MARKER)
    code('imports',imports+'\nfrom huggingface_hub import hf_hub_download\n')
    section(3)
    settings=roles['base_settings'].replace('reset_e58_s3_lro_org_lang','reset_e59_s3_level_contrast')
    settings=re.sub(r'^DEVICE\s*=.*\n','',settings,flags=re.M).replace("'device': DEVICE","'device': 'auto'")
    code('base_settings',settings)
    code('e59_settings',"""ROOT_RUNS=Path('/content/AES/E59') if Path('/content').exists() else Path.cwd()/'AES_E59'
INPUT_DIR=ROOT_RUNS/'inputs';INPUT_DIR.mkdir(parents=True,exist_ok=True)
DATASET_PATH=''
RUBRIC_PATH=''
E59_CRITERION='minimum pooled NRMSE5 ACTIVE ranges; unchanged E48 checkpoint rule'
""")
    code('serialization',roles['serialization'])
    section(4)
    for role in ['input_helper','download_inputs']:code(role,roles[role].replace('e58_public_input','e59_public_input'))
    section(5)
    for role in ['data_definitions','rubric_definitions']:code(role,roles[role])
    helpers('level_descriptor_reader',['read_level_descriptors'])
    code('read_inputs',roles['read_inputs']+"\nlevel_records,level_hash=read_level_descriptors(rubric_path)\ndisplay(pd.DataFrame(level_records))\n")
    section(6);code('split_definitions',roles['split_definitions'])
    prepare=roles['prepare']
    start=prepare.index("    'lro_weight':");end=prepare.index("    'runtime_versions':",start)
    prepare=prepare[:start]+"    'level_descriptor_records':level_records,'level_descriptor_sha256':level_hash,\n    'level_contrast_targets':['organisasi','kebahasaan'],'selection_criterion':E59_CRITERION,\n"+prepare[end:]
    prepare=prepare.replace('E58_S3_Anchored_LRO_Org_Lang','E59_S3_Rubric_Level_Contrast')
    start=prepare.index("if (BASE_CFG['micro_batch']");end=prepare.index('split =',start)
    prepare=prepare[:start]+prepare[end:]
    prepare=prepare.replace("'LRO':LRO_WEIGHT,","'treatment':'rubric level2-minus-level1',")
    code('prepare',prepare)
    section(7);code('paired_tokenization',roles['paired_tokenization'])
    section(8)
    enc=roles['encoder_helpers'];tree=ast.parse(enc);parts=[]
    for node in tree.body:
        text=ast.get_source_segment(enc,node)
        if getattr(node,'name','')=='tokenizer':
            text="""def tokenizer(cfg,role,fast=False):
    spec=cfg[role]
    if role=='bge':
        path=hf_hub_download(spec['checkpoint'],'tokenizer.json',revision=spec['revision'])
        return AutoTokenizer.from_pretrained(spec['checkpoint'],revision=spec['revision'],use_fast=True,tokenizer_file=path,from_slow=False)
    return AutoTokenizer.from_pretrained(spec['checkpoint'],revision=spec['revision'],use_fast=fast)
"""
        parts.append(text)
    code('encoder_helpers','\n\n'.join(parts))
    section(9);helpers('audit_bge_helper',['persist_bge_for_audit']);code('frozen_features',roles['frozen_features']+"\npersist_bge_for_audit(bge,bundle,output)\n")
    section(10);code('rubric_embedding_helper',roles['rubric_embedding_helper'])
    helpers('level_embedding_helper',['level_bge_features'])
    code('rubric_features',roles['rubric_features']+"\nlevel_vectors=level_bge_features(level_records,BASE_CFG,output)\nrubric_vectors={'combined':rubric_vectors,'levels':level_vectors}\nprint('Rubric combined4×1024 + contrast2×2×1024 frozen ready.')\n")
    section(11);code('scalar_mix',roles['scalar_mix'])
    section(12)
    for role in ['trait_heads','base_model','fusion_e48']:code(role,roles[role])
    section(13);helpers('level_model',['LevelContrastHeads','LevelContrastFusionJoint','make_joint_model'])
    section(14);code('engine',origdefs['JointEngine']);code('ema_and_optimizer',roles['ema_and_optimizer'].replace("'head.rubric_residuals.'","'head.rubric_residuals.', 'head.level_residuals.'"))
    code('e48_optimizer',roles['e48_optimizer'])
    section(15);code('base_metrics',roles['base_metrics']);helpers('normalized_metrics',['report_metric','metric_table','e59_quality'])
    section(16);md('```text\nLoss = (weighted_trait_MSE + 0.50 × subtotal_MSE) / 1.50\n```\nBobotTRAINOrganisasi tetapE48; kontrasrubrik masuk fitur, bukan lossbaru.')
    section(17);helpers('training_batch',['e59_training_batch']);helpers('training_loop',['train_joint'])
    section(18);helpers('fit_cache',['fit_contract','cached_fit'])
    section(19);helpers('cv_function',['run_e59_cv']);code('run_cv',roles['run_cv'].replace('e58','e59'))
    section(20);helpers('selection_lock_helpers',['lock_e59','verify_e59_seal']);code('lock_selection',roles['lock_selection'].replace('e58','e59'))
    section(21);helpers('final_test_helper',['final_e59_test']);code('final_refit_test',roles['final_refit_test'].replace('e58','e59'))
    section(22)
    for role in ['excel_helpers','prediction_helpers']:code(role,roles[role])
    helpers('evaluation_tables',['enriched_predictions','recall_confusion','cv_metric_summary_e59','e59_report'])
    code('build_reports',roles['build_reports'].replace('e58','e59')+"\ndisplay(tables05['CV Mean SD'])\n")
    section(23);helpers('zip_helper',['style_e59_workbook','package_e59_results']);code('package_results',roles['package_results'].replace('e58','e59'))
    section(24);helpers('download_helper',['download_e59_result']);code('automatic_download',roles['automatic_download'].replace('e58','e59'))
    fp=hashlib.sha256('\n'.join(''.join(c['source']) for c in cells if c['cell_type']=='code').encode()).hexdigest()
    for i,c in enumerate(cells):
        c['id']=f'e59-{i:03d}';c['source']=[s.replace(MARKER,fp) for s in c['source']]
    nb={'cells':cells,'nbformat':4,'nbformat_minor':5,'metadata':{'colab':{'name':NAME},
        'kernelspec':{'display_name':'Python3','language':'python','name':'python3'},
        'aes_standalone':{'experiment':'E59','code_sha256':fp,'recipes_count':1,'device':'auto',
            'treatment':'rubric level1/2 contrast Org/Lang','new_trainable_parameters':98304,
            'additional_loss_coefficient':None,'paper_exact_replication':False}}}
    blob=json.dumps(nb,ensure_ascii=False,indent=1)+'\n'
    for folder in ['notebooks/multitrait_reset','eksperimen/03_tiga_input_multi_trait/notebooks']:
        (ROOT/folder/NAME).write_text(blob)
    print(NAME,'cells',len(cells),'codeSHA',fp)
    return nb
if __name__=='__main__':build()
