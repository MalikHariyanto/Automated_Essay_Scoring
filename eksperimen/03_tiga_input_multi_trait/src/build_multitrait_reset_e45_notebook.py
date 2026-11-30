"""E45: E41 student + local rubric pair teacher. Adapter, not exact CAnUSe replication."""
import hashlib,json
from copy import deepcopy
from pathlib import Path
from build_multitrait_reset_e41_notebook import ROOT,GROUP,BASE,NAME as SOURCE_NAME
from build_multitrait_reset_e29_notebook import snapshot,replace
NAME='AES_Reset_E45_S3_LLM_Pairwise_Lokal_GPU.ipynb'
MARKER='__RESET_E45_CODE_SHA256__'
INTRO='''# E45 · S3 E41 + bantuan LLM pairwise lokal

Struktur/model/resep utama E41 dipertahankan: RoBERTa+BGE,ScalarMix,rubrik,
head distribusi,MSE,EMA,LRencoder5e-6/modullama1e-4/rubrik3e-5,25epoch/patience5,
splitseed2026,seed dasar44(fold45–49),checkpoint A/B mentah tetap. Tanpa cosine.

Tahap1: teacher lokal Qwen2.5-1.5B-Instruct membaca rubrik dan DUA jawaban
TRAINING pada soal yang sama, menilai aspek satu per satu. Label guru tidak
masuk prompt. Teacher menulis alasan singkat dan baris PILIHAN: A/B.
Peluang dibaca pada token keputusan yang benar-benar dihasilkan, termasuk
varian token dengan spasi. Peluang token pertama pada prompt baru dicatat sebagai diagnostik posisi.
Diagnostik ini tidak mereplikasi skor prompt versi lama.
Preflight dua pasangan per trait (maksimal delapan) harus menghasilkan pasangan
lolos sebelum kandidat lain diproses. Kandidat preflight dipakai ulang.
Cek dua urutan A/B dan B/A; hanya pasangan konsisten dan memiliki
probabilitas kondisional A/B>=0,75 pada kedua urutan yang lolos. Probabilitas
ini BUKAN ukuran ketidakpastian terkalibrasi. Cache privat per trainingfold.
Teacher tidak membaca jawaban/label validation atau test. Data tidak dikirim
ke API LLM eksternal. Teacher diunduh dari HuggingFace lalu dieksekusi lokal.

Tahap2: teacher dilepas dari GPU, encoding BGE development/rubrik seperti E41.
Tahap3: lima fold S3 dari pretrained baru. Label guru tetap target MSE utama.
Loss tambahan logistic-ranking atas expectedscore0–1, coefficient0,02,
temperature0,25, satu pasangan setiap4optimizerbatch. Pairwise dievaluasi dengan
dropoutoff dan gradien dua jawaban dihitung bergantian (micro1, hemat memori).
Bobotloss/suhu/budget32pasangan pertrait per fold/modelteacher adalah PILOTLOKAL.
Tidak mengganti skor guru, tidak menggabung prediksi eksperimen lama, tanpa refit/test/HPO.
Jika tidak ada pasangan lolos pada suatu fold, berhenti sebelum training S3;
tidak menjalankan E41 diam-diam. Cakupan tiaptrait/konfliklabel dicatat.

Acuan ide:Choi etal2026,ExploringZero-ShotEssayScoring,DMKD,
DOI10.1007/s10618-026-01193-z.CAnUSe menjelaskan pairwiseassessment dan
uncertainty-aware selftraining. E45 supervised auxiliaryranking adalah ADAPTASI,
bukan reproduksi CAnUSe. VenueQ1SJR2025darisnapshot;fulltext/rincianresep belum
terverifikasi. Jangan mengklaim Qwen/threshold/loss ini rekomendasi angka paper.

Perubahan pembacaan teacher ini merupakan pilot lokal; keberhasilan teacher
pretrained harus diperiksa melalui preflight pada runtime pengguna. Cache versi
lama tetap tersimpan, versi keputusan baru memakai fingerprint berbeda.
Colab GPU T4/L4/A100 didukung danruntime dicatat. Runall,Drive,dataset dan
Rubrik_AES_Guru_E35.xlsx sama. Progres teacher tampil sebelumBGE/CV;waktu teacher
adalah TAMBAHAN dibanding E41. ZIP Hasil_AES_Reset_E45_Validasi_04_05.zip:
Excel04/05+manifest,diagnostikteacher/filter/loss dan pembandingE41/E44.
Cachepair danZIP mengandung indeks/prediksi privat; jangan pushDrive/cache keGitHub.
'''


def build():
    base=BASE.parent/SOURCE_NAME;raw=base.read_bytes();n=json.loads(raw)
    old=n['metadata']['aes_standalone']['code_sha256'];helpers=(ROOT/'scripts/reset_e45_pairwise.py').read_text()
    new=[]
    for i,c in enumerate(n['cells']):
        role=c['metadata'].get('aes_multitrait_role');s=c['source'].replace(old,MARKER)
        if role not in ('rubric_settings','rubric_validation','rubric_bge_execute'):s=s.replace('E41','E45').replace('e41','e45')
        if i==0:s=INTRO
        elif role=='hyperparameters':s+='''
# Modelteacher dan semua angka berikut adaptasi pilot lokal, bukan optimum dari paper.
TEACHER_MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
TEACHER_REVISION = 'main'  # Resolved commit dicatat dalam cache dan Excel; cache lama tetap terikat versinya.
TEACHER_MAX_TOKENS = 4096
# Maksimal128token jawaban teacher dan8pasangan preflight ditetapkan dalam helper.
TEACHER_PAIRS_PER_TRAIT = 32
TEACHER_MIN_CONFIDENCE = 0.75
PAIRWISE_WEIGHT = 0.02
PAIRWISE_TEMPERATURE = 0.25
PAIRWISE_EVERY = 4
'''
        elif role=='prepare':
            a=s.index('def require_t4_for_control():');b=s.index('cfg = config(',a)
            s=s[:a]+'''def require_cuda_for_e45():
    if not torch.cuda.is_available():
        raise RuntimeError('Pilih runtime GPU CUDA,T4/L4/A100,lalu Runall.')
    print('GPU aktual:',torch.cuda.get_device_name(0))
    if 'T4' not in torch.cuda.get_device_name(0):
        print('E41 pembanding memakai T4;runtime berbeda dicatat sebagai batas perbandingan.')
require_cuda_for_e45()
print('Runtime aktual:',runtime_information())

'''+s[b:]
            s=s.replace("'dataset': str(DATASET_PATH),", "'teacher_model':TEACHER_MODEL,'teacher_revision':TEACHER_REVISION,'teacher_max_tokens':TEACHER_MAX_TOKENS,\n    'teacher_pairs_per_trait':TEACHER_PAIRS_PER_TRAIT,'teacher_min_confidence':TEACHER_MIN_CONFIDENCE,\n    'pairwise_weight':PAIRWISE_WEIGHT,'pairwise_temperature':PAIRWISE_TEMPERATURE,'pairwise_every':PAIRWISE_EVERY,\n    'dataset': str(DATASET_PATH),")
            refs=[]
            for ref in ('E41','E44'):
                archive=json.loads((GROUP/f'output/checkpoints/{ref}.json').read_text())
                refs.append(f"{ref}_REFERENCE = {snapshot(ref)!r}\n{ref}_FOLD_REFERENCE = {[r for r in archive['tables']['Pilihan Checkpoint'] if r['pilihan']=='B']!r}")
            s=s.replace('output = run_folder(cfg, bundle)','\n'.join(refs)+'\noutput = run_folder(cfg, bundle)')
        elif role=='definition:paired_pretrained_values':
            nc=deepcopy(c);nc['source']=helpers;nc['metadata']['aes_multitrait_role']='pairwise_helpers';new.append(nc)
            nc=deepcopy(c);nc['metadata']['aes_multitrait_role']='teacher_execute';nc['source']='''# TAHAP1 · teacher training-only untuk setiap fold; sebelum model BGE/S3 menempati GPU.
if model_stage_ready('Teacher lokal lima trainingfold', ('bundle','manifest','rubric_texts')):
    teacher_data = {}
    for fold in manifest['folds']:
        number=fold['fold']
        print(f"Teacher fold {number}/{len(manifest['folds'])} · hanya {len(fold['train'])} jawaban training",flush=True)
        teacher_data[number]=prepare_teacher_fold(bundle,fold['train'],rubric_texts,
            [name for name,*_ in TRAITS],cfg,cfg['seed']+number,output/f'teacher_fold_{number}.json')
        display(pd.DataFrame(teacher_data[number]['summary']))
    versions={r['teacher']['resolved_commit'] for r in teacher_data.values()}
    if len(versions)!=1:
        raise ValueError('Cacheteacher memuat revisibobot berbeda antar fold; gunakan satu revisionyangsama.')
    release()
    print('Teacher selesai dan dilepas dari GPU. Lanjut encoding BGE, lalu training S3.',flush=True)
''';new.append(nc)
        elif role=='definition:fit':
            s=s.replace('    seed_everything(seed)', '''    teacher_fold = seed-cfg['seed']
    if teacher_fold not in teacher_data:
        raise ValueError('Jalankan tahap teacher sebelum CV.')
    teacher_record = teacher_data[teacher_fold]
    ranking_pairs = teacher_record['pairs']
    validate_pair_records(ranking_pairs,training,bundle)
    if not ranking_pairs:raise ValueError('Tidak ada pasangan teacher aktif.')
    if (not math.isfinite(cfg['pairwise_weight']) or cfg['pairwise_weight']<=0 or
        not math.isfinite(cfg['pairwise_temperature']) or cfg['pairwise_temperature']<=0 or
        type(cfg['pairwise_every']) is not int or cfg['pairwise_every']<1):
        raise ValueError('Pengaturan pairwise tidak sah.')
    print(f"Pairwise aktif: {len(ranking_pairs)}pasangan; lambda={cfg['pairwise_weight']},suhu={cfg['pairwise_temperature']}",flush=True)
    seed_everything(seed)''',1)
            s=s.replace('        for effective in loader:', '''        pair_loss_total=pair_contribution_total=0.; pair_updates=0; pair_seen=set()
        pair_order=np.random.default_rng(seed+1000033*epoch).permutation(len(ranking_pairs)).tolist()
        for batch_number,effective in enumerate(loader):''')
            s=s.replace('            scaler.unscale_(optimizer)', '''            if batch_number % cfg['pairwise_every']==0:
                selected_index=pair_order[pair_updates % len(pair_order)]
                pair_loss,pair_contribution=pairwise_backward(engine,ranking_pairs[selected_index],
                    cfg['pairwise_weight'],cfg['pairwise_temperature'],scaler,dtype,use_cuda)
                pair_loss_total+=pair_loss;pair_contribution_total+=pair_contribution*len(batch)
                loss_total+=pair_contribution*len(batch);pair_updates+=1;pair_seen.add(selected_index)
            scaler.unscale_(optimizer)''')
            s=s.replace("        if validation is not None:\n            if ema.updates", "        row.update(pair_loss_mean=pair_loss_total/max(1,pair_updates),pair_loss_contribution=pair_contribution_total/len(training),pair_updates=pair_updates,pair_unique=len(pair_seen))\n        if validation is not None:\n            if ema.updates",1)
            s=s.replace("| CE×lambda: {row[\"train_ce_contribution\"]:.6f}","| Pair×lambda: {row[\"pair_loss_contribution\"]:.6f}")
            s=s.replace("'inference_weights': 'ema',", "'teacher_summary':teacher_record['summary'],'teacher_metadata':teacher_record['teacher'],\n            'teacher_seconds':teacher_record['seconds'],'teacher_identity':teacher_record['identity'],\n            'pairwise_pairs':len(ranking_pairs),'inference_weights': 'ema',",1)
        elif role=='fold_helpers':
            s=s.replace("        'seed': seed,", "        'seed': seed,\n        'teacher_identity':teacher_data[number]['identity'],\n        'teacher_commit':teacher_data[number]['teacher']['resolved_commit'],\n        'teacher_pairs_sha256':hashlib.sha256(json.dumps(teacher_data[number]['pairs'],sort_keys=True).encode()).hexdigest(),")
        elif role=='validation_report':
            s=s.replace("('E40', E40_REFERENCE, E40_FOLD_REFERENCE)]:", "('E40', E40_REFERENCE, E40_FOLD_REFERENCE),('E41',E41_REFERENCE,E41_FOLD_REFERENCE),('E44',E44_REFERENCE,E44_FOLD_REFERENCE)]:")
            s=s.replace("            'Konfigurasi': pd.DataFrame", "            'Audit Teacher':pd.DataFrame([{'fold':number,**r} for number,result in sorted(fold_results.items()) for r in result['training']['teacher_summary']]),\n            'Runtime Teacher':pd.DataFrame([{'fold':number,'seconds':result['training']['teacher_seconds'],'identity':result['training']['teacher_identity'],**result['training']['teacher_metadata']} for number,result in sorted(fold_results.items())]),\n            'Loss Pairwise':pd.DataFrame([{'fold':number,**{k:r[k] for k in ('epoch','train_weighted_mse_scaled','pair_loss_mean','pair_loss_contribution','pair_updates','pair_unique','train_total_loss')}} for number,result in sorted(fold_results.items()) for r in result['training']['history']]),\n            'Konfigurasi': pd.DataFrame")
        elif role=='final_report':
            s=s.replace("        print(f'ZIP validasi A/B", "        display(sheets['E45 vs E41 per Trait'].round(4))\n        display(sheets['E45 vs E41 per Fold'].round(4))\n        display(sheets['E45 vs E44 per Trait'].round(4))\n        print(f'ZIP validasi A/B")
        elif role=='architecture':
            s='''display(pd.DataFrame([
    ['Student','S3 E41: RoBERTa+BGE,ScalarMix,rubrik,attentionantartrait'],
    ['Head','1024→64→kategori4/2/2/2→expectedscore0–1'],
    ['Teacher training-only','Qwen2.5-1.5B lokal, dua urutan A/B per pasangan/rubrik'],
    ['Loss','MSE guru +0,02pairwise logistic dengan suhu0,25,setiap4batch'],
    ['Checkpoint','A minEMA rawRMSE; B macroQWK dengan marginrawRMSE0,01'],
],columns=['Komponen','E45']))
'''
        c['source']=s
        if c['cell_type']=='code':c['outputs']=[];c['execution_count']=None
        new.append(c)
    n['cells']=new
    fp=hashlib.sha256('\n'.join(c['source'] for c in new if c['cell_type']=='code').encode()).hexdigest()
    for i,c in enumerate(new):
        c['id']=f'reset-e45-{i}';c['source']=c['source'].replace(MARKER,fp)
        if c['cell_type']=='code':compile(c['source'],c['id'],'exec')
    n['metadata']['colab']['name']=NAME
    n['metadata']['aes_standalone']={'code_sha256':fp,'base':base.relative_to(ROOT).as_posix(),'base_sha256':hashlib.sha256(raw).hexdigest(),'experiment':'Reset_E45_Local_LLM_Pairwise_Adaptation'}
    data=json.dumps(n,ensure_ascii=False,indent=1)+'\n'
    for folder in (BASE.parent,GROUP/'notebooks'):(folder/NAME).write_text(data)
    for filename in ('build_multitrait_reset_e45_notebook.py','reset_e45_pairwise.py'):
        (GROUP/'src'/filename).write_text((ROOT/'scripts'/filename).read_text())
if __name__=='__main__':build()
