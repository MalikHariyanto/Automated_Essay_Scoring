"""E46: fresh E41-equivalent control for E45, with no teacher execution or ranking gradient."""
import hashlib,json
from pathlib import Path
from build_multitrait_reset_e41_notebook import ROOT,GROUP,BASE,NAME as SOURCE_NAME
from build_multitrait_reset_e29_notebook import snapshot
NAME='AES_Reset_E46_S3_Kontrol_Tanpa_Pairwise_GPU.ipynb'
MARKER='__RESET_E46_CODE_SHA256__'
INTRO='''# E46 · Kontrol E45 tanpa teacher dan loss pairwise

Jalankan paralel dengan E45 pada runtimeGPU TERPISAH. Student,arsitektur,
lossMSEguru,CE0,LR,EMA,split,seed dancheckpointA/B mengikutiE41/E45.
PAIRWISE_WEIGHT=0;tidakmemuatQwen,tidakmemerlukanpasangan/cacheteacher,
tidakmenjalankanauxforward/backward dantidakmemakaicosine.
Ini freshretraining baselineE41,bukan teknologi baru atau hasilprediksiE41disalin.

Pengguna melaporkan E45 memakai A100. E46 menerima GPU CUDA A100/L4/T4,
mencatat GPU/dtype/library aktual. Sebisa mungkin gunakan A100 juga; bila
berbeda,perbandingan tetap eksploratif tetapi selisih belum murni efekLLM.
TipeGPU saja tidak menjamin semua runtimeidentik;lihat konfigurasi/AMPpadaZIP.
Jangan menebak GPU eksperimen lama;gunakan metadatahasil yang tersedia.

Runall,hubungkanDrive,unggahdataset danRubrik_AES_Guru_E35.xlsx yangsama.
Lima fold seed45–49,splitseed2026,maks25epoch/patience5,micro1/effective8.
Encoder5e-6;proyeksi/head/ScalarMix1e-4;rubrik3e-5;dropoutMLP0,2;
EMAmax0,99offset10. AturancheckpointA/B rawRMSE/QWKtetap,bukan checkpointrelatif.
TanpaHPO/multiseed/refit/test. FolderrunE46 terpisah dariE45.
Progres BGE→fold1..5→rekap→ZIP pada cell tahapmasing-masing.

ZIP Hasil_AES_Reset_E46_Validasi_04_05.zip berisiExcel04/05+manifest,
termasukstatuskontrol danlosspairwisenol serta pembandingE41/E44.
Belumada hasilE45 untuk dimasukkan sebagai angka;bandingkanZIPkeduanya setelahselesai.
Kontrolini keputusaneksperimenlokal,tidakmengklaim teknologi/angkaoptimumbaru
bersumberpaper. AcuanideperlakuanE45:Choi2026,CAnUSe;E45adalahadaptasilokal,
bukanreplikasi paper. Notebookini tidak mengubah E45 yangsedangdijalankan.
'''


def build():
    base=BASE.parent/SOURCE_NAME;raw=base.read_bytes();n=json.loads(raw)
    old=n['metadata']['aes_standalone']['code_sha256']
    for i,c in enumerate(n['cells']):
        role=c['metadata'].get('aes_multitrait_role');s=c['source'].replace(old,MARKER)
        if role not in ('rubric_settings','rubric_validation','rubric_bge_execute'):s=s.replace('E41','E46').replace('e41','e46')
        if i==0:s=INTRO
        elif role=='hyperparameters':s+='\n# Kontrol: tidak ada teacher atau gradient pairwise.\nPAIRWISE_WEIGHT = 0.0\nE45_GPU_USER_REPORTED = "A100"  # Laporan pengguna; bukan metadata run yang sudah diverifikasi.\n'
        elif role=='prepare':
            a=s.index('def require_t4_for_control():');b=s.index('cfg = config(',a)
            s=s[:a]+'''def require_cuda_for_e46():
    if not torch.cuda.is_available():
        raise RuntimeError('E46 membutuhkanGPUCUDA. PilihruntimeGPU,laluRunall.')
    actual=torch.cuda.get_device_name(0)
    print('GPU E46 aktual:',actual)
    print('GPU E45 menurut pengguna:',E45_GPU_USER_REPORTED)
    if E45_GPU_USER_REPORTED not in actual:
        print('GPU berbeda: selisihhasil tidak boleh diatribusikan seluruhnya ke bantuanLLM.')
    return actual
require_cuda_for_e46()
print('Runtime aktual:',runtime_information())

'''+s[b:]
            s=s.replace("'dataset': str(DATASET_PATH),", "'pairwise_weight':PAIRWISE_WEIGHT,'teacher_enabled':False,'pairwise_enabled':False,\n    'e45_gpu_user_reported':E45_GPU_USER_REPORTED,\n    'dataset': str(DATASET_PATH),")
            refs=[]
            for ref in ('E41','E44'):
                archive=json.loads((GROUP/f'output/checkpoints/{ref}.json').read_text())
                refs.append(f"{ref}_REFERENCE = {snapshot(ref)!r}\n{ref}_FOLD_REFERENCE = {[r for r in archive['tables']['Pilihan Checkpoint'] if r['pilihan']=='B']!r}")
            s=s.replace('output = run_folder(cfg, bundle)','\n'.join(refs)+'\noutput = run_folder(cfg, bundle)')
        elif role=='definition:fit':
            s=s.replace('    seed_everything(seed)', "    if cfg['pairwise_weight']!=0 or cfg['teacher_enabled'] or cfg['pairwise_enabled']:\n        raise ValueError('E46harus kontrol tanpa teacher/pairwise.')\n    seed_everything(seed)",1)
            s=s.replace("        if validation is not None:\n            if ema.updates", "        row.update(pair_loss_mean=0.,pair_loss_contribution=0.,pair_updates=0,pair_unique=0)\n        if validation is not None:\n            if ema.updates",1)
            s=s.replace("'inference_weights': 'ema',", "'teacher_executed':False,'pairwise_enabled':False,'inference_weights': 'ema',",1)
        elif role=='validation_report':
            s=s.replace("('E40', E40_REFERENCE, E40_FOLD_REFERENCE)]:", "('E40', E40_REFERENCE, E40_FOLD_REFERENCE),('E41',E41_REFERENCE,E41_FOLD_REFERENCE),('E44',E44_REFERENCE,E44_FOLD_REFERENCE)]:")
            s=s.replace("            'Konfigurasi': pd.DataFrame", "            'Status Kontrol':pd.DataFrame([{'fold':number,'teacher_executed':result['training']['teacher_executed'],'pairwise_enabled':result['training']['pairwise_enabled'],'pairwise_weight':cfg['pairwise_weight'],'e45_gpu_user_reported':cfg['e45_gpu_user_reported']} for number,result in sorted(fold_results.items())]),\n            'Loss Pairwise':pd.DataFrame([{'fold':number,**{k:r[k] for k in ('epoch','train_weighted_mse_scaled','pair_loss_mean','pair_loss_contribution','pair_updates','pair_unique','train_total_loss')}} for number,result in sorted(fold_results.items()) for r in result['training']['history']]),\n            'Konfigurasi': pd.DataFrame")
        elif role=='architecture':s='''display(pd.DataFrame([
    ['Student','S3 identikE41/E45:RoBERTa+BGE,ScalarMix,rubrik,attentionantartrait'],
    ['Head','1024→64→kategori4/2/2/2→expectedscore'],
    ['Loss','MSEguru berbobot,CE0,pairwise0,EMA'],
    ['Teacher','Tidakdiunduh/dijalankan;tidakmemerlukan cacheE45'],
    ['Runtime','CUDAaktualdicatat;E45A100menurutpengguna'],
],columns=['Komponen','KontrolE46']))
'''
        elif role=='final_report':s=s.replace("        print(f'ZIP validasi A/B", "        display(sheets['E46 vs E41 per Trait'].round(4))\n        display(sheets['E46 vs E41 per Fold'].round(4))\n        display(sheets['E46 vs E44 per Trait'].round(4))\n        print('E45 memakai A100 menurut pengguna; cocokkan metadata kedua ZIP sebelum menyimpulkan efekLLM.')\n        print(f'ZIP validasi A/B")
        c['source']=s
        if c['cell_type']=='code':c['outputs']=[];c['execution_count']=None
    fp=hashlib.sha256('\n'.join(c['source'] for c in n['cells'] if c['cell_type']=='code').encode()).hexdigest()
    for i,c in enumerate(n['cells']):
        c['id']=f'reset-e46-{i}';c['source']=c['source'].replace(MARKER,fp)
        if c['cell_type']=='code':compile(c['source'],c['id'],'exec')
    n['metadata']['colab']['name']=NAME
    n['metadata']['aes_standalone']={'code_sha256':fp,'base':base.relative_to(ROOT).as_posix(),'base_sha256':hashlib.sha256(raw).hexdigest(),'experiment':'Reset_E46_No_Pairwise_Control'}
    data=json.dumps(n,ensure_ascii=False,indent=1)+'\n'
    for folder in (BASE.parent,GROUP/'notebooks'):(folder/NAME).write_text(data)
    (GROUP/'src'/Path(__file__).name).write_text(Path(__file__).read_text())
if __name__=='__main__':build()
