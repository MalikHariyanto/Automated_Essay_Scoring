"""E42: restore E40-strength categorical loss only for mechanics."""
import hashlib
import json
from pathlib import Path
from build_multitrait_reset_e41_notebook import BASE,GROUP,ROOT,NAME as SOURCE_NAME
from build_multitrait_reset_e29_notebook import snapshot,replace

NAME='AES_Reset_E42_S3_CE_Khusus_Mekanik_T4.ipynb'
MARKER='__RESET_E42_CODE_SHA256__'
INTRO='''# E42 · CE khusus Mekanik, satu model dilatih ulang

Resep dan arsitektur E41 tetap; aktifkan kembali kontribusi CE Mekanik dengan
kekuatan yang sama seperti komponen Mekanik di E40. Koefisien nominal
[Isi0, Organisasi0, Kebahasaan0, Mekanik0,02]. Denominator agregasi tetap4:
loss = weighted_MSE + (0×CE_Isi +0×CE_Org +0×CE_Lang +0,02×CE_Mech)/4.
Setiap CE sudah dibagi log(jumlahkategori). Jadi koefisien efektif terhadap
CE_Mech/log(2) adalah0,005; tidak tiba-tiba4× lebih kuat dari E40.

E41 meningkatkan Org/Lang tetapi Mekanik turun empat metrik dibanding E40.
Hipotesis lokal: CE membantu Mekanik, tanpa kontribusi langsung CE tiga trait
lain. Encoder bersama tetap bisa membawa efek lintastrait; benefit belum pasti.
Satu model S3 dilatih dari pretrained awal, BUKAN gabung prediksi/checkpoint.
Head distribusi4/2/2/2, expectedscore, threshold kategori lama, EMA, dropout,
LRencoder5e-6/modullama1e-4/rubrik3e-5, split/seed tetap E41. Tidak ada query
konteks E39, oversampling, relabel, atau parameter khusus fold.

Pilih T4, Run all, hubungkan Drive, dataset yang sama, unggah rubrik Excel
Rubrik_AES_Guru_E35.xlsx. Upload ulang aktif, hanya sheet Rubrik dibaca.
Lima fold seed45–49, maksimal25epoch/patience5, tanpa refit/test/HPO.
Folder/cache E42 terpisah; fold selesai boleh direuse hanya jika hash cocok.
Progres dan metrik muncul per fold. ZIP Hasil_AES_Reset_E42_Validasi_04_05.zip:
Excel04/05+manifest seperti E41, Loss Distribusi memuat CE tiaptrait, kontribusi
CE aktif, dan MSE; pembanding E40/E41/E37 lengkap. Bandingkan A-A dan B-B.

Koefisien0,02 adalah pilot lokal, bukan optimum paper. Ini penyesuaian objective,
bukan teknologi baru yang sudah terbukti. Filter sumber langsung mekanisme
kategori lima tahun/ScopusQ1–Q3/SINTA1–2 belum terverifikasi. Belum hasil E42
atau janji RMSE relatif0,1. Tidak mengubah dashboard.
'''


def build():
    base=BASE.parent/SOURCE_NAME;raw=base.read_bytes();n=json.loads(raw)
    old=n['metadata']['aes_standalone']['code_sha256']
    ref=json.loads((GROUP/'output/checkpoints/E41.json').read_text())
    folds=[r for r in ref['tables']['Pilihan Checkpoint'] if r['pilihan']=='B']
    for i,c in enumerate(n['cells']):
        role=c['metadata'].get('aes_multitrait_role');s=c['source'].replace(old,MARKER)
        if role not in ['rubric_settings','rubric_validation','rubric_bge_execute']:s=s.replace('E41','E42').replace('e41','e42')
        if i==0:s=INTRO
        elif role=='hyperparameters':
            s=s.replace('DISTRIBUTION_CE_WEIGHT = 0.0','DISTRIBUTION_CE_WEIGHT = 0.02\nDISTRIBUTION_CE_TRAITS = [0.0, 0.0, 0.0, 1.0]  # Isi, Organisasi, Kebahasaan, Mekanik; mean tetap empat trait.')
            s=s.replace('E42 mempertahankan head E40 dan menonaktifkan CE.', 'E42 mempertahankan head E40 dan mengaktifkan CE khusus Mekanik.')
        elif role=='prepare':
            s=s.replace("'distribution_ce_weight': DISTRIBUTION_CE_WEIGHT,", "'distribution_ce_weight': DISTRIBUTION_CE_WEIGHT, 'distribution_ce_traits': DISTRIBUTION_CE_TRAITS,")
            s=s.replace('output = run_folder(cfg, bundle)',f"E41_REFERENCE = {snapshot('E41')!r}\nE41_FOLD_REFERENCE = {folds!r}\noutput = run_folder(cfg, bundle)")
        elif role=='definition:fit':
            s=replace(s,{
                'def categorical_loss(logits, raw_labels):':'def categorical_loss(logits, raw_labels, return_per_trait=False):',
                '    return torch.stack(terms).mean()':'    terms = torch.stack(terms)\n    return terms if return_per_trait else terms.mean()',
                '    seed_everything(seed)':"    ce_traits = torch.as_tensor(cfg['distribution_ce_traits'], dtype=torch.float32)\n    if ce_traits.shape != (len(TRAITS),) or not torch.isfinite(ce_traits).all() or (ce_traits < 0).any():\n        raise ValueError('Masukkan empat bobot CE finite nonnegatif sesuai urutan trait.')\n    seed_everything(seed)",
                '        loss_total = mse_total = weighted_total = relation_total = ce_total = 0.':'        loss_total = mse_total = weighted_total = relation_total = ce_total = 0.\n        ce_trait_totals = np.zeros(len(TRAITS), dtype=np.float64)',
                '                    ce = categorical_loss(category_logits, raw_labels)':"                    ce_terms = categorical_loss(category_logits, raw_labels, return_per_trait=True)\n                    ce = (ce_terms * ce_traits.to(device)).mean()  # Denominator tetap4 seperti E40.",
                '                ce_total += ce.item()*len(ids)':'                ce_trait_totals += ce_terms.detach().float().cpu().numpy()*len(ids)\n                ce_total += ce.item()*len(ids)',
                '        if validation is not None:\n            if ema.updates':"        row.update({f'ce_{name}': float(ce_trait_totals[i]/len(training)) for i,(name,*_) in enumerate(TRAITS)})\n        if validation is not None:\n            if ema.updates",
            })
        elif role=='validation_report':
            s=s.replace("('E40', E40_REFERENCE, E40_FOLD_REFERENCE)]", "('E40', E40_REFERENCE, E40_FOLD_REFERENCE), ('E41', E41_REFERENCE, E41_FOLD_REFERENCE)]")
            s=s.replace("'train_ce_contribution','train_total_loss')", "'train_ce_contribution','train_total_loss','ce_isi','ce_organisasi','ce_kebahasaan','ce_mekanik')")
        elif role=='final_report':
            s=s.replace("        print(f'ZIP validasi A/B", "        display(sheets['E42 vs E41 per Trait'].round(4))\n        display(sheets['E42 vs E41 per Fold'].round(4))\n        print(f'ZIP validasi A/B")
        c['source']=s;c['id']=f'reset-e42-{i}'
        if c['cell_type']=='code':c['outputs']=[];c['execution_count']=None
    fp=hashlib.sha256('\n'.join(c['source'] for c in n['cells'] if c['cell_type']=='code').encode()).hexdigest()
    for c in n['cells']:
        c['source']=c['source'].replace(MARKER,fp)
        if c['cell_type']=='code':compile(c['source'],c['id'],'exec')
    n['metadata']['colab']['name']=NAME
    n['metadata']['aes_standalone']={'code_sha256':fp,'base':base.relative_to(ROOT).as_posix(),'base_sha256':hashlib.sha256(raw).hexdigest(),'experiment':'Reset_E42_S3_PerTrait_EMA_RubricAttention'}
    data=json.dumps(n,ensure_ascii=False,indent=1)+'\n'
    for folder in [BASE.parent,GROUP/'notebooks']:(folder/NAME).write_text(data)
    (GROUP/'src'/Path(__file__).name).write_text(Path(__file__).read_text())

if __name__=='__main__':build()
