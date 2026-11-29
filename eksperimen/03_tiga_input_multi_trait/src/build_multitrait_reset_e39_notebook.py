"""E39: input-conditioned rubric queries with the E37 training recipe."""
import hashlib
import json
from build_multitrait_reset_e37_notebook import BASE,GROUP,ROOT,NAME as SOURCE_NAME
from build_multitrait_reset_e29_notebook import snapshot,replace

NAME='AES_Reset_E39_S3_Rubric_Context_Query_T4.ipynb'
MARKER='__RESET_E39_CODE_SHA256__'
INTRO="""# E39 · Query rubrik mengikuti konteks soal/referensi/jawaban

E38 belum mengungguli E37. Tuning LR telah menunjukkan trade-off dan belum
menyelesaikan isi/organisasi/kebahasaan. E39 kembali ke resep E37 pada T4 lalu
mengubah satu komponen representasi: query rubrik tidak hanya W×rubrik tetap,
melainkan ditambah proyeksi fitur concat1024 milik jawaban yang sedang dinilai.
Fitur concat sudah dibentuk dari tiga teks melalui RoBERTa dan BGE frozen.

q_i = query_rubrik_i + Linear1024→64_i(fusion_jawaban).
Empat proyeksi tanpa bias mulai nol; fungsi awal dan RNG bersama mengikuti E37.
Tambahan262144parameter. Semua parameter jalur rubrik memakai3e-5, encoder5e-6,
modul lama1e-4. Key rubrik masih bersama. EMA/loss/dropout/split/seed tetap.
Ini hipotesis adaptasi lokal dari prompt-aware/rubric-aware scoring, bukan
reproduksi paper atau jaminan skor tertentu. Attention lama tetap membaca teks;
query yang tetap tidak berarti seluruh attention lama juga tetap.

Pilih T4 dan Run all, hubungkan Drive/dataset, unggah Rubrik_AES_Guru_E35.xlsx.
Upload ulang aktif, Excel hanya sheet Rubrik. Tidak ada relabel/ubah threshold,
pemindahan data, pemilihan seed atau parameter khusus fold. Lima fold seed45–49,
maksimal25epoch/patience5. Tidak refit/test. Satu konfigurasi, bukan grid HPO.

ZIP Hasil_AES_Reset_E39_Validasi_04_05.zip berisi Excel04/05 dan manifest,
perbandingan E37/E38, empat metrik, akurasi/joint, Performa per Kategori,
Runtime AMP, Pembagian LR, dan diagnostik proyeksi konteks. Fokus seluruh trait,
terutama isi dan fold2/4/5. Bobot yang berubah bukan bukti kausal kualitas fitur.

ProTACT2023 mendasari prompt/trait-aware scoring, TRATES2025 fitur rubrik.
https://aclanthology.org/2023.findings-acl.98/
https://aclanthology.org/2025.findings-acl.1054/
Keduanya relevan langsung tetapi kuartil sesuai filter belum terverifikasi.
Proyeksi, inisialisasi, dimensi dan LR ini adaptasi lokal, bukan angka optimum
paper. Belum ada hasil E39; target isi70–80% belum dijamin.
"""


def build():
    base=BASE.parent/SOURCE_NAME;raw=base.read_bytes();n=json.loads(raw)
    old=n['metadata']['aes_standalone']['code_sha256']
    ref=json.loads((GROUP/'output/checkpoints/E37.json').read_text())
    ref38=json.loads((GROUP/'output/checkpoints/E38.json').read_text())
    folds38=[r for r in ref38['tables']['Pilihan Checkpoint'] if r['pilihan']=='B']
    folds=[r for r in ref['tables']['Pilihan Checkpoint'] if r['pilihan']=='B']
    for i,c in enumerate(n['cells']):
        role=c['metadata'].get('aes_multitrait_role');s=c['source'].replace(old,MARKER)
        if role not in ['rubric_settings','rubric_validation','rubric_bge_execute']:
            s=s.replace('E37','E39').replace('e37','e39')
        if i==0:s=INTRO
        elif role=='prepare':
            s=s.replace("'rubric_lr': 3e-5,", "'rubric_lr': 3e-5, 'rubric_query_condition': 'essay_fusion_zero_init',")
            s=s.replace('output = run_folder(cfg, bundle)', f"E38_REFERENCE = {snapshot('E38')!r}\nE38_FOLD_REFERENCE = {folds38!r}\nE37_REFERENCE = {snapshot('E37')!r}\nE37_FOLD_REFERENCE = {folds!r}\nif E37_REFERENCE['split_sha256'] != manifest['split_sha256'] or E37_REFERENCE['seed'] != cfg['seed']:\n    raise ValueError('Split/seed E37 harus sama.')\noutput = run_folder(cfg, bundle)")
        elif role=='definition:SingleScoreModel':
            s=replace(s, {
                '        self.rubric_dropout = nn.Dropout(0.1)':
                    "        with torch.random.fork_rng(devices=[]):\n"
                    "            self.rubric_context_queries = nn.ModuleList([nn.Linear(1024, 64, bias=False) for _ in TRAITS])\n"
                    "        for layer in self.rubric_context_queries:\n"
                    "            nn.init.zeros_(layer.weight)\n"
                    "        self.rubric_dropout = nn.Dropout(0.1)",
                '        query = self.rubric_queries[index](rubric_vector).reshape(1, 1, 64)':
                    '        query = self.rubric_queries[index](rubric_vector).reshape(1, 1, 64)\n'
                    '        query = query + self.rubric_context_queries[index](fusion)[mapping].unsqueeze(1)',
            })
        elif role=='definition:optimizer_groups':
            s=s.replace("('head.rubric_queries.',", "('head.rubric_context_queries.', 'head.rubric_queries.',")
        elif role=='fold_helpers':
            s=s.replace("'residual_norm':", "'context_query_norm': float(model.head.rubric_context_queries[i].weight.detach().float().norm().item()), 'residual_norm':")
        elif role=='definition:fit':
            s=replace(s,{
                "'optimizer_learning_rates': learning_rates,":
                    "'optimizer_learning_rates': learning_rates,\n            'optimizer_group_counts': {g['name']: sum(p.numel() for p in g['params']) for g in groups},",
            })
        elif role=='validation_report':
            s = """def category_diagnostics(worksheets):
    rows=[]
    for choice, frame in worksheets['Prediksi OOF A B'].groupby('pilihan'):
        for name, *_ in TRAITS:
            y=frame[f'{name}_label'].to_numpy(dtype=float)
            p=frame[f'{name}_prediksi_mentah'].to_numpy(dtype=float)
            category=frame[f'{name}_prediksi_kategori'].to_numpy()
            error=(p-y)**2; total=float(error.sum())
            for label in sorted(set(y)):
                mask=y==label
                rows.append({'pilihan':choice,'trait':name,'label':int(label),'n':int(mask.sum()),
                    'mean_prediction':float(p[mask].mean()),'RMSE':float(np.sqrt(error[mask].mean())),
                    'recall':float((category[mask]==label).mean()),
                    'squared_error_share':float(error[mask].sum()/total) if total else 0.})
    return pd.DataFrame(rows)

""" + s
            s=s.replace('    export_excel_zip(path, {', "    worksheets['Performa per Kategori'] = category_diagnostics(worksheets)\n    export_excel_zip(path, {")
            s=s.replace("('E36', E36_REFERENCE, E36_FOLD_REFERENCE)]", "('E36', E36_REFERENCE, E36_FOLD_REFERENCE), ('E37', E37_REFERENCE, E37_FOLD_REFERENCE), ('E38', E38_REFERENCE, E38_FOLD_REFERENCE)]")
            s=s.replace("            'Konfigurasi': pd.DataFrame", "            'Pembagian LR': pd.DataFrame([{'fold': number, 'group': group, 'learning_rate': lr, 'parameters': result['training']['optimizer_group_counts'][group]} for number,result in sorted(fold_results.items()) for group,lr in result['training']['optimizer_learning_rates'].items()]),\n            'Konfigurasi': pd.DataFrame")
        elif role=='final_report':
            s=s.replace("        print(f'ZIP validasi A/B", "        display(sheets['E39 vs E37 per Trait'].round(4))\n        display(sheets['E39 vs E37 per Fold'].round(4))\n        display(sheets['E39 vs E38 per Trait'].round(4))\n        display(sheets['E39 vs E38 per Fold'].round(4))\n        display(sheets['Performa per Kategori'].round(4))\n        print(f'ZIP validasi A/B")
        c['source']=s;c['id']=f'reset-e39-{i}'
    fp=hashlib.sha256('\n'.join(c['source'] for c in n['cells'] if c['cell_type']=='code').encode()).hexdigest()
    for c in n['cells']:
        c['source']=c['source'].replace(MARKER,fp)
        if c['cell_type']=='code':compile(c['source'],c['id'],'exec')
    n['metadata']['colab']['name']=NAME
    n['metadata']['aes_standalone']={'code_sha256':fp,'base':base.relative_to(ROOT).as_posix(),'base_sha256':hashlib.sha256(raw).hexdigest(),'experiment':'Reset_E39_S3_PerTrait_EMA_RubricAttention'}
    data=json.dumps(n,ensure_ascii=False,indent=1)+'\n'
    for folder in [BASE.parent,GROUP/'notebooks']:(folder/NAME).write_text(data)

if __name__=='__main__':build()
