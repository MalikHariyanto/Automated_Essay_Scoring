"""E40: E37 representation, categorical heads and expected-score MSE + CE."""
import hashlib
import json
from pathlib import Path
from build_multitrait_reset_e39_notebook import BASE, GROUP, ROOT
from build_multitrait_reset_e29_notebook import snapshot, replace

NAME = 'AES_Reset_E40_S3_Distribusi_Kategori_T4.ipynb'
MARKER = '__RESET_E40_CODE_SHA256__'
INTRO = '''# E40 · Belajar peluang kategori dan skor kontinu

Kontrol arsitektur E37, bukan query konteks E39. Head tiap trait menghasilkan
peluang kategori: Isi4, Organisasi2, Kebahasaan2, Mekanik2. Skor kontinu adalah
expected score: jumlah peluang×nilai kategori. Model mengeluarkan skor0–1
sebelum Engine mengembalikan satuan rubrik. Kategori evaluasi tetap pembulatan
skor kontinu dengan aturan lama; bukan argmax baru atau threshold hasil tuning.

Loss = MSE ternormalisasi berbobot E37 +0,02×mean(CE_trait/log(K_trait)).
CE tanpa bobot kelas tambahan; bobot MSE Organisasi1,2 tetap. Ini perubahan
parameterisasi output DAN objective, bukan ablasi satu komponen atau CORAL.
Berbeda E32: E32 menambah BCE pada scalar, E40 mempunyai logits kategori.
Tambahan390parameter output, LR head1e-4. Seluruh representasi/ScalarMix/rubrik
E37 tetap, LR encoder5e-6, rubrik3e-5, EMA/dropout/split/seed tetap.
Bobot bersama dan RNG dijaga, tetapi prediksi awal berubah karena bentuk head
berbeda. Inisialisasi logits kecil, bukan salinan skor scalar baseline.

Pilih T4, Run all, hubungkan Drive, pilih dataset dan unggah Excel rubrik.
FORCE_RUBRIC_UPLOAD=True tetap meminta unggahan baru, membaca sheet Rubrik.
Lima fold dengan seed45–49, maksimal25epoch/patience5. Satu konfigurasi;
tidak ada HPO/oversampling/seed khusus fold/refit/test. Simpan progres per fold.
ZIP Hasil_AES_Reset_E40_Validasi_04_05.zip: Excel04/05 dan manifest, format E39,
plus Loss Distribusi. Progres/hasil tiap fold muncul saat proses berlangsung.
Loss CE dilaporkan terpisah, bukan disembunyikan dalam total loss.

Hipotesis lokal: peluang kategori dapat membantu pemisahan skor sambil MSE
menjaga error kontinu. Benefit belum terbukti. Koefisien0,02 bukan optimum paper.
Sumber langsung multi-trait lima tahun terakhir dengan indeks Q1–Q3/SINTA1–2
untuk mekanisme baru BELUM terverifikasi; jangan mengklaim filter terpenuhi.
E40 eksperimen adaptasi lokal, bukan reproduksi resep paper yang sudah disahkan.
Target RMSE/lebar rentang0,1 adalah sasaran, bukan janji hasil.
'''

LOSS = '''def categorical_loss(logits, raw_labels):
    """CE unweighted per trait, normalized by log(category count)."""
    if len(logits) != len(TRAITS) or raw_labels.ndim != 2 or raw_labels.shape[1] != len(TRAITS):
        raise ValueError('Logits/label harus mengikuti empat trait.')
    terms = []
    for index, (_, _, low, high) in enumerate(TRAITS):
        values = raw_labels[:, index]
        if not torch.isfinite(values).all() or not torch.equal(values, values.round()):
            raise ValueError('Label kategori harus bilangan bulat finite.')
        if ((values < low) | (values > high)).any():
            raise ValueError('Label di luar rubrik.')
        number = int(high - low + 1)
        if logits[index].shape != (len(values), number):
            raise ValueError('Dimensi logits tidak sesuai kategori rubrik.')
        target = (values - low).long()
        terms.append(torch.nn.functional.cross_entropy(logits[index].float(), target) / math.log(number))
    return torch.stack(terms).mean()


'''


def build():
    path = BASE.parent / 'AES_Reset_E39_S3_Rubric_Context_Query_T4.ipynb'
    raw = path.read_bytes(); n = json.loads(raw)
    control = json.loads((BASE.parent/'AES_Reset_E37_S3_Rubric_LR3e5_T4.ipynb').read_text())
    sources = {c['metadata'].get('aes_multitrait_role'): c['source'] for c in control['cells']}
    old = n['metadata']['aes_standalone']['code_sha256']
    for index,c in enumerate(n['cells']):
        role = c['metadata'].get('aes_multitrait_role')
        s = c['source'].replace(old, MARKER)
        if role not in ['rubric_settings','rubric_validation','rubric_bge_execute']:
            s = s.replace('E39','E40').replace('e39','e40')
        if index == 0: s = INTRO
        elif role == 'hyperparameters':
            s += '\n# E40: koefisien kandidat lokal, bukan nilai optimum dari paper.\nDISTRIBUTION_CE_WEIGHT = 0.02\n'
            s = s.replace('# Setelan training E13. Satu perubahan ada pada bobot loss organisasi.', '# Resep E37 dipertahankan; E40 mengubah output head dan menambah CE.')
            s = s.replace('# Kembali ke E30: BiGRU/co-attention/pooling/norm = 1e-4.', '# ScalarMix dan normalisasi lama; E40 tidak memakai BiGRU.')
        elif role == 'prepare':
            s = s.replace("'rubric_query_condition': 'essay_fusion_zero_init',", "'output_parameterization': 'categorical_expected_score', 'distribution_ce_weight': DISTRIBUTION_CE_WEIGHT,")
            s = s.replace('output = run_folder(cfg, bundle)', f"E39_REFERENCE = {snapshot('E39')!r}\nE39_FOLD_REFERENCE = {[r for r in json.loads((GROUP/'output/checkpoints/E39.json').read_text())['tables']['Pilihan Checkpoint'] if r['pilihan']=='B']!r}\noutput = run_folder(cfg, bundle)")
        elif role == 'definition:SingleScoreModel':
            s = sources[role]
            start = s.index('    def finish(self, states):')
            end = s.index('\n\ndef prompt_answer_masks',start)
            s = s[:start] + '''    def finish(self, states, return_distribution=False):
        hidden = torch.stack(states, dim=1)
        logits = hidden.float() @ hidden.float().transpose(1, 2) / 8
        diagonal = torch.eye(4, dtype=torch.bool, device=hidden.device)
        weights = logits.masked_fill(diagonal, float('-inf')).softmax(-1)
        updated = hidden + self.trait_residual(weights.to(hidden.dtype) @ hidden)
        category_logits = tuple(self.heads[name][3](updated[:, i]).float()
                                for i, (name, *_) in enumerate(TRAITS))
        scores = []
        for values in category_logits:
            positions = torch.linspace(0, 1, values.shape[1], device=values.device)
            scores.append((values.softmax(-1) * positions).sum(-1))
        prediction = torch.stack(scores, dim=1)
        return (prediction, category_logits) if return_distribution else prediction
''' + s[end:]
            anchor = '        self.scalar_mix = nn.ModuleDict({'
            s = s.replace(anchor, '''        # Initialize output classifiers after all shared modules, preserving their RNG.
        # Shared scalar output rows are deliberately replaced, not copied as logits.
''' + anchor)
            end = '            name: ScalarMix(scalar_mix_layers, gamma_initial) for name, *_ in TRAITS\n        })'
            s = replace(s,{end:end+'''
        with torch.random.fork_rng(devices=[]):
            for name, _, low, high in TRAITS:
                layer = nn.Linear(64, int(high - low + 1))
                nn.init.normal_(layer.weight, mean=0.0, std=0.02)
                nn.init.zeros_(layer.bias)
                self.head.heads[name][3] = layer
'''})
            s = s.replace('return_features=False):','return_features=False, return_distribution=False):')
            s = s.replace('prediction = self.head.finish(states)', 'prediction = self.head.finish(states, return_distribution=return_distribution)')
            s = s.replace('        if return_features:\n            features.update', "        if return_features and return_distribution:\n            raise ValueError('Pilih fitur atau distribusi, bukan keduanya.')\n        if return_features:\n            features.update")
        elif role == 'definition:optimizer_groups': s = sources[role]
        elif role == 'definition:Engine':
            s = s.replace('return_features=False):', 'return_features=False, return_distribution=False):')
            s = s.replace('return_features=return_features)', 'return_features=return_features, return_distribution=return_distribution)')
        elif role == 'definition:fit':
            s = LOSS + s
            s = s.replace('    seed_everything(seed)', "    if not math.isfinite(cfg['distribution_ce_weight']) or cfg['distribution_ce_weight'] < 0:\n        raise ValueError('Koefisien CE tidak sah.')\n    seed_everything(seed)")
            s = s.replace('loss_total = mse_total = weighted_total = relation_total = 0.', 'loss_total = mse_total = weighted_total = relation_total = ce_total = 0.')
            s = replace(s,{'                    prediction = engine.forward(ids).float()': '''                    prediction, category_logits = engine.forward(ids, return_distribution=True)
                    prediction = prediction.float()
                    raw_labels = torch.as_tensor(bundle.y[ids], dtype=torch.float32, device=device)
                    ce = categorical_loss(category_logits, raw_labels)'''})
            s = s.replace("loss = weighted_mse + cfg['trait_relation_weight'] * relation", "loss = weighted_mse + cfg['trait_relation_weight'] * relation + cfg['distribution_ce_weight'] * ce")
            s = s.replace('                loss_total +=', '                ce_total += ce.item()*len(ids)\n                loss_total +=')
            s = s.replace("'train_total_loss': loss_total/len(training)", "'train_ce_normalized': ce_total/len(training), 'train_ce_contribution': cfg['distribution_ce_weight']*ce_total/len(training), 'train_total_loss': loss_total/len(training)")
            s = s.replace("'optimizer_learning_rates': learning_rates,", "'optimizer_learning_rates': learning_rates,\n            'optimizer_group_counts': {g['name']: sum(p.numel() for p in g['params']) for g in groups},")
            s = s.replace("{row[\"train_total_loss\"]:.6f}'+message", "{row[\"train_total_loss\"]:.6f} | CE×lambda: {row[\"train_ce_contribution\"]:.6f}'+message")
        elif role == 'fold_helpers':
            s = s.replace("'context_query_norm': float(model.head.rubric_context_queries[i].weight.detach().float().norm().item()), ", '')
        elif role == 'validation_report':
            s = s.replace("('E38', E38_REFERENCE, E38_FOLD_REFERENCE)]", "('E38', E38_REFERENCE, E38_FOLD_REFERENCE), ('E39', E39_REFERENCE, E39_FOLD_REFERENCE)]")
            s = s.replace("            'Konfigurasi': pd.DataFrame", "            'Loss Distribusi': pd.DataFrame([{'fold': number, **{k: row[k] for k in ('epoch','train_weighted_mse_scaled','train_ce_normalized','train_ce_contribution','train_total_loss')}} for number,result in sorted(fold_results.items()) for row in result['training']['history']]),\n            'Konfigurasi': pd.DataFrame")
        elif role == 'final_report':
            s = s.replace("        print(f'ZIP validasi A/B", "        display(sheets['E40 vs E39 per Trait'].round(4))\n        display(sheets['E40 vs E39 per Fold'].round(4))\n        print(f'ZIP validasi A/B")
        c['source']=s; c['id']=f'reset-e40-{index}'
        if c['cell_type']=='code':c['outputs']=[];c['execution_count']=None
    fp=hashlib.sha256('\n'.join(c['source'] for c in n['cells'] if c['cell_type']=='code').encode()).hexdigest()
    for c in n['cells']:
        c['source']=c['source'].replace(MARKER,fp)
        if c['cell_type']=='code':compile(c['source'],c['id'],'exec')
    n['metadata']['colab']['name']=NAME
    n['metadata']['aes_standalone']={'code_sha256':fp,'base':path.relative_to(ROOT).as_posix(),'base_sha256':hashlib.sha256(raw).hexdigest(),'experiment':'Reset_E40_S3_PerTrait_EMA_RubricAttention'}
    data=json.dumps(n,ensure_ascii=False,indent=1)+'\n'
    for folder in [BASE.parent,GROUP/'notebooks']:(folder/NAME).write_text(data)
    (GROUP/'src'/Path(__file__).name).write_text(Path(__file__).read_text())

if __name__=='__main__':build()
