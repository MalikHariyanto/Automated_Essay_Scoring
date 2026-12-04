import ast
import hashlib
import json
from pathlib import Path

import nbformat

root = Path(__file__).resolve().parents[1]
notebooks = root / 'notebooks/multitrait_reset'
base = notebooks / 'AES_Reset_E50_S3_WeightedMSE_QWK_PerTrait_GPU.ipynb'
nb = json.loads(base.read_text())
old_hash = nb['metadata']['aes_standalone']['code_sha256']
marker = '__E54_SOURCE_SHA256__'
name = 'AES_Reset_E54_S3_Concat_WeightedCE_GPU.ipynb'
markdown = {
    0: """# E54 multi-trait · Concat + weighted cross-entropy

Bandingkan kontrol weighted MSE dengan kandidat E54. Kedua run memakai arsitektur
concat E48, seed 44, split yang sama, EMA dan seleksi epoch dengan macro QWK empat
trait. Jika QWK seri, pilih NRMSE lebih kecil. Ambang kategori biner tetap 1,50.

Pada kandidat, weighted CE menggantikan MSE khusus organisasi dan kebahasaan.
Rasio bobot skor 1 terhadap skor 2 tetap 1,2 untuk organisasi dan 1,0 untuk
kebahasaan, seperti kontrol. Bobot dinormalisasi agar rata-rata di setiap
train fold atau development refit sama dengan 1. Isi, mekanik dan loss subtotal
memakai resep kontrol. Ini mengisolasi perubahan fungsi loss.

Pilih GPU, pilih **Run all**, lalu izinkan mount Google Drive. Dataset dan rubrik
diunduh otomatis dari commit GitHub yang dipin dan diperiksa SHA-256. Lima fit CV
per resep, lalu satu refit untuk pemenang OOF. Hasil test memakai holdout lama
dan bersifat eksploratif. ZIP hasil berisi Excel 04 dan 05.
""",
    12: """## Loss dan seleksi
Kedua resep menggunakan expected score untuk prediksi. Saat training kandidat,
logit dua kelas dipakai langsung oleh cross-entropy. Bobot dikalikan ke loss
tiap jawaban sebelum dirata-ratakan sehingga tetap berlaku untuk microbatch 1.
""",
    22: "## 5 · Lima fold untuk masing-masing resep\n",
    24: "### Kontrol · weighted MSE\n",
    26: "### Kandidat · CE organisasi dan kebahasaan\n",
    30: "## 6 · Kunci pemenang dari OOF sebelum test\n",
    32: "## 7 · Refit dan test resep terpilih\n",
    38: """## Interpretasi
Bandingkan macro QWK, NRMSE, QWK per trait, recall skor 1 dan confusion matrix di
OOF untuk kedua resep. Test tersedia untuk resep yang dipilih berdasarkan OOF.
Rancangan ini merupakan uji lokal satu seed pada data yang digunakan E48.
""",
}
cells = []

def change(source, target, replacement):
    assert source.count(target) == 1, target
    return source.replace(target, replacement)

for i, cell in enumerate(nb['cells']):
    if i in (28, 29):
        continue
    role = cell['metadata'].get('aes_multitrait_role', '')
    source = ''.join(cell['source']).replace(old_hash, marker).replace('E50','E54').replace('e50','e54')
    if i in markdown:
        source = markdown[i]
    if role == 'e41_architecture_support':
        source = change(source,
            "        if return_features and return_distribution:\n            raise ValueError('Pilih fitur atau distribusi, bukan keduanya.')\n", "")
    if role == 'joint_models':
        source = change(source,
            'def forward(self, windows, mapping, n_essays, bge, question_mask, answer_mask, **unused):',
            'def forward(self, windows, mapping, n_essays, bge, question_mask, answer_mask, return_distribution=False, **unused):')
        source = change(source, 'question_mask, answer_mask, return_features=True)',
            'question_mask, answer_mask, return_features=True,\n                                            return_distribution=return_distribution)')
        source = change(source, '        return torch.cat([traits, self.total_head(fusion)], dim=1)',
            '''        subtotal = self.total_head(fusion)
        if return_distribution:
            scores, logits = traits
            return torch.cat([scores, subtotal], dim=1), logits
        return torch.cat([traits, subtotal], dim=1)''')
        source = change(source, 'def forward(self, indices):', 'def forward(self, indices, return_distribution=False):')
        source = change(source, '        return self.model(**kwargs)', '''        if return_distribution:
            kwargs['return_distribution'] = True
        return self.model(**kwargs)''')
    if role == 'e50_runtime':
        source = change(source, "E54_NAMES = ['E54_00_control', 'E54_01_ratio_150', 'E54_02_ratio_200']",
            "E54_NAMES = ['E54_00_control', 'E54_01_org_lang_ce']")
        function = next(node for node in ast.parse(source).body if getattr(node,'name',None)=='e54_recipes')
        source = change(source, ast.get_source_segment(source, function), '''def e54_recipes(base):
    return [{**base, 'scenario': 'S3', 'candidate': name,
             'class_loss_ratios': [1.2, 1.0, 1.0],
             'org_lang_ce': index == 1, 'selection_criterion': E54_CRITERION}
            for index, name in enumerate(E54_NAMES)]''')
        source = change(source, 'def joint_loss(prediction, targets, raw, cfg, class_weights):',
            'def joint_loss(prediction, targets, raw, cfg, class_weights, logits=None):')
        source = change(source, '    trait_loss = (squared[:, :4] * weights).mean()', '''    trait_errors = squared[:, :4]
    if cfg['org_lang_ce']:
        if logits is None:
            raise ValueError('Kandidat CE memerlukan logit kategori.')
        ce = [torch.nn.functional.cross_entropy(logits[j].float(), raw[:, j].long() - 1,
                                                 reduction='none') for j in (1, 2)]
        trait_errors = torch.stack((squared[:, 0], *ce, squared[:, 3]), dim=1)
    trait_loss = (trait_errors * weights).mean()''')
        source = change(source, '                    pred = engine.forward(micro)\n                    loss, tl, sl = joint_loss(pred, target, raw, cfg, class_weights)', '''                    if cfg['org_lang_ce']:
                        pred, logits = engine.forward(micro, return_distribution=True)
                    else:
                        pred, logits = engine.forward(micro), None
                    loss, tl, sl = joint_loss(pred, target, raw, cfg, class_weights, logits)''')
        source = source.replace('Selesaikan ketiga kandidat', 'Selesaikan kedua resep')
    if role == 'prepare_e50':
        source = source.replace('15 fit CV baru + 1 refit terpilih; kontrol memakai kriteria E54 yang sama.',
                                '10 fit CV baru + 1 refit resep terpilih.')
        source = source.replace("'candidate','class_loss_ratios'", "'candidate','org_lang_ce','class_loss_ratios'")
    if role == 'cv_E50_01_ratio_150':
        source = source.replace('E54_01_ratio_150','E54_01_org_lang_ce')
    if cell['cell_type']=='code':
        compile(source, role, 'exec')
    cell['source'] = source.splitlines(keepends=True)
    if role:
        cell['metadata']['aes_multitrait_role'] = role.replace('E50','E54').replace('e50','e54').replace('ratio_150','org_lang_ce')
    cell['id'] = f'e54-{i:03}'
    cells.append(cell)

nb['cells'] = cells
fp = hashlib.sha256('\n'.join(''.join(c['source']) for c in cells if c['cell_type']=='code').encode()).hexdigest()
for cell in cells:
    cell['source'] = [line.replace(marker, fp) for line in cell['source']]
nb['metadata']['aes_standalone'] = {'code_sha256':fp,'experiment':'E54','parent_E50':old_hash}
nb['metadata']['colab']['name'] = name
notebook = nbformat.reads(json.dumps(nb), as_version=4)
nbformat.validate(notebook)
data = nbformat.writes(notebook) + '\n'
for folder in (notebooks, root / 'eksperimen/03_tiga_input_multi_trait/notebooks'):
    (folder / name).write_text(data, encoding='utf-8')
