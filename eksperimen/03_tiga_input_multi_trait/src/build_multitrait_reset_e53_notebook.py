"""Build E53: one combined recipe, gated concat with trait-specific routers."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = 'AES_Reset_E53_S3_Trait_Specific_Gated_Concat_GPU.ipynb'
GROUP = ROOT / 'eksperimen/03_tiga_input_multi_trait'

INTRO = '''# E53 · Gated concatenation + router khusus tiap trait

Satu konfigurasi gabungan, lima fold CV baru dan satu refit/test. Dua perubahan
dipakai bersama: fusion dinamis dan empat router independen (isi, organisasi,
kebahasaan, mekanik). Ini mengukur paket gabungan, bukan kontribusi terpisah
setiap perubahan. E51 weighted sudah dijalankan; hasil gated belum tersedia.

Fondasi arsitektur dan hyperparameter kontrol E48. Seleksi checkpoint memakai
macro QWK empat trait, tie-break RMSE relatif seperti kontrol E50/E51.
Dataset dan rubrik otomatis dari GitHub terpin, 2688 jawaban valid;
2148 development / 540 test, lima fold kelompok siswa dan duplikasi.
Maksimal 25 epoch, patience 5; head subtotal dan loss 0,50 tetap dilatih.

Untuk trait t: alpha_t = softmax(W_t [r_t; b] + bias_t).
Fusion = concat(2*alpha_t,R*r_t, 2*alpha_t,B*b), dimensi 1024.
Empat Linear(1024,2), total 8200 parameter baru. Inisialisasi nol menghasilkan
bobot 0,5 dan persis concat awal. LR mengikuti grup pooling_norm lama;
nilai aktual dicetak dan disimpan dalam riwayat. Tidak ada sweep mode/seed.

Hipotesis 1: bobot berdasarkan input lebih berguna daripada bobot global E51
yang hampir selalu 50:50. Hipotesis 2: router khusus trait mengurangi kompromi
antara kebutuhan isi dan tiga dimensi lainnya. Risiko: tambahan parameter
memperbesar overfit atau gate tetap mendekati 50:50. Audit per trait disimpan.

Acuan dari Excel: Wang & Yu (2025), Improving Prompt Generalization for
Cross-prompt Essay Trait Scoring from the Scoring-invariance Perspective,
Findings of EMNLP, DOI 10.18653/v1/2025.findings-emnlp.142.
https://aclanthology.org/2025.findings-emnlp.142/
Register mencatat routing per trait dari metadata/abstrak. Implementasi gate
dua encoder ini adalah adaptasi lokal, bukan replikasi rumus/angka paper.
Kuartil Q1–Q3 belum terverifikasi; akses ulang penerbit 403. Karena itu kode
ini kandidat eksploratif dan belum boleh disebut memenuhi filter indeks.

Evaluasi utama: metrik tiap trait dari pasangan skor guru/prediksi per jawaban,
lalu macro empat trait; RMSE relatif memakai lebar rentang 3/1/1/1.
Subtotal dan total100 siswa adalah tambahan. Test lama sudah pernah ditinjau,
hasil berikut eksploratif. Tidak ada cosine, LLM, consistency E52, atau HPO baru.
'''

HELPER = '''class EncoderConcat(nn.Module):
    """Four independent two-source gates; teacher scores never enter the router."""
    def __init__(self, mode):
        super().__init__()
        if mode != 'gated':
            raise ValueError('E53 hanya gated; tidak menjalankan weighted.')
        self.mode = mode
        self.routers = nn.ModuleList([nn.Linear(1024, 2) for _ in TRAITS])
        for router in self.routers:
            nn.init.zeros_(router.weight)
            nn.init.zeros_(router.bias)
        self.capture = False
        self.observations = []

    def forward(self, r, b, trait_index):
        alpha = self.routers[trait_index](torch.cat([r, b], dim=1)).softmax(1)
        if self.capture:
            self.observations.append((trait_index, alpha.detach().float().cpu()))
        return torch.cat([2 * alpha[:, :1] * r, 2 * alpha[:, 1:] * b], dim=1)

    def report(self):
        if not self.observations:
            raise ValueError('Audit fusion belum memiliki observasi.')
        all_alpha = torch.cat([a for _, a in self.observations])[:, 0]
        result = {'mode': self.mode, 'router_scope': 'per_trait',
                  'n_trait_vectors': len(all_alpha),
                  'alpha_R_mean': float(all_alpha.mean()),
                  'alpha_R_std': float(all_alpha.std(unbiased=False)),
                  'alpha_R_min': float(all_alpha.min()),
                  'alpha_R_max': float(all_alpha.max())}
        for index, (name, *_) in enumerate(TRAITS):
            values = torch.cat([a for t, a in self.observations if t == index])[:, 0]
            for key, value in [('mean', values.mean()), ('std', values.std(unbiased=False)),
                               ('min', values.min()), ('max', values.max())]:
                result[f'{name}_alpha_R_{key}'] = float(value)
        return result

'''


def build():
    n = json.loads((ROOT / 'notebooks/multitrait_reset/AES_Reset_E51_S3_Weighted_Gated_Concat_GPU.ipynb').read_text())
    old = n['metadata']['aes_standalone']['code_sha256']
    marker = '__E53_CODE_SHA256__'
    for i, cell in enumerate(n['cells']):
        s = ''.join(cell['source']).replace(old, marker).replace('E51', 'E53').replace('e51', 'e53')
        role = cell['metadata'].get('aes_multitrait_role', '')
        if i == 0:
            s = INTRO
        if role == 'e50_settings':
            s = s.replace("FUSION_MODE = 'weighted'  # pilih weighted ATAU gated; satu mode per run", "FUSION_MODE = 'gated'  # E53: gated dengan empat router khusus trait")
        if role == 'joint_models':
            s = HELPER + s[s.index('class SingleEncoderJoint'):]
        if role == 'e41_architecture_support':
            assert 'self.fusion_operator(r,projected)' in s
            s = s.replace('self.fusion_operator(r,projected)', 'self.fusion_operator(r, projected, index)')
        if role == 'e50_runtime':
            s = s.replace("'fusion_mode':FUSION_MODE,", "'fusion_mode':FUSION_MODE,'fusion_router_scope':'per_trait',")
            s = s.replace('"_"+FUSION_MODE', '"_gated_per_trait"')
        if role == 'prepare_e50':
            s = s.replace('if FUSION_MODE not in ("weighted","gated"):', 'if FUSION_MODE != "gated":')
        if cell['cell_type'] == 'markdown' and s.startswith('## Provenance'):
            s = '## Acuan dan batas interpretasi\n\n' + INTRO[INTRO.index('Acuan dari Excel:'):]
        cell['source'] = s.splitlines(keepends=True)
        cell['id'] = f'e53-{i:03}'
        if cell['cell_type'] == 'code':
            ast.parse(s)
            cell['outputs'] = []
            cell['execution_count'] = None
    fp = hashlib.sha256('\n'.join(''.join(c['source']) for c in n['cells'] if c['cell_type'] == 'code').encode()).hexdigest()
    for c in n['cells']:
        c['source'] = [line.replace(marker, fp) for line in c['source']]
    n['metadata']['aes_standalone'] = {'experiment': 'E53', 'code_sha256': fp, 'parent_E51': old}
    n['metadata']['colab']['name'] = NAME
    data = json.dumps(n, ensure_ascii=False, indent=1) + '\n'
    for folder in [ROOT / 'notebooks/multitrait_reset', GROUP / 'notebooks']:
        (folder / NAME).write_text(data)
    (GROUP / 'src' / Path(__file__).name).write_text(Path(__file__).read_text())


if __name__ == '__main__':
    build()
