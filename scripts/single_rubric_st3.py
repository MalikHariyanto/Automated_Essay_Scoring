"""ST3: S3-only refit, fixed duration from historical ST2 CV, horizon25.
Native Colab code; no CV/S1/S2 training. Student outputs remain private.
"""
# %% 01 · Import dan identitas
import os
os.environ['USE_TF'] = '0'
os.environ['USE_FLAX'] = '0'
os.environ['USE_TORCH'] = '1'
os.environ.setdefault('HF_HOME', str(__import__('pathlib').Path.cwd() / '.hf_st1'))
import sys, json, math, hashlib, random, warnings, re, unicodedata, zipfile, gc, shutil, time, html
from pathlib import Path
from dataclasses import dataclass
from collections import Counter
from urllib.request import Request, urlopen
from importlib.metadata import version
import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers.utils import import_utils
# Text encoders only; do not import optional image/TF binaries in Colab.
import_utils._torchvision_available = False
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from huggingface_hub import hf_hub_download
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import GroupShuffleSplit
from scipy.stats import pearsonr
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from tqdm.auto import tqdm
from IPython.display import display

SCENARIOS = ('S3',)
TOLERANCE_REFERENCE = {
 'title': 'A Unified Framework to Elicit Structured Feedback for Interpretable Multi-Trait Essay Scoring',
 'authors': 'Shihang Yang, Sanwoo Lee, Ningning Zhao, Yunfang Wu', 'year': 2026,
 'verified_scope': 'author repository: CFMS-34 dual 0–5 summed to 0–10; evaluator QWK/MSE; no verified 0.7 rule',
 'full_paper_read': False,
 'repo_commit': '933489269eb9dbf5f6f00f8e8be6ba0ccebc3dbb',
 'url': 'https://github.com/Atiyahsama/HiFTS/blob/933489269eb9dbf5f6f00f8e8be6ba0ccebc3dbb/hifts/metrics.py',
 'decision': 'Use user-prespecified raw-score tolerance ±0.7 as secondary, not exact correctness or literature standard.',
}

EXPERIMENT = 'ST3_S3_Refit_Horizon_25'
CODE_SHA256 = 'a08333039dd9ef034752983360d920e15584492c6cff1911dede078a59583a1e'
DATA_COMMIT = '8f1fd236b9b53dd08e0547914dc39bb1ab312e79'
GITHUB_ROOT = 'https://raw.githubusercontent.com/MalikHariyanto/Automated_Essay_Scoring/'
INPUTS = {
 'dataset': {'path': 'datasets/penelitian/Dataset_AES_4Sekolah.xlsx',
             'sha256': '9889f3e4046a87af89a2477648016fbf1ccb41051054cde45e55b152d4b341ad'},
 'rubric': {'path': 'eksperimen/03_tiga_input_multi_trait/rubrik/Rubrik_AES_Guru_E35.xlsx',
            'sha256': '5e36066dfa31d8b158bd54a14211046099ea752ef6f1156866f4c6a34ecf87e3'},
}
TRAIT_COLUMNS = ['Skor_Isi', 'Skor_Organisasi', 'Skor_Tata_Bahasa', 'Skor_Mekanik']
TRAIT_LIMITS = [4, 2, 2, 2]
CFG = {
 'score_min': 0, 'score_max': 10, 'epochs': 25, 'folds': 5, 'patience': 5,
 'seed': 42, 'split_seed': 2026, 'effective_batch': 8, 'micro_batch': 1,
 's3_encoder_lr': 5e-6, 'projection_lr': 1e-4, 's3_mlp_lr': 1e-4,
 's3_layers_lr': 1e-4, 'scalar_mix_lr': 1e-4,
 'weight_decay': .01, 'warmup_ratio': .10, 'gradient_clip': 1.,
 's3_sequence_hidden': 64, 'pooling_attention_hidden': 64,
 'scalar_mix_layers': 4, 'scalar_mix_gamma_init': 1., 's3_mlp_dropout': .1,
 'roberta_max_length': 512, 'roberta_overlap': 128,
 'bge_max_length': 1024, 'bge_overlap': 128,
 'context_max_tokens': 192, 'question_max_tokens': 64, 'input_format': 'single_sequence',
 'rubric_attention_hidden': 128,
 'roberta': {'checkpoint': 'flax-community/indonesian-roberta-base',
             'revision': 'cc5ecee7de8532880ad08d802292a6f42865bc83'},
 'bge': {'checkpoint': 'BAAI/bge-m3', 'revision': '5617a9f61b028005a4858fdac845db406aefb181'},
 'target_column': 'Skor_Total', 'target_kind': 'teacher_subtotal_per_answer_not_independent_holistic',
 'recipe': 'E43_single_trait_comparison_with_existing_rubric',
 'tolerance_points': .7, 'tolerance_basis': 'user_prespecified_operational_not_paper_standard',
 'show_progress': True,
 'gradient_checkpointing': True,
}

# %% 02 · Unduhan GitHub dan penyimpanan atomik

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.pending')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temp.replace(path)


def download_inputs(root):
    folder = Path(root)/'inputs'; folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for kind, spec in INPUTS.items():
        path = folder/Path(spec['path']).name
        if not path.exists() or digest(path) != spec['sha256']:
            temp = path.with_suffix('.download')
            url = GITHUB_ROOT+DATA_COMMIT+'/'+spec['path']
            for attempt in range(3):
                try:
                    print('Unduh GitHub:', path.name, flush=True)
                    with urlopen(Request(url, headers={'User-Agent': 'AES-ST2'}), timeout=120) as src, temp.open('wb') as dst:
                        shutil.copyfileobj(src, dst)
                    if digest(temp) != spec['sha256']:
                        raise ValueError('Checksum GitHub tidak cocok: '+path.name)
                    temp.replace(path); break
                except Exception:
                    temp.unlink(missing_ok=True)
                    if attempt == 2: raise
                    time.sleep(attempt+1)
        paths[kind] = path
    return paths

# %% 03 · Helper token, pooling dan metrik warisan E43
def clean(text, normalize_punctuation=False):
    text = unicodedata.normalize('NFC', text).replace('\r\n','\n').replace('\r','\n')
    text = ''.join(c for c in text if c in '\n\t' or unicodedata.category(c) != 'Cc')
    if normalize_punctuation:
        text = text.translate(str.maketrans({'“':'"','”':'"','‘':"'",'’':"'",'–':'-','—':'-'})).replace('…','...')
    return text

@dataclass
class Bundle:
    rows: list
    y: np.ndarray
    groups: np.ndarray
    source_sha256: str
    summary: dict

    @property
    def texts(self):
        return [r['text'] for r in self.rows]

def contexts_from_bundle(bundle):
    """Ambil soal/referensi tanpa membaca target skor guru."""
    contexts = []
    for row in bundle.rows:
        question, reference = row.get('question'), row.get('reference')
        if not isinstance(question, str) or not question.strip():
            raise ValueError('Context pair memerlukan soal yang tidak kosong.')
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError('Context pair memerlukan jawaban referensi yang tidak kosong.')
        contexts.append((clean(question), clean(reference)))
    return contexts

def content_windows(text, tokenizer, maximum=512, overlap=128):
    capacity = maximum - tokenizer.num_special_tokens_to_add(pair=False)
    if not 0 <= overlap < capacity: raise ValueError('Overlap harus lebih kecil dari content capacity')
    # Tokenizer mengubah teks menjadi ID subword, bukan menghitung skor.
    ids = tokenizer.encode(text, add_special_tokens=False)
    starts = [0]
    while starts[-1]+capacity < len(ids): starts.append(starts[-1]+capacity-overlap)
    chunks=[]
    for start in starts:
        content=ids[start:start+capacity]
        prepared=tokenizer.prepare_for_model(content, add_special_tokens=True, truncation=False,
                                             return_attention_mask=True, return_token_type_ids=False)
        assert len(prepared['input_ids']) <= maximum
        chunks.append(dict(prepared))
    return chunks, {'content_tokens':len(ids),'capacity':capacity,'stride':capacity-overlap,
                    'starts':starts,'windows':len(chunks)}

def mean_by_essay(cls, mapping, n):
    sums=cls.new_zeros((n,cls.shape[-1])).index_add(0,mapping,cls)
    counts=cls.new_zeros(n).index_add(0,mapping,cls.new_ones(len(mapping)))
    if (counts==0).any(): raise ValueError('Esai tanpa window')
    return sums / counts[:,None]

def context_token_ids(context, tokenizer, cfg):
    """Sisakan anggaran untuk soal dan referensi sekaligus."""
    if not isinstance(context, (tuple, list)) or len(context) != 2:
        raise ValueError('Konteks harus pasangan (soal, jawaban referensi).')
    question, reference = context
    if not all(isinstance(t, str) and t.strip() for t in context):
        raise ValueError('Isi soal dan jawaban referensi sebelum memprediksi.')
    limit, qlimit = cfg['context_max_tokens'], cfg['question_max_tokens']
    if not 1 <= qlimit < limit:
        raise ValueError('Anggaran token soal harus lebih kecil daripada konteks.')
    # Prefix menjadi bagian input; nilai guru tidak pernah dimasukkan.
    qids = tokenizer.encode('Soal: '+question, add_special_tokens=False)
    rids = tokenizer.encode('\nJawaban referensi: '+reference, add_special_tokens=False)
    question_kept = qids[:qlimit]
    reference_kept = rids[:limit-len(question_kept)]
    return question_kept+reference_kept, {
        'question_tokens': len(qids), 'question_kept': len(question_kept),
        'reference_tokens': len(rids), 'reference_kept': len(reference_kept),
        'question_truncated': len(question_kept) < len(qids),
        'reference_truncated': len(reference_kept) < len(rids),
        'context_tokens_kept': len(question_kept)+len(reference_kept),
    }

def reference_context_positions(context, tok, cfg, info):
    """Posisi isi referensi dari offset karakter; ID token berulang tidak ditebak."""
    prefix = '\nJawaban referensi: '
    text = prefix + context[1]
    try:
        aligned = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    except NotImplementedError:
        # RoBERTa training tetap slow seperti E26; fast hanya membaca offset.
        if not hasattr(tok, '_aes_reference_fast'):
            spec = cfg['roberta']
            tok._aes_reference_fast = AutoTokenizer.from_pretrained(
                spec['checkpoint'], revision=spec['revision'], use_fast=True)
        aligned = tok._aes_reference_fast(text, add_special_tokens=False, return_offsets_mapping=True)
    original = tok.encode(text, add_special_tokens=False)
    if list(aligned['input_ids']) != original or len(aligned['offset_mapping']) != len(original):
        raise ValueError('ID/offset tokenizer referensi tidak identik; posisi tidak ditebak.')
    positions = []
    for index, (start, end) in enumerate(aligned['offset_mapping'][:info['reference_kept']]):
        if not 0 <= start <= end <= len(text):
            raise ValueError('Offset tokenizer referensi tidak sah.')
        # Token yang mencakup teks isi diperbolehkan; token prefix/spasi saja dikecualikan.
        if end > len(prefix) and text[max(start, len(prefix)):end].strip():
            positions.append(info['question_kept'] + index)
    if not positions:
        raise ValueError('Isi referensi habis oleh truncation/prefix. Tambah anggaran konteks sebelum training.')
    return positions

def pair_content_windows(text, context, tokenizer, maximum=512, overlap=128, cfg=None):
    """Informasi dan window sama; E22 menambah separator resmi pasangan."""
    if cfg is None or cfg.get('input_format') not in ('single_sequence', 'context_pair'):
        raise ValueError('Pilih format input E21 atau E22 sebelum tokenisasi.')
    context_ids, context_info = context_token_ids(context, tokenizer, cfg)
    reference_positions = reference_context_positions(context, tokenizer, cfg, context_info)
    context_layout = [-1]*len(context_ids)
    for position in reference_positions:context_layout[position] = -4
    ids = tokenizer.encode(text, add_special_tokens=False)
    answer_prefix = tokenizer.encode('\nJawaban siswa:\n', add_special_tokens=False)
    if not ids:
        raise ValueError('Jawaban tidak menghasilkan token.')
    paired = cfg['input_format'] == 'context_pair'
    specials = tokenizer.num_special_tokens_to_add(pair=paired)
    # Cadangkan overhead terbesar untuk KEDUA eksperimen. Starts/cakupan sama.
    reserved = max(tokenizer.num_special_tokens_to_add(pair=False),
                   tokenizer.num_special_tokens_to_add(pair=True))
    capacity = maximum-len(context_ids)-len(answer_prefix)-reserved
    if not 0 <= overlap < capacity:
        raise ValueError('Konteks dan penanda jawaban menyisakan kapasitas di bawah overlap.')
    starts = [0]
    while starts[-1]+capacity < len(ids):
        starts.append(starts[-1]+capacity-overlap)
    chunks, answer_positions, reference_window_positions, segments = [], [], [], []
    for start in starts:
        answer = ids[start:start+capacity]
        second = answer_prefix+answer
        if paired:
            prepared = tokenizer.build_inputs_with_special_tokens(context_ids, second)
            layout = tokenizer.build_inputs_with_special_tokens(context_layout,
                     [-3]*len(answer_prefix)+[-2]*len(answer))
        else:
            prepared = tokenizer.build_inputs_with_special_tokens(context_ids+second)
            layout = tokenizer.build_inputs_with_special_tokens(
                     context_layout+[-3]*len(answer_prefix)+[-2]*len(answer))
        positions = [i for i, value in enumerate(layout) if value == -2]
        if (len(prepared) != len(layout) or len(prepared) > maximum
                or len(prepared)-len(context_ids)-len(second) != specials
                or [prepared[i] for i in positions] != answer):
            raise ValueError('Template tokenizer tidak konsisten dengan format input.')
        chunks.append({'input_ids':prepared, 'attention_mask':[1]*len(prepared)})
        answer_positions.append(positions)
        reference_window_positions.append([i for i, value in enumerate(layout) if value == -4])
        segments.append(['Soal/referensi' if v == -1 else 'Jawaban siswa' if v == -2
                         else 'Penanda jawaban' if v == -3 else 'Isi referensi' if v == -4 else 'Token khusus' for v in layout])
    stats = {**context_info, 'input_format':cfg['input_format'], 'content_tokens':len(ids),
             'capacity':capacity, 'stride':capacity-overlap, 'starts':starts,
             'windows':len(chunks), 'pair_special_tokens':specials,
             'reserved_special_tokens':reserved, 'answer_prefix_tokens':len(answer_prefix),
             'answer_positions':answer_positions, 'reference_positions':reference_window_positions,
             'reference_content_kept':len(reference_positions), 'segments':segments, 'answer_tokens_uncovered':0}
    return chunks, stats

def pair_batch_windows(texts, contexts, tokenizer, device='cpu', maximum=512, overlap=128, cfg=None):
    """Susun batch pasangan tanpa menukar konteks antarjawaban."""
    if len(texts) != len(contexts) or not texts:
        raise ValueError('Jumlah konteks harus sama dengan jumlah jawaban.')
    chunks, mapping, stats = [], [], []
    for index, (text, context) in enumerate(zip(texts, contexts)):
        values, detail = pair_content_windows(text, context, tokenizer, maximum, overlap, cfg)
        chunks.extend(values)
        mapping.extend([index]*len(values))
        stats.append(detail)
    batch = tokenizer.pad(chunks, padding=True, return_tensors='pt')
    return {key: value.to(device) for key, value in batch.items()}, torch.tensor(mapping, device=device), stats

def answer_token_mask(windows, mapping, details, padding_side='right'):
    """Mask posisi respons saja; konteks/prefix/special/padding tidak dipool."""
    valid = windows['attention_mask'].bool()
    mask = torch.zeros_like(valid)
    flat = [(essay, positions) for essay, info in enumerate(details)
            for positions in info['answer_positions']]
    if len(flat) != len(valid) or padding_side not in ('left', 'right'):
        raise ValueError('Pemetaan window/posisi jawaban tidak cocok.')
    for window, (essay, positions) in enumerate(flat):
        if int(mapping[window]) != essay or not positions:
            raise ValueError('Window harus berisi token jawaban dari esai yang benar.')
        offset = valid.shape[1] - int(valid[window].sum()) if padding_side == 'left' else 0
        indices = torch.tensor(positions, dtype=torch.long, device=valid.device) + offset
        if int(indices.min()) < 0 or int(indices.max()) >= valid.shape[1]:
            raise ValueError('Posisi token jawaban keluar dari window.')
        if not bool(valid[window, indices].all()):
            raise ValueError('Token padding tidak boleh menjadi token jawaban.')
        mask[window, indices] = True
    return mask

def check_answer_pool_inputs(hidden, mask):
    if (hidden.ndim != 3 or mask is None or mask.dtype != torch.bool
            or tuple(mask.shape) != tuple(hidden.shape[:2])
            or mask.device != hidden.device):
        raise ValueError('Pooling memerlukan hidden [window,token,768] dan mask jawaban boolean.')
    if not bool(mask.any(dim=1).all()):
        raise ValueError('Setiap window harus memiliki minimal satu token jawaban.')

class AnswerBiGRUAttention(nn.Module):
    """E26: urutan token -> BiGRU -> attention atas semua output -> proyeksi768."""
    def __init__(self, hidden_size=64, attention_hidden_size=64):
        super().__init__()
        self.gru = nn.GRU(768, hidden_size, batch_first=True, bidirectional=True)
        self.attention_hidden = nn.Linear(2*hidden_size, attention_hidden_size)
        self.attention_score = nn.Linear(attention_hidden_size, 1, bias=False)
        self.output = nn.Linear(2*hidden_size, 768)
        self.last_weights = None
        self.last_summary = None

    def forward(self, hidden, mask):
        check_answer_pool_inputs(hidden, mask)
        sequences = [row[keep] for row, keep in zip(hidden, mask)]
        lengths = torch.tensor([len(row) for row in sequences], dtype=torch.long)
        padded = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
        packed = torch.nn.utils.rnn.pack_padded_sequence(padded, lengths, batch_first=True, enforce_sorted=False)
        packed_outputs, _ = self.gru(packed)
        outputs, _ = torch.nn.utils.rnn.pad_packed_sequence(packed_outputs, batch_first=True)
        valid = torch.arange(outputs.shape[1], device=outputs.device)[None] < lengths.to(outputs.device)[:,None]
        scores = self.attention_score(torch.tanh(self.attention_hidden(outputs))).squeeze(-1).float()
        weights = torch.softmax(scores.masked_fill(~valid, -torch.inf), dim=1)
        summary = (weights.unsqueeze(-1)*outputs.float()).sum(1).to(outputs.dtype)
        # Pemetaan balik bobot ke posisi token asli, supaya Excel tidak menggeser konteks/padding.
        self.last_weights = torch.zeros_like(mask, dtype=torch.float32).masked_scatter(mask, weights[valid]).detach()
        self.last_summary = summary.detach()
        return self.output(summary)

def reference_token_mask(windows, mapping, details, padding_side='right'):
    """Pemetaan posisi referensi memakai offset padding yang sama dengan respons."""
    converted = [{**info, 'answer_positions': info['reference_positions']} for info in details]
    return answer_token_mask(windows, mapping, converted, padding_side)

class AnswerBiGRUCoAttentionMeanPool(AnswerBiGRUAttention):
    """E43: BiGRU + co-attention respons–referensi, lalu masked mean token matching128."""
    def __init__(self, hidden_size=64, attention_hidden_size=64):
        super().__init__(hidden_size, attention_hidden_size)
        dim = 2 * hidden_size
        # Sesudah layer acuan: inisialisasi BiGRU/attention/output E26 tetap sama.
        self.reference_projection = nn.Linear(768, dim)
        self.matching_projection = nn.Linear(5 * dim, dim)
        self.capture_alignment = False
        self.last_cross_attention = None
        self.last_reference_weights = None
        self.last_weights = None
        self.last_response_coattention_weights = None
        # Semua bobot bersama dibuat dengan urutan RNG E42 yang sama.
        # Dua layer skor pooling acuan kemudian dihapus; tidak ada parameter attention pooling yang dilatih.
        del self.attention_hidden
        del self.attention_score

    def forward(self, hidden, mask, reference_mask):
        check_answer_pool_inputs(hidden, mask)
        check_answer_pool_inputs(hidden, reference_mask)
        if bool((mask & reference_mask).any()):
            raise ValueError('Mask respons dan referensi harus terpisah.')
        responses = [row[keep] for row, keep in zip(hidden, mask)]
        references = [row[keep] for row, keep in zip(hidden, reference_mask)]
        lengths = torch.tensor([len(row) for row in responses], dtype=torch.long)
        ref_lengths = torch.tensor([len(row) for row in references], dtype=torch.long)
        padded = torch.nn.utils.rnn.pad_sequence(responses, batch_first=True)
        packed = torch.nn.utils.rnn.pack_padded_sequence(padded, lengths, batch_first=True, enforce_sorted=False)
        packed_outputs, _ = self.gru(packed)
        response, _ = torch.nn.utils.rnn.pad_packed_sequence(packed_outputs, batch_first=True)
        reference = self.reference_projection(torch.nn.utils.rnn.pad_sequence(references, batch_first=True))
        valid = torch.arange(response.shape[1], device=hidden.device)[None] < lengths.to(hidden.device)[:, None]
        ref_valid = torch.arange(reference.shape[1], device=hidden.device)[None] < ref_lengths.to(hidden.device)[:, None]
        # Softmax/produk skor FP32 juga saat encoder memakai AMP. Kedua urutan punya >=1 token.
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            response32, reference32 = response.float(), reference.float()
            scores = torch.bmm(response32, reference32.transpose(1, 2)) / math.sqrt(response.shape[-1])
            a_to_r = torch.softmax(scores.masked_fill(~ref_valid[:, None, :], -torch.inf), dim=-1)
            a_to_r = a_to_r.masked_fill(~valid[:, :, None], 0.)
            r_to_a = torch.softmax(scores.transpose(1, 2).masked_fill(~valid[:, None, :], -torch.inf), dim=-1)
            r_to_a = r_to_a.masked_fill(~ref_valid[:, :, None], 0.)
            aligned_reference = torch.bmm(a_to_r, reference32)
            # Jalur balik respons→referensi→respons; bukan attention atas satu vektor BGE.
            round_trip = torch.bmm(a_to_r, torch.bmm(r_to_a, response32))
            matching = torch.cat([response32, aligned_reference, response32 - aligned_reference,
                                  response32 * aligned_reference, round_trip], dim=-1)
        matched = torch.tanh(self.matching_projection(matching.to(response.dtype)))
        # Setiap token matching yang valid mendapat bobot 1/N.
        # Padding berbobot 0; mean ini merangkum token dalam satu window.
        pooling_weights = valid.float() / lengths.to(hidden.device).unsqueeze(1)
        summary = (pooling_weights.unsqueeze(-1) * matched.float()).sum(1).to(response.dtype)
        self.last_weights = torch.zeros_like(mask, dtype=torch.float32).masked_scatter(mask, pooling_weights[valid]).detach()
        # Rata-rata bobot arah referensi→respons untuk inspeksi, terpisah dari pooling.
        response_importance = r_to_a.sum(1) / ref_lengths.to(hidden.device)[:, None]
        self.last_response_coattention_weights = torch.zeros_like(mask, dtype=torch.float32).masked_scatter(
            mask, response_importance[valid]).detach()
        self.last_summary = summary.detach()
        reference_importance = a_to_r.sum(1) / lengths.to(hidden.device)[:, None]
        self.last_reference_weights = torch.zeros_like(reference_mask, dtype=torch.float32).masked_scatter(
            reference_mask, reference_importance[ref_valid]).detach()
        # Matriks hanya ditahan untuk ekspor inspeksi, bukan graph training atau seluruh dataset.
        self.last_cross_attention = a_to_r.detach() if self.capture_alignment else None
        return self.output(summary)

class ScalarMix(nn.Module):
    """Campurkan k layer Transformer terakhir dengan bobot global yang dipelajari."""
    def __init__(self, number_of_layers=4, gamma_initial=1.0):
        super().__init__()
        if type(number_of_layers) is not int or number_of_layers < 1:
            raise ValueError('Jumlah layer Scalar Mix harus bilangan bulat positif.')
        self.number_of_layers = number_of_layers
        # Empat logit nol memberi bobot0.25; gamma awal1 mempertahankan keluaran awal E41.
        self.logits = nn.Parameter(torch.zeros(number_of_layers))
        self.gamma = nn.Parameter(torch.full((1,), float(gamma_initial)))
        self.capture_stats = False

    def weights(self):
        return torch.softmax(self.logits, dim=0)

    def forward(self, hidden_states, attention_mask=None):
        # hidden_states[0] adalah embeddings; hanya keluaran layer Transformer dipilih.
        if hidden_states is None or len(hidden_states)-1 < self.number_of_layers:
            raise ValueError('Encoder tidak menyediakan cukup layer Transformer untuk Scalar Mix.')
        selected = hidden_states[-self.number_of_layers:]
        if any(value.shape != selected[0].shape for value in selected):
            raise ValueError('Semua tensor layer Scalar Mix harus mempunyai shape yang sama.')
        weights = self.weights().to(dtype=selected[0].dtype)
        # Penjumlahan bertahap menghindari stack tambahan [4,batch,token,768].
        mixed = torch.zeros_like(selected[0])
        for weight, value in zip(weights, selected):
            mixed = mixed + weight * value
        scaled = self.gamma.to(dtype=mixed.dtype) * mixed
        # Statistik hanya saat inspeksi fitur, tanpa graph gradien atau sinkronisasi CPU tiap train step.
        if self.capture_stats:
            with torch.no_grad():
                valid = attention_mask.bool() if attention_mask is not None else torch.ones_like(mixed[..., 0], dtype=torch.bool)
                counts = valid.sum(1).clamp_min(1)
                def average_norm(value):
                    return ((value.float().norm(dim=-1)*valid).sum(1)/counts).unsqueeze(1)
                self.norm_before = average_norm(mixed)
                self.norm_after = average_norm(scaled)
                self.norm_last_layer = average_norm(hidden_states[-1])
        return scaled

    def report(self, encoder_layers):
        weights = self.weights().detach().float().cpu().tolist()
        logits = self.logits.detach().float().cpu().tolist()
        start = encoder_layers-self.number_of_layers
        return [{'Indeks Layer RoBERTa': start+i, 'Layer ke-': start+i+1,
                 'Logit': logits[i], 'Bobot Softmax': weights[i],
                 'Bobot Awal': 1/self.number_of_layers, 'Gamma': float(self.gamma.detach().cpu().item())}
                for i in range(self.number_of_layers)]

def gwet_ac2(teacher, predicted, categories):
    a=np.asarray(teacher);b=np.asarray(predicted);c=np.asarray(categories,dtype=float)
    if len(a)!=len(b) or len(a)<2: raise ValueError('AC2 perlu minimal dua pasangan')
    if not np.isin(a,c).all() or not np.isin(b,c).all(): raise ValueError('Kategori AC2 tidak sah')
    q=len(c); weights=1-((c[:,None]-c[None,:])/(c.max()-c.min()))**2
    ai=np.searchsorted(c,a); bi=np.searchsorted(c,b)
    pa=weights[ai,bi].mean()
    pi=(np.bincount(ai,minlength=q)+np.bincount(bi,minlength=q))/(2*len(a))
    pe=weights.sum()*np.sum(pi*(1-pi))/(q*(q-1))
    return float((pa-pe)/(1-pe))

def metrics(teacher, prediction, cfg):
    y, p = np.asarray(teacher, dtype=float), np.asarray(prediction, dtype=float)
    if y.ndim != 1 or y.shape != p.shape or len(y) == 0:
        raise ValueError('Metrik satu skor memerlukan dua vektor [N] yang sama dan tidak kosong.')
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('Label/prediksi tidak finite.')
    cats = np.arange(cfg['score_min'], cfg['score_max']+1)
    if not np.isin(y, cats).all():
        raise ValueError('Skor guru harus kategori integer pada rentang yang dinyatakan.')
    # Buat SALINAN skor sah untuk agreement; prediksi mentah tetap utuh.
    clipped = np.clip(p, cfg['score_min'], cfg['score_max'])
    # Tie .5 memilih kategori lebih rendah, sama dengan kontrak konversi proyek.
    ordinal = cats[np.abs(clipped[:, None]-cats[None, :]).argmin(axis=1)]
    result = {'RMSE': float(np.sqrt(np.mean((y-p)**2))), 'Pearson': None,
              'QWK': None, 'AC2': None, 'undefined_reasons': {},
              'out_of_range_fraction': float(np.mean((p < cats[0]) | (p > cats[-1])))}
    if len(y) > 1 and np.ptp(y) > 0 and np.ptp(p) > 0:
        result['Pearson'] = float(pearsonr(y, p).statistic)
    else:
        result['undefined_reasons']['Pearson'] = 'Perlu minimal dua pasangan dan kedua vektor tidak konstan.'
    if len(y) > 1:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            # QWK memakai jarak kategori kuadratik, bukan vektor embedding.
            qwk = cohen_kappa_score(y, ordinal, labels=cats, weights='quadratic')
        if np.isfinite(qwk):
            result['QWK'] = float(qwk)
        else:
            result['undefined_reasons']['QWK'] = 'Expected disagreement nol; undefined, bukan nol.'
        # AC2 memakai kategori yang sama dengan QWK dan koreksi peluang berbeda.
        result['AC2'] = gwet_ac2(y, ordinal, cats)
    else:
        result['undefined_reasons'].update(QWK='Perlu minimal dua pasangan.', AC2='Perlu minimal dua pasangan.')
    return result

def optimizer_groups(model, cfg):
    """Lima kelompok optimizer S3; semua parameter trainable tercakup tepat sekali."""
    buckets = {'roberta': [], 'projection': [], 'head': [], 'pooling_norm': [], 'scalar_mix': []}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith('roberta.'):
            group = 'roberta'
        elif name.startswith('scalar_mix.'):
            group = 'scalar_mix'
        elif name.startswith('projection.'):
            group = 'projection'
        elif name.startswith('head.'):
            group = 'head'
        else:
            group = 'pooling_norm'
        buckets[group].append(parameter)
    rates = {'roberta': cfg['s3_encoder_lr'],
             'projection': cfg['projection_lr'],
             'head': cfg['s3_mlp_lr'],
             'pooling_norm': cfg['s3_layers_lr'], 'scalar_mix': cfg['scalar_mix_lr']}
    result = [{'name': name, 'params': params, 'lr': rates[name]} for name, params in buckets.items() if params]
    ids = [id(p) for group in result for p in group['params']]
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if len(ids) != len(set(ids)) or set(ids) != expected:
        raise ValueError('Optimizer harus mencakup setiap parameter trainable tepat sekali.')
    return result

# %% 04 · Dataset terbaru dan rubrik existing

def read_data(path):
    if digest(path) != INPUTS['dataset']['sha256']: raise ValueError('Dataset berubah.')
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        values = iter(book['Sheet1'].values); header = list(next(values))
        required = ['ID_Jawaban', 'ID_Siswa', 'Nama Sekolah', 'No_Soal', 'Pertanyaan',
                    'Kunci_Jawaban', 'Jawaban', 'Skor_Total', *TRAIT_COLUMNS]
        if any(header.count(k) != 1 for k in required): raise ValueError('Header wajib hilang/duplikat.')
        records = [dict(zip(header, row)) for row in values if any(x is not None for x in row)]
    finally: book.close()
    rows, scores, excluded, seen, ids = [], [], [], set(), set()
    for pos, r in enumerate(records, 2):
        label = [r[k] for k in TRAIT_COLUMNS]
        if any(isinstance(x, bool) or not isinstance(x, (int,float)) or not math.isfinite(x)
               or int(x) != x or not 0 <= x <= hi for x, hi in zip(label, TRAIT_LIMITS)):
            raise ValueError('Skor sumber di luar rubrik/integer: baris '+str(pos))
        if isinstance(r['Skor_Total'], bool) or not isinstance(r['Skor_Total'], (int,float)) or sum(label) != r['Skor_Total']:
            raise ValueError('Skor_Total tidak sama dengan jumlah empat skor guru.')
        if r['ID_Jawaban'] in ids: raise ValueError('ID jawaban duplikat.')
        ids.add(r['ID_Jawaban'])
        if any(x == 0 for x in label):
            excluded.append({'row_id': r['ID_Jawaban'], 'source_row': pos,
                             'question_no': str(r['No_Soal']), 'question': r['Pertanyaan'],
                             'reference': r['Kunci_Jawaban'], 'answer': r['Jawaban'],
                             'teacher_subtotal': float(r['Skor_Total']),
                             'reason': 'zero_pending_excluded_same_scope_as_E48'})
            continue  # Bukan aturan bahwa nol selalu invalid; dua nol sumber masih pending.
        key = (r['ID_Siswa'], r['No_Soal'])
        if key in seen: raise ValueError('Siswa/soal duplikat.')
        seen.add(key)
        if any(not isinstance(r[k], str) or not r[k].strip() for k in ['Pertanyaan','Kunci_Jawaban','Jawaban']):
            raise ValueError('Tiga teks wajib terisi.')
        rows.append({'row_id': r['ID_Jawaban'], 'student': r['ID_Siswa'],
                     'school': r['Nama Sekolah'], 'response_number': str(r['No_Soal']),
                     'source_row': pos, 'question': clean(r['Pertanyaan']),
                     'reference': clean(r['Kunci_Jawaban']), 'text': clean(r['Jawaban']),
                     'raw_text': r['Jawaban']})
        scores.append(float(r['Skor_Total']))
    # Grouping identik E48: sambungkan siswa dan duplikat teks lintas siswa.
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    students, texts = {}, {}
    for i, r in enumerate(rows):
        for lookup, key in [(students,r['student']), (texts,' '.join(r['text'].casefold().split()))]:
            if key in lookup: parent[find(lookup[key])] = find(i)
            lookup[key] = i
    roots = {root:i for i,root in enumerate(sorted({find(i) for i in range(len(rows))}))}
    groups = np.array([roots[find(i)] for i in range(len(rows))])
    summary = {'before': len(records), 'retained': len(rows), 'students': len(students),
               'excluded': excluded, 'connected_groups': len(roots),
               'target': 'Skor_Total per jawaban, bukan Total_per_Siswa',
               'full_rubric_range': [0,10], 'active_training_scope': [4,10],
               'normalization_primary_span': 10, 'active_scope_span_for_separate_diagnostic': 6}
    if (len(records),len(rows),len(students),len(excluded)) != (2690,2688,269,2):
        raise ValueError('Cakupan data berubah; audit dahulu, jangan memotong otomatis.')
    return Bundle(rows,np.array(scores,dtype=np.float32),groups,digest(path),summary)


def read_rubric(path):
    if digest(path) != INPUTS['rubric']['sha256']: raise ValueError('Rubrik berubah.')
    book = load_workbook(path,read_only=True,data_only=True)
    try:
        values = iter(book['Rubrik'].values)
        if tuple(next(values)) != ('Aspek','Skor','Deskriptor'): raise ValueError('Header rubrik tidak cocok.')
        records = [dict(zip(['Aspek','Skor','Deskriptor'], row)) for row in values if any(x is not None for x in row)]
    finally: book.close()
    expected = {(a,n) for a,m in [('isi',4),('organisasi',2),('kebahasaan',2),('mekanik',2)] for n in range(m+1)}
    if len(records)!=14 or {(r['Aspek'],r['Skor']) for r in records}!=expected:
        raise ValueError('Empat aspek/14 deskriptor rubrik tidak cocok.')
    if any(not isinstance(r['Deskriptor'],str) or not r['Deskriptor'].strip() for r in records):
        raise ValueError('Deskriptor kosong.')
    # Semua level disertakan, tanpa memilih deskriptor berdasarkan label siswa.
    text = '\n'.join(f"{r['Aspek']} | skor {r['Skor']}: {r['Deskriptor']}" for r in records)
    return records, text

# %% 05 · Partisi lama untuk pembuktian split, tanpa training CV

def make_split(bundle, cfg):
    indices = np.arange(len(bundle.rows))
    dev,test = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=cfg['split_seed']).split(indices,groups=bundle.groups))
    rng = np.random.default_rng(cfg['split_seed']); groups = np.unique(bundle.groups[dev]); rng.shuffle(groups)
    groups = sorted(groups,key=lambda g:-int(np.sum(bundle.groups[dev]==g)))
    if len(groups)<cfg['folds']: raise ValueError('Kelompok development kurang.')
    buckets,sizes = [[] for _ in range(cfg['folds'])],[0]*cfg['folds']
    for group in groups:
        f = int(np.argmin(sizes)); buckets[f].append(int(group)); sizes[f]+=int(np.sum(bundle.groups[dev]==group))
    folds=[]
    for bucket in buckets:
        val = dev[np.isin(bundle.groups[dev],bucket)]; train = dev[~np.isin(bundle.groups[dev],bucket)]
        if set(bundle.groups[train])&set(bundle.groups[val]): raise ValueError('Kebocoran fold.')
        folds.append({'train':train.tolist(),'validation':val.tolist()})
    if set(bundle.groups[dev])&set(bundle.groups[test]): raise ValueError('Kebocoran holdout.')
    if sorted(i for f in folds for i in f['validation'])!=sorted(dev.tolist()): raise ValueError('OOF tidak lengkap.')
    result = {'seed':cfg['split_seed'],'development':dev.tolist(),'test':test.tolist(),'folds':folds,
              'row_ids':[r['row_id'] for r in bundle.rows],'groups':bundle.groups.tolist()}
    result['split_sha256']=identity(result)
    return result

# %% 06 · Tokenizer aman dan preflight sebelum encoding/training

def device_name():
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def release():
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()


def tokenizer(cfg, role):
    spec=cfg[role]
    if role=='bge':
        # Gunakan fast tokenizer JSON langsung: tidak mengimpor converter SentencePiece/Protobuf.
        asset=hf_hub_download(spec['checkpoint'],'tokenizer.json',revision=spec['revision'])
        return AutoTokenizer.from_pretrained(spec['checkpoint'],revision=spec['revision'],
                    use_fast=True, tokenizer_file=asset, from_slow=False)
    return AutoTokenizer.from_pretrained(spec['checkpoint'],revision=spec['revision'],use_fast=False)


def encoder(cfg,role):
    model=AutoModel.from_pretrained(**{'pretrained_model_name_or_path':cfg[role]['checkpoint'],
                'revision':cfg[role]['revision'],'add_pooling_layer':False})
    if model.config.hidden_size != (768 if role=='roberta' else 1024): raise ValueError('Dimensi encoder salah.')
    model.requires_grad_(role=='roberta')
    if role=='roberta' and cfg['gradient_checkpointing']:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    return model


def preflight(bundle,cfg,tokens):
    checks=[]
    for role,tok in tokens.items():
        for index,row in enumerate(bundle.rows):
            chunks,info=pair_content_windows(row['text'],(row['question'],row['reference']),tok,
                        cfg[role+'_max_length'],cfg[role+'_overlap'],cfg)
            # Audit coverage riil berdasarkan intervals, bukan field konstan.
            size=len(tok.encode(row['text'],add_special_tokens=False)); covered=np.zeros(size,dtype=bool)
            for start,positions in zip(info['starts'],info['answer_positions']): covered[start:start+len(positions)]=True
            if not covered.all() or info['question_truncated'] or info['reference_truncated']:
                raise ValueError('Konteks/jawaban tidak utuh; periksa sebelum training: '+row['row_id'])
            checks.append({'role':role,'row_id':row['row_id'],'windows':len(chunks),
                           'answer_tokens':size,'uncovered':int((~covered).sum()),
                           'context_tokens':info['context_tokens_kept']})
        print('Preflight',role,':',len(bundle.rows),'jawaban utuh.',flush=True)
    return checks

# %% 07 · BGE frozen untuk tiga teks dan rubrik, dengan cache hash

def prepare_features(bundle,rubric_text,cfg,root,tok):
    contract={'dataset':bundle.source_sha256,'rubric':INPUTS['rubric']['sha256'],
              'texts':[(r['question'],r['reference'],r['text']) for r in bundle.rows],
              'rubric_text':rubric_text,'bge':cfg['bge'],
              'encoding':{k:cfg[k] for k in ['bge_max_length','bge_overlap','context_max_tokens','question_max_tokens','input_format']},
              'pooling':'mean_window_CLS_then_L2_v1'}
    folder=Path(root)/'cache';folder.mkdir(parents=True,exist_ok=True)
    path=folder/('bge_'+identity(contract)+'.npz'); proof=path.with_suffix('.json')
    coverage=[]
    if path.exists() and proof.exists():
        meta=json.loads(proof.read_text())
        if meta['contract']!=identity(contract) or meta['sha256']!=digest(path): raise ValueError('Cache BGE tidak valid.')
        with np.load(path,allow_pickle=False) as data:
            vectors=data['answers']; rubric=data['rubric']
        coverage=meta['coverage']
        print('Cache BGE terverifikasi dipakai ulang.',flush=True)
    else:
        model=encoder(cfg,'bge').to(device_name()).eval();vectors=[]
        with torch.no_grad():
            for i,row in enumerate(bundle.rows):
                windows,mapping,details=pair_batch_windows([row['text']],[(row['question'],row['reference'])],tok,
                            device_name(),cfg['bge_max_length'],cfg['bge_overlap'],cfg)
                # BGE besar: forward satu window pada satu waktu agar memori stabil.
                parts=[]
                for start in range(len(mapping)):
                    w={k:v[start:start+1] for k,v in windows.items()}
                    parts.append(model(**w,return_dict=True).last_hidden_state[:,0].float())
                value=torch.nn.functional.normalize(torch.cat(parts).mean(0,keepdim=True),dim=1)
                vectors.append(value.cpu().numpy())
                coverage.append({'row_id':row['row_id'],'windows':len(mapping)})
                if (i+1)%100==0 or i+1==len(bundle.rows): print('BGE frozen:',i+1,'/',len(bundle.rows),flush=True)
            chunks,info=content_windows(rubric_text,tok,cfg['bge_max_length'],cfg['bge_overlap'])
            parts=[]
            for chunk in chunks:
                w={k:v.to(device_name()) for k,v in tok.pad([chunk],return_tensors='pt').items()}
                parts.append(model(**w,return_dict=True).last_hidden_state[:,0].float())
            rubric=torch.nn.functional.normalize(torch.cat(parts).mean(0,keepdim=True),dim=1).cpu().numpy()
            vectors=np.concatenate(vectors).astype('float32');rubric=rubric.astype('float32')
        if any(p.requires_grad for p in model.parameters()): raise ValueError('BGE tidak frozen.')
        del model;release()
        temp=path.with_suffix('.pending')
        with temp.open('wb') as f:np.savez_compressed(f,answers=vectors,rubric=rubric)
        temp.replace(path)
        dump(proof,{'contract':identity(contract),'sha256':digest(path),'coverage':coverage})
    if vectors.shape!=(len(bundle.rows),1024) or rubric.shape!=(1,1024):raise ValueError('Shape fitur salah.')
    if not np.isfinite(vectors).all() or not np.isfinite(rubric).all():raise ValueError('Fitur nonfinite.')
    if not np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-4) or not np.allclose(np.linalg.norm(rubric,axis=1),1,atol=1e-4):
        raise ValueError('Fitur BGE tidak L2.')
    return torch.from_numpy(vectors),torch.from_numpy(rubric),coverage

# %% 08 · Model S3 saja: dua encoder dan satu subtotal

class SingleScoreModel(nn.Module):
    """S3 saja: parameter dan urutan inisialisasi sama persis dengan S3 ST2."""
    def __init__(self,roberta,rubric,cfg):
        super().__init__();self.scenario='S3'
        if cfg['scenario']!='S3' or roberta is None:raise ValueError('Notebook ini hanya S3.')
        self.roberta=roberta;roberta.requires_grad_(True)
        self.roberta_norm=nn.LayerNorm(768)
        self.projection=nn.Sequential(nn.Linear(1024,256),nn.LayerNorm(256))
        self.head=nn.Sequential(nn.Linear(1024,256),nn.GELU(),nn.Dropout(cfg['s3_mlp_dropout']),nn.Linear(256,1))
        self.register_buffer('rubric_vector',rubric.clone())
        width=cfg['rubric_attention_hidden']
        self.sequence_pool=AnswerBiGRUCoAttentionMeanPool(cfg['s3_sequence_hidden'],cfg['pooling_attention_hidden'])
        self.scalar_mix=ScalarMix(cfg['scalar_mix_layers'],cfg['scalar_mix_gamma_init'])
        if roberta.config.num_hidden_layers<cfg['scalar_mix_layers']:raise ValueError('Layer encoder kurang.')
        self.rubric_query=nn.Linear(1024,width,bias=False)
        self.rubric_key=nn.Linear(768,width,bias=False)
        self.rubric_residual=nn.Linear(768,768,bias=False)
        nn.init.zeros_(self.rubric_residual.weight)

    def forward(self,windows=None,mapping=None,n_essays=None,bge=None,answer_mask=None,reference_mask=None):
        encoded=self.roberta(**windows,output_hidden_states=True,return_dict=True)
        hidden=self.scalar_mix(encoded.hidden_states,windows['attention_mask'])
        base=self.sequence_pool(hidden,answer_mask,reference_mask)
        with torch.autocast(device_type=hidden.device.type,enabled=False):
            q=self.rubric_query(self.rubric_vector.float());k=self.rubric_key(hidden.float())
            scores=(k*q[:,None,:]).sum(-1)/math.sqrt(q.shape[-1])
            weights=torch.softmax(scores.masked_fill(~answer_mask,-torch.inf),dim=1)
            supported=(weights[...,None]*hidden.float()).sum(1)
        rubric_context=mean_by_essay(supported,mapping,n_essays)
        essay=mean_by_essay(base,mapping,n_essays)+self.rubric_residual(rubric_context.to(base.dtype))
        features=torch.cat([self.roberta_norm(essay),self.projection(bge)],dim=1)
        prediction=self.head(features)
        if tuple(prediction.shape)!=(n_essays,1):raise ValueError('Harus satu subtotal per jawaban.')
        return prediction


class Engine:
    def __init__(self,model,bundle,bge,cfg,tok):
        self.model,self.rows,self.bge,self.cfg,self.tok=model,bundle.rows,bge,cfg,tok

    def forward(self,indices):
        ids=[int(i) for i in indices];device=next(self.model.parameters()).device
        rows=[self.rows[i] for i in ids]
        windows,mapping,details=pair_batch_windows([r['text'] for r in rows],
                        [(r['question'],r['reference']) for r in rows],self.tok,device,
                        self.cfg['roberta_max_length'],self.cfg['roberta_overlap'],self.cfg)
        am=answer_token_mask(windows,mapping,details,self.tok.padding_side)
        rm=reference_token_mask(windows,mapping,details,self.tok.padding_side)
        features=self.bge[ids].to(device)
        return self.model(windows,mapping,len(ids),features,am,rm)

    def predict(self,indices):
        self.model.eval();values=[]
        size=1
        with torch.no_grad():
            for start in range(0,len(indices),size):
                values.extend(self.forward(indices[start:start+size]).reshape(-1).float().cpu().tolist())
        return np.array(values,dtype=float)*(self.cfg['score_max']-self.cfg['score_min'])+self.cfg['score_min']

# %% 09 · Metrik setara dan jumlah prediksi tepat

base_metrics=metrics

def score_metrics(y,p,cfg):
    result=base_metrics(y,p,cfg)
    span=cfg['score_max']-cfg['score_min']
    result['NRMSE_full_rubric']=result['RMSE']/span
    result['MAE']=float(np.mean(np.abs(np.asarray(y)-np.asarray(p))))
    result['NMAE_full_rubric']=result['MAE']/span
    # Diagnostic positif 4–10 terpisah; tidak menggantikan basis utama 0–10.
    result['NRMSE_active_scope_4_10']=result['RMSE']/6
    result['NMAE_active_scope_4_10']=result['MAE']/6
    ordinal=ordinal_copy(p,cfg)
    result['n']=len(y);result['exact_rounded']=int(np.sum(np.asarray(y)==ordinal))
    result['exact_rounded_fraction']=result['exact_rounded']/len(y)
    result['exact_raw']=int(np.sum(np.asarray(y)==np.asarray(p)))
    accepted=np.abs(np.asarray(y)-np.asarray(p))<=cfg['tolerance_points']+1e-12
    result['within_tolerance_count']=int(accepted.sum())
    result['within_tolerance_fraction']=float(accepted.mean())
    result['tolerance_points']=cfg['tolerance_points']
    return result


def ordinal_copy(p,cfg):
    cats=np.arange(cfg['score_min'],cfg['score_max']+1)
    return cats[np.abs(np.clip(np.asarray(p),cats[0],cats[-1])[:,None]-cats[None,:]).argmin(1)]


def prediction_rows(bundle,indices,p,cfg,stage,fold=None):
    ordinal=ordinal_copy(p,cfg);out=[]
    for i,raw,rounded in zip(indices,p,ordinal):
        r=bundle.rows[i];y=float(bundle.y[i])
        out.append({'stage':stage,'fold':fold,'row_id':r['row_id'],'source_row':r.get('source_row'),
                    'question_no':r['response_number'],'teacher_subtotal':y,'prediction_raw':float(raw),
                    'prediction_normalized':float(raw)/10,'teacher_normalized':y/10,
                    'prediction_rounded':int(rounded),'absolute_error_raw':abs(y-float(raw)),
                    'exact_rounded':bool(y==rounded),'exact_raw':bool(y==raw),
                    'within_tolerance':bool(abs(y-float(raw))<=cfg['tolerance_points']+1e-12),
                    'tolerance_points':cfg['tolerance_points'],
                    'scenario':cfg['scenario'],
                    'question':r['question'],'reference':r['reference'],'answer':r['text']})
    return out

# %% 10 · Fit S3 dengan durasi dan horizon scheduler terpisah

def seed_everything(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False


def make_model(cfg,rubric):
    return SingleScoreModel(None if cfg['scenario']=='S2' else encoder(cfg,'roberta'),rubric,cfg)


def fit(bundle,bge,rubric,cfg,tok,training,validation,epochs,seed,model_factory=None):
    if validation is not None and set(training)&set(validation):raise ValueError('Train/val overlap.')
    seed_everything(seed)
    model=(model_factory or make_model)(cfg,rubric).to(device_name());engine=Engine(model,bundle,bge,cfg,tok)
    optimizer=torch.optim.AdamW(optimizer_groups(model,cfg),weight_decay=cfg['weight_decay'])
    batches=math.ceil(len(training)/cfg['effective_batch']);total_steps=batches*cfg['epochs']
    warmup=min(int(cfg['warmup_ratio']*total_steps),max(0,total_steps-1))
    scheduler=get_linear_schedule_with_warmup(optimizer,warmup,total_steps)
    cuda=device_name()=='cuda';dtype=torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16
    scaler=torch.amp.GradScaler('cuda',enabled=cuda and dtype==torch.float16)
    generator=torch.Generator().manual_seed(seed)
    scenario=cfg['scenario'];stage=cfg.get('stage_label','CV');started=time.perf_counter()
    initial_rates={group['name']:group['lr'] for group in optimizer.param_groups}
    print(f'[{scenario} | {stage}] START | device otomatis={device_name()} | optimizer AdamW | '
          f'TRAIN n={len(training)}, VALIDATION n={0 if validation is None else len(validation)} | '
          'encoder=RoBERTa fine-tuned; BGE frozen/cache',flush=True)
    print('  LR_initial: '+', '.join(name+'='+format(lr,'.3g') for name,lr in initial_rates.items()),flush=True)
    best_rmse=float('inf');best_epoch=0;best_state=None;wait=0;history=[];steps=0;skips=0;active=0
    initial_residual=model.rubric_residual.weight.detach().cpu().clone()
    for epoch in range(1,epochs+1):
        model.train();loss_sum=0.;order=torch.randperm(len(training),generator=generator).tolist()
        order=[training[i] for i in order]
        progress=tqdm(range(0,len(order),cfg['effective_batch']),desc=f'{scenario} | {stage} | epoch {epoch}/{epochs}',
                      unit='batch',leave=False,disable=not cfg['show_progress'])
        for start in progress:
            batch=order[start:start+cfg['effective_batch']];optimizer.zero_grad(set_to_none=True)
            for offset in range(0,len(batch),cfg['micro_batch']):
                ids=batch[offset:offset+cfg['micro_batch']]
                target=torch.tensor((bundle.y[ids]-cfg['score_min'])/(cfg['score_max']-cfg['score_min']),
                            dtype=torch.float32,device=device_name()).reshape(-1,1)
                with torch.autocast(device_type=device_name(),dtype=dtype,enabled=cuda):
                    prediction=engine.forward(ids).float()
                    if prediction.shape!=target.shape:raise ValueError('Broadcast target dilarang.')
                    loss=((prediction-target)**2).mean()
                if not torch.isfinite(loss):raise RuntimeError('Loss nonfinite.')
                scaler.scale(loss*len(ids)/len(batch)).backward();loss_sum+=float(loss.detach())*len(ids)
            scaler.unscale_(optimizer)
            # FP16 overflow is handled by GradScaler: skip update, record it, preserve LR step.
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'],
                                           error_if_nonfinite=not scaler.is_enabled())
            lr_active=any(g['lr']>0 for g in optimizer.param_groups)
            old=scaler.get_scale();scaler.step(optimizer);scaler.update()
            skipped=scaler.is_enabled() and scaler.get_scale()<old
            if skipped:skips+=1
            else:steps+=1;active+=int(lr_active);scheduler.step()
            progress.set_postfix(loss=f'{loss_sum/min(start+len(batch),len(order)):.5f}',updates=steps,amp_skips=skips)
        row={'epoch':epoch,'train_online_MSE_normalized':loss_sum/len(training),
             'train_online_RMSE_equivalent_raw':math.sqrt(loss_sum/len(training))*(cfg['score_max']-cfg['score_min']),
             'optimizer_steps':steps,'active_lr_steps':active,'amp_skips':skips,
             'lr_after_epoch':{g['name']:g['lr'] for g in optimizer.param_groups},
             'elapsed_seconds':time.perf_counter()-started}
        if validation is not None:
            predicted=engine.predict(validation);row['validation']=score_metrics(bundle.y[validation],predicted,cfg)
            value=row['validation']['RMSE']
            row['validation_MSE_normalized']=(value/(cfg['score_max']-cfg['score_min']))**2
            if value<best_rmse:
                best_rmse=value;best_epoch=epoch;wait=0
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:wait+=1
            row['best_epoch_so_far']=best_epoch
            row['epochs_without_improvement']=wait
            qwk=row['validation']['QWK']
            qwk_text='undefined' if qwk is None else f'{qwk:.4f}'
            print(f"[{scenario} | {stage} | epoch {epoch:02d}/{epochs}] "
                  f"TRAIN loss={row['train_online_MSE_normalized']:.6f}, RMSE_online={row['train_online_RMSE_equivalent_raw']:.4f} | "
                  f"VALIDATION loss={row['validation_MSE_normalized']:.6f}, RMSE={value:.4f}, QWK={qwk_text} | "
                  f"best epoch={best_epoch}, best RMSE={best_rmse:.4f} | early stopping patience={wait}/{cfg['patience']} | "
                  f"updates={steps}, AMP skips={skips} | elapsed={row['elapsed_seconds']:.1f}s",flush=True)
            print('  LR_end: '+', '.join(name+'='+format(lr,'.3g') for name,lr in row['lr_after_epoch'].items()),flush=True)
        else:
            best_epoch=epoch
            print(f"[{scenario} | REFIT | epoch {epoch:02d}/{epochs}] TRAIN loss={row['train_online_MSE_normalized']:.6f}, "
                  f"RMSE_online={row['train_online_RMSE_equivalent_raw']:.4f} | epoch fixed dari CV | TEST belum dibuka | "
                  f"updates={steps}, AMP skips={skips}",flush=True)
        history.append(row)
        if validation is not None and wait>=cfg['patience']:
            print(f'[{scenario}] early stopping: validation RMSE tidak membaik; pulihkan best epoch {best_epoch}.',flush=True);break
    if active==0:raise RuntimeError('Tidak ada update dengan LR aktif.')
    if best_state is not None:model.load_state_dict(best_state)
    model.eval()
    residual_changed=not torch.equal(initial_residual,model.rubric_residual.weight.detach().cpu())
    if not residual_changed:raise RuntimeError('Jalur rubrik tidak belajar pada checkpoint terpilih.')
    info={'history':history,'best_epoch':best_epoch,'epochs_completed':len(history),
          'best_validation_RMSE':None if validation is None else best_rmse,
          'rubric_residual_changed':residual_changed,
          'rubric_residual_norm':float(model.rubric_residual.weight.detach().float().norm()),
          'scalar_mix_weights':model.scalar_mix.weights().detach().cpu().tolist(),
          'scalar_mix_gamma':float(model.scalar_mix.gamma.detach().cpu().item()),
          'optimizer_steps':steps,'active_lr_steps':active,'amp_skips':skips,
          'schedule_horizon_epochs':cfg['epochs'],'fit_duration_epochs':epochs,'device_actual':device_name(),
          'initial_learning_rates':initial_rates,
          'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
          'encoder_policy':'RoBERTa fine-tuned; BGE frozen/cache'}
    return model,engine,info


# %% 11 · Bukti CV lama dan baseline agregat, bukan training ulang

PRIOR_CV = {'scope': 'historical_ST2_CV_not_retrained', 'parent_commit': '0f642cbf1321eed731cb2eb957bb0863f98908d3', 'parent_code_sha256': '23deadf706f068dadc75c278358ec46781d563b9f6f37d6b4c11e9bbfd241c42', 'parent_report_sha256': 'e1b610f837ee683a7ba34d39eec4915d012a6083900a3ee872201d69c2053896', 'dataset_sha256': '9889f3e4046a87af89a2477648016fbf1ccb41051054cde45e55b152d4b341ad', 'rubric_sha256': '5e36066dfa31d8b158bd54a14211046099ea752ef6f1156866f4c6a34ecf87e3', 'split_sha256': '180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc', 'cfg': {'score_min': 0, 'score_max': 10, 'epochs': 25, 'folds': 5, 'patience': 5, 'seed': 42, 'split_seed': 2026, 'effective_batch': 8, 'micro_batch': 1, 's3_encoder_lr': 5e-06, 'projection_lr': 0.0001, 's3_mlp_lr': 0.0001, 's3_layers_lr': 0.0001, 'scalar_mix_lr': 0.0001, 'weight_decay': 0.01, 'warmup_ratio': 0.1, 'gradient_clip': 1.0, 's3_sequence_hidden': 64, 'pooling_attention_hidden': 64, 'scalar_mix_layers': 4, 'scalar_mix_gamma_init': 1.0, 's3_mlp_dropout': 0.1, 'roberta_max_length': 512, 'roberta_overlap': 128, 'bge_max_length': 1024, 'bge_overlap': 128, 'context_max_tokens': 192, 'question_max_tokens': 64, 'input_format': 'single_sequence', 'rubric_attention_hidden': 128, 'roberta': {'checkpoint': 'flax-community/indonesian-roberta-base', 'revision': 'cc5ecee7de8532880ad08d802292a6f42865bc83'}, 'bge': {'checkpoint': 'BAAI/bge-m3', 'revision': '5617a9f61b028005a4858fdac845db406aefb181'}, 'target_column': 'Skor_Total', 'target_kind': 'teacher_subtotal_per_answer_not_independent_holistic', 'recipe': 'E43_single_trait_comparison_with_existing_rubric', 'tolerance_points': 0.7, 'tolerance_basis': 'user_prespecified_operational_not_paper_standard', 'show_progress': True, 'gradient_checkpointing': True, 'scenario': 'S3'}, 'folds': [{'fold': 1, 'training': {'best_epoch': 7, 'epochs_completed': 12}, 'metrics': {'RMSE': 0.8254598886224895, 'Pearson': 0.6544772296924396, 'QWK': 0.6388100860579742, 'AC2': 0.9846095180125144, 'undefined_reasons': {}, 'out_of_range_fraction': 0.1372093023255814, 'NRMSE_full_rubric': 0.08254598886224895, 'MAE': 0.5851128890070805, 'NMAE_full_rubric': 0.058511288900708044, 'NRMSE_active_scope_4_10': 0.13757664810374826, 'NMAE_active_scope_4_10': 0.09751881483451341, 'n': 430, 'exact_rounded': 249, 'exact_rounded_fraction': 0.5790697674418605, 'exact_raw': 0, 'within_tolerance_count': 306, 'within_tolerance_fraction': 0.7116279069767442, 'tolerance_points': 0.7}}, {'fold': 2, 'training': {'best_epoch': 12, 'epochs_completed': 17}, 'metrics': {'RMSE': 0.9160722591410286, 'Pearson': 0.7030650649011904, 'QWK': 0.6655880444892568, 'AC2': 0.9779450804925953, 'undefined_reasons': {}, 'out_of_range_fraction': 0.004651162790697674, 'NRMSE_full_rubric': 0.09160722591410286, 'MAE': 0.6543352447276891, 'NMAE_full_rubric': 0.06543352447276891, 'NRMSE_active_scope_4_10': 0.1526787098568381, 'NMAE_active_scope_4_10': 0.10905587412128152, 'n': 430, 'exact_rounded': 232, 'exact_rounded_fraction': 0.5395348837209303, 'exact_raw': 0, 'within_tolerance_count': 301, 'within_tolerance_fraction': 0.7, 'tolerance_points': 0.7}}, {'fold': 3, 'training': {'best_epoch': 4, 'epochs_completed': 9}, 'metrics': {'RMSE': 0.8334176619450938, 'Pearson': 0.7491869337256633, 'QWK': 0.7086971293374102, 'AC2': 0.9817403629194276, 'undefined_reasons': {}, 'out_of_range_fraction': 0.03953488372093023, 'NRMSE_full_rubric': 0.08334176619450938, 'MAE': 0.6160006801749385, 'NMAE_full_rubric': 0.06160006801749385, 'NRMSE_active_scope_4_10': 0.13890294365751563, 'NMAE_active_scope_4_10': 0.10266678002915641, 'n': 430, 'exact_rounded': 231, 'exact_rounded_fraction': 0.5372093023255814, 'exact_raw': 0, 'within_tolerance_count': 282, 'within_tolerance_fraction': 0.6558139534883721, 'tolerance_points': 0.7}}, {'fold': 4, 'training': {'best_epoch': 10, 'epochs_completed': 15}, 'metrics': {'RMSE': 1.0412661638443836, 'Pearson': 0.7089242262929403, 'QWK': 0.6896317280453258, 'AC2': 0.9728172026155498, 'undefined_reasons': {}, 'out_of_range_fraction': 0.06293706293706294, 'NRMSE_full_rubric': 0.10412661638443836, 'MAE': 0.698929096574272, 'NMAE_full_rubric': 0.0698929096574272, 'NRMSE_active_scope_4_10': 0.17354436064073062, 'NMAE_active_scope_4_10': 0.11648818276237867, 'n': 429, 'exact_rounded': 235, 'exact_rounded_fraction': 0.5477855477855478, 'exact_raw': 0, 'within_tolerance_count': 295, 'within_tolerance_fraction': 0.6876456876456877, 'tolerance_points': 0.7}}, {'fold': 5, 'training': {'best_epoch': 6, 'epochs_completed': 11}, 'metrics': {'RMSE': 1.0764523858416934, 'Pearson': 0.6586890308330978, 'QWK': 0.627114195531983, 'AC2': 0.9694445639283018, 'undefined_reasons': {}, 'out_of_range_fraction': 0.07459207459207459, 'NRMSE_full_rubric': 0.10764523858416934, 'MAE': 0.7681009452659767, 'NMAE_full_rubric': 0.07681009452659768, 'NRMSE_active_scope_4_10': 0.17940873097361557, 'NMAE_active_scope_4_10': 0.1280168242109961, 'n': 429, 'exact_rounded': 203, 'exact_rounded_fraction': 0.4731934731934732, 'exact_raw': 0, 'within_tolerance_count': 255, 'within_tolerance_fraction': 0.5944055944055944, 'tolerance_points': 0.7}}], 'oof_metrics': {'RMSE': 0.9441474719026576, 'Pearson': 0.6963522406307702, 'QWK': 0.6717975850897628, 'AC2': 0.9771915954552718, 'undefined_reasons': {}, 'out_of_range_fraction': 0.06378026070763501, 'NRMSE_full_rubric': 0.09441474719026575, 'MAE': 0.6644315074164996, 'NMAE_full_rubric': 0.06644315074164996, 'NRMSE_active_scope_4_10': 0.15735791198377627, 'NMAE_active_scope_4_10': 0.1107385845694166, 'n': 2148, 'exact_rounded': 1150, 'exact_rounded_fraction': 0.5353817504655494, 'exact_raw': 0, 'within_tolerance_count': 1439, 'within_tolerance_fraction': 0.6699255121042831, 'tolerance_points': 0.7}, 'refit_epochs': 7, 'development_n': 2148, 'test_n': 540, 'test_used_for_selection': False, 'original_runtime': {'torch': '2.14.1+cu130', 'transformers': '4.48.3', 'device': 'cuda', 'gpu': 'Tesla T4', 'bge_features_sha256': '7bf0b503f465dea0306811f5b625347ffe4355f561047241f80c439973b7b578', 'rubric_vector_sha256': 'ec91060c3d882fd6f4b918fa50e19d9a5c122fee8b559985e04a40e4e12abb5e'}}

BASELINES_ST2 = {'scope': 'historical_ST2_S1_S2_aggregate_only', 'source_commit': '0f642cbf1321eed731cb2eb957bb0863f98908d3', 'parent_code_sha256': '23deadf706f068dadc75c278358ec46781d563b9f6f37d6b4c11e9bbfd241c42', 'dataset_sha256': '9889f3e4046a87af89a2477648016fbf1ccb41051054cde45e55b152d4b341ad', 'split_sha256': '180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc', 'scenarios': {'S1': {'source_report_sha256': '9878dc65aea57d809415b040e7cfca7ab70b3870b1ec3cb53b35ac880fc93863', 'folds': [{'fold': 1, 'training': {'best_epoch': 8, 'epochs_completed': 13}, 'metrics': {'RMSE': 0.7900188882078008, 'Pearson': 0.6842329315871888, 'QWK': 0.6149815451409881, 'AC2': 0.9840062209856367, 'undefined_reasons': {}, 'out_of_range_fraction': 0.009302325581395349, 'NRMSE_full_rubric': 0.07900188882078008, 'MAE': 0.6040291417476743, 'NMAE_full_rubric': 0.06040291417476743, 'NRMSE_active_scope_4_10': 0.13166981470130013, 'NMAE_active_scope_4_10': 0.10067152362461239, 'n': 430, 'exact_rounded': 227, 'exact_rounded_fraction': 0.5279069767441861, 'exact_raw': 0, 'within_tolerance_count': 294, 'within_tolerance_fraction': 0.6837209302325581, 'tolerance_points': 0.7}}, {'fold': 2, 'training': {'best_epoch': 8, 'epochs_completed': 13}, 'metrics': {'RMSE': 0.916677588185869, 'Pearson': 0.7052462656284512, 'QWK': 0.6876364531315746, 'AC2': 0.9799045305592101, 'undefined_reasons': {}, 'out_of_range_fraction': 0.020930232558139535, 'NRMSE_full_rubric': 0.0916677588185869, 'MAE': 0.6540646228679391, 'NMAE_full_rubric': 0.0654064622867939, 'NRMSE_active_scope_4_10': 0.15277959803097815, 'NMAE_active_scope_4_10': 0.10901077047798985, 'n': 430, 'exact_rounded': 230, 'exact_rounded_fraction': 0.5348837209302325, 'exact_raw': 0, 'within_tolerance_count': 291, 'within_tolerance_fraction': 0.6767441860465117, 'tolerance_points': 0.7}}, {'fold': 3, 'training': {'best_epoch': 4, 'epochs_completed': 9}, 'metrics': {'RMSE': 0.8367061271777315, 'Pearson': 0.7550916761027177, 'QWK': 0.6936446516866395, 'AC2': 0.9835872460948569, 'undefined_reasons': {}, 'out_of_range_fraction': 0.2302325581395349, 'NRMSE_full_rubric': 0.08367061271777315, 'MAE': 0.6079477407211481, 'NMAE_full_rubric': 0.06079477407211481, 'NRMSE_active_scope_4_10': 0.13945102119628858, 'NMAE_active_scope_4_10': 0.10132462345352468, 'n': 430, 'exact_rounded': 237, 'exact_rounded_fraction': 0.5511627906976744, 'exact_raw': 0, 'within_tolerance_count': 298, 'within_tolerance_fraction': 0.6930232558139535, 'tolerance_points': 0.7}}, {'fold': 4, 'training': {'best_epoch': 10, 'epochs_completed': 15}, 'metrics': {'RMSE': 1.0310829161722397, 'Pearson': 0.7079973988758046, 'QWK': 0.6670440989142083, 'AC2': 0.9720165993719155, 'undefined_reasons': {}, 'out_of_range_fraction': 0.0, 'NRMSE_full_rubric': 0.10310829161722397, 'MAE': 0.7370469699372778, 'NMAE_full_rubric': 0.07370469699372778, 'NRMSE_active_scope_4_10': 0.1718471526953733, 'NMAE_active_scope_4_10': 0.12284116165621296, 'n': 429, 'exact_rounded': 211, 'exact_rounded_fraction': 0.49184149184149184, 'exact_raw': 0, 'within_tolerance_count': 297, 'within_tolerance_fraction': 0.6923076923076923, 'tolerance_points': 0.7}}, {'fold': 5, 'training': {'best_epoch': 6, 'epochs_completed': 11}, 'metrics': {'RMSE': 1.0795148996296624, 'Pearson': 0.6637732720432461, 'QWK': 0.629695990792752, 'AC2': 0.9682852601619003, 'undefined_reasons': {}, 'out_of_range_fraction': 0.11188811188811189, 'NRMSE_full_rubric': 0.10795148996296625, 'MAE': 0.7570235754226471, 'NMAE_full_rubric': 0.0757023575422647, 'NRMSE_active_scope_4_10': 0.17991914993827707, 'NMAE_active_scope_4_10': 0.12617059590377452, 'n': 429, 'exact_rounded': 217, 'exact_rounded_fraction': 0.5058275058275058, 'exact_raw': 0, 'within_tolerance_count': 280, 'within_tolerance_fraction': 0.6526806526806527, 'tolerance_points': 0.7}}], 'oof_metrics': {'RMSE': 0.9372184532345937, 'Pearson': 0.6979810505599685, 'QWK': 0.6644536179575198, 'AC2': 0.9774891872483114, 'undefined_reasons': {}, 'out_of_range_fraction': 0.074487895716946, 'NRMSE_full_rubric': 0.09372184532345937, 'MAE': 0.6719525657608079, 'NMAE_full_rubric': 0.06719525657608079, 'NRMSE_active_scope_4_10': 0.15620307553909896, 'NMAE_active_scope_4_10': 0.11199209429346797, 'n': 2148, 'exact_rounded': 1122, 'exact_rounded_fraction': 0.5223463687150838, 'exact_raw': 0, 'within_tolerance_count': 1460, 'within_tolerance_fraction': 0.6797020484171322, 'tolerance_points': 0.7}, 'test_metrics': {'RMSE': 1.0154113759875398, 'Pearson': 0.6163506257592127, 'QWK': 0.6108548289007223, 'AC2': 0.9754107886980545, 'undefined_reasons': {}, 'out_of_range_fraction': 0.11481481481481481, 'NRMSE_full_rubric': 0.10154113759875398, 'MAE': 0.6802928112171315, 'NMAE_full_rubric': 0.06802928112171315, 'NRMSE_active_scope_4_10': 0.16923522933125665, 'NMAE_active_scope_4_10': 0.11338213520285524, 'n': 540, 'exact_rounded': 296, 'exact_rounded_fraction': 0.5481481481481482, 'exact_raw': 0, 'within_tolerance_count': 359, 'within_tolerance_fraction': 0.6648148148148149, 'tolerance_points': 0.7}, 'train_refit_metrics': {'RMSE': 0.6483992546789439, 'Pearson': 0.8695882932682522, 'QWK': 0.8461989384169404, 'AC2': 0.9884177243588932, 'undefined_reasons': {}, 'out_of_range_fraction': 0.12616387337057727, 'NRMSE_full_rubric': 0.06483992546789438, 'MAE': 0.4718079989293878, 'NMAE_full_rubric': 0.04718079989293878, 'NRMSE_active_scope_4_10': 0.10806654244649065, 'NMAE_active_scope_4_10': 0.0786346664882313, 'n': 2148, 'exact_rounded': 1389, 'exact_rounded_fraction': 0.6466480446927374, 'exact_raw': 0, 'within_tolerance_count': 1682, 'within_tolerance_fraction': 0.7830540037243948, 'tolerance_points': 0.7}}, 'S2': {'source_report_sha256': '66eebf26d93383b34012f10c14c024bfde04fa65522638748bcbcbd5aca8296e', 'folds': [{'fold': 1, 'training': {'best_epoch': 18, 'epochs_completed': 23}, 'metrics': {'RMSE': 0.8216141978223263, 'Pearson': 0.6280778684630308, 'QWK': 0.5638456927950892, 'AC2': 0.9848122679811322, 'undefined_reasons': {}, 'out_of_range_fraction': 0.1186046511627907, 'NRMSE_full_rubric': 0.08216141978223263, 'MAE': 0.6084448980730633, 'NMAE_full_rubric': 0.060844489807306334, 'NRMSE_active_scope_4_10': 0.13693569963705438, 'NMAE_active_scope_4_10': 0.10140748301217722, 'n': 430, 'exact_rounded': 238, 'exact_rounded_fraction': 0.5534883720930233, 'exact_raw': 0, 'within_tolerance_count': 294, 'within_tolerance_fraction': 0.6837209302325581, 'tolerance_points': 0.7}}, {'fold': 2, 'training': {'best_epoch': 14, 'epochs_completed': 19}, 'metrics': {'RMSE': 1.006082441403044, 'Pearson': 0.6215134921077141, 'QWK': 0.5076967481239176, 'AC2': 0.9737587590462282, 'undefined_reasons': {}, 'out_of_range_fraction': 0.02558139534883721, 'NRMSE_full_rubric': 0.1006082441403044, 'MAE': 0.7419115953667219, 'NMAE_full_rubric': 0.07419115953667219, 'NRMSE_active_scope_4_10': 0.16768040690050734, 'NMAE_active_scope_4_10': 0.12365193256112032, 'n': 430, 'exact_rounded': 201, 'exact_rounded_fraction': 0.46744186046511627, 'exact_raw': 0, 'within_tolerance_count': 261, 'within_tolerance_fraction': 0.6069767441860465, 'tolerance_points': 0.7}}, {'fold': 3, 'training': {'best_epoch': 25, 'epochs_completed': 25}, 'metrics': {'RMSE': 0.8772071045173068, 'Pearson': 0.6950255581351659, 'QWK': 0.6628136071539346, 'AC2': 0.9803374765124743, 'undefined_reasons': {}, 'out_of_range_fraction': 0.09302325581395349, 'NRMSE_full_rubric': 0.08772071045173067, 'MAE': 0.6409764793030052, 'NMAE_full_rubric': 0.06409764793030051, 'NRMSE_active_scope_4_10': 0.1462011840862178, 'NMAE_active_scope_4_10': 0.10682941321716753, 'n': 430, 'exact_rounded': 223, 'exact_rounded_fraction': 0.5186046511627908, 'exact_raw': 0, 'within_tolerance_count': 282, 'within_tolerance_fraction': 0.6558139534883721, 'tolerance_points': 0.7}}, {'fold': 4, 'training': {'best_epoch': 24, 'epochs_completed': 25}, 'metrics': {'RMSE': 1.0702827150239103, 'Pearson': 0.6744269779157926, 'QWK': 0.5874723259610439, 'AC2': 0.9671626189170791, 'undefined_reasons': {}, 'out_of_range_fraction': 0.04428904428904429, 'NRMSE_full_rubric': 0.10702827150239103, 'MAE': 0.778737910143979, 'NMAE_full_rubric': 0.0778737910143979, 'NRMSE_active_scope_4_10': 0.17838045250398504, 'NMAE_active_scope_4_10': 0.12978965169066317, 'n': 429, 'exact_rounded': 195, 'exact_rounded_fraction': 0.45454545454545453, 'exact_raw': 0, 'within_tolerance_count': 264, 'within_tolerance_fraction': 0.6153846153846154, 'tolerance_points': 0.7}}, {'fold': 5, 'training': {'best_epoch': 24, 'epochs_completed': 25}, 'metrics': {'RMSE': 1.0855684704683983, 'Pearson': 0.6395789275660613, 'QWK': 0.5573593435102604, 'AC2': 0.9668926346647122, 'undefined_reasons': {}, 'out_of_range_fraction': 0.027972027972027972, 'NRMSE_full_rubric': 0.10855684704683984, 'MAE': 0.7794180950084766, 'NMAE_full_rubric': 0.07794180950084766, 'NRMSE_active_scope_4_10': 0.1809280784113997, 'NMAE_active_scope_4_10': 0.1299030158347461, 'n': 429, 'exact_rounded': 193, 'exact_rounded_fraction': 0.44988344988344986, 'exact_raw': 0, 'within_tolerance_count': 265, 'within_tolerance_fraction': 0.6177156177156177, 'tolerance_points': 0.7}}], 'oof_metrics': {'RMSE': 0.9777269331227535, 'Pearson': 0.6572005763958255, 'QWK': 0.5863613941940646, 'AC2': 0.9746242097912472, 'undefined_reasons': {}, 'out_of_range_fraction': 0.06191806331471136, 'NRMSE_full_rubric': 0.09777269331227535, 'MAE': 0.7098333819784932, 'NMAE_full_rubric': 0.07098333819784933, 'NRMSE_active_scope_4_10': 0.16295448885379224, 'NMAE_active_scope_4_10': 0.1183055636630822, 'n': 2148, 'exact_rounded': 1050, 'exact_rounded_fraction': 0.4888268156424581, 'exact_raw': 0, 'within_tolerance_count': 1366, 'within_tolerance_fraction': 0.6359404096834265, 'tolerance_points': 0.7}, 'test_metrics': {'RMSE': 0.9880891897024339, 'Pearson': 0.5869930271639183, 'QWK': 0.5503773057574064, 'AC2': 0.9753572040606681, 'undefined_reasons': {}, 'out_of_range_fraction': 0.06851851851851852, 'NRMSE_full_rubric': 0.09880891897024338, 'MAE': 0.7035700913932589, 'NMAE_full_rubric': 0.07035700913932588, 'NRMSE_active_scope_4_10': 0.1646815316170723, 'NMAE_active_scope_4_10': 0.11726168189887648, 'n': 540, 'exact_rounded': 262, 'exact_rounded_fraction': 0.48518518518518516, 'exact_raw': 0, 'within_tolerance_count': 339, 'within_tolerance_fraction': 0.6277777777777778, 'tolerance_points': 0.7}, 'train_refit_metrics': {'RMSE': 0.8314587871280785, 'Pearson': 0.7678184202155742, 'QWK': 0.7123940764133113, 'AC2': 0.98131870383705, 'undefined_reasons': {}, 'out_of_range_fraction': 0.053538175046554934, 'NRMSE_full_rubric': 0.08314587871280785, 'MAE': 0.5992009048410856, 'NMAE_full_rubric': 0.059920090484108554, 'NRMSE_active_scope_4_10': 0.13857646452134642, 'NMAE_active_scope_4_10': 0.09986681747351427, 'n': 2148, 'exact_rounded': 1202, 'exact_rounded_fraction': 0.5595903165735568, 'exact_raw': 0, 'within_tolerance_count': 1497, 'within_tolerance_fraction': 0.696927374301676, 'tolerance_points': 0.7}}}}

MAIN_METRICS = ['RMSE', 'NRMSE_full_rubric', 'MAE', 'NMAE_full_rubric', 'Pearson', 'QWK', 'AC2']


def cv_metric_summary(report):
    rows=[]
    for metric in MAIN_METRICS:
        vals=[f['metrics'][metric] for f in report['folds'] if f['metrics'].get(metric) is not None]
        rows.append({'scenario':report['cfg']['scenario'],'metric':metric,
                     'mean':float(np.mean(vals)) if vals else None,
                     'SD':float(np.std(vals,ddof=1)) if len(vals)>1 else None,
                     'n_defined_folds':len(vals),'n_total_folds':len(report['folds']),
                     'basis':'unweighted arithmetic mean of separately computed fold metrics; not pooled OOF'})
    return rows


def fmt(value,digits=4):
    return 'undefined' if value is None else f'{value:.{digits}f}'


def fmt_metric(value,metric):
    if value is None:return 'undefined'
    return f'{value:.2%}' if metric.startswith(('NRMSE','NMAE')) else fmt(value)


def print_stage_summary(scenario,stage,metrics,cfg):
    n=metrics['n'];yes=metrics['exact_rounded'];no=n-yes;tol=metrics['within_tolerance_count']
    majority='tepat kategori' if yes>no else 'salah kategori' if no>yes else 'imbang'
    print(f'[{scenario} | {stage}] RMSE={fmt(metrics["RMSE"])} / NRMSE={metrics["NRMSE_full_rubric"]:.2%} | '
          f'Pearson={fmt(metrics["Pearson"])} | QWK={fmt(metrics["QWK"])} | AC2={fmt(metrics["AC2"])}',flush=True)
    print(f'  Tepat kategori {yes}/{n} ({yes/n:.2%}) | salah {no}/{n} ({no/n:.2%}) | mayoritas: {majority}\n'
          f'  Dalam toleransi ±{cfg["tolerance_points"]:g}: {tol}/{n} ({tol/n:.2%}) | '
          f'di luar: {n-tol}/{n} ({(n-tol)/n:.2%}) | bukan exact correctness',flush=True)


def table_rows(records):
    if not records:return [['status'],['Tidak ada baris']]
    keys=list(dict.fromkeys(k for r in records for k in r))
    return [keys]+[[r.get(k) for k in keys] for r in records]


def count_summary(scenario,stage,rows,cfg):
    n=len(rows);exact=sum(r['exact_rounded'] for r in rows);tol=sum(r['within_tolerance'] for r in rows)
    return {'scenario':scenario,'stage':stage,'n_predicted':n,'exact_correct':exact,'exact_wrong':n-exact,
            'exact_correct_fraction':exact/n,'exact_wrong_fraction':(n-exact)/n,
            'within_tolerance':tol,'outside_tolerance':n-tol,
            'within_tolerance_fraction':tol/n,'outside_tolerance_fraction':(n-tol)/n,
            'tolerance_points':cfg['tolerance_points'],
            'majority_exact':'correct' if exact>n-exact else 'wrong' if exact<n-exact else 'tie',
            'majority_tolerance':'within' if tol>n-tol else 'outside' if tol<n-tol else 'tie'}


def workbook_save(path,sheets):
    from openpyxl.utils import get_column_letter
    book=Workbook();book.remove(book.active)
    green='E3F0E7';red='FAE5E3';amber='FFF2D7'
    for title,rows in sheets.items():
        if len(title)>31:raise ValueError('Nama sheet terlalu panjang.')
        ws=book.create_sheet(title)
        for row in rows:
            safe=[]
            for value in row:
                if isinstance(value,(dict,list,tuple)):value=json.dumps(value,ensure_ascii=False,allow_nan=False)
                if isinstance(value,str):
                    value=re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F]','',value)
                    if len(value)>32767:raise ValueError('Teks melampaui kapasitas Excel; tidak dipotong diam-diam.')
                    if value.startswith(('=','+','-','@')):value="'"+value
                safe.append(value)
            ws.append(safe)
        for cell in ws[1]:cell.font=Font(bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='23463D')
        ws.freeze_panes='F2' if title=='Prediksi Semua Essay' else 'D2' if title=='Prediksi Per Tahap' else 'A2'
        ws.auto_filter.ref=ws.dimensions
        headers={c.value:c.column for c in ws[1]}
        for name,col in headers.items():
            width=50 if name in ['question','reference','answer'] else 22
            ws.column_dimensions[get_column_letter(col)].width=width
            if name in ['question','reference','answer']:
                for cells in ws.iter_rows(min_row=2,min_col=col,max_col=col):cells[0].alignment=Alignment(wrap_text=True,vertical='top')
            if isinstance(name,str) and ('fraction' in name or name.startswith(('NRMSE','NMAE','val_NRMSE','val_NMAE'))):
                for cells in ws.iter_rows(min_row=2,min_col=col,max_col=col):cells[0].number_format='0.00%'
        if title in ['CV Mean SD','Macro Skenario']:
            for row in ws.iter_rows(min_row=2):
                metric=row[headers['metric']-1].value
                if str(metric).startswith(('NRMSE','NMAE')):
                    for key in ['mean','SD','macro_mean_scenarios']:
                        if key in headers:row[headers[key]-1].number_format='0.00%'
        if title=='Prediksi Per Tahap':
            col=headers['exact_rounded']
            for row in ws.iter_rows(min_row=2):
                if row[col-1].value is False:
                    for c in row:c.font=Font(bold=True,color='9E2923');c.fill=PatternFill('solid',fgColor=red)
        if title=='Prediksi Semua Essay':
            for row in ws.iter_rows(min_row=2):
                excluded=row[headers['stage']-1].value=='EXCLUDED_PENDING_ZERO'
                for scenario in SCENARIOS:
                    col=headers[scenario+'_exact_rounded'];wrong=row[col-1].value is False
                    for key in ['prediction_raw','prediction_rounded','absolute_error_raw','exact_rounded','within_tolerance']:
                        cell=row[headers[scenario+'_'+key]-1]
                        if excluded:cell.fill=PatternFill('solid',fgColor=amber)
                        elif wrong:cell.font=Font(bold=True,color='9E2923');cell.fill=PatternFill('solid',fgColor=red)
                if any(row[headers[s+'_exact_rounded']-1].value is False for s in SCENARIOS):
                    row[headers['answer']-1].font=Font(bold=True,color='9E2923')
        if title=='Benar Salah Persen':
            for row in ws.iter_rows(min_row=2):
                for yes,no in [('exact_correct','exact_wrong'),('within_tolerance','outside_tolerance')]:
                    a,b=row[headers[yes]-1],row[headers[no]-1]
                    a.fill=PatternFill('solid',fgColor=green);b.fill=PatternFill('solid',fgColor=red)
                    winner=a if a.value>b.value else b if b.value>a.value else None
                    if winner:winner.font=Font(bold=True,color='23463D' if winner==a else '9E2923')
    book.save(path)
    check=load_workbook(path,read_only=True,data_only=True)
    if set(check.sheetnames)!=set(sheets):raise ValueError('Sheet ekspor hilang.')
    check.close()


# %% 12 · Kunci keputusan CV lama dan periksa kontrak

def validate_reference(reference,cfg,bundle,split):
    if cfg!=reference['cfg'] or cfg['scenario']!='S3':
        raise ValueError('Resep berbeda dari CV ST2. Jangan reuse keputusan CV untuk hyperparameter baru.')
    if reference['test_used_for_selection'] is not False or len(reference['folds'])!=5:
        raise ValueError('Bukti seleksi CV tidak sah.')
    epochs=math.ceil(float(np.median([f['training']['best_epoch'] for f in reference['folds']])))
    if epochs!=reference['refit_epochs'] or not 1<=epochs<=cfg['epochs']:
        raise ValueError('Durasi refit bukan ceil median best epoch CV lama.')
    if bundle.source_sha256!=reference['dataset_sha256'] or INPUTS['rubric']['sha256']!=reference['rubric_sha256']:
        raise ValueError('Data/rubrik berbeda dari bukti CV.')
    unsigned={k:v for k,v in split.items() if k!='split_sha256'}
    if identity(unsigned)!=split['split_sha256'] or split['split_sha256']!=reference['split_sha256']:
        raise ValueError('Hash split berbeda dari CV.')
    if (len(split['development']),len(split['test']))!=(reference['development_n'],reference['test_n']):
        raise ValueError('Jumlah development/TEST berubah.')
    if [f['fold'] for f in reference['folds']]!=list(range(1,6)):
        raise ValueError('Nomor fold CV lama tidak lengkap.')
    if any(f['metrics']['n']!=len(part['validation']) for f,part in zip(reference['folds'],split['folds'])):
        raise ValueError('Ukuran validation CV lama berubah.')
    if reference['oof_metrics']['n']!=len(split['development']):raise ValueError('Ukuran pooled OOF lama berubah.')
    if set(split['development'])&set(split['test']):raise ValueError('Overlap baris development/TEST.')
    if set(bundle.groups[split['development']])&set(bundle.groups[split['test']]):raise ValueError('Overlap kelompok development/TEST.')
    return epochs


def st3_contract(bundle,bge,rubric,cfg,split,reference):
    epochs=validate_reference(reference,cfg,bundle,split)
    return {'experiment':EXPERIMENT,'code_sha256':CODE_SHA256,'cfg':cfg,
            'dataset_sha256':bundle.source_sha256,'rubric_sha256':INPUTS['rubric']['sha256'],
            'split_sha256':split['split_sha256'],'prior_cv_reference_sha256':identity(reference),
            'intervention':'refit scheduler uses maximum CV horizon; fit duration unchanged',
            'refit_epochs':epochs,'scheduler_horizon_epochs':cfg['epochs'],
            'torch':str(torch.__version__),'transformers':version('transformers'),
            'device':device_name(),'gpu':torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            'bge_features_sha256':hashlib.sha256(bge.numpy().tobytes()).hexdigest(),
            'rubric_vector_sha256':hashlib.sha256(rubric.numpy().tobytes()).hexdigest()}


def check_prediction_artifact(artifact,bundle,indices,cfg,stage,seal,weights_sha):
    if artifact['seal']!=seal or artifact['weights_sha256']!=weights_sha:
        raise ValueError('Prediksi dari kontrak/bobot berbeda: '+stage)
    rows=artifact['predictions'];expected={bundle.rows[i]['row_id']:float(bundle.y[i]) for i in indices}
    if len(rows)!=len(expected) or {r['row_id'] for r in rows}!=set(expected):raise ValueError('Cakupan prediksi rusak: '+stage)
    for r in rows:
        y=expected[r['row_id']];p=r['prediction_raw']
        if r['teacher_subtotal']!=y or r['stage']!=stage or r['scenario']!='S3':raise ValueError('Label/tahap berubah.')
        o=int(ordinal_copy([p],cfg)[0])
        if r['prediction_rounded']!=o or r['exact_rounded']!=bool(o==y):raise ValueError('Status kategori rusak.')
        if r['within_tolerance']!=bool(abs(y-p)<=cfg['tolerance_points']+1e-12):raise ValueError('Status toleransi rusak.')
        if r['prediction_normalized']!=p/10 or r['teacher_normalized']!=y/10 or r['absolute_error_raw']!=abs(y-p):
            raise ValueError('Normalisasi/selisih prediksi berubah.')
    calculated=score_metrics([r['teacher_subtotal'] for r in rows],[r['prediction_raw'] for r in rows],cfg)
    if identity(calculated)!=identity(artifact['metrics']):raise ValueError('Metrik tidak cocok dengan prediksi.')
    return True


def validate_refit_report(report,bundle,split,cfg,root,reference):
    root=Path(root);epochs=validate_reference(reference,cfg,bundle,split)
    if report['experiment']!=EXPERIMENT or report['cfg']!=cfg or report['cv_reference']!=reference:
        raise ValueError('Laporan berbeda dari resep/bukti CV.')
    contract=json.loads((root/'contract.json').read_text())
    if identity(contract['contract'])!=contract['seal'] or contract['seal']!=report['seal']:
        raise ValueError('Seal kontrak rusak.')
    if contract['contract']!=report['contract']:raise ValueError('Kontrak laporan berubah.')
    if report['selection']!=json.loads((root/'selection_locked.json').read_text()):raise ValueError('Selection lock berubah.')
    if report['refit']!=json.loads((root/'refit_complete.json').read_text()):raise ValueError('Metadata refit berubah.')
    if report['selection']['test_used_for_selection'] is not False:raise ValueError('TEST dipakai untuk seleksi.')
    if report['selection']['refit_epochs']!=epochs or report['selection']['scheduler_horizon_epochs']!=cfg['epochs']:
        raise ValueError('Durasi/horizon refit berubah.')
    info=report['refit']['training'];history=info['history']
    if info['epochs_completed']!=epochs or info['schedule_horizon_epochs']!=cfg['epochs'] or len(history)!=epochs:
        raise ValueError('Riwayat refit tidak mengikuti protokol.')
    if [r['epoch'] for r in history]!=list(range(1,epochs+1)):raise ValueError('Urutan epoch tidak lengkap.')
    for r in history:
        if not math.isclose(r['train_online_RMSE_equivalent_raw'],10*math.sqrt(r['train_online_MSE_normalized']),abs_tol=1e-10):
            raise ValueError('RMSE online bukan sqrt(loss)*10.')
    weights=root/'model_final_refit.pt';weights_sha=digest(weights)
    if weights_sha!=report['refit']['weights_sha256']:raise ValueError('Bobot refit rusak.')
    for key,stage,indices,file in [('test','TEST',split['test'],'test_predictions_locked.json'),
                                 ('train_refit','TRAIN_REFIT_IN_SAMPLE',split['development'],'development_refit_insample.json')]:
        if report[key]!=json.loads((root/file).read_text()):raise ValueError('Artefak prediksi berubah: '+key)
        check_prediction_artifact(report[key],bundle,indices,cfg,stage,report['seal'],weights_sha)
    if 'oof' in report or 'folds' in report:raise ValueError('ST3 tidak membuat CV/OOF baru.')
    return True

# %% 13 · Satu refit S3 dan satu TEST, tanpa training CV/S1/S2

def run_refit_only(bundle,bge,rubric,cfg,tok,split,root,reference=None,model_factory=None):
    reference=PRIOR_CV if reference is None else reference
    contract=st3_contract(bundle,bge,rubric,cfg,split,reference);seal=identity(contract)
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    file=root/'contract.json'
    if file.exists() and json.loads(file.read_text())!={'seal':seal,'contract':contract}:
        raise ValueError('Kontrak run berubah. Gunakan folder run baru, jangan campur checkpoint.')
    dump(file,{'seal':seal,'contract':contract})
    report_file=root/'report.json'
    if report_file.exists():
        report=json.loads(report_file.read_text())
        validate_refit_report(report,bundle,split,cfg,root,reference)
        print('ST3 selesai dan hash cocok: reuse laporan; tidak melatih atau mengevaluasi TEST ulang.')
        return report
    epochs=contract['refit_epochs']
    locked={'seal':seal,'refit_epochs':epochs,'scheduler_horizon_epochs':cfg['epochs'],
            'selection':'ceil median best epoch from historical ST2 S3 CV; minimum validation RMSE',
            'prior_cv_reference_sha256':identity(reference),'parent_report_sha256':reference['parent_report_sha256'],
            'test_used_for_selection':False,'new_cv_fits':0,'refit_fits':1,
            'holdout_note':'same questions; reused historical holdout, exploratory'}
    lockfile=root/'selection_locked.json'
    if lockfile.exists() and json.loads(lockfile.read_text())!=locked:raise ValueError('Selection lock berubah.')
    dump(lockfile,locked)
    weights=root/'model_final_refit.pt';complete=root/'refit_complete.json'
    if complete.exists():
        refit=json.loads(complete.read_text())
        if refit['seal']!=seal or not weights.exists() or digest(weights)!=refit['weights_sha256']:
            raise ValueError('Refit cache tidak cocok/rusak.')
        payload=torch.load(weights,map_location='cpu',weights_only=True)
        if payload['seal']!=seal or payload['selection']!=locked:raise ValueError('Bobot bukan dari seleksi ini.')
        model=(model_factory or make_model)(cfg,rubric).to(device_name())
        model.load_state_dict(payload['state_dict']);del payload
        engine=Engine(model,bundle,bge,cfg,tok)
        print('Refit selesai dipakai ulang, tanpa training ulang.')
    else:
        print(f'S3 REFIT: {epochs} epoch, horizon scheduler {cfg["epochs"]}; tanpa CV baru. TEST belum digunakan.',flush=True)
        model,engine,info=fit(bundle,bge,rubric,{**cfg,'stage_label':'REFIT'},tok,
                              split['development'],None,epochs,cfg['seed']+100,model_factory)
        pending=weights.with_suffix('.pending')
        torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                    'seal':seal,'cfg':cfg,'experiment':EXPERIMENT,'code_sha256':CODE_SHA256,
                    'dataset_sha256':bundle.source_sha256,'rubric_sha256':INPUTS['rubric']['sha256'],
                    'split_sha256':split['split_sha256'],'selection':locked,
                    'purpose':'S3 refit-only horizon-parity study; historical CV not rerun'},pending)
        pending.replace(weights)
        refit={'seal':seal,'training':info,'weights_sha256':digest(weights)};dump(complete,refit)
    artifacts={}
    for key,stage,indices,filename in [('test','TEST',split['test'],'test_predictions_locked.json'),
                                      ('train_refit','TRAIN_REFIT_IN_SAMPLE',split['development'],'development_refit_insample.json')]:
        path=root/filename
        if path.exists():
            artifact=json.loads(path.read_text());check_prediction_artifact(artifact,bundle,indices,cfg,stage,seal,refit['weights_sha256'])
            print(stage,'reuse prediksi tersimpan; tidak melakukan forward ulang.')
        else:
            print(stage,'satu evaluasi checkpoint refit final.',flush=True);started=time.perf_counter()
            p=engine.predict(indices)
            artifact={'seal':seal,'weights_sha256':refit['weights_sha256'],
                      'metrics':score_metrics(bundle.y[indices],p,cfg),
                      'predictions':prediction_rows(bundle,indices,p,cfg,stage),
                      'evaluation':{'seconds':time.perf_counter()-started,'n_answers':len(indices),
                                    'test_used_for_selection':False,'inference_weights':'refit final, not EMA'}}
            dump(path,artifact)
        artifacts[key]=artifact
    del model,engine;release()
    report={'experiment':EXPERIMENT,'seal':seal,'contract':contract,'cfg':cfg,
            'cv_reference':reference,'selection':locked,'refit':refit,**artifacts}
    validate_refit_report(report,bundle,split,cfg,root,reference);dump(report_file,report)
    print_stage_summary('S3','TEST',report['test']['metrics'],cfg)
    print('S1/S2 tidak dijalankan; CV/OOF baru tidak dibuat. Selesai.')
    return report

# %% 14 · Excel S3 baru dan baseline historis dengan label tahap

def historical_baseline_rows(baselines=None):
    baselines=BASELINES_ST2 if baselines is None else baselines;rows=[]
    for scenario,values in baselines['scenarios'].items():
        for metric in MAIN_METRICS:
            scores=[f['metrics'][metric] for f in values['folds'] if f['metrics'][metric] is not None]
            rows.append({'scenario':scenario,'origin':'HISTORICAL_ST2_NOT_RETRAINED','stage':'CV_MEAN',
                         'metric':metric,'value':float(np.mean(scores)) if scores else None,
                         'SD':float(np.std(scores,ddof=1)) if len(scores)>1 else None})
        for stage,key in [('POOLED_OOF','oof_metrics'),('TEST','test_metrics'),('TRAIN_REFIT_IN_SAMPLE','train_refit_metrics')]:
            for metric in MAIN_METRICS:
                rows.append({'scenario':scenario,'origin':'HISTORICAL_ST2_NOT_RETRAINED','stage':stage,
                             'metric':metric,'value':values[key][metric],'SD':None})
    return rows


def build_st3_tables(report,bundle,split,rubric_records,coverage):
    cfg=report['cfg'];reference=report['cv_reference'];newmetrics=[];counts=[];predictions=[];confusion=[];tolerances=[];questions=[]
    for stage,key in [('TRAIN_REFIT_IN_SAMPLE','train_refit'),('TEST','test')]:
        data=report[key];rows=data['predictions'];predictions.extend(rows)
        newmetrics.append({'scenario':'S3','origin':'NEW_ST3_REFIT','stage':stage,**data['metrics']})
        counts.append(count_summary('S3',stage,rows,cfg))
        for y in range(11):
            for p in range(11):confusion.append({'stage':stage,'teacher':y,'prediction':p,'n':sum(r['teacher_subtotal']==y and r['prediction_rounded']==p for r in rows)})
        for tol in sorted({0.,.5,cfg['tolerance_points'],1.,2.}):
            yes=sum(r['absolute_error_raw']<=tol+1e-12 for r in rows)
            tolerances.append({'stage':stage,'tolerance_points':tol,'within':yes,'outside':len(rows)-yes,'within_fraction':yes/len(rows)})
        for q in sorted({r['question_no'] for r in rows},key=str):
            selected=[r for r in rows if r['question_no']==q]
            questions.append({'stage':stage,'question_no':q,**score_metrics([r['teacher_subtotal'] for r in selected],[r['prediction_raw'] for r in selected],cfg)})
    lookup={r['row_id']:r for r in predictions};allrows=[]
    for row in bundle.rows:
        r=lookup[row['row_id']]
        allrows.append({'row_id':r['row_id'],'source_row':r['source_row'],'question_no':r['question_no'],'stage':r['stage'],
                        'teacher_subtotal':r['teacher_subtotal'],'question':r['question'],'reference':r['reference'],'answer':r['answer'],
                        **{'S3_'+k:r[k] for k in ['prediction_raw','prediction_rounded','absolute_error_raw','exact_rounded','within_tolerance']}})
    for r in bundle.summary['excluded']:
        allrows.append({'row_id':r['row_id'],'source_row':r['source_row'],'question_no':r['question_no'],'stage':'EXCLUDED_PENDING_ZERO',
                        'teacher_subtotal':r['teacher_subtotal'],'question':r['question'],'reference':r['reference'],'answer':r['answer'],
                        **{'S3_'+k:None for k in ['prediction_raw','prediction_rounded','absolute_error_raw','exact_rounded','within_tolerance']}})
    allrows.sort(key=lambda x:x['source_row'])
    cv=cv_metric_summary({'cfg':reference['cfg'],'folds':reference['folds']})
    for r in cv:r['origin']='HISTORICAL_ST2_CV_NOT_RETRAINED'
    guide=[['Bagian','Cara membaca'],
           ['Perubahan','Hanya horizon scheduler refit: durasi7, horizon25. Arsitektur/loss/seed/LR ST2 tetap.'],
           ['S3 saja','Tidak melatih S1/S2 atau lima CV lagi. Baseline S1/S2 merupakan agregat historis ST2.'],
           ['Target','Satu subtotal guru per jawaban, skala0–10; bukan total per siswa atau empat head trait.'],
           ['CV lama','CV Mean SD, Tiap Fold dan Pooled OOF Lama hanya bukti ST2 lama. Tidak mengklaim OOF baru meningkat.'],
           ['TEST','540 jawaban terpisah siswa/duplikat; holdout historis eksploratif. Tidak memilih epoch atau konfigurasi dari TEST.'],
           ['Semua essay','Development diprediksi checkpoint refit sebagai TRAIN_REFIT_IN_SAMPLE; ini BUKAN OOF dan bukan bukti generalisasi. TEST tetap terpisah.'],
           ['Dua nol','Dua jawaban pending ditampilkan tanpa prediksi. Skor guru tidak diubah.'],
           ['Metrik','RMSE/MAE raw poin0–10. NRMSE/NMAE penuh dibagi10; diagnostic aktif dibagi6. Pearson/QWK/AC2 tidak dibagi rentang.'],
           ['Tepat vs toleransi','Tepat kategori=round/clip0–10 sama guru, tie0,5ke bawah. ±0,7 raw hanya toleransi operasional, bukan standar paper.'],
           ['History','MSE online dan RMSE_online berubah per batch; bukan snapshot model tetap. Refit tidak memakai early stopping/validation baru.'],
           ['Bobot','Bobot refit final, bukan EMA. BGE frozen/cache; bobot BGE pretrained tidak disertakan.'],
           ['Privasi','Hasil berisi teks/prediksi/bobot mahasiswa. Jangan mengunggah hasil privat ini ke repository publik.'],
           ['Upload','MasterZIP>30MB dibagi menjadi ZIP bernomor. Unggah SEMUA bagian, bukan hanya bagian pertama.']]
    split_rows=[{'row_id':bundle.rows[i]['row_id'],'connected_group':int(bundle.groups[i]),'stage':'DEVELOPMENT' if i in set(split['development']) else 'TEST'} for i in range(len(bundle.rows))]
    return {'Panduan':guide,'Metrik TEST TRAIN':table_rows(newmetrics),'CV Mean SD':table_rows(cv),
            'CV Tiap Fold Lama':table_rows([{'fold':f['fold'],'origin':'HISTORICAL_ST2_CV','best_epoch':f['training']['best_epoch'],**f['metrics']} for f in reference['folds']]),
            'Pooled OOF Lama':table_rows([{'origin':'HISTORICAL_ST2_POOLED_OOF','scenario':'S3',**reference['oof_metrics']}]),
            'Baseline S1S2 ST2':table_rows(historical_baseline_rows()),
            'Benar Salah Persen':table_rows(counts),'History Refit':table_rows(report['refit']['training']['history']),
            'Learning Rate Refit':table_rows([{'epoch':r['epoch'],'optimizer_group':g,'LR_end':v,'fit_duration':report['selection']['refit_epochs'],'schedule_horizon':cfg['epochs']} for r in report['refit']['training']['history'] for g,v in r['lr_after_epoch'].items()]),
            'Prediksi Semua Essay':table_rows(allrows),'Prediksi Per Tahap':table_rows(predictions),
            'Confusion Subtotal':table_rows(confusion),'Toleransi Raw':table_rows(tolerances),'Metrik Per Soal':table_rows(questions),
            'Rubrik Existing':table_rows(rubric_records),'BGE Coverage':table_rows(coverage),'Split':table_rows(split_rows),
            'Kontrak':[['field','value']]+[[k,v] for k,v in report['contract'].items()],
            'Seleksi CV Lama':[['field','value']]+[[k,v] for k,v in report['selection'].items()]}


def refit_history_svg(report,path,field,title):
    history=report['refit']['training']['history'];values=[r[field] for r in history]
    low=min(values);high=max(values);span=max(high-low,1e-8)
    points=' '.join(f'{60+i*650/max(1,len(values)-1):.2f},{270-(v-low)*200/span:.2f}' for i,v in enumerate(values))
    text=f'<svg xmlns="http://www.w3.org/2000/svg" width="780" height="340" viewBox="0 0 780 340"><rect width="780" height="340" fill="#f6f9f7"/><text x="30" y="30" font-size="18">{html.escape(title)}</text><text x="30" y="54" font-size="12">TRAIN online; model berubah per batch. Bukan validation/TEST per epoch.</text><polyline points="{points}" fill="none" stroke="#397e6c" stroke-width="3"/><text x="30" y="310">Epoch1 sampai{len(values)}; min={low:.6f}; max={high:.6f}</text></svg>'
    Path(path).write_text(text,encoding='utf-8')


def export_st3(report,bundle,split,rubric_records,coverage,root,bge,rubric):
    root=Path(root);validate_refit_report(report,bundle,split,report['cfg'],root,report['cv_reference'])
    tables=build_st3_tables(report,bundle,split,rubric_records,coverage)
    workbook=root/'Hasil_ST3_S3_Refit_Horizon_25.xlsx';workbook_save(workbook,tables)
    from openpyxl.chart import LineChart,Reference
    book=load_workbook(workbook);ws=book['History Refit'];headers={c.value:c.column for c in ws[1]}
    chart=LineChart();chart.title='TRAIN online: RMSE raw0–10';chart.y_axis.title='RMSE raw';chart.x_axis.title='Epoch'
    chart.add_data(Reference(ws,min_col=headers['train_online_RMSE_equivalent_raw'],min_row=1,max_row=ws.max_row),titles_from_data=True)
    chart.set_categories(Reference(ws,min_col=headers['epoch'],min_row=2,max_row=ws.max_row));ws.add_chart(chart,'L2');book.save(workbook);book.close()
    if hashlib.sha256(bge.numpy().tobytes()).hexdigest()!=report['contract']['bge_features_sha256']:
        raise ValueError('Fitur BGE yang diekspor berbeda dari training.')
    features=root/'frozen_bge_for_audit.npz'
    np.savez_compressed(features,features=bge.numpy(),rubric=rubric.numpy(),row_ids=np.asarray([r['row_id'] for r in bundle.rows]))
    refit_history_svg(report,root/'History_REFIT.svg','train_online_RMSE_equivalent_raw','S3 ST3: RMSE TRAIN online (raw0–10)')
    refit_history_svg(report,root/'Loss_REFIT.svg','train_online_MSE_normalized','S3 ST3: loss MSE TRAIN online (target0–1)')
    dump(root/'split.json',split);dump(root/'cv_reference_historical.json',report['cv_reference'])
    dump(root/'baseline_s1_s2_historical_aggregate.json',BASELINES_ST2)
    dump(root/'sources.json',{'data_commit':DATA_COMMIT,'inputs':INPUTS,'cleaning':bundle.summary,'code_sha256':CODE_SHA256,
                              'parent_cv_report_sha256':report['cv_reference']['parent_report_sha256']})
    paths=[workbook,features,root/'History_REFIT.svg',root/'Loss_REFIT.svg']+[root/n for n in [
        'report.json','contract.json','selection_locked.json','refit_complete.json','test_predictions_locked.json',
        'development_refit_insample.json','split.json','cv_reference_historical.json','baseline_s1_s2_historical_aggregate.json','sources.json','model_final_refit.pt']]
    if any(not p.exists() for p in paths):raise ValueError('Artefak output belum lengkap.')
    manifest={'experiment':EXPERIMENT,'code_sha256':CODE_SHA256,'seal':report['seal'],'new_cv_fits':0,'new_scenarios':['S3'],
              'refit_epochs':report['selection']['refit_epochs'],'scheduler_horizon_epochs':report['cfg']['epochs'],
              'prior_cv_reference_sha256':identity(report['cv_reference']),'test_used_for_selection':False,
              'files':[{'file':p.name,'bytes':p.stat().st_size,'sha256':digest(p)} for p in paths]}
    dump(root/'manifest.json',manifest);paths.append(root/'manifest.json')
    archive=root/'Hasil_ST3_S3_Refit_Horizon_25.zip';pending=archive.with_suffix('.pending.zip')
    # Reports appear before the large weight file, so small evidence is readable early.
    with zipfile.ZipFile(pending,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(paths,key=lambda p:(p.suffix=='.pt',p.name)):
            z.write(p,p.name,compress_type=zipfile.ZIP_STORED if p.suffix=='.pt' else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(pending) as z:
        if z.testzip() is not None:raise ValueError('CRC hasil ZIP gagal.')
        for record in manifest['files']:
            with z.open(record['file']) as stream:
                h=hashlib.sha256();n=0
                for block in iter(lambda:stream.read(1024*1024),b''):h.update(block);n+=len(block)
            if h.hexdigest()!=record['sha256'] or n!=record['bytes']:raise ValueError('Hash isi ZIP gagal.')
    pending.replace(archive);print('Hasil lengkap:',archive)
    return archive

# %% 15 · Prediksi baru opsional, tanpa label guru

def predict_new_answer(question,reference,answer,cfg,run_root,tokens,rubric_text):
    if not all(isinstance(x,str) and x.strip() for x in [question,reference,answer]):raise ValueError('Isi soal, kunci jawaban dan jawaban siswa.')
    root=Path(run_root);contract=json.loads((root/'contract.json').read_text());payload=torch.load(root/'model_final_refit.pt',map_location='cpu',weights_only=True)
    complete=json.loads((root/'refit_complete.json').read_text())
    if digest(root/'model_final_refit.pt')!=complete['weights_sha256'] or payload['seal']!=contract['seal'] or payload['cfg']!=cfg:
        raise ValueError('Model prediksi berbeda dari refit yang disimpan.')
    row={'row_id':'NEW_UNLABELED','student':'NEW','school':'UNSPECIFIED','response_number':'NEW','source_row':None,
         'question':clean(question),'reference':clean(reference),'text':clean(answer),'raw_text':answer}
    new_bundle=Bundle([row],np.array([np.nan],np.float32),np.array([0]),identity([question,reference,answer]),{'unlabeled_inference':True})
    features,_,_=prepare_features(new_bundle,rubric_text,cfg,root/'new_answer_cache',tokens['bge'])
    model=make_model(cfg,payload['state_dict']['rubric_vector']).to(device_name());model.load_state_dict(payload['state_dict']);del payload
    value=float(Engine(model,new_bundle,features,cfg,tokens['roberta']).predict([0])[0]);del model;release()
    return {'prediction_raw':value,'prediction_normalized':value/10,'prediction_rounded':int(ordinal_copy([value],cfg)[0]),
            'out_of_rubric_range':not cfg['score_min']<=value<=cfg['score_max'],'teacher_score_required':False,
            'note':'Tidak ada evaluasi akurasi/metrik tanpa skor guru; tidak menjalankan CV/refit/TEST lagi.'}

# %% 16 · Partisi upload maksimal30MB dan unduh ulang tanpa training


def reassembly_script_st3():
    return '''"""Put every numbered ZIP beside this script, then run: python gabungkan_hasil_st3.py"""
import hashlib,json,zipfile
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    folder=Path(__file__).resolve().parent
    candidates=sorted(folder.glob('ST3_Upload_Part_*.zip'))
    if not candidates:raise RuntimeError('Put all ST3_Upload_Part_*.zip beside this script.')
    with zipfile.ZipFile(candidates[0]) as z:
        manifest=json.loads(z.read('REASSEMBLY_MANIFEST.json'))
    name=manifest['original_name']
    if Path(name).name!=name:raise ValueError('Unsafe output name.')
    target=folder/name
    if target.exists():
        if sha(target)==manifest['original_sha256']:
            print('Already complete:',target);return
        raise RuntimeError('A different output already exists. Use a separate folder.')
    temporary=target.with_suffix('.reassembling')
    try:
        with temporary.open('wb') as output:
            for part in manifest['parts']:
                path=folder/part['file']
                if not path.is_file():raise RuntimeError('Missing part: '+part['file'])
                with zipfile.ZipFile(path) as z:
                    if json.loads(z.read('REASSEMBLY_MANIFEST.json'))!=manifest:
                        raise ValueError('Parts belong to different runs.')
                    h=hashlib.sha256();n=0
                    with z.open(part['payload']) as stream:
                        for block in iter(lambda:stream.read(1024*1024),b''):
                            h.update(block);n+=len(block);output.write(block)
                    if h.hexdigest()!=part['sha256'] or n!=part['bytes']:
                        raise ValueError('Corrupt part: '+part['file'])
        if temporary.stat().st_size!=manifest['original_bytes'] or sha(temporary)!=manifest['original_sha256']:
            raise ValueError('Reassembled archive size/checksum mismatch.')
        with zipfile.ZipFile(temporary) as z:
            if z.testzip() is not None:raise ValueError('Reassembled archive CRC mismatch.')
        temporary.replace(target)
    except BaseException:
        temporary.unlink(missing_ok=True);raise
    print('Complete, checksum verified:',target)

if __name__=='__main__':main()
'''

def split_st3_upload(archive_path, payload_limit=27_000_000, file_limit=30_000_000):
    """Balanced independent ZIP containers; payloads reassemble the original archive byte-for-byte."""
    source = Path(archive_path)
    if not source.is_file() or not zipfile.is_zipfile(source):
        raise ValueError('A complete verified results ZIP is required before partitioning.')
    if not 1 <= payload_limit < file_limit:
        raise ValueError('Payload must leave room for ZIP/manifest overhead.')
    if source.stat().st_size <= file_limit:
        return [source]
    folder = source.parent/'upload_parts'
    folder.mkdir(parents=True, exist_ok=True)
    total = source.stat().st_size
    n = math.ceil(total/payload_limit)
    base, remainder = divmod(total, n)
    parts = []
    with source.open('rb') as stream:
        for i in range(n):
            size = base+int(i < remainder)
            content = stream.read(size)
            if len(content) != size:
                raise ValueError('Archive changed while partitioning.')
            parts.append({'number': i+1, 'file': f'ST3_Upload_Part_{i+1:03d}_of_{n:03d}.zip',
                'payload': f'payload_{i+1:03d}.bin', 'bytes': size,
                'sha256': hashlib.sha256(content).hexdigest()})
    manifest = {'format': 'st3-balanced-zip-containers-v1', 'original_name': source.name,
        'original_bytes': total, 'original_sha256': digest(source), 'file_limit_bytes': file_limit,
        'parts': parts, 'instructions': 'Upload ALL numbered ZIPs. Each is an independent ZIP containing a byte fragment. Extract the script from any part; place script beside ALL numbered ZIPs and run it to reconstruct the original archive. Do not open payload fragments with torch.load.'}
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2)
    script = reassembly_script_st3()
    result = []
    with source.open('rb') as stream:
        for part in parts:
            content = stream.read(part['bytes'])
            if hashlib.sha256(content).hexdigest() != part['sha256']:
                raise ValueError('Source archive changed between partition passes.')
            path = folder/part['file']
            reuse = False
            if path.exists():
                with zipfile.ZipFile(path) as z:
                    reuse = (json.loads(z.read('REASSEMBLY_MANIFEST.json')) == manifest
                             and hashlib.sha256(z.read(part['payload'])).hexdigest() == part['sha256'])
            if not reuse:
                pending = path.with_suffix('.pending.zip')
                with zipfile.ZipFile(pending, 'w', compression=zipfile.ZIP_STORED) as z:
                    z.writestr(part['payload'], content)
                    z.writestr('REASSEMBLY_MANIFEST.json', manifest_text)
                    z.writestr('gabungkan_hasil_st3.py', script)
                pending.replace(path)
            if path.stat().st_size > file_limit:
                raise ValueError('Part exceeds upload cap; reduce payload_limit before downloading.')
            with zipfile.ZipFile(path) as z:
                if z.testzip() is not None:
                    raise ValueError('Upload part CRC failed.')
            result.append(path)
    (folder/'gabungkan_hasil_st3.py').write_text(script, encoding='utf-8')
    dump(folder/'upload_manifest.json', manifest)
    print(f'Upload package: {n} balanced ZIPs; maximum {max(p.stat().st_size for p in result)/1e6:.2f} MB; cap 30 MB.')
    return result

def download_st3_result(paths):
    from IPython.display import FileLink, display
    paths = [Path(p).resolve() for p in paths]
    if any(not p.is_file() or p.stat().st_size > 30_000_000 for p in paths):
        raise ValueError('Download files must exist and be at most 30 MB each.')
    print('Unggah SEMUA bagian bernomor ke chat; jangan hanya bagian pertama.')
    for path in paths:
        print(path.name, '|', f'{path.stat().st_size/1e6:.2f} MB')
        display(FileLink(str(path)))
    try:
        from google.colab import files
    except ImportError:
        print('Di luar Colab: unduh melalui tautan/path di atas.')
    else:
        for path in paths:
            try:
                files.download(str(path))
            except Exception as error:
                print('Browser download gagal:', path.name, repr(error))
        print('Jika browser membatasi multiple downloads, izinkan unduhan atau klik tautan tiap bagian. Cell ini aman diulang tanpa training.')
