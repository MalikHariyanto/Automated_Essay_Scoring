"""ST5: S3 CORN ordinal scoring, fresh five-fold CV, ST2 refit schedule.
Native Colab code; only S3 with fresh CV. Student outputs remain private.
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

EXPERIMENT = 'ST5_S3_CORN_Ordinal'
CODE_SHA256 = '11557857cfff9b8ef9df94b9ab25b294bb78b4ed1465fae900cea86e7068c038'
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

CFG.update({'scenario':'S3','recipe':'ST5_S3_CORN_from_ST2',
            'scoring_head':'CORN_independent_conditional_logits','corn_classes':11,
            'loss':'CORN_conditional_BCE_global_eligible_mean','prediction_decoder':'expected_score_sum_tail_probabilities',
            'primary_error_scale':'full_rubric_normalized_0_1'})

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

class CornHead(nn.Module):
    """Independent conditional logits; feature extractor initialization remains ST4."""
    def __init__(self,previous_linear,num_classes=11):
        super().__init__()
        if num_classes!=11:raise ValueError('Rubrik0–10 diperlukan.')
        # Local RNG avoids changing dropout/feature initialization RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42005)
            layer=nn.Linear(previous_linear.in_features,num_classes-1)
        self.weight=nn.Parameter(layer.weight.detach().clone())
        self.bias=nn.Parameter(layer.bias.detach().clone())
    def forward(self,x):return torch.nn.functional.linear(x,self.weight,self.bias)

class SingleScoreModel(nn.Module):
    """S3 ST2 feature extractor; only final head/loss becomes ordinal."""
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
        self.head[3]=CornHead(self.head[3],cfg['corn_classes'])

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
        if tuple(prediction.shape)!=(n_essays,10):raise ValueError('Harus10logit threshold untuk satu subtotal.')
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
        self.model.eval();tails=[];logits=[]
        with torch.no_grad():
            for start in range(len(indices)):
                raw=self.forward(indices[start:start+1]).float()
                if not torch.isfinite(raw).all():raise ValueError('Logit prediksi nonfinite.')
                logits.append(raw.cpu().numpy());tails.append(corn_tails(raw).cpu().numpy())
        self.last_prediction_logits=np.concatenate(logits).astype('float32')
        self.last_tail_probabilities=np.concatenate(tails).astype('float32')
        if np.any(np.diff(self.last_tail_probabilities,axis=1)>1e-7):raise ValueError('Probabilitas ordinal tidak monoton.')
        # One continuous score per answer, fixed before observing TEST.
        return self.last_tail_probabilities.astype('float64').sum(axis=1)

# %% 09 · Metrik setara dan jumlah prediksi tepat

base_metrics=metrics

def score_metrics(y,p,cfg):
    result=base_metrics(y,p,cfg);span=cfg['score_max']-cfg['score_min']
    result['RMSE_raw']=result['RMSE'];result['RMSE']=result['RMSE_raw']/span
    result['MAE_raw']=float(np.mean(np.abs(np.asarray(y)-np.asarray(p))))
    result['MAE']=result['MAE_raw']/span
    result['NRMSE_full_rubric']=result['RMSE'];result['NMAE_full_rubric']=result['MAE']
    result['error_scale']='full_rubric_0_1; raw errors separate; coefficients unchanged'
    ordinal=ordinal_copy(p,cfg);result['n']=len(y)
    result['exact_rounded']=int(np.sum(np.asarray(y)==ordinal));result['exact_rounded_fraction']=result['exact_rounded']/len(y)
    accepted=np.abs(np.asarray(y)-np.asarray(p))<=cfg['tolerance_points']+1e-12
    result['within_tolerance_count']=int(accepted.sum());result['within_tolerance_fraction']=float(accepted.mean())
    result['tolerance_points']=cfg['tolerance_points']
    return result


def ordinal_copy(p,cfg):
    cats=np.arange(cfg['score_min'],cfg['score_max']+1)
    return cats[np.abs(np.clip(np.asarray(p),cats[0],cats[-1])[:,None]-cats[None,:]).argmin(1)]


def prediction_rows(bundle,indices,p,cfg,stage,fold=None,tail_probabilities=None):
    if tail_probabilities is None or np.shape(tail_probabilities)!=(len(indices),10):raise ValueError('Probabilitas ordinal wajib dicatat.')
    ordinal=ordinal_copy(p,cfg);out=[]
    for i,raw,rounded,tail in zip(indices,p,ordinal,tail_probabilities):
        r=bundle.rows[i];y=float(bundle.y[i]);values=np.asarray(tail,dtype=float)
        if np.any(np.diff(values)>1e-7) or not np.isfinite(values).all() or values.min()<0 or values.max()>1:raise ValueError('Probabilitas tidak sah.')
        if not math.isclose(float(raw),float(values.sum()),abs_tol=1e-10):raise ValueError('Expected score berbeda dari sum tail probabilities.')
        out.append({'stage':stage,'fold':fold,'row_id':r['row_id'],'source_row':r.get('source_row'),
                    'question_no':r['response_number'],'teacher_subtotal':y,'prediction_raw':float(raw),
                    'prediction_normalized':float(raw)/10,'teacher_normalized':y/10,
                    'prediction_rounded':int(rounded),'absolute_error_raw':abs(y-float(raw)),
                    'absolute_error_normalized':abs(y-float(raw))/10,
                    'exact_rounded':bool(y==rounded),'within_tolerance':bool(abs(y-float(raw))<=cfg['tolerance_points']+1e-12),
                    'tolerance_points':cfg['tolerance_points'],'scenario':'S3',
                    **{f'P_score_gt_{j}':float(v) for j,v in enumerate(values)},
                    'question':r['question'],'reference':r['reference'],'answer':r['text']})
    return out

# %% 10 · Loss ordinal, RMSE online terpisah, dan satu fit CV/refit

def ordinal_levels(teacher,cfg):
    teacher=torch.as_tensor(teacher).reshape(-1)
    if not torch.isfinite(teacher).all() or not torch.equal(teacher,teacher.round()):raise ValueError('Target ordinal harus integer finite.')
    if bool(((teacher<cfg['score_min'])|(teacher>cfg['score_max'])).any()):raise ValueError('Skor guru di luar rubrik.')
    cuts=torch.arange(cfg['score_min'],cfg['score_max'],device=teacher.device)
    return (teacher[:,None]>cuts[None,:]).float()


def corn_loss_parts(logits,teacher,cfg):
    levels=ordinal_levels(teacher,cfg).to(logits.device)
    if logits.shape!=levels.shape:raise ValueError('Bentuk logit ordinal salah.')
    y=torch.as_tensor(teacher,device=logits.device).reshape(-1)
    cuts=torch.arange(10,device=logits.device)
    eligible=y[:,None]>(cuts[None,:]-1)
    bce=torch.nn.functional.binary_cross_entropy_with_logits(logits.float(),levels,reduction='none')
    return (bce*eligible).sum(),eligible.sum()

def corn_loss(logits,teacher,cfg):
    numerator,denominator=corn_loss_parts(logits,teacher,cfg)
    return numerator/denominator.clamp_min(1)

def corn_tails(logits):
    # P(Y>k)=product_{j<=k} P(Y>j | Y>j-1).
    return torch.cumprod(torch.sigmoid(logits.float()),dim=1)

def seed_everything(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def make_model(cfg,rubric):
    return SingleScoreModel(encoder(cfg,'roberta'),rubric,cfg)


def fit(bundle,bge,rubric,cfg,tok,training,validation,epochs,seed,model_factory=None):
    if validation is not None and set(training)&set(validation):raise ValueError('TRAIN/validation overlap.')
    seed_everything(seed);model=(model_factory or make_model)(cfg,rubric).to(device_name())
    engine=Engine(model,bundle,bge,cfg,tok)
    optimizer=torch.optim.AdamW(optimizer_groups(model,cfg),weight_decay=cfg['weight_decay'])
    batches=math.ceil(len(training)/cfg['effective_batch']);total_steps=batches*epochs
    warmup=min(int(cfg['warmup_ratio']*total_steps),max(0,total_steps-1))
    scheduler=get_linear_schedule_with_warmup(optimizer,warmup,total_steps)
    cuda=device_name()=='cuda';dtype=torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16
    scaler=torch.amp.GradScaler('cuda',enabled=cuda and dtype==torch.float16)
    generator=torch.Generator().manual_seed(seed);stage=cfg.get('stage_label','CV');started=time.perf_counter()
    initial_rates={g['name']:g['lr'] for g in optimizer.param_groups}
    print(f'[S3 | {stage}] START | TRAIN {len(training)} | VALIDATION {0 if validation is None else len(validation)} | device={device_name()}',flush=True)
    print('Loss=CORN BCE (bukan MSE). RMSE utama0–1 dihitung dari expected score/10; bukan sqrt(BCE).',flush=True)
    print(f'Scheduler ST2: fit={epochs}epoch, horizon={epochs}epoch; tidak memakai perubahan ST3.',flush=True)
    best_rmse=float('inf');best_epoch=0;best_state=None;wait=0;history=[];steps=0;skips=0;active=0
    initial_residual=model.rubric_residual.weight.detach().cpu().clone()
    for epoch in range(1,epochs+1):
        model.train();loss_sum=0.;eligible_sum=0;sse_sum=0.;online_y=[];online_p=[];order=torch.randperm(len(training),generator=generator).tolist();order=[training[i] for i in order]
        progress=tqdm(range(0,len(order),cfg['effective_batch']),desc=f'S3 | {stage} | epoch {epoch}/{epochs}',unit='batch',leave=False,disable=not cfg['show_progress'])
        for start in progress:
            batch=order[start:start+cfg['effective_batch']];optimizer.zero_grad(set_to_none=True)
            batch_denominator=int(np.minimum(bundle.y[batch]+1,10).sum())
            for offset in range(0,len(batch),cfg['micro_batch']):
                ids=batch[offset:offset+cfg['micro_batch']]
                teacher=torch.as_tensor(bundle.y[ids],dtype=torch.float32,device=device_name())
                with torch.autocast(device_type=device_name(),dtype=dtype,enabled=cuda):
                    logits=engine.forward(ids).float();numerator,denominator=corn_loss_parts(logits,teacher,cfg);loss=numerator/batch_denominator
                if not torch.isfinite(loss):raise RuntimeError('CORN loss nonfinite.')
                normalized_score=corn_tails(logits.detach()).sum(1)/10
                sse_sum+=float(((normalized_score-teacher/10)**2).sum())
                online_y.extend(teacher.detach().cpu().tolist());online_p.extend((normalized_score*10).cpu().tolist())
                scaler.scale(loss).backward();loss_sum+=float(numerator.detach());eligible_sum+=int(denominator)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'],error_if_nonfinite=not scaler.is_enabled())
            lr_active=any(g['lr']>0 for g in optimizer.param_groups);old_scale=scaler.get_scale();scaler.step(optimizer);scaler.update()
            skipped=scaler.is_enabled() and scaler.get_scale()<old_scale
            if skipped:skips+=1
            else:steps+=1;active+=int(lr_active);scheduler.step()
            progress.set_postfix(loss_BCE=f'{loss_sum/max(1,eligible_sum):.5f}',updates=steps,AMP_skips=skips)
        row={'epoch':epoch,'train_online_CORN_BCE':loss_sum/max(1,eligible_sum),'train_online_RMSE':math.sqrt(sse_sum/len(training)),
             'train_online_RMSE_raw':10*math.sqrt(sse_sum/len(training)),
             'optimizer_steps':steps,'active_lr_steps':active,'amp_skips':skips,
             'lr_after_epoch':{g['name']:g['lr'] for g in optimizer.param_groups},'elapsed_seconds':time.perf_counter()-started}
        row['train_online_metrics']=score_metrics(online_y,online_p,cfg)
        if validation is not None:
            prediction=engine.predict(validation);row['validation']=score_metrics(bundle.y[validation],prediction,cfg)
            row['validation_CORN_BCE']=float(corn_loss(torch.from_numpy(engine.last_prediction_logits),torch.as_tensor(bundle.y[validation]),cfg))
            value=row['validation']['RMSE']
            if value<best_rmse:
                best_rmse=value;best_epoch=epoch;wait=0;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:wait+=1
            row['best_epoch_so_far']=best_epoch;row['epochs_without_improvement']=wait
            qwk=row['validation']['QWK'];qwk_text='undefined' if qwk is None else f'{qwk:.4f}'
            print(f'[S3 | {stage} | epoch {epoch:02d}/{epochs}] TRAIN BCE={row["train_online_CORN_BCE"]:.5f}, RMSE0–1={row["train_online_RMSE"]:.5f} | VALIDATION RMSE0–1={value:.5f}, QWK={qwk_text} | best={best_epoch}, patience={wait}/{cfg["patience"]} | updates={steps}, AMPskips={skips}',flush=True)
        else:
            best_epoch=epoch
            print(f'[S3 | REFIT | epoch {epoch:02d}/{epochs}] TRAIN BCE={row["train_online_CORN_BCE"]:.5f}, RMSE0–1={row["train_online_RMSE"]:.5f} | epoch fixed dari CV; TEST belum dibuka | updates={steps}, AMPskips={skips}',flush=True)
        print('LR_end:',row['lr_after_epoch'],flush=True);history.append(row)
        if validation is not None and wait>=cfg['patience']:
            print('Early stopping: validation RMSE0–1 tidak membaik; restore best epoch.',flush=True);break
    if active==0:raise RuntimeError('Tidak ada update optimizer dengan LRaktif.')
    if best_state is not None:model.load_state_dict(best_state)
    model.eval();changed=not torch.equal(initial_residual,model.rubric_residual.weight.detach().cpu())
    if not changed:raise RuntimeError('Jalur rubrik tidak belajar pada checkpoint terpilih.')
    info={'history':history,'best_epoch':best_epoch,'epochs_completed':len(history),'best_validation_RMSE':None if validation is None else best_rmse,
          'primary_error_scale':'full_rubric_0_1','rubric_residual_changed':changed,'rubric_residual_norm':float(model.rubric_residual.weight.detach().float().norm()),
          'scalar_mix_weights':model.scalar_mix.weights().detach().cpu().tolist(),'scalar_mix_gamma':float(model.scalar_mix.gamma.detach().cpu()),
          'corn_biases':model.head[3].bias.detach().cpu().tolist(),
          'corn_rank_weight_norm':float(model.head[3].weight.detach().norm()),
          'optimizer_steps':steps,'active_lr_steps':active,'amp_skips':skips,'schedule_horizon_epochs':epochs,
          'device_actual':device_name(),'initial_learning_rates':initial_rates,
          'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'encoder_policy':'RoBERTa fine-tuned; BGE frozen/cache',
          'output_decoder':'expected score=sum tail probabilities, fixed before TEST','loss':'CORN conditional BCE eligible-pair mean; no MSE term'}
    return model,engine,info

# %% 11 · Satu lima-fold CV S3, satu refit, satu TEST

def make_contract(bundle,bge,rubric,cfg,split):
    return {'code':CODE_SHA256,'dataset':bundle.source_sha256,'rubric':INPUTS['rubric']['sha256'],
              'cfg':cfg,'split':split['split_sha256'],'torch':str(torch.__version__),
              'transformers':version('transformers'),'device':device_name(),
              'gpu':torch.cuda.get_device_name() if torch.cuda.is_available() else None,
              'bge_features_sha256':hashlib.sha256(bge.numpy().tobytes()).hexdigest(),
              'rubric_vector_sha256':hashlib.sha256(rubric.numpy().tobytes()).hexdigest()}


def run_training(bundle,bge,rubric,cfg,tok,split,root,model_factory=None):
    if cfg['scenario']!='S3':raise ValueError('ST5 hanya menjalankan S3.')
    if cfg['folds']!=5 or cfg['corn_classes']!=11 or (cfg['score_min'],cfg['score_max'])!=(0,10):
        raise ValueError('Protokol ST5: lima CV, satu subtotal rubrik0–10.')
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    contract=make_contract(bundle,bge,rubric,cfg,split)
    seal=identity(contract);state=root/'contract.json'
    if state.exists() and json.loads(state.read_text())['seal']!=seal:raise ValueError('Kontrak run berubah; jangan campur checkpoint.')
    dump(state,{'seal':seal,'contract':contract})
    report_path=root/'report.json'
    if report_path.exists():
        old=json.loads(report_path.read_text())
        if old['seal']!=seal:raise ValueError('Laporan beda kontrak.')
        validate_report(old,bundle,split,cfg,root)
        print('Run lengkap cocok hash: laporan dipakai ulang, tanpa training/TEST ulang.',flush=True)
        return old
    folds=[];oof=[];scenario=cfg['scenario']
    for number,part in enumerate(split['folds'],1):
        result_path=root/f'fold_{number}_complete.json'
        if result_path.exists():
            result=json.loads(result_path.read_text())
            if result['seal']!=seal or result['validation_indices']!=part['validation']:raise ValueError('Fold beda kontrak.')
            print('Reuse fold selesai:',number,flush=True)
        else:
            print(f'\n[{scenario}] CV fold {number}/{cfg["folds"]} | TRAIN {len(part["train"])} | VALIDATION {len(part["validation"])} | TEST tidak digunakan',flush=True)
            model,engine,info=fit(bundle,bge,rubric,{**cfg,'stage_label':f'CV {number}/{cfg["folds"]}'},tok,part['train'],part['validation'],
                              cfg['epochs'],cfg['seed']+number,model_factory)
            p=engine.predict(part['validation'])
            result={'seal':seal,'fold':number,'validation_indices':part['validation'],'training':info,
                    'metrics':score_metrics(bundle.y[part['validation']],p,cfg),
                    'predictions':prediction_rows(bundle,part['validation'],p,cfg,'VALIDATION_OOF',number,engine.last_tail_probabilities)}
            dump(result_path,result);del model,engine;release()
        verify_fold(result,bundle,split,cfg,number,seal)
        print_stage_summary(scenario,f'CV {number}',result['metrics'],cfg)
        folds.append(result);oof.extend(result['predictions'])
    refit_epochs=int(math.ceil(float(np.median([f['training']['best_epoch'] for f in folds]))))
    locked={'seal':seal,'refit_epochs':refit_epochs,'selection':'ceil median new CV best epoch; min validation RMSE normalized0–1','decoder':'expected score=sum tail probabilities','refit_scheduler':'same as ST2: horizon equals refit duration',
            'test_used_for_selection':False,'holdout_note':'same existing questions; historical holdout exploratory'}
    locked_path=root/'selection_locked.json'
    if locked_path.exists() and json.loads(locked_path.read_text())!=locked:raise ValueError('Refit lock berubah.')
    dump(locked_path,locked)
    complete=root/'refit_complete.json';weights=root/'model_final_refit.pt'
    if complete.exists():
        refit=json.loads(complete.read_text())
        if refit['seal']!=seal or not weights.exists() or digest(weights)!=refit['weights_sha256']:
            raise ValueError('Refit checkpoint rusak/berbeda.')
        model=(model_factory or make_model)(cfg,rubric).to(device_name())
        payload=torch.load(weights,map_location='cpu',weights_only=True)
        if payload['seal']!=seal:raise ValueError('Bobot beda run.')
        model.load_state_dict(payload['state_dict']);engine=Engine(model,bundle,bge,cfg,tok)
    else:
        print(f'\n[{scenario}] REFIT | epoch terkunci dari CV: {refit_epochs} | TEST belum digunakan',flush=True)
        model,engine,info=fit(bundle,bge,rubric,{**cfg,'stage_label':'REFIT'},tok,split['development'],None,
                             refit_epochs,cfg['seed']+100,model_factory)
        temp=weights.with_suffix('.pending')
        torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                    'seal':seal,'cfg':cfg,'experiment':EXPERIMENT,'code_sha256':CODE_SHA256,
                    'dataset_sha256':bundle.source_sha256,'rubric_sha256':INPUTS['rubric']['sha256'],
                    'split_sha256':split['split_sha256'],'selection':locked,
                    'purpose':'ST5 S3 CORN one-subtotal refit; not EMA or fold weights'},temp)
        temp.replace(weights)
        refit={'seal':seal,'training':info,'weights_sha256':digest(weights)};dump(complete,refit)
    # Sealed prediction artefacts avoid repeating TEST when exporting/re-running.
    test_path=root/'test_predictions_locked.json'
    if test_path.exists():
        test=json.loads(test_path.read_text())
        if test['seal']!=seal or test['weights_sha256']!=refit['weights_sha256']:raise ValueError('TEST beda checkpoint.')
    else:
        print(f'[{scenario}] TEST | satu evaluasi setelah selection terkunci',flush=True)
        p=engine.predict(split['test'])
        test={'seal':seal,'weights_sha256':refit['weights_sha256'],
              'metrics':score_metrics(bundle.y[split['test']],p,cfg),
              'predictions':prediction_rows(bundle,split['test'],p,cfg,'TEST',tail_probabilities=engine.last_tail_probabilities)}
        dump(test_path,test)
    train_path=root/'development_refit_insample.json'
    if train_path.exists():
        train=json.loads(train_path.read_text())
        if train['seal']!=seal or train['weights_sha256']!=refit['weights_sha256']:raise ValueError('TRAIN beda checkpoint.')
    else:
        p=engine.predict(split['development'])
        train={'seal':seal,'weights_sha256':refit['weights_sha256'],
               'metrics':score_metrics(bundle.y[split['development']],p,cfg),
               'predictions':prediction_rows(bundle,split['development'],p,cfg,'TRAIN_REFIT_IN_SAMPLE',tail_probabilities=engine.last_tail_probabilities)}
        dump(train_path,train)
    del model,engine;release()
    oof.sort(key=lambda r:r['row_id'])
    report={'experiment':EXPERIMENT,'seal':seal,'cfg':cfg,'split_sha256':split['split_sha256'],
            'folds':folds,'selection':locked,'refit':refit,'test':test,'train_refit':train,
            'oof':{'metrics':score_metrics([r['teacher_subtotal'] for r in oof],[r['prediction_raw'] for r in oof],cfg),
                   'predictions':oof}}
    validate_report(report,bundle,split,cfg,root)
    dump(report_path,report)
    print_stage_summary(scenario,'POOLED OOF',report['oof']['metrics'],cfg)
    print_stage_summary(scenario,'TEST',report['test']['metrics'],cfg)
    return report


# %% 12 · Gate bukti ordinal, CV dan bobot sebelum laporan diterima

def check_ordinal_rows(rows,bundle,indices,cfg,stage=None):
    expected={bundle.rows[i]['row_id']:float(bundle.y[i]) for i in indices}
    if len(rows)!=len(expected) or {r['row_id'] for r in rows}!=set(expected):raise ValueError('Cakupan ID prediksi salah.')
    for r in rows:
        y=expected[r['row_id']];p=r['prediction_raw'];tail=np.asarray([r[f'P_score_gt_{j}'] for j in range(10)],dtype=float)
        if r['teacher_subtotal']!=y or r['scenario']!='S3' or (stage is not None and r['stage']!=stage):raise ValueError('Label/tahap berubah.')
        if not np.isfinite(tail).all() or tail.min()<0 or tail.max()>1 or np.any(np.diff(tail)>1e-7):raise ValueError('Tail probability tidak sah/monoton.')
        if not math.isclose(p,float(tail.sum()),abs_tol=1e-10):raise ValueError('Expected-score decoder berubah.')
        o=int(ordinal_copy([p],cfg)[0])
        if o!=r['prediction_rounded'] or r['exact_rounded']!=bool(y==o):raise ValueError('Status tepat kategori rusak.')
        if r['prediction_normalized']!=p/10 or r['teacher_normalized']!=y/10:raise ValueError('Normalisasi prediksi berubah.')
        if r['absolute_error_raw']!=abs(y-p) or r['absolute_error_normalized']!=abs(y-p)/10:raise ValueError('Error perjawaban berubah.')
        if r['within_tolerance']!=bool(abs(y-p)<=cfg['tolerance_points']+1e-12):raise ValueError('Status toleransi berubah.')
    return score_metrics([r['teacher_subtotal'] for r in rows],[r['prediction_raw'] for r in rows],cfg)


def verify_fold(result,bundle,split,cfg,number,seal):
    part=split['folds'][number-1]
    if result['seal']!=seal or result['fold']!=number or result['validation_indices']!=part['validation']:raise ValueError('Fold dari kontrak/partisi lain.')
    computed=check_ordinal_rows(result['predictions'],bundle,part['validation'],cfg,'VALIDATION_OOF')
    if identity(computed)!=identity(result['metrics']):raise ValueError('Metrik fold tidak cocok prediksi.')
    history=result['training']['history']
    if [r['epoch'] for r in history]!=list(range(1,len(history)+1)):raise ValueError('History epoch tidak lengkap.')
    best=min(history,key=lambda r:r['validation']['RMSE'])['epoch']
    if best!=result['training']['best_epoch']:raise ValueError('Checkpoint bukan minimum validation RMSE0–1.')
    for h in history:
        if not math.isfinite(h['train_online_CORN_BCE']) or h['train_online_CORN_BCE']<0:raise ValueError('Loss CORN tidak sah.')
        if not 0<=h['train_online_RMSE']<=1+1e-7:raise ValueError('RMSE utama keluar rentang normalisasi.')
        if not math.isclose(h['train_online_RMSE_raw'],10*h['train_online_RMSE'],abs_tol=1e-10):raise ValueError('Raw/normalized RMSE tidak cocok.')
    if len(result['training']['corn_biases'])!=10:raise ValueError('Head harus10conditional logits.')
    return True


def validate_report(report,bundle,split,cfg,root):
    root=Path(root)
    if report['cfg']!=cfg or report['split_sha256']!=split['split_sha256'] or cfg['scenario']!='S3':raise ValueError('Resep/split berbeda.')
    if len(report['folds'])!=5 or report['selection']['test_used_for_selection'] is not False:raise ValueError('Protokol CV/selection salah.')
    contract=json.loads((root/'contract.json').read_text())
    if contract['seal']!=report['seal'] or identity(contract['contract'])!=report['seal']:raise ValueError('Seal kontrak berubah.')
    if contract['contract']['code']!=CODE_SHA256 or contract['contract']['cfg']!=cfg:raise ValueError('Kode/config kontrak berbeda.')
    for number,f in enumerate(report['folds'],1):
        verify_fold(f,bundle,split,cfg,number,report['seal'])
        if f!=json.loads((root/f'fold_{number}_complete.json').read_text()):raise ValueError('Cache fold berbeda dari laporan.')
    for stage,key,indices in [('OOF','oof',split['development']),('TEST','test',split['test']),('TRAIN_REFIT_IN_SAMPLE','train_refit',split['development'])]:
        calc=check_ordinal_rows(report[key]['predictions'],bundle,indices,cfg,None if key=='oof' else stage)
        if identity(calc)!=identity(report[key]['metrics']):raise ValueError('Metrik tidak cocok prediksi '+stage)
    lookup={r['row_id']:r for r in report['oof']['predictions']}
    if any(r!=lookup[r['row_id']] for f in report['folds'] for r in f['predictions']):raise ValueError('OOF tidak sesuai validation tiapfold.')
    epochs=math.ceil(float(np.median([f['training']['best_epoch'] for f in report['folds']])))
    if epochs!=report['selection']['refit_epochs'] or epochs!=report['refit']['training']['epochs_completed']:raise ValueError('Epoch refit tidak dari CV.')
    if report['refit']['training']['schedule_horizon_epochs']!=epochs:raise ValueError('Scheduler refit bukan ST2; jangan memakai ST3.')
    if digest(root/'model_final_refit.pt')!=report['refit']['weights_sha256']:raise ValueError('Bobot final berubah.')
    for key in ['test','train_refit']:
        if report[key]['seal']!=report['seal'] or report[key]['weights_sha256']!=report['refit']['weights_sha256']:
            raise ValueError('Prediksi dari bobot/kontrak berbeda.')
    for key,file in [('selection','selection_locked.json'),('refit','refit_complete.json'),('test','test_predictions_locked.json'),('train_refit','development_refit_insample.json')]:
        if report[key]!=json.loads((root/file).read_text()):raise ValueError('Artefak cache tidak cocok laporan: '+file)
    return True

# %% 13 · Ringkasan metrik normalized, bukan mengubah koefisien agreement

MAIN_METRICS=['RMSE','MAE','Pearson','QWK','AC2']


def cv_metric_summary(report):
    result=[]
    for metric in MAIN_METRICS:
        values=[f['metrics'][metric] for f in report['folds'] if f['metrics'][metric] is not None]
        result.append({'scenario':'S3','metric':metric,'mean':float(np.mean(values)) if values else None,
                       'SD':float(np.std(values,ddof=1)) if len(values)>1 else None,'n_defined_folds':len(values),
                       'n_total_folds':len(report['folds']),'basis':'unweighted mean of fold metrics; RMSE/MAE normalized by full span10'})
    return result


def fmt(value,digits=5):return 'undefined' if value is None else f'{value:.{digits}f}'


def print_stage_summary(scenario,stage,values,cfg):
    print(f'[S3 | {stage}] RMSE0–1={fmt(values["RMSE"])} | MAE0–1={fmt(values["MAE"])} | Pearson={fmt(values["Pearson"])} | QWK={fmt(values["QWK"])} | AC2={fmt(values["AC2"])}',flush=True)
    n=values['n'];exact=values['exact_rounded'];accepted=values['within_tolerance_count']
    print(f'  Tepat kategori {exact}/{n} ({exact/n:.2%}); toleransi operasional±{cfg["tolerance_points"]} raw {accepted}/{n} ({accepted/n:.2%}); bukan metrik yang sama.',flush=True)


def print_cv_summary(report):
    print('CV Mean ± SD per fold; RMSE/MAE utama0–1. Pooled OOF dan TEST terpisah.')
    for r in cv_metric_summary(report):print(r['metric'],fmt(r['mean']),'±',fmt(r['SD']),f'({r["n_defined_folds"]}/{r["n_total_folds"]}fold defined)')

# %% 14 · Tabel prediksi, gaya Excel dan baseline historis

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


def all_essay_predictions(reports,bundle,split,cfg):
    lookup={s:{r['row_id']:r for stage in ['oof','test'] for r in reports[s][stage]['predictions']} for s in SCENARIOS}
    rows=[]
    for i,r in enumerate(bundle.rows):
        preds={s:lookup[s][r['row_id']] for s in SCENARIOS}
        if len({p['stage'] for p in preds.values()})!=1:raise ValueError('Stage antar skenario tidak cocok.')
        row={'row_id':r['row_id'],'source_row':r['source_row'],'question_no':r['response_number'],
             'stage':preds['S3']['stage'],'teacher_subtotal':float(bundle.y[i]),
             'question':r['question'],'reference':r['reference'],'answer':r['text']}
        for s,p in preds.items():
            for name in ['prediction_raw','prediction_rounded','absolute_error_raw','exact_rounded','within_tolerance']:
                row[s+'_'+name]=p[name]
        rows.append(row)
    for r in bundle.summary.get('excluded',[]):
        rows.append({'row_id':r['row_id'],'source_row':r['source_row'],'question_no':r['question_no'],
                     'stage':'EXCLUDED_PENDING_ZERO','teacher_subtotal':r['teacher_subtotal'],
                     'question':r['question'],'reference':r['reference'],'answer':r['answer']})
    return sorted(rows,key=lambda r:r['source_row'])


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


HISTORICAL_S3_ST2 = {'scope': 'historical_ST2_CV_not_retrained', 'parent_commit': '0f642cbf1321eed731cb2eb957bb0863f98908d3', 'parent_code_sha256': '23deadf706f068dadc75c278358ec46781d563b9f6f37d6b4c11e9bbfd241c42', 'parent_report_sha256': 'e1b610f837ee683a7ba34d39eec4915d012a6083900a3ee872201d69c2053896', 'dataset_sha256': '9889f3e4046a87af89a2477648016fbf1ccb41051054cde45e55b152d4b341ad', 'rubric_sha256': '5e36066dfa31d8b158bd54a14211046099ea752ef6f1156866f4c6a34ecf87e3', 'split_sha256': '180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc', 'cfg': {'score_min': 0, 'score_max': 10, 'epochs': 25, 'folds': 5, 'patience': 5, 'seed': 42, 'split_seed': 2026, 'effective_batch': 8, 'micro_batch': 1, 's3_encoder_lr': 5e-06, 'projection_lr': 0.0001, 's3_mlp_lr': 0.0001, 's3_layers_lr': 0.0001, 'scalar_mix_lr': 0.0001, 'weight_decay': 0.01, 'warmup_ratio': 0.1, 'gradient_clip': 1.0, 's3_sequence_hidden': 64, 'pooling_attention_hidden': 64, 'scalar_mix_layers': 4, 'scalar_mix_gamma_init': 1.0, 's3_mlp_dropout': 0.1, 'roberta_max_length': 512, 'roberta_overlap': 128, 'bge_max_length': 1024, 'bge_overlap': 128, 'context_max_tokens': 192, 'question_max_tokens': 64, 'input_format': 'single_sequence', 'rubric_attention_hidden': 128, 'roberta': {'checkpoint': 'flax-community/indonesian-roberta-base', 'revision': 'cc5ecee7de8532880ad08d802292a6f42865bc83'}, 'bge': {'checkpoint': 'BAAI/bge-m3', 'revision': '5617a9f61b028005a4858fdac845db406aefb181'}, 'target_column': 'Skor_Total', 'target_kind': 'teacher_subtotal_per_answer_not_independent_holistic', 'recipe': 'E43_single_trait_comparison_with_existing_rubric', 'tolerance_points': 0.7, 'tolerance_basis': 'user_prespecified_operational_not_paper_standard', 'show_progress': True, 'gradient_checkpointing': True, 'scenario': 'S3'}, 'folds': [{'fold': 1, 'training': {'best_epoch': 7, 'epochs_completed': 12}, 'metrics': {'RMSE': 0.8254598886224895, 'Pearson': 0.6544772296924396, 'QWK': 0.6388100860579742, 'AC2': 0.9846095180125144, 'undefined_reasons': {}, 'out_of_range_fraction': 0.1372093023255814, 'NRMSE_full_rubric': 0.08254598886224895, 'MAE': 0.5851128890070805, 'NMAE_full_rubric': 0.058511288900708044, 'NRMSE_active_scope_4_10': 0.13757664810374826, 'NMAE_active_scope_4_10': 0.09751881483451341, 'n': 430, 'exact_rounded': 249, 'exact_rounded_fraction': 0.5790697674418605, 'exact_raw': 0, 'within_tolerance_count': 306, 'within_tolerance_fraction': 0.7116279069767442, 'tolerance_points': 0.7}}, {'fold': 2, 'training': {'best_epoch': 12, 'epochs_completed': 17}, 'metrics': {'RMSE': 0.9160722591410286, 'Pearson': 0.7030650649011904, 'QWK': 0.6655880444892568, 'AC2': 0.9779450804925953, 'undefined_reasons': {}, 'out_of_range_fraction': 0.004651162790697674, 'NRMSE_full_rubric': 0.09160722591410286, 'MAE': 0.6543352447276891, 'NMAE_full_rubric': 0.06543352447276891, 'NRMSE_active_scope_4_10': 0.1526787098568381, 'NMAE_active_scope_4_10': 0.10905587412128152, 'n': 430, 'exact_rounded': 232, 'exact_rounded_fraction': 0.5395348837209303, 'exact_raw': 0, 'within_tolerance_count': 301, 'within_tolerance_fraction': 0.7, 'tolerance_points': 0.7}}, {'fold': 3, 'training': {'best_epoch': 4, 'epochs_completed': 9}, 'metrics': {'RMSE': 0.8334176619450938, 'Pearson': 0.7491869337256633, 'QWK': 0.7086971293374102, 'AC2': 0.9817403629194276, 'undefined_reasons': {}, 'out_of_range_fraction': 0.03953488372093023, 'NRMSE_full_rubric': 0.08334176619450938, 'MAE': 0.6160006801749385, 'NMAE_full_rubric': 0.06160006801749385, 'NRMSE_active_scope_4_10': 0.13890294365751563, 'NMAE_active_scope_4_10': 0.10266678002915641, 'n': 430, 'exact_rounded': 231, 'exact_rounded_fraction': 0.5372093023255814, 'exact_raw': 0, 'within_tolerance_count': 282, 'within_tolerance_fraction': 0.6558139534883721, 'tolerance_points': 0.7}}, {'fold': 4, 'training': {'best_epoch': 10, 'epochs_completed': 15}, 'metrics': {'RMSE': 1.0412661638443836, 'Pearson': 0.7089242262929403, 'QWK': 0.6896317280453258, 'AC2': 0.9728172026155498, 'undefined_reasons': {}, 'out_of_range_fraction': 0.06293706293706294, 'NRMSE_full_rubric': 0.10412661638443836, 'MAE': 0.698929096574272, 'NMAE_full_rubric': 0.0698929096574272, 'NRMSE_active_scope_4_10': 0.17354436064073062, 'NMAE_active_scope_4_10': 0.11648818276237867, 'n': 429, 'exact_rounded': 235, 'exact_rounded_fraction': 0.5477855477855478, 'exact_raw': 0, 'within_tolerance_count': 295, 'within_tolerance_fraction': 0.6876456876456877, 'tolerance_points': 0.7}}, {'fold': 5, 'training': {'best_epoch': 6, 'epochs_completed': 11}, 'metrics': {'RMSE': 1.0764523858416934, 'Pearson': 0.6586890308330978, 'QWK': 0.627114195531983, 'AC2': 0.9694445639283018, 'undefined_reasons': {}, 'out_of_range_fraction': 0.07459207459207459, 'NRMSE_full_rubric': 0.10764523858416934, 'MAE': 0.7681009452659767, 'NMAE_full_rubric': 0.07681009452659768, 'NRMSE_active_scope_4_10': 0.17940873097361557, 'NMAE_active_scope_4_10': 0.1280168242109961, 'n': 429, 'exact_rounded': 203, 'exact_rounded_fraction': 0.4731934731934732, 'exact_raw': 0, 'within_tolerance_count': 255, 'within_tolerance_fraction': 0.5944055944055944, 'tolerance_points': 0.7}}], 'oof_metrics': {'RMSE': 0.9441474719026576, 'Pearson': 0.6963522406307702, 'QWK': 0.6717975850897628, 'AC2': 0.9771915954552718, 'undefined_reasons': {}, 'out_of_range_fraction': 0.06378026070763501, 'NRMSE_full_rubric': 0.09441474719026575, 'MAE': 0.6644315074164996, 'NMAE_full_rubric': 0.06644315074164996, 'NRMSE_active_scope_4_10': 0.15735791198377627, 'NMAE_active_scope_4_10': 0.1107385845694166, 'n': 2148, 'exact_rounded': 1150, 'exact_rounded_fraction': 0.5353817504655494, 'exact_raw': 0, 'within_tolerance_count': 1439, 'within_tolerance_fraction': 0.6699255121042831, 'tolerance_points': 0.7}, 'refit_epochs': 7, 'development_n': 2148, 'test_n': 540, 'test_used_for_selection': False, 'original_runtime': {'torch': '2.14.1+cu130', 'transformers': '4.48.3', 'device': 'cuda', 'gpu': 'Tesla T4', 'bge_features_sha256': '7bf0b503f465dea0306811f5b625347ffe4355f561047241f80c439973b7b578', 'rubric_vector_sha256': 'ec91060c3d882fd6f4b918fa50e19d9a5c122fee8b559985e04a40e4e12abb5e'}}

BASELINES_ST2 = {'scope': 'historical_ST2_S1_S2_aggregate_only', 'source_commit': '0f642cbf1321eed731cb2eb957bb0863f98908d3', 'parent_code_sha256': '23deadf706f068dadc75c278358ec46781d563b9f6f37d6b4c11e9bbfd241c42', 'dataset_sha256': '9889f3e4046a87af89a2477648016fbf1ccb41051054cde45e55b152d4b341ad', 'split_sha256': '180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc', 'scenarios': {'S1': {'source_report_sha256': '9878dc65aea57d809415b040e7cfca7ab70b3870b1ec3cb53b35ac880fc93863', 'folds': [{'fold': 1, 'training': {'best_epoch': 8, 'epochs_completed': 13}, 'metrics': {'RMSE': 0.7900188882078008, 'Pearson': 0.6842329315871888, 'QWK': 0.6149815451409881, 'AC2': 0.9840062209856367, 'undefined_reasons': {}, 'out_of_range_fraction': 0.009302325581395349, 'NRMSE_full_rubric': 0.07900188882078008, 'MAE': 0.6040291417476743, 'NMAE_full_rubric': 0.06040291417476743, 'NRMSE_active_scope_4_10': 0.13166981470130013, 'NMAE_active_scope_4_10': 0.10067152362461239, 'n': 430, 'exact_rounded': 227, 'exact_rounded_fraction': 0.5279069767441861, 'exact_raw': 0, 'within_tolerance_count': 294, 'within_tolerance_fraction': 0.6837209302325581, 'tolerance_points': 0.7}}, {'fold': 2, 'training': {'best_epoch': 8, 'epochs_completed': 13}, 'metrics': {'RMSE': 0.916677588185869, 'Pearson': 0.7052462656284512, 'QWK': 0.6876364531315746, 'AC2': 0.9799045305592101, 'undefined_reasons': {}, 'out_of_range_fraction': 0.020930232558139535, 'NRMSE_full_rubric': 0.0916677588185869, 'MAE': 0.6540646228679391, 'NMAE_full_rubric': 0.0654064622867939, 'NRMSE_active_scope_4_10': 0.15277959803097815, 'NMAE_active_scope_4_10': 0.10901077047798985, 'n': 430, 'exact_rounded': 230, 'exact_rounded_fraction': 0.5348837209302325, 'exact_raw': 0, 'within_tolerance_count': 291, 'within_tolerance_fraction': 0.6767441860465117, 'tolerance_points': 0.7}}, {'fold': 3, 'training': {'best_epoch': 4, 'epochs_completed': 9}, 'metrics': {'RMSE': 0.8367061271777315, 'Pearson': 0.7550916761027177, 'QWK': 0.6936446516866395, 'AC2': 0.9835872460948569, 'undefined_reasons': {}, 'out_of_range_fraction': 0.2302325581395349, 'NRMSE_full_rubric': 0.08367061271777315, 'MAE': 0.6079477407211481, 'NMAE_full_rubric': 0.06079477407211481, 'NRMSE_active_scope_4_10': 0.13945102119628858, 'NMAE_active_scope_4_10': 0.10132462345352468, 'n': 430, 'exact_rounded': 237, 'exact_rounded_fraction': 0.5511627906976744, 'exact_raw': 0, 'within_tolerance_count': 298, 'within_tolerance_fraction': 0.6930232558139535, 'tolerance_points': 0.7}}, {'fold': 4, 'training': {'best_epoch': 10, 'epochs_completed': 15}, 'metrics': {'RMSE': 1.0310829161722397, 'Pearson': 0.7079973988758046, 'QWK': 0.6670440989142083, 'AC2': 0.9720165993719155, 'undefined_reasons': {}, 'out_of_range_fraction': 0.0, 'NRMSE_full_rubric': 0.10310829161722397, 'MAE': 0.7370469699372778, 'NMAE_full_rubric': 0.07370469699372778, 'NRMSE_active_scope_4_10': 0.1718471526953733, 'NMAE_active_scope_4_10': 0.12284116165621296, 'n': 429, 'exact_rounded': 211, 'exact_rounded_fraction': 0.49184149184149184, 'exact_raw': 0, 'within_tolerance_count': 297, 'within_tolerance_fraction': 0.6923076923076923, 'tolerance_points': 0.7}}, {'fold': 5, 'training': {'best_epoch': 6, 'epochs_completed': 11}, 'metrics': {'RMSE': 1.0795148996296624, 'Pearson': 0.6637732720432461, 'QWK': 0.629695990792752, 'AC2': 0.9682852601619003, 'undefined_reasons': {}, 'out_of_range_fraction': 0.11188811188811189, 'NRMSE_full_rubric': 0.10795148996296625, 'MAE': 0.7570235754226471, 'NMAE_full_rubric': 0.0757023575422647, 'NRMSE_active_scope_4_10': 0.17991914993827707, 'NMAE_active_scope_4_10': 0.12617059590377452, 'n': 429, 'exact_rounded': 217, 'exact_rounded_fraction': 0.5058275058275058, 'exact_raw': 0, 'within_tolerance_count': 280, 'within_tolerance_fraction': 0.6526806526806527, 'tolerance_points': 0.7}}], 'oof_metrics': {'RMSE': 0.9372184532345937, 'Pearson': 0.6979810505599685, 'QWK': 0.6644536179575198, 'AC2': 0.9774891872483114, 'undefined_reasons': {}, 'out_of_range_fraction': 0.074487895716946, 'NRMSE_full_rubric': 0.09372184532345937, 'MAE': 0.6719525657608079, 'NMAE_full_rubric': 0.06719525657608079, 'NRMSE_active_scope_4_10': 0.15620307553909896, 'NMAE_active_scope_4_10': 0.11199209429346797, 'n': 2148, 'exact_rounded': 1122, 'exact_rounded_fraction': 0.5223463687150838, 'exact_raw': 0, 'within_tolerance_count': 1460, 'within_tolerance_fraction': 0.6797020484171322, 'tolerance_points': 0.7}, 'test_metrics': {'RMSE': 1.0154113759875398, 'Pearson': 0.6163506257592127, 'QWK': 0.6108548289007223, 'AC2': 0.9754107886980545, 'undefined_reasons': {}, 'out_of_range_fraction': 0.11481481481481481, 'NRMSE_full_rubric': 0.10154113759875398, 'MAE': 0.6802928112171315, 'NMAE_full_rubric': 0.06802928112171315, 'NRMSE_active_scope_4_10': 0.16923522933125665, 'NMAE_active_scope_4_10': 0.11338213520285524, 'n': 540, 'exact_rounded': 296, 'exact_rounded_fraction': 0.5481481481481482, 'exact_raw': 0, 'within_tolerance_count': 359, 'within_tolerance_fraction': 0.6648148148148149, 'tolerance_points': 0.7}, 'train_refit_metrics': {'RMSE': 0.6483992546789439, 'Pearson': 0.8695882932682522, 'QWK': 0.8461989384169404, 'AC2': 0.9884177243588932, 'undefined_reasons': {}, 'out_of_range_fraction': 0.12616387337057727, 'NRMSE_full_rubric': 0.06483992546789438, 'MAE': 0.4718079989293878, 'NMAE_full_rubric': 0.04718079989293878, 'NRMSE_active_scope_4_10': 0.10806654244649065, 'NMAE_active_scope_4_10': 0.0786346664882313, 'n': 2148, 'exact_rounded': 1389, 'exact_rounded_fraction': 0.6466480446927374, 'exact_raw': 0, 'within_tolerance_count': 1682, 'within_tolerance_fraction': 0.7830540037243948, 'tolerance_points': 0.7}}, 'S2': {'source_report_sha256': '66eebf26d93383b34012f10c14c024bfde04fa65522638748bcbcbd5aca8296e', 'folds': [{'fold': 1, 'training': {'best_epoch': 18, 'epochs_completed': 23}, 'metrics': {'RMSE': 0.8216141978223263, 'Pearson': 0.6280778684630308, 'QWK': 0.5638456927950892, 'AC2': 0.9848122679811322, 'undefined_reasons': {}, 'out_of_range_fraction': 0.1186046511627907, 'NRMSE_full_rubric': 0.08216141978223263, 'MAE': 0.6084448980730633, 'NMAE_full_rubric': 0.060844489807306334, 'NRMSE_active_scope_4_10': 0.13693569963705438, 'NMAE_active_scope_4_10': 0.10140748301217722, 'n': 430, 'exact_rounded': 238, 'exact_rounded_fraction': 0.5534883720930233, 'exact_raw': 0, 'within_tolerance_count': 294, 'within_tolerance_fraction': 0.6837209302325581, 'tolerance_points': 0.7}}, {'fold': 2, 'training': {'best_epoch': 14, 'epochs_completed': 19}, 'metrics': {'RMSE': 1.006082441403044, 'Pearson': 0.6215134921077141, 'QWK': 0.5076967481239176, 'AC2': 0.9737587590462282, 'undefined_reasons': {}, 'out_of_range_fraction': 0.02558139534883721, 'NRMSE_full_rubric': 0.1006082441403044, 'MAE': 0.7419115953667219, 'NMAE_full_rubric': 0.07419115953667219, 'NRMSE_active_scope_4_10': 0.16768040690050734, 'NMAE_active_scope_4_10': 0.12365193256112032, 'n': 430, 'exact_rounded': 201, 'exact_rounded_fraction': 0.46744186046511627, 'exact_raw': 0, 'within_tolerance_count': 261, 'within_tolerance_fraction': 0.6069767441860465, 'tolerance_points': 0.7}}, {'fold': 3, 'training': {'best_epoch': 25, 'epochs_completed': 25}, 'metrics': {'RMSE': 0.8772071045173068, 'Pearson': 0.6950255581351659, 'QWK': 0.6628136071539346, 'AC2': 0.9803374765124743, 'undefined_reasons': {}, 'out_of_range_fraction': 0.09302325581395349, 'NRMSE_full_rubric': 0.08772071045173067, 'MAE': 0.6409764793030052, 'NMAE_full_rubric': 0.06409764793030051, 'NRMSE_active_scope_4_10': 0.1462011840862178, 'NMAE_active_scope_4_10': 0.10682941321716753, 'n': 430, 'exact_rounded': 223, 'exact_rounded_fraction': 0.5186046511627908, 'exact_raw': 0, 'within_tolerance_count': 282, 'within_tolerance_fraction': 0.6558139534883721, 'tolerance_points': 0.7}}, {'fold': 4, 'training': {'best_epoch': 24, 'epochs_completed': 25}, 'metrics': {'RMSE': 1.0702827150239103, 'Pearson': 0.6744269779157926, 'QWK': 0.5874723259610439, 'AC2': 0.9671626189170791, 'undefined_reasons': {}, 'out_of_range_fraction': 0.04428904428904429, 'NRMSE_full_rubric': 0.10702827150239103, 'MAE': 0.778737910143979, 'NMAE_full_rubric': 0.0778737910143979, 'NRMSE_active_scope_4_10': 0.17838045250398504, 'NMAE_active_scope_4_10': 0.12978965169066317, 'n': 429, 'exact_rounded': 195, 'exact_rounded_fraction': 0.45454545454545453, 'exact_raw': 0, 'within_tolerance_count': 264, 'within_tolerance_fraction': 0.6153846153846154, 'tolerance_points': 0.7}}, {'fold': 5, 'training': {'best_epoch': 24, 'epochs_completed': 25}, 'metrics': {'RMSE': 1.0855684704683983, 'Pearson': 0.6395789275660613, 'QWK': 0.5573593435102604, 'AC2': 0.9668926346647122, 'undefined_reasons': {}, 'out_of_range_fraction': 0.027972027972027972, 'NRMSE_full_rubric': 0.10855684704683984, 'MAE': 0.7794180950084766, 'NMAE_full_rubric': 0.07794180950084766, 'NRMSE_active_scope_4_10': 0.1809280784113997, 'NMAE_active_scope_4_10': 0.1299030158347461, 'n': 429, 'exact_rounded': 193, 'exact_rounded_fraction': 0.44988344988344986, 'exact_raw': 0, 'within_tolerance_count': 265, 'within_tolerance_fraction': 0.6177156177156177, 'tolerance_points': 0.7}}], 'oof_metrics': {'RMSE': 0.9777269331227535, 'Pearson': 0.6572005763958255, 'QWK': 0.5863613941940646, 'AC2': 0.9746242097912472, 'undefined_reasons': {}, 'out_of_range_fraction': 0.06191806331471136, 'NRMSE_full_rubric': 0.09777269331227535, 'MAE': 0.7098333819784932, 'NMAE_full_rubric': 0.07098333819784933, 'NRMSE_active_scope_4_10': 0.16295448885379224, 'NMAE_active_scope_4_10': 0.1183055636630822, 'n': 2148, 'exact_rounded': 1050, 'exact_rounded_fraction': 0.4888268156424581, 'exact_raw': 0, 'within_tolerance_count': 1366, 'within_tolerance_fraction': 0.6359404096834265, 'tolerance_points': 0.7}, 'test_metrics': {'RMSE': 0.9880891897024339, 'Pearson': 0.5869930271639183, 'QWK': 0.5503773057574064, 'AC2': 0.9753572040606681, 'undefined_reasons': {}, 'out_of_range_fraction': 0.06851851851851852, 'NRMSE_full_rubric': 0.09880891897024338, 'MAE': 0.7035700913932589, 'NMAE_full_rubric': 0.07035700913932588, 'NRMSE_active_scope_4_10': 0.1646815316170723, 'NMAE_active_scope_4_10': 0.11726168189887648, 'n': 540, 'exact_rounded': 262, 'exact_rounded_fraction': 0.48518518518518516, 'exact_raw': 0, 'within_tolerance_count': 339, 'within_tolerance_fraction': 0.6277777777777778, 'tolerance_points': 0.7}, 'train_refit_metrics': {'RMSE': 0.8314587871280785, 'Pearson': 0.7678184202155742, 'QWK': 0.7123940764133113, 'AC2': 0.98131870383705, 'undefined_reasons': {}, 'out_of_range_fraction': 0.053538175046554934, 'NRMSE_full_rubric': 0.08314587871280785, 'MAE': 0.5992009048410856, 'NMAE_full_rubric': 0.059920090484108554, 'NRMSE_active_scope_4_10': 0.13857646452134642, 'NMAE_active_scope_4_10': 0.09986681747351427, 'n': 2148, 'exact_rounded': 1202, 'exact_rounded_fraction': 0.5595903165735568, 'exact_raw': 0, 'within_tolerance_count': 1497, 'within_tolerance_fraction': 0.696927374301676, 'tolerance_points': 0.7}}}}

def historical_rows():
    result=[]
    references={**BASELINES_ST2['scenarios'],'S3':HISTORICAL_S3_ST2}
    for scenario,data in references.items():
        for metric in MAIN_METRICS:
            values=[f['metrics'][metric] for f in data['folds'] if f['metrics'][metric] is not None]
            scale=10 if metric in ['RMSE','MAE'] else 1
            result.append({'scenario':scenario,'origin':'HISTORICAL_ST2_NOT_RETRAINED','stage':'CV_MEAN','metric':metric,
                           'value':float(np.mean(values))/scale if values else None,
                           'SD':float(np.std(values,ddof=1))/scale if len(values)>1 else None,
                           'basis':'RMSE/MAE raw ST2 divided by10; coefficients unchanged'})
        for metric in MAIN_METRICS:
            scale=10 if metric in ['RMSE','MAE'] else 1
            result.append({'scenario':scenario,'origin':'HISTORICAL_ST2_NOT_RETRAINED','stage':'POOLED_OOF','metric':metric,
                           'value':data['oof_metrics'][metric]/scale if data['oof_metrics'][metric] is not None else None,'SD':None,
                           'basis':'RMSE/MAE raw ST2 divided by10; coefficients unchanged'})
    return result


def build_tables(report,bundle,split,cfg,rubric_records,coverage):
    primary=[];raw=[];counts=[];predictions=[];confusion=[];tolerances=[];questions=[];scores=[];history=[];rates=[];thresholds=[]
    for stage,key in [('TRAIN_REFIT_IN_SAMPLE','train_refit'),('POOLED_OOF','oof'),('TEST','test')]:
        data=report[key];rows=data['predictions'];predictions.extend(rows);values=data['metrics']
        primary.append({'scenario':'S3','stage':stage,'n':values['n'],**{k:values[k] for k in MAIN_METRICS},
                        'error_basis':'RMSE/MAE normalized0–1 by full span10','coefficient_basis':'original, may be negative; never rescaled/clipped'})
        raw.append({'stage':stage,'n':values['n'],'RMSE_raw_0_10':values['RMSE_raw'],'MAE_raw_0_10':values['MAE_raw'],
                    'RMSE_0_1':values['RMSE'],'MAE_0_1':values['MAE']})
        counts.append(count_summary('S3',stage,rows,cfg))
        for y in range(11):
            for p in range(11):confusion.append({'stage':stage,'teacher':y,'prediction':p,'n':sum(r['teacher_subtotal']==y and r['prediction_rounded']==p for r in rows)})
        for tol in sorted({0.,.5,cfg['tolerance_points'],1.,2.}):
            yes=sum(r['absolute_error_raw']<=tol+1e-12 for r in rows)
            tolerances.append({'stage':stage,'tolerance_points_raw':tol,'within':yes,'outside':len(rows)-yes,'within_fraction':yes/len(rows)})
        for q in sorted({r['question_no'] for r in rows},key=str):
            group=[r for r in rows if r['question_no']==q];m=score_metrics([r['teacher_subtotal'] for r in group],[r['prediction_raw'] for r in group],cfg)
            questions.append({'stage':stage,'question_no':q,'n':m['n'],**{k:m[k] for k in MAIN_METRICS}})
        for value in sorted({r['teacher_subtotal'] for r in rows}):
            group=[r for r in rows if r['teacher_subtotal']==value];m=score_metrics([value]*len(group),[r['prediction_raw'] for r in group],cfg)
            scores.append({'stage':stage,'teacher_subtotal':value,'n':len(group),'prediction_raw_mean':float(np.mean([r['prediction_raw'] for r in group])),
                           'bias_raw':float(np.mean([r['prediction_raw']-value for r in group])),'RMSE_0_1':m['RMSE'],
                           'MAE_0_1':m['MAE'],'exact_correct':m['exact_rounded'],'exact_fraction':m['exact_rounded_fraction']})
    for f in report['folds']:
        for h in f['training']['history']:
            history.append({'stage':'CV','fold':f['fold'],**{k:v for k,v in h.items() if k!='validation'},
                            **{'val_'+k:h['validation'][k] for k in MAIN_METRICS}})
            rates.extend({'stage':'CV','fold':f['fold'],'epoch':h['epoch'],'optimizer_group':g,'LR_end':lr} for g,lr in h['lr_after_epoch'].items())
        thresholds.extend({'stage':'CV_BEST','fold':f['fold'],'threshold_score_gt':j,'bias':b,'rank_weight_norm':f['training']['corn_rank_weight_norm']} for j,b in enumerate(f['training']['corn_biases']))
    for h in report['refit']['training']['history']:
        rates.extend({'stage':'REFIT','fold':None,'epoch':h['epoch'],'optimizer_group':g,'LR_end':lr} for g,lr in h['lr_after_epoch'].items())
    thresholds.extend({'stage':'REFIT_FINAL','fold':None,'threshold_score_gt':j,'bias':b,'rank_weight_norm':report['refit']['training']['corn_rank_weight_norm']} for j,b in enumerate(report['refit']['training']['corn_biases']))
    guide=[['Bagian','Cara membaca'],
           ['Target','Satu Skor_Total guru per jawaban0–10. CORN memiliki10probabilitas internal, tetapi keluaran akhirnya tetap SATU subtotal.'],
           ['Perubahan metode','Fondasi S3 ST2 tetap; scoring head/loss menjadi CORN ordinal, tanpa MSE tambahan, EMA, gate atau weighting baru.'],
           ['Normalisasi utama','RMSE/MAE dibagi rentang rubrik penuh10: tampil sebagai desimal0–1. Raw0–10 ada pada sheet diagnostik terpisah.'],
           ['Koefisien asli','Pearson/QWK/AC2 tidak dibagi10 atau dipetakan ulang. Nilai negatif sah dan tidak dipotong. Keempat metrik tidak memiliki arti identik meski angka positifnya0–1.'],
           ['Loss bukan RMSE','Loss=sum BCE pada pasangan jawaban/batas eligible, dibagi jumlah pasangan eligible batch efektif. Loss BCE bukan MSE dan tidak dibatasi0–1. RMSE online dihitung terpisah dari expected score/10.'],
           ['Decoder','Prediksi=sum P(score>k),k0–9. Ini adaptasi expected-score proyek, bukan count(prob>.5) helper penulis. Ditentukan sebelum TEST.'],
           ['Threshold','Sepuluh conditional logits independen; cumulative product menghasilkan tail probabilities monoton. Bias tidak harus berurutan.'],
           ['CV dan TEST','5CV baru→ceilmedianbestepoch→1refit→1TEST. Checkpoint minimumvalidationRMSE0–1/patience5. TEST bukan dasar memilih epoch/threshold.'],
           ['Scheduler','Mengikuti ST2: CVhorizon25; refit horizon=durasi dari CV. Perubahan horizon tetap25 milik ST3 tidak dipakai.'],
           ['Pooled OOF','MeanCV±SD dihitung per fold; pooledOOF dari seluruh2148prediksi validation. TEST540 terpisah; tidak menghitung metrik gabunganOOF+TEST.'],
           ['Semua essay','2688OOF+TEST dengan tahap jelas,2nolpendingtanpaprediksi. TRAINrefitin-sample disediakan terpisah, bukan generalisasi.'],
           ['Tepat/toleransi','Pembulatan kategori sesuai kontrak lama. ±0,7 raw hanya ukuran tambahan operasional, bukan tepat kategori atau standar paper.'],
           ['Baseline','S1/S2/S3 ST2 hanya agregat historis; RMSE/MAE ditampilkan setelah pembagian10 yang sama. S1/S2 tidak dilatih ulang.'],
           ['Cakupan','Data aktif4–10, dua nol pending dikecualikan tanpa relabel. Rubrik tetap0–10; kemampuan0–3 belum diuji. Pertanyaan sama; holdout historis eksploratif.'],
           ['Privasi','Hasil memuat teks, skor, prediksi, fitur dan bobot mahasiswa. Jangan unggah hasil privat ini ke GitHub publik. Laporan mandiri; bobot terpisah dan satu download per klik.']]
    splitrows=[{'row_id':bundle.rows[i]['row_id'],'connected_group':int(bundle.groups[i]),'stage':'DEVELOPMENT' if i in set(split['development']) else 'TEST'} for i in range(len(bundle.rows))]
    return {'Riwayat Training Metrik':table_rows([{'stage':stage,'fold':number,'epoch':h['epoch'],**h['train_online_metrics']} for stage,number,fit in [('CV',f['fold'],f['training']) for f in report['folds']]+[('REFIT',None,report['refit']['training'])] for h in fit['history']]),
            'Riwayat Validasi Metrik':table_rows([{'fold':f['fold'],'epoch':h['epoch'],**h['validation']} for f in report['folds'] for h in f['training']['history']]),
            'Riwayat Testing':table_rows([{'stage':'TEST_FINAL_ONCE',**report['test']['metrics']}]),'Panduan':guide,'Metrik Utama 0-1':table_rows(primary),'CV Mean SD':table_rows(cv_metric_summary(report)),
            'CV Tiap Fold':table_rows([{'fold':f['fold'],'best_epoch':f['training']['best_epoch'],**{k:f['metrics'][k] for k in MAIN_METRICS}} for f in report['folds']]),
            'Error Raw Diagnostik':table_rows(raw),'Baseline ST2 Normalized':table_rows(historical_rows()),
            'Benar Salah Persen':table_rows(counts),'History CV':table_rows(history),'History Refit':table_rows(report['refit']['training']['history']),
            'Learning Rate':table_rows(rates),'Prediksi Semua Essay':table_rows(all_essay_predictions({'S3':report},bundle,split,cfg)),
            'Prediksi Per Tahap':table_rows(predictions),'Confusion Subtotal':table_rows(confusion),'Toleransi Raw':table_rows(tolerances),
            'Metrik Per Soal':table_rows(questions),'Distribusi Per Skor':table_rows(scores),'Threshold CORN':table_rows(thresholds),
            'Rubrik Existing':table_rows(rubric_records),'BGE Coverage':table_rows(coverage),'Split':table_rows(splitrows),
            'Konfigurasi':[['field','value']]+[[k,v] for k,v in cfg.items()]+[['code_sha256',CODE_SHA256],['split_sha256',split['split_sha256']]],
            'Seleksi':[['field','value']]+[[k,v] for k,v in report['selection'].items()]}


def history_svg(report,path,loss=False):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="850" viewBox="0 0 1100 850"><rect width="1100" height="850" fill="#f5f9f7"/>']
    name='CORN conditional BCE eligible-pair mean, tidak dibatasi0–1' if loss else 'RMSE normalized0–1; raw score dibagi10'
    svg.append(f'<text x="25" y="28" font-size="18">{html.escape(name)}</text><text x="25" y="48" font-size="12">Hijau: TRAIN online; biru: VALIDATION. TEST tidak diukur per epoch.</text>')
    fits=[(f'CV fold{f["fold"]}',f['training']['history']) for f in report['folds']]+[('REFIT',report['refit']['training']['history'])]
    for i,(title,hist) in enumerate(fits):
        left=35+(i%2)*540;top=85+(i//2)*250;key='train_online_CORN_BCE' if loss else 'train_online_RMSE'
        training=[h[key] for h in hist];valid=[h.get('validation_CORN_BCE') if loss else h.get('validation',{}).get('RMSE') for h in hist]
        maxy=max([v for v in training+valid if v is not None]+[1.]) if loss else 1.
        svg.append(f'<text x="{left}" y="{top}" font-size="15">{title}</text><text x="{left}" y="{top+18}" font-size="11">y:0–{maxy:.3f}; epoch1–{len(hist)}</text>')
        for values,color in [(training,'#3b8067'),(valid,'#4b70a0')]:
            points=' '.join(f'{left+j*470/max(1,len(hist)-1):.2f},{top+205-float(v)*170/maxy:.2f}' for j,v in enumerate(values) if v is not None)
            if points:svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
    svg.append('</svg>');Path(path).write_text(''.join(svg),encoding='utf-8')


def export_results(report,bundle,split,cfg,rubric_records,coverage,bge,rubric,root):
    root=Path(root);validate_report(report,bundle,split,cfg,root)
    workbook=root/'Hasil_ST5_S3_CORN.xlsx';tables=build_tables(report,bundle,split,cfg,rubric_records,coverage);workbook_save(workbook,tables)
    from openpyxl.chart import LineChart,Reference
    book=load_workbook(workbook)
    for title in ['Metrik Utama 0-1','CV Tiap Fold','CV Mean SD','Metrik Per Soal','Distribusi Per Skor']:
        ws=book[title];heads={c.value:c.column for c in ws[1]}
        for name in ['RMSE','MAE','Pearson','QWK','AC2','mean','SD','RMSE_0_1','MAE_0_1']:
            if name in heads:
                for row in ws.iter_rows(min_row=2,min_col=heads[name],max_col=heads[name]):row[0].number_format='0.000000'
    ws=book['History Refit'];heads={c.value:c.column for c in ws[1]};chart=LineChart();chart.title='TRAIN online RMSE0–1';chart.y_axis.title='RMSE normalized0–1';chart.y_axis.scaling.min=0;chart.y_axis.scaling.max=1
    chart.add_data(Reference(ws,min_col=heads['train_online_RMSE'],min_row=1,max_row=ws.max_row),titles_from_data=True);chart.set_categories(Reference(ws,min_col=heads['epoch'],min_row=2,max_row=ws.max_row));ws.add_chart(chart,'L2')
    book.save(workbook);book.close()
    workbook_save(root/'04_Prediksi_dan_Evaluasi.xlsx',tables)
    workbook_save(root/'05_Riwayat_Pelatihan.xlsx',{k:v for k,v in tables.items() if k in ['Panduan','CV Mean SD','CV Tiap Fold','History CV','History Refit','Learning Rate','Threshold CORN','Rubrik Existing','Split','Konfigurasi','Seleksi','Riwayat Training Metrik','Riwayat Validasi Metrik','Riwayat Testing']})
    history_svg(report,root/'History_RMSE_0_1.svg');history_svg(report,root/'History_CORN_BCE.svg',True)
    contract=json.loads((root/'contract.json').read_text())['contract']
    if hashlib.sha256(bge.numpy().tobytes()).hexdigest()!=contract['bge_features_sha256'] or hashlib.sha256(rubric.numpy().tobytes()).hexdigest()!=contract['rubric_vector_sha256']:
        raise ValueError('Fitur yang diekspor berbeda dari training.')
    features=root/'frozen_bge_for_audit.npz';np.savez_compressed(features,features=bge.numpy(),rubric=rubric.numpy(),row_ids=np.asarray([r['row_id'] for r in bundle.rows]))
    dump(root/'split.json',split);dump(root/'baseline_historical_ST2.json',{'S3':HISTORICAL_S3_ST2,'S1_S2':BASELINES_ST2})
    dump(root/'sources.json',{'data_commit':DATA_COMMIT,'inputs':INPUTS,'cleaning':bundle.summary,
                              'corn_paper':'Shi, Cao, Raschka (2021), arXiv:2111.08851, https://arxiv.org/abs/2111.08851',
                              'author_code_commit':'9129c609d25de5bfcaf2ee10eec934049abee596',
                              'adaptations':['independent linear conditional head with local RNG initialization','expected-score decoder','effective-batch eligible denominator'],
                              'full_paper_read':False,'direct_AES_gain_proven':False})
    paths=[root/'04_Prediksi_dan_Evaluasi.xlsx',root/'05_Riwayat_Pelatihan.xlsx',workbook,features,root/'History_RMSE_0_1.svg',root/'History_CORN_BCE.svg']+[root/n for n in [
        'report.json','contract.json','selection_locked.json','refit_complete.json','test_predictions_locked.json','development_refit_insample.json',
        'split.json','sources.json','baseline_historical_ST2.json','model_final_refit.pt']]
    paths.extend(root/f'fold_{i}_complete.json' for i in range(1,6))
    if any(not p.is_file() for p in paths):raise ValueError('Output belum lengkap.')
    manifest={'experiment':EXPERIMENT,'code_sha256':CODE_SHA256,'seal':report['seal'],'scenarios':['S3'],'cv_fits':5,'refit_fits':1,'test_evaluations':1,
              'primary_error_scale':'RMSE/MAE normalized0–1 by full rubric span10','coefficients':'unchanged; signed values preserved',
              'decoder':'expected score=sum tail probabilities','test_used_for_selection':False,
              'files':[{'file':p.name,'bytes':p.stat().st_size,'sha256':digest(p)} for p in paths]}
    dump(root/'manifest.json',manifest);paths.append(root/'manifest.json')
    archive=root/'Hasil_ST5_S3_CORN.zip';pending=archive.with_suffix('.pending.zip')
    with zipfile.ZipFile(pending,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(paths,key=lambda p:(p.suffix=='.pt',p.name)):z.write(p,p.name,compress_type=zipfile.ZIP_STORED if p.suffix=='.pt' else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(pending) as z:
        if z.testzip() is not None:raise ValueError('ZIP CRC gagal.')
        for rec in manifest['files']:
            with z.open(rec['file']) as stream:
                h=hashlib.sha256();n=0
                for block in iter(lambda:stream.read(1024*1024),b''):h.update(block);n+=len(block)
            if h.hexdigest()!=rec['sha256'] or n!=rec['bytes']:raise ValueError('Hash ZIP tidak cocok.')
    pending.replace(archive);print('Hasil lengkap:',archive);return archive

# %% 15 · Prediksi baru tanpa nilai guru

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


# %% 16 · ZIP laporan mandiri dan bobot terpisah
def package_st5_results(archive_path,file_limit=30_000_000):
    archive_path=Path(archive_path);folder=archive_path.parent/'portable_output';folder.mkdir(exist_ok=True)
    # Reports contain complete files, never fragments of a master ZIP.
    with zipfile.ZipFile(archive_path) as z:
        names=[n for n in z.namelist() if not n.endswith('.pt')]
        manifest=json.loads(z.read('manifest.json'))
        manifest['files']=[x for x in manifest['files'] if not x['file'].endswith('.pt')]
        manifest['scope']='reports only; trained weights stored separately'
        blobs={n:z.read(n) for n in names if n!='manifest.json'}
    blobs['manifest.json']=json.dumps(manifest,ensure_ascii=False,indent=2).encode()
    paths=[];current={};budget=file_limit-100_000
    def save_report(items,index):
        p=folder/f'ST5_Report_{index:03d}.zip'
        recs=[{'file':n,'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()} for n,b in items.items()]
        with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED) as z:
            for n,b in items.items():z.writestr(n,b)
            z.writestr('PACKAGE_MANIFEST.json',json.dumps(recs,indent=2))
        with zipfile.ZipFile(p) as z:
            if z.testzip() is not None:raise ValueError('Report CRC gagal.')
            for r in recs:
                if hashlib.sha256(z.read(r['file'])).hexdigest()!=r['sha256']:raise ValueError('Report SHA gagal.')
        if p.stat().st_size>file_limit:raise ValueError('Report melebihi batas.')
        return p
    for name,blob in blobs.items():
        if len(blob)>budget:raise ValueError('Satu file laporan terlalu besar; pisahkan tabel/file utuh sebelum download.')
        if sum(map(len,current.values()))+len(blob)>budget:
            paths.append(save_report(current,len(paths)+1));current={}
        current[name]=blob
    if current:paths.append(save_report(current,len(paths)+1))
    # Standard .pt files hold cloned tensor pieces, not raw master-ZIP byte fragments.
    payload=torch.load(archive_path.parent/'model_final_refit.pt',map_location='cpu',weights_only=True)
    state=payload['state_dict'];metadata={k:v for k,v in payload.items() if k!='state_dict'}
    cap=min(24_000_000,file_limit-200_000);records=[];chunks={};size=0
    def flush():
        nonlocal chunks,size
        if not chunks:return
        number=len(records)+1;p=folder/f'ST5_Weights_{number:03d}.zip'
        pt=folder/'tensor_chunks.pt';torch.save(chunks,pt)
        rec={'file':p.name,'payload_sha256':digest(pt),'chunks':[]}
        for key,value in chunks.items():
            name,offset=key.rsplit('::',1)
            rec['chunks'].append({'key':key,'tensor':name,'offset':int(offset),'numel':value.numel(),
              'sha256':hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()})
        with zipfile.ZipFile(p,'w',zipfile.ZIP_STORED) as z:z.write(pt,'tensor_chunks.pt');z.writestr('PACKAGE_MANIFEST.json',json.dumps(rec,indent=2))
        pt.unlink()
        if p.stat().st_size>file_limit:raise ValueError('Weight package exceeds cap.')
        with zipfile.ZipFile(p) as z:
            if z.testzip() is not None:raise ValueError('Weights CRC gagal.')
        records.append(rec);paths.append(p);chunks={};size=0
    tensors=[]
    for name,t in state.items():
        flat=t.detach().cpu().contiguous().reshape(-1);stride=max(1,cap//max(1,t.element_size()))
        tensors.append({'name':name,'shape':list(t.shape),'dtype':str(t.dtype),'numel':t.numel(),
          'sha256':hashlib.sha256(flat.view(torch.uint8).numpy().tobytes()).hexdigest()})
        for start in range(0,max(1,flat.numel()),stride):
            value=flat[start:start+stride].clone();nb=value.numel()*value.element_size()
            if chunks and size+nb>cap:flush()
            chunks[f'{name}::{start}']=value;size+=nb
    flush()
    index={'tensors':tensors,'packages':records,'metadata':metadata,'original_file_sha256':digest(archive_path.parent/'model_final_refit.pt')}
    # Small companion ZIP contains index and executable reconstruction instructions.
    p=folder/'ST5_Weights_Index.zip'
    helper=RECONSTRUCT_ST5
    with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED) as z:z.writestr('WEIGHTS_INDEX.json',json.dumps(index,indent=2));z.writestr('reconstruct_st5.py',helper)
    paths.append(p);print('Laporan/bobot:',folder);return paths

def download_st5_result(paths):
    from google.colab import files
    import ipywidgets as widgets
    paths=[Path(p) for p in paths]
    for p in paths:print(p.name,round(p.stat().st_size/1e6,2),'MB',str(p))
    options=widgets.Dropdown(options=[(p.name,str(p)) for p in paths],description='File:')
    button=widgets.Button(description='Download file terpilih')
    button.on_click(lambda _:files.download(options.value))
    display(widgets.VBox([options,button]))
    print('Satu klik satu download. Laporan dapat dibaca tanpa bobot. Fallback: panel Files → portable_output → Download.')
    files.download(str(next(p for p in paths if p.name.startswith('ST5_Report_'))))

RECONSTRUCT_ST5="import io,json,hashlib,zipfile\nfrom pathlib import Path\nimport torch\nroot=Path(__file__).resolve().parent\nindex=json.loads((root/'WEIGHTS_INDEX.json').read_text());pieces={}\nfor rec in index['packages']:\n    with zipfile.ZipFile(root/rec['file']) as z:\n        assert z.testzip() is None\n        b=z.read('tensor_chunks.pt');assert hashlib.sha256(b).hexdigest()==rec['payload_sha256']\n        part=torch.load(io.BytesIO(b),map_location='cpu',weights_only=True)\n    assert set(part)=={x['key'] for x in rec['chunks']}\n    for c in rec['chunks']:\n        t=part[c['key']];assert t.numel()==c['numel']\n        assert hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()==c['sha256']\n        pieces.setdefault(c['tensor'],[]).append((c['offset'],t))\nstate={}\nfor rec in index['tensors']:\n    parts=sorted(pieces.pop(rec['name']));position=0\n    for start,t in parts:assert start==position;position+=t.numel()\n    assert position==rec['numel']\n    t=torch.cat([v for _,v in parts]).reshape(rec['shape']);assert str(t.dtype)==rec['dtype']\n    assert hashlib.sha256(t.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()==rec['sha256']\n    state[rec['name']]=t\nassert not pieces\ntorch.save({**index['metadata'],'state_dict':state},root/'model_final_refit.pt')\n(root/'RECONSTRUCTION_PROOF.json').write_text(json.dumps({'tensor_hashes_verified':True,'note':'torch.save file bytes may differ; tensor values verified'},indent=2))\nprint('Verified all tensors; reconstructed model_final_refit.pt')\n"
