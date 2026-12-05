"""ST2: S1/S2/S3 comparison, one teacher subtotal, existing rubric support.
Native code embedded in Colab. No execution on import. Outputs stay private.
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

SCENARIOS = ('S1', 'S2', 'S3')
TOLERANCE_REFERENCE = {
 'title': 'A Unified Framework to Elicit Structured Feedback for Interpretable Multi-Trait Essay Scoring',
 'authors': 'Shihang Yang, Sanwoo Lee, Ningning Zhao, Yunfang Wu', 'year': 2026,
 'verified_scope': 'author repository: CFMS-34 dual 0–5 summed to 0–10; evaluator QWK/MSE; no verified 0.7 rule',
 'full_paper_read': False,
 'repo_commit': '933489269eb9dbf5f6f00f8e8be6ba0ccebc3dbb',
 'url': 'https://github.com/Atiyahsama/HiFTS/blob/933489269eb9dbf5f6f00f8e8be6ba0ccebc3dbb/hifts/metrics.py',
 'decision': 'Use user-prespecified raw-score tolerance ±0.7 as secondary, not exact correctness or literature standard.',
}

EXPERIMENT = 'ST2_S1_S2_S3_Subtotal_Rubrik'
CODE_SHA256 = '23deadf706f068dadc75c278358ec46781d563b9f6f37d6b4c11e9bbfd241c42'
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

# %% 05 · Split kelompok dan lima fold terkunci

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

# %% 08 · Model S1, S2, S3: cabang encoder terpisah

class SingleScoreModel(nn.Module):
    """S1 RoBERTa; S2 frozen BGE + trainable readout; S3 fusion ST1 unchanged."""
    def __init__(self,roberta,rubric,cfg):
        super().__init__();self.scenario=cfg['scenario']
        if self.scenario not in SCENARIOS:raise ValueError('Skenario tidak dikenal.')
        use_roberta=self.scenario in ('S1','S3')
        if use_roberta:
            if roberta is None:raise ValueError('Encoder RoBERTa diperlukan.')
            self.roberta=roberta;roberta.requires_grad_(True)
            self.roberta_norm=nn.LayerNorm(768)
        if self.scenario in ('S2','S3'):
            self.projection=nn.Sequential(nn.Linear(1024,256),nn.LayerNorm(256))
        dims={'S1':768,'S2':256,'S3':1024}
        self.head=nn.Sequential(nn.Linear(dims[self.scenario],256),nn.GELU(),nn.Dropout(cfg['s3_mlp_dropout']),nn.Linear(256,1))
        self.register_buffer('rubric_vector',rubric.clone())
        width=cfg['rubric_attention_hidden']
        if use_roberta:
            self.sequence_pool=AnswerBiGRUCoAttentionMeanPool(cfg['s3_sequence_hidden'],cfg['pooling_attention_hidden'])
            self.scalar_mix=ScalarMix(cfg['scalar_mix_layers'],cfg['scalar_mix_gamma_init'])
            if roberta.config.num_hidden_layers<cfg['scalar_mix_layers']:raise ValueError('Layer encoder kurang.')
            self.rubric_query=nn.Linear(768 if self.scenario=='S1' else 1024,width,bias=False)
            self.rubric_key=nn.Linear(768,width,bias=False)
            self.rubric_residual=nn.Linear(768,768,bias=False)
        else:
            # Fixed BGE rubric conditions the trainable BGE feature readout.
            # No hidden RoBERTa path or online heavy BGE forwards during S2 training.
            self.rubric_query=nn.Linear(1024,256,bias=False)
            self.rubric_residual=nn.Linear(256,256,bias=False)
        nn.init.zeros_(self.rubric_residual.weight)

    def forward(self,windows=None,mapping=None,n_essays=None,bge=None,answer_mask=None,reference_mask=None):
        if self.scenario=='S2':
            base=self.projection(bge)
            supported=base*torch.tanh(self.rubric_query(self.rubric_vector))
            features=base+self.rubric_residual(supported)
        else:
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
            features=self.roberta_norm(essay)
            if self.scenario=='S3':features=torch.cat([features,self.projection(bge)],dim=1)
        prediction=self.head(features)
        if tuple(prediction.shape)!=(n_essays,1):raise ValueError('Harus satu skor per essay.')
        return prediction


class Engine:
    def __init__(self,model,bundle,bge,cfg,tok):
        self.model,self.rows,self.bge,self.cfg,self.tok=model,bundle.rows,bge,cfg,tok

    def forward(self,indices):
        ids=[int(i) for i in indices];device=next(self.model.parameters()).device
        if self.model.scenario=='S2':return self.model(n_essays=len(ids),bge=self.bge[ids].to(device))
        rows=[self.rows[i] for i in ids]
        windows,mapping,details=pair_batch_windows([r['text'] for r in rows],
                        [(r['question'],r['reference']) for r in rows],self.tok,device,
                        self.cfg['roberta_max_length'],self.cfg['roberta_overlap'],self.cfg)
        am=answer_token_mask(windows,mapping,details,self.tok.padding_side)
        rm=reference_token_mask(windows,mapping,details,self.tok.padding_side)
        features=None if self.model.scenario=='S1' else self.bge[ids].to(device)
        return self.model(windows,mapping,len(ids),features,am,rm)

    def predict(self,indices):
        self.model.eval();values=[]
        # S2 has cached frozen features: batch its lightweight readout.
        size=128 if self.model.scenario=='S2' else 1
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

# %% 10 · Training fold/refit: loss MSE, early stopping, checkpoint selesai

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
    batches=math.ceil(len(training)/cfg['effective_batch']);total_steps=batches*epochs
    warmup=min(int(cfg['warmup_ratio']*total_steps),max(0,total_steps-1))
    scheduler=get_linear_schedule_with_warmup(optimizer,warmup,total_steps)
    cuda=device_name()=='cuda';dtype=torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16
    scaler=torch.amp.GradScaler('cuda',enabled=cuda and dtype==torch.float16)
    generator=torch.Generator().manual_seed(seed)
    scenario=cfg['scenario'];stage=cfg.get('stage_label','CV');started=time.perf_counter()
    initial_rates={group['name']:group['lr'] for group in optimizer.param_groups}
    print(f'[{scenario} | {stage}] START | device otomatis={device_name()} | optimizer AdamW | '
          f'TRAIN n={len(training)}, VALIDATION n={0 if validation is None else len(validation)} | '
          f'encoder={"BGE frozen/cache" if scenario=="S2" else "RoBERTa fine-tuned"}',flush=True)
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
          'scalar_mix_weights':None if scenario=='S2' else model.scalar_mix.weights().detach().cpu().tolist(),
          'scalar_mix_gamma':None if scenario=='S2' else float(model.scalar_mix.gamma.detach().cpu().item()),
          'optimizer_steps':steps,'active_lr_steps':active,'amp_skips':skips,
          'schedule_horizon_epochs':epochs,'device_actual':device_name(),
          'initial_learning_rates':initial_rates,
          'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
          'encoder_policy':'BGE frozen/cache' if scenario=='S2' else 'RoBERTa fine-tuned'}
    return model,engine,info

# %% 11 · Satu 5CV, kunci refit, satu TEST; reuse hasil selesai

def run_training(bundle,bge,rubric,cfg,tok,split,root,model_factory=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    contract={'code':CODE_SHA256,'dataset':bundle.source_sha256,'rubric':INPUTS['rubric']['sha256'],
              'cfg':cfg,'split':split['split_sha256'],'torch':str(torch.__version__),
              'transformers':version('transformers'),'device':device_name(),
              'gpu':torch.cuda.get_device_name() if torch.cuda.is_available() else None,
              'bge_features_sha256':None if cfg['scenario']=='S1' else hashlib.sha256(bge.numpy().tobytes()).hexdigest(),
              'rubric_vector_sha256':hashlib.sha256(rubric.numpy().tobytes()).hexdigest()}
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
                    'predictions':prediction_rows(bundle,part['validation'],p,cfg,'VALIDATION_OOF',number)}
            dump(result_path,result);del model,engine;release()
        print_stage_summary(scenario,f'CV {number}',result['metrics'],cfg)
        folds.append(result);oof.extend(result['predictions'])
    refit_epochs=int(math.ceil(float(np.median([f['training']['best_epoch'] for f in folds]))))
    locked={'seal':seal,'refit_epochs':refit_epochs,'selection':'ceil median CV best epoch; min validation RMSE',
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
                    'purpose':'one_output_subtotal_refit_not_fold_weights'},temp)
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
              'predictions':prediction_rows(bundle,split['test'],p,cfg,'TEST')}
        dump(test_path,test)
    train_path=root/'development_refit_insample.json'
    if train_path.exists():
        train=json.loads(train_path.read_text())
        if train['seal']!=seal or train['weights_sha256']!=refit['weights_sha256']:raise ValueError('TRAIN beda checkpoint.')
    else:
        p=engine.predict(split['development'])
        train={'seal':seal,'weights_sha256':refit['weights_sha256'],
               'metrics':score_metrics(bundle.y[split['development']],p,cfg),
               'predictions':prediction_rows(bundle,split['development'],p,cfg,'TRAIN_REFIT_IN_SAMPLE')}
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

# %% 12 · Pemeriksaan hasil sebelum ekspor

def validate_report(report,bundle,split,cfg,root):
    if report['cfg']!=cfg or report['split_sha256']!=split['split_sha256']:
        raise ValueError('Konfigurasi/split laporan berbeda.')
    if len(report['folds'])!=cfg['folds'] or report['selection']['test_used_for_selection']:
        raise ValueError('Protokol fold/selection tidak cocok.')
    for stage,indices in [('oof',split['development']),('test',split['test']),('train_refit',split['development'])]:
        rows=report[stage]['predictions'];expected={bundle.rows[i]['row_id']:float(bundle.y[i]) for i in indices}
        if len(rows)!=len(expected) or {r['row_id'] for r in rows}!=set(expected):raise ValueError('Cakupan prediksi salah: '+stage)
        if any(r['teacher_subtotal']!=expected[r['row_id']] for r in rows):raise ValueError('Label berubah.')
        computed=score_metrics([r['teacher_subtotal'] for r in rows],[r['prediction_raw'] for r in rows],cfg)
        if identity(computed)!=identity(report[stage]['metrics']):raise ValueError('Metrik tidak cocok prediksi: '+stage)
        for r in rows:
            if r['prediction_normalized']!=r['prediction_raw']/10 or r['teacher_normalized']!=r['teacher_subtotal']/10:
                raise ValueError('Normalisasi per jawaban rusak.')
            if r['within_tolerance']!=bool(abs(r['teacher_subtotal']-r['prediction_raw'])<=cfg['tolerance_points']+1e-12):
                raise ValueError('Status toleransi rusak.')
            if r['absolute_error_raw']!=abs(r['teacher_subtotal']-r['prediction_raw']):
                raise ValueError('Selisih mentah per jawaban rusak.')
            ordinal=int(ordinal_copy([r['prediction_raw']],cfg)[0])
            if ordinal!=r['prediction_rounded'] or bool(ordinal==r['teacher_subtotal'])!=r['exact_rounded']:
                raise ValueError('Hitungan tepat/pembulatan rusak.')
    epochs=int(math.ceil(float(np.median([f['training']['best_epoch'] for f in report['folds']]))))
    if epochs!=report['selection']['refit_epochs'] or len(report['refit']['training']['history'])!=epochs:raise ValueError('Refit bukan epoch CV.')
    oof_lookup={r['row_id']:r for r in report['oof']['predictions']}
    for number,(f,part) in enumerate(zip(report['folds'],split['folds']),1):
        history=f['training']['history'];best=min(history,key=lambda r:r['validation']['RMSE'])['epoch']
        if best!=f['training']['best_epoch']:raise ValueError('Best epoch bukan minimum val RMSE.')
        if f['fold']!=number or f['validation_indices']!=part['validation']:raise ValueError('Partisi fold berubah.')
        if [r['epoch'] for r in history]!=list(range(1,len(history)+1)):raise ValueError('History epoch tidak kontinu.')
        if any(not math.isfinite(r['train_online_MSE_normalized']) or r['train_online_MSE_normalized']<0 for r in history):
            raise ValueError('History loss tidak valid.')
        rows=f['predictions'];expected={bundle.rows[i]['row_id'] for i in part['validation']}
        if len(rows)!=len(expected) or {r['row_id'] for r in rows}!=expected:raise ValueError('ID fold tidak cocok.')
        if any(r!=oof_lookup[r['row_id']] for r in rows):raise ValueError('Prediksi fold tidak cocok OOF.')
        recomputed=score_metrics([r['teacher_subtotal'] for r in rows],[r['prediction_raw'] for r in rows],cfg)
        if identity(recomputed)!=identity(f['metrics']):raise ValueError('Metrik fold tidak cocok.')
    if digest(Path(root)/'model_final_refit.pt')!=report['refit']['weights_sha256']:raise ValueError('Bobot final berubah.')
    return True


# %% 13 · Rubrik RoBERTa frozen untuk S1, ringkasan CV dan status run

def prepare_roberta_rubric(text,cfg,root,tok):
    contract={'text':text,'model':cfg['roberta'],'maximum':cfg['roberta_max_length'],
              'overlap':cfg['roberta_overlap'],'pooling':'mean_CLS_then_L2_frozen'}
    path=Path(root)/'cache'/('rubric_roberta_'+identity(contract)+'.npz')
    path.parent.mkdir(parents=True,exist_ok=True);meta=path.with_suffix('.json')
    if path.exists() and meta.exists():
        proof=json.loads(meta.read_text())
        if proof['contract']!=identity(contract) or proof['sha256']!=digest(path):raise ValueError('Cache rubric RoBERTa rusak.')
        with np.load(path,allow_pickle=False) as data:vec=data['vector']
    else:
        model=encoder(cfg,'roberta').requires_grad_(False).to(device_name()).eval()
        chunks,info=content_windows(text,tok,cfg['roberta_max_length'],cfg['roberta_overlap'])
        parts=[]
        with torch.no_grad():
            for chunk in chunks:
                w={k:v.to(device_name()) for k,v in tok.pad([chunk],return_tensors='pt').items()}
                parts.append(model(**w,return_dict=True).last_hidden_state[:,0].float())
        vec=torch.nn.functional.normalize(torch.cat(parts).mean(0,keepdim=True),dim=1).cpu().numpy().astype('float32')
        del model;release()
        temp=path.with_suffix('.pending')
        with temp.open('wb') as f:np.savez_compressed(f,vector=vec)
        temp.replace(path);dump(meta,{'contract':identity(contract),'sha256':digest(path)})
    if vec.shape!=(1,768) or not np.isfinite(vec).all() or not np.allclose(np.linalg.norm(vec,axis=1),1,atol=1e-4):
        raise ValueError('Rubric RoBERTa harus 1×768, finite dan L2.')
    return torch.from_numpy(vec)


MAIN_METRICS=('RMSE','NRMSE_full_rubric','MAE','NMAE_full_rubric','Pearson','QWK','AC2')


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


def print_cv_summary(report):
    scenario=report['cfg']['scenario'];rows=cv_metric_summary(report)
    print(f'\n[{scenario}] CV SUMMARY · mean ± SD dari {len(report["folds"])} fold, bukan pooled OOF',flush=True)
    for r in rows:
        print(f'  {r["metric"]}: {fmt_metric(r["mean"],r["metric"])} ± {fmt_metric(r["SD"],r["metric"])} (defined {r["n_defined_folds"]}/{r["n_total_folds"]})')

# %% 14 · Laporan learnable: data lengkap, metrik benar, bold kesalahan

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
             'stage':preds['S1']['stage'],'teacher_subtotal':float(bundle.y[i]),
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


def build_tables(reports,bundle,split,cfg,rubric_records,coverage):
    cv=[];metrics_rows=[];counts=[];history=[];refit=[];folds=[];predictions=[];confusion=[];tolerances=[]
    by_question=[]
    for scenario in SCENARIOS:
        report=reports[scenario];cv.extend(cv_metric_summary(report))
        for stage,key in [('TRAIN_REFIT_IN_SAMPLE','train_refit'),('POOLED_OOF','oof'),('TEST','test')]:
            values=report[key]['metrics'];rows=report[key]['predictions']
            metrics_rows.append({'scenario':scenario,'stage':stage,**values})
            counts.append(count_summary(scenario,stage,rows,cfg));predictions.extend(rows)
            for teacher in range(11):
                for predicted in range(11):
                    confusion.append({'scenario':scenario,'stage':stage,'teacher':teacher,'prediction':predicted,
                                      'n':sum(r['teacher_subtotal']==teacher and r['prediction_rounded']==predicted for r in rows)})
            for tol in sorted({0.,.5,cfg['tolerance_points'],1.,2.}):
                yes=sum(r['absolute_error_raw']<=tol+1e-12 for r in rows)
                tolerances.append({'scenario':scenario,'stage':stage,'tolerance_points':tol,'within':yes,
                                   'outside':len(rows)-yes,'within_fraction':yes/len(rows),'outside_fraction':1-yes/len(rows),
                                   'basis':'raw absolute error; operational sensitivity, not a literature standard'})
            for q in sorted({r['question_no'] for r in rows}):
                part=[r for r in rows if r['question_no']==q]
                by_question.append({'scenario':scenario,'stage':stage,'question_no':q,
                                    **score_metrics([r['teacher_subtotal'] for r in part],[r['prediction_raw'] for r in part],cfg)})
        # Coverage counts only: do not compute a pooled generalization metric from OOF+TEST.
        counts.append(count_summary(scenario,'ALL_ESSAYS_OOF_PLUS_TEST_DESCRIPTIVE',
                                    report['oof']['predictions']+report['test']['predictions'],cfg))
        for f in report['folds']:
            folds.append({'scenario':scenario,'fold':f['fold'],'best_epoch':f['training']['best_epoch'],**f['metrics']})
            for r in f['training']['history']:
                history.append({'scenario':scenario,'stage':'CV','fold':f['fold'],
                                **{k:v for k,v in r.items() if k!='validation'},
                                **{'val_'+k:v for k,v in r['validation'].items() if k!='undefined_reasons'}})
        refit.extend({'scenario':scenario,'stage':'REFIT',**r} for r in report['refit']['training']['history'])
    macro=[]
    for stage in ['CV_MEAN','POOLED_OOF','TEST']:
        for metric in MAIN_METRICS:
            vals=([next(r['mean'] for r in cv if r['scenario']==s and r['metric']==metric) for s in SCENARIOS] if stage=='CV_MEAN'
                  else [reports[s]['oof' if stage=='POOLED_OOF' else 'test']['metrics'][metric] for s in SCENARIOS])
            valid=[x for x in vals if x is not None]
            macro.append({'stage':stage,'metric':metric,'macro_mean_scenarios':float(np.mean(valid)) if valid else None,
                          'n_defined_scenarios':len(valid),'n_scenarios':3,
                          'note':'descriptive average of three methods, not the score of a model or ensemble'})
    guide=[['Bagian','Cara membaca'],
       ['Target','Satu Skor_Total guru per essay, 0–10. Jumlah empat aspek, bukan label holistik independen.'],
       ['Skenario','S1 RoBERTa fine-tuned; S2 BGE frozen + trainable readout; S3 fusion. Dataset/split/CV/target/metrik sama.'],
       ['Rubrik S1','Deskriptor existing di-encode RoBERTa pretrained frozen (768); query attention di token RoBERTa jawaban. Tidak memakai BGE.'],
       ['Rubrik S2','Deskriptor BGE frozen (1024) mengondisikan fitur BGE projected256 via tanh/product/residual. Tidak memakai RoBERTa.'],
       ['Rubrik S3','Query BGE rubric pada token RoBERTa + residual, lalu concat BGE; mengikuti S3 ST1.'],
       ['Batas pembanding','Ini perbandingan resep encoder/readout, bukan ablasi encoder dengan seluruh head/conditioning identik. Inklusi rubrik belum membuktikan manfaatnya.'],
       ['CV mean SD','Rata-rata aritmetika metrik tiap fold, SD sampel ddof1. Metrik undefined tidak diisi0; jumlah fold defined dicatat.'],
       ['Pooled OOF','Dihitung dari seluruh prediksi out-of-fold; terpisah dari CV mean. Keduanya bisa berbeda karena metrik nonlinear.'],
       ['TEST','Satu evaluasi tiap skenario setelah epoch refit terkunci dari CV. Bukan rata-rata history atau jumlah prediksi benar.'],
       ['Macro skenario','Rata-rata tiga nilai metrik metode, deskriptif. Tidak berarti model gabungan atau hasil generalisasi model tertentu.'],
       ['Persentase','Benar/salah dihitung count/N pada tahap yang sama. Ini tidak digunakan menghitung RMSE/Pearson/QWK/AC2.'],
       ['Tepat kategori','Kategori bulat sama subtotal guru. Salah kategori dibold merah; highlight mayoritas mengikuti hasil nyata.'],
       ['Toleransi ±0.7','|prediksi raw−guru|≤0,7, inklusif. Pilihan operasional usulan pengguna sebelum run; bukan standar paper terverifikasi. Tidak mengubah skor guru atau empat metrik utama.'],
       ['Contoh toleransi','Guru7,prediksi7,6: salah kategori (bulat8), tetapi dalam toleransi0,7. Kedua status ditampilkan terpisah.'],
       ['Normalisasi','NRMSE/NMAE utama dibagi span rubrik penuh10. Diagnostic span aktif6 dipisahkan. QWK/Pearson/AC2 tidak dibagi rentang.'],
       ['Seluruh essay','OOF2148+TEST540 digabung hanya untuk daftar cakupan2688 jawaban, bukan pooled metrik generalisasi. Dua nol pending ditampilkan tanpa prediksi.'],
       ['TRAIN history','Loss online dan RMSE_online=sqrt(MSE online)×10 memakai prediksi saat model berubah. Bukan RMSE seluruh TRAIN pada checkpoint yang sama.'],
       ['TRAIN final','TRAIN_REFIT_IN_SAMPLE dievaluasi sesudah refit, bukan bukti generalisasi. VALIDATION history dan TEST terpisah.'],
       ['Early stopping','Minimum validation RMSE, patience5; restore best checkpoint. Refit fixed ceil median best epoch CV; TEST tidak ikut memilih.'],
       ['Privasi dan bobot','ZIP berisi teks jawaban, prediksi dan tiga checkpoint refit untuk audit. Jangan unggah publik. BGE pretrained/fold weights tidak disertakan.'],
       ['Reuse','Completed folds/refit/TEST direuse hanya jika seal/hash cocok; fit terputus diulang. Reset runtime menghapus cache lokal.'],
       ['Cakupan nol','2690 sumber,2688 diprediksi. Dua nol pending dikecualikan sesuai E48, bukan diubah atau disebut selalu invalid. Kategori0 belum dievaluasi.'],
       ['Holdout','Siswa/duplikat terpisah, pertanyaan sama. Bukan cross-prompt; holdout historis eksploratif.']]
    tables={'Panduan':guide,'CV Mean SD':table_rows(cv),'Metrik OOF TEST TRAIN':table_rows(metrics_rows),
            'Macro Skenario':table_rows(macro),'Benar Salah Persen':table_rows(counts),
            'CV Tiap Fold':table_rows(folds),'History Training CV':table_rows(history),
            'History Refit':table_rows(refit),'Prediksi Semua Essay':table_rows(all_essay_predictions(reports,bundle,split,cfg)),
            'Prediksi Per Tahap':table_rows(predictions),'Confusion Subtotal':table_rows(confusion),
            'Toleransi Raw':table_rows(tolerances),'Metrik Per Soal':table_rows(by_question),
            'Rubrik Existing':table_rows(rubric_records),'BGE Coverage':table_rows(coverage),
            'Config dan Referensi':[['field','value']]+[[k,v] for k,v in cfg.items()]+[['tolerance_reference',TOLERANCE_REFERENCE]],
            'Data dan Split':[['field','value'],['summary',bundle.summary],['split_sha256',split['split_sha256']],
                              ['data_sha256',bundle.source_sha256],['code_sha256',CODE_SHA256]]}
    return tables,counts,cv,metrics_rows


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


def history_svg(report,path,mode='RMSE'):
    if mode not in ['RMSE','LOSS']:raise ValueError('Unknown history mode.')
    colors=['#255f49','#a34a2c','#395e91','#8d4987','#8a741d'];series=[]
    for f in report['folds']:
        h=f['training']['history'];color=colors[(f['fold']-1)%5]
        series.append((f"Fold {f['fold']} TRAIN online",[r['train_online_RMSE_equivalent_raw'] if mode=='RMSE' else r['train_online_MSE_normalized'] for r in h],color,True))
        series.append((f"Fold {f['fold']} VALIDATION",[r['validation']['RMSE'] if mode=='RMSE' else r['validation_MSE_normalized'] for r in h],color,False))
    xmax=max(len(s[1]) for s in series);ymax=max(v for s in series for v in s[1])*1.1 or 1
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="640" viewBox="0 0 1000 640">',
           '<rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" font-size="13" fill="#243d35">',
           f'<text x="70" y="25" font-size="18">{report["cfg"]["scenario"]} · CV history · {"RMSE poin 0–10" if mode=="RMSE" else "loss MSE target normalisasi 0–1"}</text>']
    for i in range(6):
        v=ymax*i/5;y=45+390*(1-i/5)
        parts.append(f'<path d="M70,{y}h870" stroke="#e0e6e2"/><text x="15" y="{y+4}">{v:.2f}</text>')
    for j,(label,values,color,dashed) in enumerate(series):
        points=' '.join(f'{70+(i/max(1,xmax-1))*870:.1f},{45+390*(1-v/ymax):.1f}' for i,v in enumerate(values))
        dash='stroke-dasharray="5,4"' if dashed else ''
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2" {dash}/>')
        lx=70+(j%2)*450;ly=485+(j//2)*25
        parts.append(f'<path d="M{lx},{ly-4}h25" stroke="{color}" {dash}/><text x="{lx+33}" y="{ly}">{label}</text>')
    parts.append(f'<text x="70" y="455">Epoch1–{xmax}; putus=TRAIN online, utuh=VALIDATION. TEST satu evaluasi, bukan kurva epoch.</text></g></svg>')
    Path(path).write_text(''.join(parts))


def render_html_report(path,reports,tables,counts,cv,bundle,cfg):
    e=lambda x:html.escape(str(x),quote=True)
    parts=['''<!doctype html><html lang="id"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ST2 · S1/S2/S3</title><style>
:root{font:16px/1.6 system-ui;color:#203b33;background:#f4f6f2}body{max-width:1400px;margin:auto;padding:24px}h1,h2,h3{line-height:1.25}nav{position:sticky;top:0;background:#f4f6f2;border-bottom:1px solid #dce4dd;padding:12px;display:flex;flex-wrap:wrap;gap:16px;z-index:2}a{color:#245940}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px}.card,section{background:white;border:1px solid #dce4dd;border-radius:16px;padding:22px;margin:18px 0}.good{color:#236044}.bad{color:#a42c27}.muted{color:#617069}.big{font-size:1.65rem;font-weight:700}.bar{height:14px;display:flex;background:#f3d5d1;border-radius:8px;overflow:hidden}.bar i{background:#39835a}.scroll{overflow:auto;max-height:72vh;border:1px solid #dce4dd}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{text-align:left;padding:10px;border-bottom:1px solid #e2e6e1;white-space:nowrap}th{position:sticky;top:0;background:#e8efe8;z-index:1}tr.wrong td{font-weight:700;background:#fff0ee;color:#8e2822}details{max-width:600px;white-space:normal}button,select,input{padding:10px;border:1px solid #bbcdbf;border-radius:8px;background:white;color:#244b36;margin:5px}caption{text-align:left;padding:10px}.note{border-left:4px solid #8ea982;padding:12px;background:#edf3e9}small{font-size:.85rem}</style>
<h1>ST2 · S1 / S2 / S3</h1><p>Satu subtotal guru per essay · skala 0–10 · data dan split sama</p>
<nav><a href="#ringkasan">Ringkasan TEST</a><a href="#cv">CV mean ± SD</a><a href="#history">History</a><a href="#prediksi">Prediksi setiap essay</a><a href="#panduan">Cara membaca</a></nav>
<p class="note">Tepat kategori dan dalam toleransi adalah dua ukuran berbeda. ±0,7 merupakan pilihan operasional pengguna, bukan standar paper. Empat metrik utama tidak diubah oleh toleransi.</p><section id="ringkasan"><h2>TEST · evaluasi setelah refit</h2><div class="grid">''']
    for s in SCENARIOS:
        m=reports[s]['test']['metrics'];n=m['n'];yes=m['exact_rounded'];no=n-yes;tol=m['within_tolerance_count']
        majority='tepat kategori lebih banyak' if yes>no else 'salah kategori lebih banyak' if no>yes else 'tepat dan salah imbang'
        parts.append(f'<div class="card"><h3>{s}</h3><div class="big good">{yes}/{n} tepat · {yes/n:.1%}</div>'
                     f'<p class="bad">{no}/{n} salah · {no/n:.1%}</p><div class="bar" aria-label="benar {yes}, salah {no}"><i style="width:{yes/n*100:.4f}%"></i></div>'
                     f'<p><strong>{majority}</strong></p><p>Dalam ±{cfg["tolerance_points"]:g}: <strong>{tol}/{n} ({tol/n:.1%})</strong><br>'
                     f'Di luar: {n-tol}/{n} ({(n-tol)/n:.1%})</p><small>RMSE {fmt(m["RMSE"])} · NRMSE {m["NRMSE_full_rubric"]:.2%}<br>'
                     f'Pearson {fmt(m["Pearson"])} · QWK {fmt(m["QWK"])} · AC2 {fmt(m["AC2"])}</small></div>')
    parts.append('</div><p>Warna hijau/merah adalah status. Kalimat mayoritas mengikuti hitungan; tidak diasumsikan hasil selalu baik.</p></section><section id="cv"><h2>CV · mean ± SD</h2><p>Setiap metrik dihitung pada tiap fold terlebih dahulu, lalu dirata-ratakan tanpa bobot. Pooled OOF tersedia terpisah di Excel.</p><div class="scroll"><table><tr><th>Skenario</th><th>Metrik</th><th>Mean ± SD</th><th>Fold defined</th></tr>')
    for r in cv:parts.append(f'<tr><td>{r["scenario"]}</td><td>{e(r["metric"])}</td><td>{fmt_metric(r["mean"],r["metric"])} ± {fmt_metric(r["SD"],r["metric"])}</td><td>{r["n_defined_folds"]}/{r["n_total_folds"]}</td></tr>')
    parts.append('</table></div></section><section id="history"><h2>Training dan VALIDATION history</h2><p>Loss dan RMSE_online di TRAIN dikumpulkan ketika model sedang berubah. VALIDATION RMSE berasal dari checkpoint akhir epoch; early stopping memakai VALIDATION. Refit history lengkap di Excel/JSON.</p>')
    for s in SCENARIOS:
        parts.append(f'<details><summary>{s} · lihat kurva dan history per epoch</summary><h4>RMSE</h4><img style="width:100%" src="History_{s}.svg" alt="{s} TRAIN online dan VALIDATION RMSE"><h4>Loss</h4><img style="width:100%" src="Loss_{s}.svg" alt="{s} TRAIN online dan VALIDATION loss"><div class="scroll"><table><tr><th>Fold</th><th>Epoch</th><th>TRAIN loss</th><th>TRAIN RMSE_online</th><th>VAL loss</th><th>VAL RMSE</th><th>VAL QWK</th></tr>')
        for f in reports[s]['folds']:
            for r in f['training']['history']:
                parts.append(f'<tr><td>{f["fold"]}</td><td>{r["epoch"]}</td><td>{fmt(r["train_online_MSE_normalized"],6)}</td><td>{fmt(r["train_online_RMSE_equivalent_raw"])}</td><td>{fmt(r["validation_MSE_normalized"],6)}</td><td>{fmt(r["validation"]["RMSE"])}</td><td>{fmt(r["validation"]["QWK"])}</td></tr>')
        parts.append('</table></div></details>')
    parts.append('</section><section id="prediksi"><h2>Prediksi tiap essay</h2><p>OOF dan TEST tetap berlabel. Baris salah kategori dibold merah; klik teks untuk membaca soal, kunci dan jawaban. Dua nol pending ada di Excel tanpa prediksi.</p><label>Skenario <select id="scenario"><option>S1</option><option>S2</option><option>S3</option></select></label><label>Tahap <select id="stage"><option value="ALL">OOF + TEST (daftar cakupan)</option><option value="VALIDATION_OOF">OOF</option><option value="TEST">TEST</option></select></label><label>Status <select id="status"><option value="ALL">Semua</option><option value="WRONG">Salah kategori</option><option value="EXACT">Tepat kategori</option><option value="OUTSIDE">Di luar toleransi</option></select></label><input id="search" placeholder="Cari ID atau teks" aria-label="Cari ID atau teks"><p id="counter"></p><div class="scroll"><table><thead><tr><th>ID</th><th>Tahap</th><th>Soal</th><th>Guru</th><th>Raw</th><th>Bulat</th><th>Error</th><th>Kategori</th><th>Toleransi</th><th>Teks</th></tr></thead><tbody id="body"></tbody></table></div><button id="prev">Sebelumnya</button><span id="page"></span><button id="next">Berikutnya</button></section><section id="panduan"><h2>Cara membaca laporan</h2>')
    for title,description in tables['Panduan'][1:]:parts.append(f'<details><summary>{e(title)}</summary><p>{e(description)}</p></details>')
    payload={s:reports[s]['oof']['predictions']+reports[s]['test']['predictions'] for s in SCENARIOS}
    # Embed JSON inertly: student text can contain script tags. Escape HTML codepoints.
    data=json.dumps(payload,ensure_ascii=False,allow_nan=False).replace('&','\\u0026').replace('<','\\u003c').replace('>','\\u003e').replace('\u2028','\\u2028').replace('\u2029','\\u2029')
    parts.append('</section><script type="application/json" id="preddata">'+data+'</script>')
    parts.append('''<script>
const data=JSON.parse(document.getElementById('preddata').textContent),el=id=>document.getElementById(id);let page=0;
function cell(tr,text){const td=document.createElement('td');td.textContent=text;tr.append(td);return td}
function render(){let rows=data[el('scenario').value],stage=el('stage').value,status=el('status').value,q=el('search').value.toLocaleLowerCase();
rows=rows.filter(r=>(stage==='ALL'||r.stage===stage)&&(status==='ALL'||(status==='WRONG'&&!r.exact_rounded)||(status==='EXACT'&&r.exact_rounded)||(status==='OUTSIDE'&&!r.within_tolerance))&&(!q||(r.row_id+' '+r.answer+' '+r.question).toLocaleLowerCase().includes(q)));
let pages=Math.max(1,Math.ceil(rows.length/50));page=Math.min(Math.max(0,page),pages-1);el('body').replaceChildren();
for(const r of rows.slice(page*50,page*50+50)){const tr=document.createElement('tr');if(!r.exact_rounded)tr.className='wrong';
for(const x of [r.row_id,r.stage,r.question_no,r.teacher_subtotal,r.prediction_raw.toFixed(3),r.prediction_rounded,r.absolute_error_raw.toFixed(3),r.exact_rounded?'TEPAT':'SALAH',r.within_tolerance?'DALAM':'DI LUAR'])cell(tr,x);
const td=cell(tr,''),d=document.createElement('details'),sum=document.createElement('summary');sum.textContent='Baca jawaban';d.append(sum);
for(const [label,text] of [['Soal',r.question],['Kunci',r.reference],['Jawaban',r.answer]]){const p=document.createElement('p'),b=document.createElement('strong');b.textContent=label+': ';p.append(b,document.createTextNode(text));d.append(p)}td.append(d);el('body').append(tr)}
el('counter').textContent=rows.length+' prediksi sesuai filter. Angka ini daftar cakupan, bukan pooled metrik generalisasi.';el('page').textContent=(page+1)+' / '+pages;el('prev').disabled=page===0;el('next').disabled=page===pages-1}
for(const id of ['scenario','stage','status','search'])el(id).addEventListener(id==='search'?'input':'change',()=>{page=0;render()});el('prev').onclick=()=>{page--;render()};el('next').onclick=()=>{page++;render()};render();
</script></html>''')
    Path(path).write_text(''.join(parts),encoding='utf-8')

# %% 15 · Gate akhir, ZIP semua skenario dan auto-download

def validate_comparison(reports,bundle,split,cfg,run_dirs):
    if set(reports)!=set(SCENARIOS):raise ValueError('S1/S2/S3 belum lengkap.')
    for s in SCENARIOS:
        scenario_cfg={**cfg,'scenario':s}
        validate_report(reports[s],bundle,split,scenario_cfg,run_dirs[s])
        if reports[s]['cfg']['scenario']!=s:raise ValueError('Skenario tertukar.')
        if reports[s]['cfg']['tolerance_points']!=cfg['tolerance_points']:raise ValueError('Toleransi berubah setelah run.')
    return True


def export_comparison(reports,bundle,split,cfg,rubric_records,coverage,root,run_dirs):
    root=Path(root);validate_comparison(reports,bundle,split,cfg,run_dirs)
    folder=root/'hasil_perbandingan';folder.mkdir(exist_ok=True)
    tables,counts,cv,metric_rows=build_tables(reports,bundle,split,cfg,rubric_records,coverage)
    workbook_save(folder/'Hasil_ST2_S1_S2_S3.xlsx',tables)
    render_html_report(folder/'Laporan_ST2.html',reports,tables,counts,cv,bundle,cfg)
    for s in SCENARIOS:
        history_svg(reports[s],folder/f'History_{s}.svg')
        history_svg(reports[s],folder/f'Loss_{s}.svg',mode='LOSS')
        dest=folder/s;dest.mkdir(exist_ok=True)
        for name in ['report.json','contract.json','selection_locked.json','refit_complete.json','test_predictions_locked.json','development_refit_insample.json']:
            shutil.copyfile(Path(run_dirs[s])/name,dest/name)
    dump(folder/'split.json',split)
    dump(folder/'sources.json',{'commit':DATA_COMMIT,'inputs':INPUTS,'dataset_summary':bundle.summary,
                              'tolerance_reference':TOLERANCE_REFERENCE,'operational_tolerance':cfg['tolerance_points']})
    manifest={'experiment':EXPERIMENT,'status':'COMPLETED_ALL_SCENARIOS','code_sha256':CODE_SHA256,
              'files':{str(p.relative_to(folder)):digest(p) for p in sorted(folder.rglob('*')) if p.is_file() and p.name!='manifest.json'},
              'refit_weights':{s:reports[s]['refit']['weights_sha256'] for s in SCENARIOS}}
    dump(folder/'manifest.json',manifest)
    archive=root/'Hasil_ST2_S1_S2_S3_Subtotal_Rubrik.zip';temp=archive.with_suffix('.pending')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(folder.rglob('*')):
            if p.is_file():z.write(p,str(p.relative_to(folder)))
        for s in SCENARIOS:z.write(Path(run_dirs[s])/'model_final_refit.pt',s+'/model_final_refit.pt',compress_type=zipfile.ZIP_STORED)
    with zipfile.ZipFile(temp) as z:
        if z.testzip() is not None:raise ValueError('CRC ZIP gagal.')
        for name,sha in manifest['files'].items():
            with z.open(name) as stream:
                h=hashlib.sha256()
                for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
                if h.hexdigest()!=sha:raise ValueError('Hash ZIP berbeda: '+name)
        for s in SCENARIOS:
            with z.open(s+'/model_final_refit.pt') as stream:
                h=hashlib.sha256()
                for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
                if h.hexdigest()!=manifest['refit_weights'][s]:raise ValueError('Bobot ZIP tidak cocok.')
    temp.replace(archive)
    print('ZIP selesai:',archive,'| ukuran MB:',round(archive.stat().st_size/1024**2,1),flush=True)
    return archive


def auto_download(archive):
    archive=Path(archive)
    if not archive.is_file():raise FileNotFoundError('ZIP hasil belum dibuat.')
    try:
        from google.colab import files
        files.download(str(archive))
    except ImportError:print('Di luar Colab. ZIP:',archive)
    except Exception as error:
        print('Browser belum menerima unduhan:',type(error).__name__,str(error))
        print('Ulangi cell unduh atau ambil ZIP dari panel Files:',archive)
