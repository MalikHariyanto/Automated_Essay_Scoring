import os, json, math, hashlib, random, warnings, re, itertools, unicodedata
import zipfile, gc, logging, time, urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize
from openpyxl import Workbook, load_workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["USE_TORCH"] = "1"
from transformers.utils import import_utils
if not hasattr(import_utils, "_torchvision_available"):
    raise RuntimeError("Versi Transformers tidak sesuai setup Kode2.")
import_utils._torchvision_available = False
from transformers import AutoModel, AutoTokenizer
from huggingface_hub import hf_hub_download

CODE_SHA256 = "fa7f6245b26e59627a7bd6f0bbf1add77fd4c47fd231709d256f0e4968a88b98"
EXPECTED_DATASET_SHA = "9889f3e4046a87af89a2477648016fbf1ccb41051054cde45e55b152d4b341ad"
EXPECTED_SPLIT_SHA = "3de74b74c7fecbedf4a551ff7fb92559b16bd7b976b9b2ea7d406a24ba3f828d"
TRAITS = (("isi", "Skor_Isi", 0, 4), ("organisasi", "Skor_Organisasi", 0, 2),
          ("kebahasaan", "Skor_Tata_Bahasa", 0, 2), ("mekanik", "Skor_Mekanik", 0, 2))
JOINT_MIN = np.zeros(4, dtype=np.float32)
JOINT_SPAN = np.array([4, 2, 2, 2], dtype=np.float32)


def clean(text, normalize_punctuation=False):
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = "".join((c for c in text if c in "\n\t" or unicodedata.category(c) != "Cc"))
    if normalize_punctuation:
        text = text.translate(
            str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-"})
        ).replace("…", "...")
    return text

def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()

@dataclass
class Bundle:
    rows: list
    y: np.ndarray
    groups: np.ndarray
    source_sha256: str
    summary: dict

    @property
    def texts(self):
        return [r["text"] for r in self.rows]

def identity(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()

def read_joint_data(path, expected_sha):
    if digest(path) != expected_sha:
        raise ValueError(
            "Dataset bukan workbook acuan penelitian. Periksa versi, jangan memakai hasil lama."
        )
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        values = iter(book["Sheet1"].values)
        header = next(values)
        records = [dict(zip(header, row)) for row in values if any((v is not None for v in row))]
    finally:
        book.close()
    rows, labels, excluded = ([], [], [])
    seen = set()
    for record in records:
        scores = [record[column] for _, column, *_ in TRAITS]
        if any(
            (
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or (not math.isfinite(v))
                or (int(v) != v)
                for v in scores
            )
        ):
            raise ValueError("Skor guru wajib integer finite, bukan teks/kosong.")
        if any((not low <= v <= high for v, (_, _, low, high) in zip(scores, TRAITS))):
            raise ValueError("Skor di luar kategori rubrik resmi.")
        if sum(scores) != record["Skor_Total"]:
            raise ValueError("Subtotal bukan jumlah empat skor guru.")
        key = (record["ID_Siswa"], record["No_Soal"])
        if key in seen:
            raise ValueError("Siswa/soal duplikat.")
        seen.add(key)
        for column in ["Pertanyaan", "Kunci_Jawaban", "Jawaban"]:
            if not isinstance(record[column], str) or not record[column].strip():
                raise ValueError("Tiga teks wajib tersedia; tidak mengarang jawaban.")
        rows.append(
            {
                "row_id": record["ID_Jawaban"],
                "student": record["ID_Siswa"],
                "school": record["Nama Sekolah"],
                "response_number": str(record["No_Soal"]),
                "question": clean(record["Pertanyaan"]),
                "reference": clean(record["Kunci_Jawaban"]),
                "text": clean(record["Jawaban"]),
                "raw_text": record["Jawaban"],
            }
        )
        labels.append(scores)
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        parent[find(b)] = find(a)

    students, texts = ({}, {})
    for i, row in enumerate(rows):
        for lookup, key in [
            (students, row["student"]),
            (texts, " ".join(row["text"].casefold().split())),
        ]:
            if key in lookup:
                union(i, lookup[key])
            lookup[key] = i
    roots = {root: i for i, root in enumerate(sorted({find(i) for i in range(len(rows))}))}
    groups = np.array([roots[find(i)] for i in range(len(rows))])
    summary = {
        "dataset_sha256": digest(path),
        "before_cleaning": len(records),
        "after_cleaning": len(rows),
        "excluded_zero_answers": excluded,
        "students_retained": len(students),
        "connected_groups": len(roots),
        "input_order": "Soal + Kunci jawaban + Jawaban siswa",
        "teacher_scores_are_targets_not_features": True,
    }
    if (len(records), len(rows), len(students), len(excluded)) != (2690, 2690, 269, 0):
        raise ValueError("Jumlah sumber/acuan berubah; audit sebelum melanjutkan training.")
    return Bundle(rows, np.asarray(labels, dtype=np.float32), groups, digest(path), summary)

def mean_by_essay(cls, mapping, n):
    sums = cls.new_zeros((n, cls.shape[-1])).index_add(0, mapping, cls)
    counts = cls.new_zeros(n).index_add(0, mapping, cls.new_ones(len(mapping)))
    if (counts == 0).any():
        raise ValueError("Esai tanpa window")
    return sums / counts[:, None]

def pair_content_windows(text, context, tokenizer, maximum=512, overlap=128, cfg=None):
    if cfg is None or cfg.get("input_format") != "single_sequence":
        raise ValueError("Input gabungan memakai single_sequence.")
    if not isinstance(context, (tuple, list)) or len(context) != 2:
        raise ValueError("Konteks harus memuat soal dan kunci jawaban.")
    sections = [
        ("question", "Soal:\n", context[0]),
        ("reference", "\nKunci jawaban:\n", context[1]),
        ("answer", "\nJawaban siswa:\n", text),
    ]
    fields = []
    tags = {"question": -11, "reference": -12, "rubric": -13, "answer": -14}
    for name, _, content in sections:
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Teks input wajib tersedia: " + name)
    pieces, ranges, position = [], [], 0
    for name, prefix, content in sections:
        pieces.append(prefix + content)
        ranges.append((position, position + len(prefix + content), tags[name]))
        position += len(prefix + content)
    combined = "".join(pieces)
    encoded = tokenizer(
        combined, add_special_tokens=False, truncation=False, return_offsets_mapping=True
    )
    ids = list(encoded["input_ids"])
    offsets = list(encoded["offset_mapping"])
    if not ids or len(ids) != len(offsets):
        raise ValueError("Token dan offset input gabungan tidak sah.")
    for start, end in offsets:
        if not 0 <= start <= end <= len(combined):
            raise ValueError("Offset tokenizer gabungan tidak sah.")
        anchor = min(start, len(combined) - 1)
        match = [tag for lo, hi, tag in ranges if anchor < hi and max(end, anchor + 1) > lo]
        if not match:
            raise ValueError("Token tidak dapat dipetakan ke bagian input.")
        fields.append(match[-1])
    # Hitung token khusus dari template yang benar-benar dipakai membentuk window.
    special_tokens = len(tokenizer.build_inputs_with_special_tokens([]))
    capacity = maximum - special_tokens
    if not 0 <= overlap < capacity:
        raise ValueError("Overlap harus lebih kecil daripada kapasitas window.")
    starts = [0]
    while starts[-1] + capacity < len(ids):
        starts.append(starts[-1] + capacity - overlap)
    chunks, segments, answer_positions, content_positions, question_positions = [], [], [], [], []
    covered = np.zeros(len(ids), dtype=bool)
    names = {tag: name for name, tag in tags.items()}
    for start in starts:
        end = min(start + capacity, len(ids))
        values = tokenizer.build_inputs_with_special_tokens(ids[start:end])
        layout = tokenizer.build_inputs_with_special_tokens(fields[start:end])
        content = [i for i, tag in enumerate(layout) if tag in names]
        if len(values) != len(layout) or len(values) > maximum or len(content) != end - start:
            raise ValueError("Template tokenizer tidak konsisten.")
        if [values[i] for i in content] != ids[start:end]:
            raise ValueError("ID token berubah saat membentuk window.")
        chunks.append({"input_ids": values, "attention_mask": [1] * len(values)})
        segments.append([names.get(tag, "special") for tag in layout])
        answer_positions.append([i for i, tag in enumerate(layout) if tag == tags["answer"]])
        question_positions.append([i for i, tag in enumerate(layout) if tag == tags["question"]])
        content_positions.append(content)
        covered[start:end] = True
    fields = np.asarray(fields)
    detail = {
        "input_format": "single_sequence",
        "input_policy": "question_reference_answer_full_windows_v1",
        "content_tokens": len(ids),
        "capacity": capacity,
        "stride": capacity - overlap,
        "starts": starts,
        "windows": len(starts),
        "segments": segments,
        "answer_positions": answer_positions,
        "all_content_positions": content_positions,
        "question_positions": question_positions,
        "question_tokens": int((fields == tags["question"]).sum()),
        "question_kept": int((fields == tags["question"]).sum()),
        "reference_tokens": int((fields == tags["reference"]).sum()),
        "reference_kept": int((fields == tags["reference"]).sum()),
        "rubric_tokens": int((fields == tags["rubric"]).sum()),
        "question_truncated": False,
        "reference_truncated": False,
        "answer_tokens_uncovered": int(((fields == tags["answer"]) & ~covered).sum()),
        "rubric_tokens_uncovered": int(((fields == tags["rubric"]) & ~covered).sum()),
        "all_tokens_uncovered": int((~covered).sum()),
        "pooling_mask": "all combined content; question fallback CLS for windows without question",
    }
    if not covered.all():
        raise ValueError("Ada token input yang tidak tercakup window.")
    return chunks, detail

def pair_batch_windows(
    texts, contexts, tokenizer, device="cpu", maximum=512, overlap=128, cfg=None
):
    if len(texts) != len(contexts) or not texts:
        raise ValueError("Jumlah konteks harus sama dengan jumlah jawaban.")
    chunks, mapping, stats = ([], [], [])
    for index, (text, context) in enumerate(zip(texts, contexts)):
        values, detail = pair_content_windows(text, context, tokenizer, maximum, overlap, cfg)
        chunks.extend(values)
        mapping.extend([index] * len(values))
        stats.append(detail)
    batch = tokenizer.pad(chunks, padding=True, return_tensors="pt")
    return (
        {key: value.to(device) for key, value in batch.items()},
        torch.tensor(mapping, device=device),
        stats,
    )

def release():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def device_name(cfg):
    requested = cfg["device"]
    if requested == "cuda" and (not torch.cuda.is_available()):
        raise RuntimeError(
            "CUDA diminta tetapi tidak tersedia; pilih GPU di Colab atau device=cpu."
        )
    return ("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested

class ExpectedPoolerNotice(logging.Filter):

    def filter(self, record):
        import ast
        import re

        message = record.getMessage()
        if (
            not message.startswith("Some weights of the model checkpoint at ")
            or "were not used when initializing" not in message
        ):
            return True
        match = re.search("\\['[^\\n]+?\\]", message)
        if match is None:
            return True
        try:
            keys = ast.literal_eval(match.group())
        except (ValueError, SyntaxError):
            return True
        return set(keys) != {"pooler.dense.bias", "pooler.dense.weight"}

def encoder(cfg, role):
    spec = cfg[role]
    logger = logging.getLogger("transformers.modeling_utils")
    notice = ExpectedPoolerNotice()
    logger.addFilter(notice)
    try:
        result = AutoModel.from_pretrained(
            spec["checkpoint"], revision=spec["revision"], add_pooling_layer=False
        )
    finally:
        logger.removeFilter(notice)
    expected = 768 if role == "roberta" else 1024
    if result.config.hidden_size != expected:
        raise ValueError(f"{role}: dimensi checkpoint tidak cocok dengan {expected}.")
    result.requires_grad_(role == "roberta")
    return result

def tokenizer(cfg, role):
    # Offset dari tokenizer fast dipakai untuk memeriksa cakupan semua bagian teks.
    options = {}
    if role == "bge":
        options = {
            "tokenizer_file": hf_hub_download(
                cfg[role]["checkpoint"], "tokenizer.json", revision=cfg[role]["revision"]
            ),
            "from_slow": False,
        }
    result = AutoTokenizer.from_pretrained(
        cfg[role]["checkpoint"], revision=cfg[role]["revision"], use_fast=True, **options
    )
    if not result.is_fast:
        raise ValueError("Input gabungan membutuhkan offset dari tokenizer fast.")
    return result

class ScalarMix(nn.Module):

    def __init__(self, number_of_layers=4, gamma_initial=1.0):
        super().__init__()
        if type(number_of_layers) is not int or number_of_layers < 1:
            raise ValueError("Jumlah layer Scalar Mix harus bilangan bulat positif.")
        self.number_of_layers = number_of_layers
        self.logits = nn.Parameter(torch.zeros(number_of_layers))
        self.gamma = nn.Parameter(torch.full((1,), float(gamma_initial)))
        self.capture_stats = False

    def weights(self):
        return torch.softmax(self.logits, dim=0)

    def forward(self, hidden_states, attention_mask=None):
        if hidden_states is None or len(hidden_states) - 1 < self.number_of_layers:
            raise ValueError("Encoder tidak menyediakan cukup layer Transformer untuk Scalar Mix.")
        selected = hidden_states[-self.number_of_layers :]
        if any((value.shape != selected[0].shape for value in selected)):
            raise ValueError("Semua tensor layer Scalar Mix harus mempunyai shape yang sama.")
        weights = self.weights().to(dtype=selected[0].dtype)
        mixed = torch.zeros_like(selected[0])
        for weight, value in zip(weights, selected):
            mixed = mixed + weight * value
        scaled = self.gamma.to(dtype=mixed.dtype) * mixed
        if self.capture_stats:
            with torch.no_grad():
                valid = (
                    attention_mask.bool()
                    if attention_mask is not None
                    else torch.ones_like(mixed[..., 0], dtype=torch.bool)
                )
                counts = valid.sum(1).clamp_min(1)

                def average_norm(value):
                    return ((value.float().norm(dim=-1) * valid).sum(1) / counts).unsqueeze(1)

                self.norm_before = average_norm(mixed)
                self.norm_after = average_norm(scaled)
                self.norm_last_layer = average_norm(hidden_states[-1])
        return scaled

    def report(self, encoder_layers):
        weights = self.weights().detach().float().cpu().tolist()
        logits = self.logits.detach().float().cpu().tolist()
        start = encoder_layers - self.number_of_layers
        return [
            {
                "Indeks Layer RoBERTa": start + i,
                "Layer ke-": start + i + 1,
                "Logit": logits[i],
                "Bobot Softmax": weights[i],
                "Bobot Awal": 1 / self.number_of_layers,
                "Gamma": float(self.gamma.detach().cpu().item()),
            }
            for i in range(self.number_of_layers)
        ]

class JointEngine:
    def __init__(self, model, bundle, bge, cfg, tok=None):
        self.model, self.bundle, self.bge, self.cfg = model, bundle, bge, cfg
        self.device = next(model.parameters()).device
        self.tok = tok or (
            tokenizer(cfg, "roberta") if cfg["scenario"] != "S2" else None
        )
        self.bge_tok = tokenizer(cfg, "bge") if cfg["scenario"] != "S1" else None
        self.frozen_bge = (
            frozen_bge_backbone(cfg, self.device) if cfg["scenario"] != "S1" else None
        )

    def pooled_role(self, indices, role):
        rows = [self.bundle.rows[i] for i in indices]
        tok = self.tok if role == "roberta" else self.bge_tok
        windows, mapping, detail = pair_batch_windows(
            [r["text"] for r in rows],
            [(r["question"], r["reference"]) for r in rows],
            tok,
            str(self.device),
            self.cfg[role + "_max_length"],
            self.cfg[role + "_overlap"],
            self.cfg,
        )
        question, answer = student_answer_masks(
            detail, windows["input_ids"].shape[1], tok.padding_side, self.device
        )
        block = (
            self.model.roberta_pooling if role == "roberta" else self.model.bge_pooling
        )
        parts, contexts = [], []
        size = self.cfg["bge_batch"] if role == "bge" else len(mapping)
        for start in range(0, len(mapping), size):
            stop = start + size
            chunk = {k: v[start:stop] for k, v in windows.items()}
            if role == "bge":
                self.frozen_bge.eval()
                with torch.no_grad():
                    encoded = self.frozen_bge(
                        **chunk, output_hidden_states=True, return_dict=True
                    )
            else:
                encoded = self.model.roberta(
                    **chunk, output_hidden_states=True, return_dict=True
                )
            cls, context = block(
                encoded.hidden_states,
                question[start:stop],
                answer[start:stop],
                chunk["attention_mask"],
            )
            parts.append(cls)
            contexts.append(context)
        cls, context = torch.cat(parts), torch.cat(contexts)
        return tuple(
            torch.stack(
                [mean_by_essay(values[:, i], mapping, len(indices)) for i in range(4)],
                dim=1,
            )
            for values in (cls, context)
        )

    def forward(self, indices):
        ids = list(map(int, indices))
        kwargs = {}
        if self.cfg["scenario"] != "S2":
            kwargs["roberta_parts"] = self.pooled_role(ids, "roberta")
        if self.cfg["scenario"] != "S1":
            kwargs["bge_parts"] = self.pooled_role(ids, "bge")
        return self.model(**kwargs)

    def predict(self, indices):
        self.model.eval()
        with torch.no_grad():
            values = [
                self.forward(indices[i : i + self.cfg["micro_batch"]])
                .float()
                .cpu()
                .numpy()
                for i in range(0, len(indices), self.cfg["micro_batch"])
            ]
        if not values:
            raise ValueError("Tidak ada jawaban untuk diprediksi.")
        scaled = np.concatenate(values)
        if scaled.shape != (len(indices), 4) or not np.isfinite(scaled).all():
            raise ValueError("Prediksi harus finite dan berbentuk [jumlah jawaban,4].")
        return scaled * JOINT_SPAN + JOINT_MIN

def make_joint_model(cfg, rubric_vectors):
    backbone = None if cfg["scenario"] == "S2" else encoder(cfg, "roberta")
    return CommonAttentionModel(backbone, cfg)

class LayerTokenPooling(nn.Module):
    """ScalarMix dan prompt attention yang sama pada setiap jalur encoder."""

    def __init__(self, width, cfg):
        super().__init__()
        self.scalar_mix = nn.ModuleDict(
            {
                name: ScalarMix(
                    cfg["scalar_mix_layers"], cfg["scalar_mix_gamma_initial"]
                )
                for name, *_ in TRAITS
            }
        )
        self.queries = nn.ModuleDict(
            {name: nn.Linear(width, 64, bias=False) for name, *_ in TRAITS}
        )
        self.key = nn.Linear(width, 64, bias=False)

    def forward(self, hidden_states, question_mask, answer_mask, attention_mask):
        cls, contexts = [], []
        has_answer = answer_mask.any(dim=1)
        safe_mask = answer_mask.clone()
        # Window yang hanya berisi konteks tidak boleh menimbulkan softmax(-inf).
        first_valid = attention_mask.long().argmax(dim=1)
        safe_mask[~has_answer, first_valid[~has_answer]] = True
        for name, *_ in TRAITS:
            hidden = self.scalar_mix[name](hidden_states, attention_mask)
            prompt = (hidden * question_mask.unsqueeze(-1)).sum(1) / question_mask.sum(
                1, keepdim=True
            ).clamp_min(1)
            query = self.queries[name](prompt).unsqueeze(1)
            keys = self.key(hidden)
            logits = query.float() @ keys.float().transpose(1, 2) / 8.0
            weights = logits.masked_fill(~safe_mask[:, None, :], float("-inf")).softmax(
                -1
            )
            context = (weights.to(hidden.dtype) @ hidden).squeeze(1)
            contexts.append(context * has_answer[:, None].to(context.dtype))
            cls.append(
                hidden[torch.arange(len(hidden), device=hidden.device), first_valid]
            )
        return torch.stack(cls, dim=1), torch.stack(contexts, dim=1)

def frozen_bge_backbone(cfg, device):
    # Di luar model trainable agar EMA tidak menggandakan 568 juta bobot BGE.
    global _FROZEN_BGE_SERVICE
    key = (cfg["bge"]["checkpoint"], cfg["bge"]["revision"], str(device))
    current = globals().get("_FROZEN_BGE_SERVICE")
    if current is None or current[0] != key:
        with torch.random.fork_rng(devices=[]):
            backbone = encoder(cfg, "bge").to(device).eval().requires_grad_(False)
        _FROZEN_BGE_SERVICE = (key, backbone)
    return _FROZEN_BGE_SERVICE[1]

def student_answer_masks(details, width, padding_side, device):
    questions, answers = [], []
    for detail in details:
        for segment, question, answer in zip(
            detail["segments"], detail["question_positions"], detail["answer_positions"]
        ):
            offset = width - len(segment) if padding_side == "left" else 0
            question = question or [0]
            questions.append([i - offset in question for i in range(width)])
            answers.append([i - offset in answer for i in range(width)])
    return torch.tensor(questions, dtype=torch.bool, device=device), torch.tensor(
        answers, dtype=torch.bool, device=device
    )

class ResidualLowRankFusion(nn.Module):
    """Tambahkan interaksi LMF pada concat; skala vektor disetarakan tanpa sigmoid."""

    def __init__(self, rank=4, dropout=0.30):
        super().__init__()
        self.bge_factor = nn.Parameter(torch.empty(rank, 257, 1024))
        self.roberta_factor = nn.Parameter(torch.empty(rank, 769, 1024))
        self.rank_weights = nn.Parameter(torch.empty(rank))
        self.bias = nn.Parameter(torch.zeros(1024))
        self.alpha = nn.Parameter(torch.tensor(0.0))
        self.dropout = nn.Dropout(dropout)
        for k in range(rank):
            nn.init.xavier_normal_(self.bge_factor[k])
            nn.init.xavier_normal_(self.roberta_factor[k])
        nn.init.normal_(self.rank_weights, std=rank**-0.5)

    def forward(self, roberta, bge):
        base = torch.cat([roberta, bge], dim=-1)
        ones = torch.ones_like(bge[..., :1])
        b = torch.cat([bge, ones], dim=-1)
        r = torch.cat([roberta, ones], dim=-1)
        # Semua perkalian faktor dilakukan FP32 untuk stabilitas mixed precision.
        with torch.autocast(device_type=base.device.type, enabled=False):
            fb = torch.einsum("...i,kio->...ko", b.float(), self.bge_factor.float())
            fr = torch.einsum("...i,kio->...ko", r.float(), self.roberta_factor.float())
            interaction = ((fb * fr) * self.rank_weights.float()[:, None]).sum(
                dim=-2
            ) + self.bias.float()
            # Concat memiliki dua LayerNorm (norma sekitar sqrt(1024)); samakan skala residual.
            interaction = torch.nn.functional.normalize(
                interaction, dim=-1
            ) * math.sqrt(1024)
        return base + self.alpha * self.dropout(interaction.to(base.dtype))

class CommonAttentionModel(nn.Module):
    """Empat MLP256/GELU/linear; pola pooling dan attention sama di S1/S2/S3."""

    def __init__(self, roberta, cfg):
        super().__init__()
        self.roberta = roberta
        self.scenario = cfg["scenario"]
        width = 768 if self.scenario == "S1" else 1024
        if self.scenario != "S2":
            self.roberta_pooling = LayerTokenPooling(768, cfg)
            self.roberta_norm = nn.LayerNorm(768)
        if self.scenario != "S1":
            self.bge_pooling = LayerTokenPooling(1024, cfg)
        if self.scenario == "S2":
            self.bge_norm = nn.LayerNorm(1024)
        if self.scenario == "S3":
            self.projection = nn.Sequential(nn.Linear(1024, 256), nn.LayerNorm(256))
        self.trait_heads = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(width, 256),
                    nn.GELU(),
                    nn.Dropout(cfg["simple_dropout"]),
                    nn.Linear(256, 1),
                )
                for name, *_ in TRAITS
            }
        )
        self.prompt_residual = nn.Linear(width, 256, bias=False)
        self.trait_residual = nn.Linear(256, 256, bias=False)
        nn.init.zeros_(self.prompt_residual.weight)
        nn.init.zeros_(self.trait_residual.weight)
        # Modul khusus varian2 tidak mengubah RNG/initial weights komponen bersama.
        if self.scenario == "S3" and int(cfg["architecture_variant"]) == 2:
            with torch.random.fork_rng(devices=[]):
                self.fusion = ResidualLowRankFusion(cfg["lmf_rank"], cfg["lmf_dropout"])

    def forward(self, roberta_parts=None, bge_parts=None):
        if self.scenario == "S1":
            cls, context = roberta_parts
            features = self.roberta_norm(cls)
        elif self.scenario == "S2":
            cls, context = bge_parts
            features = self.bge_norm(torch.nn.functional.normalize(cls, dim=-1))
        else:
            rcls, rcontext = roberta_parts
            bcls, bcontext = bge_parts
            r = self.roberta_norm(rcls)
            b = self.projection(torch.nn.functional.normalize(bcls, dim=-1))
            bc = self.projection(bcontext)
            if hasattr(self, "fusion"):
                features = self.fusion(r, b)
                context = self.fusion(rcontext, bc)
            else:
                features = torch.cat([r, b], dim=-1)
                context = torch.cat([rcontext, bc], dim=-1)
        states = []
        for i, (name, *_) in enumerate(TRAITS):
            linear, activation, dropout, _ = self.trait_heads[name]
            states.append(
                dropout(
                    activation(
                        linear(features[:, i]) + self.prompt_residual(context[:, i])
                    )
                )
            )
        hidden = torch.stack(states, dim=1)
        logits = hidden.float() @ hidden.float().transpose(1, 2) / math.sqrt(256)
        diagonal = torch.eye(4, dtype=torch.bool, device=hidden.device)
        weights = logits.masked_fill(diagonal, float("-inf")).softmax(-1)
        updated = hidden + self.trait_residual(weights.to(hidden.dtype) @ hidden)
        return torch.cat(
            [
                self.trait_heads[name][3](updated[:, i])
                for i, (name, *_) in enumerate(TRAITS)
            ],
            dim=1,
        )

def category_values(values, low, high):
    cats = np.arange(low, high + 1)
    return cats[np.abs(np.clip(values, low, high)[:, None] - cats).argmin(1)]

def load_final_model(folder, cfg, rubric):
    marker = json.loads((Path(folder) / "complete.json").read_text())
    path = Path(folder) / "model_final_refit.pt"
    if digest(path) != marker["files"][path.name]:
        raise ValueError("Bobot final berubah.")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["code"] != CODE_SHA256 or payload["inference_weights"] != "ema":
        raise ValueError("Checkpoint bukan model final notebook ini.")
    model = make_joint_model(cfg, rubric)
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device_name(cfg))


# --- SECTION: Menemukan artefak dan satu contoh development ---
SCENARIOS = ("S1", "S2", "S3")
PREFERRED_FOLDERS = {
    "S1": "S1_30ce4dedcf6a6847",
    "S2": "S2_22d1d3662db1a7e4",
    "S3": "S3_1830ddecedd61e4a",
}
STAGE_NOTES = {
    "roberta_CLS_pool": "ScalarMix/CLS lalu mean antarwindow; empat representasi trait.",
    "roberta_context_pool": "Context attention token jawaban yang dikondisikan soal; mean antarwindow.",
    "bge_CLS_pool": "Backbone BGE frozen, tetapi ScalarMix/pooling mengikuti checkpoint skenario.",
    "bge_context_pool": "Context attention jalur BGE per trait; bukan embedding mentah pretrained.",
    "roberta_norm": "CLS RoBERTa setelah LayerNorm; masukan fitur S1/S3.",
    "bge_norm": "CLS BGE setelah normalisasi L2 dan LayerNorm; fitur S2.",
    "bge_projection_CLS": "BGE CLS dinormalisasi L2 lalu linear1024→256 dan LayerNorm.",
    "bge_projection_context": "Proyeksi context BGE; mengikuti operasi source asli.",
    "S3_concat_base": "Concat RoBERTa768 dan BGE256 sebelum residual LMF.",
    "S3_fusion_features": "Fitur concat + alpha×interaksi LMF; masukan fitur head S3.",
    "S3_fusion_context": "Fusion pada context; dipakai melalui prompt residual.",
    "head_hidden_256": "Hidden tiap head sesudah GELU/dropout eval dan sebelum inter-trait.",
    "head_updated_256": "Hidden sesudah residual inter-trait, tepat sebelum linear terakhir.",
}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def discover_artifacts(root, overrides=None):
    root = Path(root)
    overrides = overrides or {}
    result = {}
    for scenario in SCENARIOS:
        if scenario in overrides:
            folder = Path(overrides[scenario])
        else:
            preferred = root / PREFERRED_FOLDERS[scenario]
            if (preferred / "reports/configuration.json").is_file():
                folder = preferred
            else:
                found = []
                for path in root.glob(scenario + "_*/reports/configuration.json"):
                    if load_json(path).get("scenario") == scenario:
                        found.append(path.parent.parent)
                if len(found) != 1:
                    raise FileNotFoundError(
                        f"{scenario}: ditemukan {len(found)} folder hasil yang sesuai. "
                        "Set SCENARIO_FOLDERS ke folder run yang ingin diperiksa. "
                        "Checkpoint model_final_refit.pt wajib tersedia; training tidak dijalankan."
                    )
                folder = found[0]
        cfg_path = folder / "reports/configuration.json"
        split_path = folder / "reports/split.json"
        marker_path = folder / "refit/complete.json"
        weight_path = folder / "refit/model_final_refit.pt"
        for path in (cfg_path, split_path, marker_path, weight_path):
            if not path.is_file():
                raise FileNotFoundError(f"Artefak {scenario} belum tersedia: {path}")
        cfg, split, marker = map(load_json, (cfg_path, split_path, marker_path))
        if cfg.get("scenario") != scenario or cfg.get("inference_weights") != "ema":
            raise ValueError(f"Config {scenario} bukan checkpoint EMA yang diharapkan.")
        if int(cfg.get("architecture_variant", -1)) != 2 or cfg.get("rubric_in_encoder") is not False:
            raise ValueError("Hanya Kode2 final dengan rubrik reference_only yang didukung.")
        expected = marker.get("files", {}).get("model_final_refit.pt")
        actual_sha = digest(weight_path)
        if expected is None or expected != actual_sha:
            raise ValueError(f"Checksum checkpoint {scenario} tidak cocok.")
        manifest_path = folder / "reports/manifest.json"
        if manifest_path.exists():
            entries = {x["file"]: x["sha256"] for x in load_json(manifest_path)["files"]}
            for path in (cfg_path, split_path):
                if path.name in entries and digest(path) != entries[path.name]:
                    raise ValueError(f"Manifest tidak cocok: {path}")
        result[scenario] = {
            "folder": folder, "cfg": cfg, "split": split,
            "model_sha256": actual_sha, "config_sha256": digest(cfg_path),
        }
        print(f"{scenario}: checkpoint EMA ditemukan dan checksum cocok.", flush=True)
    base = result["S1"]["split"]
    for scenario in SCENARIOS:
        split = result[scenario]["split"]
        if split != base:
            raise ValueError("S1/S2/S3 tidak memakai split yang identik.")
    if base.get("split_sha256") != EXPECTED_SPLIT_SHA:
        raise ValueError("Split berbeda dari 2690 jawaban acuan Kode2.")
    return result


def choose_example(root, artifacts, offset=0):
    path = Path(root) / "input/Dataset_AES.xlsx"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = (
            "https://raw.githubusercontent.com/MalikHariyanto/Automated_Essay_Scoring/"
            "c52626e674486bf8503bd6486774cd79a6dffd5c/skripsi_final/input/Dataset_AES.xlsx"
        )
        with urllib.request.urlopen(url, timeout=90) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != EXPECTED_DATASET_SHA:
            raise ValueError("Dataset GitHub tidak sesuai checksum acuan.")
        pending = path.with_suffix(".download")
        pending.write_bytes(content)
        pending.replace(path)
    bundle = read_joint_data(path, EXPECTED_DATASET_SHA)
    split = artifacts["S1"]["split"]
    if [row["row_id"] for row in bundle.rows] != split["row_ids"]:
        raise ValueError("Urutan ID dataset berbeda dari split checkpoint.")
    development = sorted(split["development"])
    if type(offset) is not int or not 0 <= offset < len(development):
        raise ValueError("EXAMPLE_OFFSET harus posisi integer pada development.")
    index = development[offset]
    if index in set(split["test"]):
        raise ValueError("Contoh default harus development, bukan TEST.")
    print("Satu contoh development dipilih berdasarkan urutan indeks, tanpa memilih skor.")
    print("Status: inspeksi in-sample checkpoint refit; bukan OOF atau evaluasi TEST baru.")
    return bundle, index


# --- SECTION: Hook read-only untuk merekam tensor aktual ---
class ForwardRecorder:
    def __init__(self):
        self.values = {}
        self.handles = []

    def record(self, key, tensor):
        array = tensor.detach().float().cpu().numpy().copy()
        if not np.isfinite(array).all():
            raise ValueError("Tensor tidak finite: " + key)
        self.values.setdefault(key, []).append(array)

    def hook(self, module, key, select=None):
        def capture(_module, _inputs, output):
            self.record(key, output if select is None else select(output))
        self.handles.append(module.register_forward_hook(capture))

    def prehook(self, module, key):
        def capture(_module, inputs):
            self.record(key, inputs[0])
        self.handles.append(module.register_forward_pre_hook(capture))

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def install_head_hooks(model, recorder):
    if hasattr(model, "roberta_norm"):
        recorder.hook(model.roberta_norm, "roberta_norm")
    if hasattr(model, "bge_norm"):
        recorder.hook(model.bge_norm, "bge_norm")
    if hasattr(model, "projection"):
        recorder.hook(model.projection, "bge_projection")
    if hasattr(model, "fusion"):
        recorder.hook(model.fusion, "fusion")
    for name, *_ in TRAITS:
        recorder.hook(model.trait_heads[name][2], "hidden_" + name)
        recorder.prehook(model.trait_heads[name][3], "updated_" + name)


def head_vectors(recorder, parts):
    values = recorder.values
    result = {}
    for role, pair in parts.items():
        result[role + "_CLS_pool"] = pair[0].detach().float().cpu().numpy().copy()
        result[role + "_context_pool"] = pair[1].detach().float().cpu().numpy().copy()
    for name in ("roberta_norm", "bge_norm"):
        if name in values:
            result[name] = values[name][0]
    if "bge_projection" in values:
        if len(values["bge_projection"]) != 2:
            raise ValueError("Urutan panggilan proyeksi tidak sesuai source final.")
        result["bge_projection_CLS"], result["bge_projection_context"] = values["bge_projection"]
    if "fusion" in values:
        if len(values["fusion"]) != 2:
            raise ValueError("Urutan panggilan fusion tidak sesuai source final.")
        result["S3_concat_base"] = np.concatenate(
            (result["roberta_norm"], result["bge_projection_CLS"]), axis=-1
        )
        result["S3_fusion_features"], result["S3_fusion_context"] = values["fusion"]
    for prefix, stage in (("hidden_", "head_hidden_256"), ("updated_", "head_updated_256")):
        result[stage] = np.stack([values[prefix + name][0] for name, *_ in TRAITS], axis=1)
    for name, array in result.items():
        if array.ndim != 3 or array.shape[:2] != (1, 4) or not np.isfinite(array).all():
            raise ValueError(f"Shape representasi tidak sesuai: {name}, {array.shape}")
    return result


def saved_prediction_reference(record, index, prediction):
    folder = record["folder"]
    path = folder / "train_model_final.npz"
    proof = path.with_suffix(".json")
    if not path.exists() or not proof.exists():
        return {"status": "REFERENSI_TIDAK_TERSEDIA", "reference": None, "max_abs_delta": None}
    info = load_json(proof)
    if digest(path) != info.get("sha256"):
        raise ValueError("Checksum prediksi referensi tidak cocok.")
    with np.load(path, allow_pickle=False) as cache:
        indices = cache["indices"].astype(int)
        found = np.flatnonzero(indices == index)
        if len(found) != 1:
            raise ValueError("Contoh tidak ditemukan tepat sekali pada prediksi referensi.")
        expected_contract = identity({
            "code": CODE_SHA256,
            "selection": digest(folder / "selection_locked.json"),
            "weights": record["model_sha256"],
            "stage": "TRAIN_MODEL_FINAL",
            "indices": indices.tolist(),
        })
        if info.get("contract") != expected_contract:
            raise ValueError("Referensi bukan dari checkpoint/selection yang sama.")
        reference = cache["prediction"][found[0]].astype(float)
    delta = float(np.max(np.abs(prediction - reference)))
    same = np.allclose(prediction, reference, atol=1e-4, rtol=1e-5)
    return {"status": "COCOK_TOLERANSI_NUMERIK" if same else "PERBEDAAN_PERLU_DIPERIKSA",
            "reference": reference.tolist(), "max_abs_delta": delta}


def load_extraction_model(record):
    cfg = record["cfg"]
    path = record["folder"] / "refit/model_final_refit.pt"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("code") != CODE_SHA256 or payload.get("inference_weights") != "ema":
        raise ValueError("Checkpoint bukan refit EMA Kode2 final.")
    keys = [
        "scenario", "architecture_variant", "roberta", "bge", "input_format", "input_policy",
        "roberta_max_length", "bge_max_length", "roberta_overlap", "bge_overlap",
        "scalar_mix_layers", "scalar_mix_gamma_initial", "simple_dropout", "simple_hidden",
        "s3_fusion", "lmf_rank", "lmf_dropout", "rubric_in_encoder", "output_parameterization",
    ]
    for key in keys:
        if identity(cfg.get(key)) != identity(payload.get("cfg", {}).get(key)):
            raise ValueError("Config laporan berbeda dari checkpoint pada pengaturan: " + key)
    model = make_joint_model(cfg, None)
    model.load_state_dict(payload["state_dict"], strict=True)
    del payload
    return model.to(device_name(cfg))


def extract_scenario(scenario, record, bundle, index):
    cfg = record["cfg"]
    print(f"\n{scenario}: memuat checkpoint refit EMA; tidak ada training.", flush=True)
    started = time.monotonic()
    model = load_extraction_model(record)
    model.eval().requires_grad_(False)
    engine = JointEngine(model, bundle, None, cfg)
    recorder = ForwardRecorder()
    versions = {name: tensor._version for name, tensor in model.state_dict().items()}
    token_data, parts, mix_rows = {}, {}, []
    try:
        with torch.no_grad():
            for role in (("roberta",) if scenario == "S1" else ("bge",) if scenario == "S2" else ("roberta", "bge")):
                print(f"{scenario}: forward {role} untuk satu jawaban…", flush=True)
                tok = engine.tok if role == "roberta" else engine.bge_tok
                backbone = model.roberta if role == "roberta" else engine.frozen_bge
                backbone.eval()
                recorder.hook(backbone.get_input_embeddings(), role + "_token_embedding")
                recorder.hook(backbone, role + "_token_last_hidden", select=lambda out: out.hidden_states[-1])
                row = bundle.rows[index]
                windows, mapping, details = pair_batch_windows(
                    [row["text"]], [(row["question"], row["reference"])], tok,
                    str(engine.device), cfg[role + "_max_length"], cfg[role + "_overlap"], cfg,
                )
                token_data[role] = {
                    "input_ids": windows["input_ids"].cpu().numpy(),
                    "attention_mask": windows["attention_mask"].cpu().numpy(),
                    "mapping": mapping.cpu().numpy(), "details": details,
                    "tokens": [tok.convert_ids_to_tokens(ids.tolist()) for ids in windows["input_ids"].cpu()],
                }
                del windows, mapping
                parts[role] = engine.pooled_role([index], role)
                pooling = model.roberta_pooling if role == "roberta" else model.bge_pooling
                for trait, *_ in TRAITS:
                    mix = pooling.scalar_mix[trait]
                    for k, weight in enumerate(mix.weights().detach().cpu().tolist(), 1):
                        mix_rows.append([scenario, role, trait, k, weight, float(mix.gamma.detach().cpu())])
            install_head_hooks(model, recorder)
            kwargs = {role + "_parts": value for role, value in parts.items()}
            normalized = model(**kwargs).float().cpu().numpy()[0]
            vectors = head_vectors(recorder, parts)
        token_arrays = {}
        for role, data in token_data.items():
            for suffix in ("token_embedding", "token_last_hidden"):
                array = np.concatenate(recorder.values[role + "_" + suffix], axis=0)
                if array.shape[:2] != data["input_ids"].shape:
                    raise ValueError("Embedding token tidak cocok dengan tokenisasi.")
                token_arrays[role + "_" + suffix] = array
        if any(tensor._version != versions[name] for name, tensor in model.state_dict().items()):
            raise RuntimeError("Parameter/buffer model berubah selama ekstraksi.")
        points = normalized * JOINT_SPAN + JOINT_MIN
        reference = saved_prediction_reference(record, index, points)
        print(f"{scenario}: {len(vectors)} tahap vektor; referensi {reference['status']}", flush=True)
        return {
            "scenario": scenario, "vectors": vectors, "tokens": token_data,
            "token_arrays": token_arrays, "normalized": normalized, "points": points,
            "scalar_mix": mix_rows, "reference": reference,
            "metadata": {
                "model_sha256": record["model_sha256"], "config_sha256": record["config_sha256"],
                "checkpoint": str(record["folder"] / "refit/model_final_refit.pt"),
                "device": str(engine.device), "seconds": time.monotonic() - started,
                "weights": "ema", "parameter_versions_unchanged": True,
                "alpha": float(model.fusion.alpha.detach().cpu()) if hasattr(model, "fusion") else None,
                "encoder_revisions": {r: cfg[r] for r in token_data},
            },
        }
    finally:
        recorder.close()
        del engine, model, parts
        release()


# --- SECTION: Excel lengkap, NPZ dan paket unduhan ---
def write_readable_excel(path, sheets):
    book = Workbook(write_only=True)
    for title, headers, rows in sheets:
        ws = book.create_sheet(title)
        ws.freeze_panes = "A2"
        for i, name in enumerate(headers, 1):
            width = 20
            if name in ("Penjelasan", "Teks", "Keterangan", "Nilai konfigurasi"):
                width = 85
            elif name in ("Tahap representasi", "Status"):
                width = 37
            ws.column_dimensions[get_column_letter(i)].width = width
        first = []
        for name in headers:
            cell = WriteOnlyCell(ws, value=name)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="365A51")
            cell.alignment = Alignment(wrap_text=True)
            first.append(cell)
        ws.append(first)
        count = 1
        for row in rows:
            values = []
            for j, value in enumerate(row):
                if isinstance(value, np.generic):
                    value = value.item()
                if isinstance(value, float) and not math.isfinite(value):
                    raise ValueError("Angka nonfinite tidak boleh diekspor.")
                if isinstance(value, (list, dict, tuple)):
                    value = json.dumps(value, ensure_ascii=False)
                if isinstance(value, str) and len(value) > 32767:
                    raise ValueError("Teks melampaui kapasitas sel Excel; tidak dipotong diam-diam.")
                cell = WriteOnlyCell(ws, value=value)
                if isinstance(value, str):
                    cell.data_type = "s"
                if isinstance(value, float):
                    cell.number_format = "0.00000000"
                cell.alignment = Alignment(vertical="top", wrap_text=headers[j] in ("Teks", "Penjelasan", "Keterangan"))
                values.append(cell)
            ws.append(values)
            count += 1
        ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{count}"
    book.save(path)
    book.close()


def export_extraction(output, bundle, index, results, preview_dimensions=16, preview_tokens=12):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    row = bundle.rows[index]
    guide = [
        ["Tujuan", "Membaca representasi aktual checkpoint S1/S2/S3 pada jawaban yang sama; tanpa training/CV/refit."],
        ["Status contoh", "Development, checkpoint refit: inspeksi in-sample; bukan OOF atau TEST baru."],
        ["Embedding token", "Output lookup get_input_embeddings sebelum penambahan konteks transformer; bukan skor."],
        ["Hidden token", "Hidden states layer transformer terakhir; sudah kontekstual."],
        ["Representasi per trait", "CLS/context sesudah ScalarMix dan pooling; diproses berbeda oleh checkpoint tiap skenario."],
        ["Perbandingan", "Dimensi dan tahap diberi label. Komponen bernomor sama dari model berbeda tidak dijamin searah/searti."],
        ["Angka besar", "Nilai komponen atau norma lebih besar tidak berarti model lebih baik."],
        ["Vektor lengkap", "Semua komponen representasi per trait ada di Vektor Lengkap; semua array token ada di NPZ."],
        ["Token Vektor", f"Preview {preview_tokens} token valid pertama per window dan {preview_dimensions} komponen per token; NPZ menyimpan semuanya."],
        ["Referensi prediksi", "Dibandingkan dengan train_model_final.npz lama jika lengkap dan contract cocok; bukan evaluasi global ulang."],
        ["Kategori", "Clip salinan untuk kategori terdekat, tie ke bawah. Prediksi kontinu tidak diclip."],
        ["Rubrik dan guru", "Deskriptor tidak masuk encoder; skor guru hanya pembanding di laporan ini."],
        ["Kelengkapan", "Jika checkpoint tidak ada, program berhenti; tidak mengulang training atau membuat vektor fiktif."],
    ]
    text_rows = [
        ["ID jawaban", row["row_id"]], ["Indeks dataset (0-based)", index],
        ["Tahap", "DEVELOPMENT_IN_SAMPLE_REFIT"], ["Soal", row["question"]],
        ["Kunci", row["reference"]], ["Jawaban", row["raw_text"]],
    ]
    comparisons, brief, predictions, tokens, token_previews, mixes, checks = [], [], [], [], [], [], []
    arrays, metadata = {}, {}
    for scenario in SCENARIOS:
        result = results[scenario]
        metadata[scenario] = result["metadata"]
        for stage, array in result["vectors"].items():
            arrays[scenario + "__" + stage] = array
            for j, (trait, *_rest) in enumerate(TRAITS):
                vector = array[0, j]
                comparisons.append([scenario, trait, stage, len(vector), float(vector.mean()),
                                     float(vector.std()), float(np.linalg.norm(vector)), STAGE_NOTES.get(stage, "")])
                brief.append([scenario, trait, stage, len(vector), *vector[:preview_dimensions].tolist(),
                              *([None] * max(0, preview_dimensions - len(vector)))])
        for j, (trait, _, low, high) in enumerate(TRAITS):
            actual, predicted = float(bundle.y[index, j]), float(result["points"][j])
            category = int(category_values([predicted], low, high)[0])
            reference = result["reference"]["reference"]
            predictions.append([scenario, trait, actual, float(result["normalized"][j]), predicted,
                                category, "Ya" if category == actual else "Tidak", abs(predicted - actual),
                                None if reference is None else reference[j],
                                None if reference is None else predicted - reference[j]])
        for role, data in result["tokens"].items():
            for suffix in ("input_ids", "attention_mask", "mapping"):
                arrays[scenario + "__" + role + "__" + suffix] = data[suffix]
            for suffix in ("token_embedding", "token_last_hidden"):
                arrays[scenario + "__" + role + "__" + suffix] = result["token_arrays"][role + "_" + suffix]
            detail = data["details"][0]
            for w, ids in enumerate(data["input_ids"]):
                valid = np.flatnonzero(data["attention_mask"][w])
                segment = detail["segments"][w]
                # Match valid token positions; pad locations are explicitly excluded.
                for ordinal, position in enumerate(valid):
                    label = segment[ordinal] if ordinal < len(segment) else "unknown"
                    token = data["tokens"][w][position]
                    tokens.append([scenario, role, w, int(position), int(ids[position]), token, label])
                    if ordinal < preview_tokens:
                        for suffix in ("token_embedding", "token_last_hidden"):
                            vec = result["token_arrays"][role + "_" + suffix][w, position]
                            token_previews.append([scenario, role, w, int(position), token, suffix,
                                                   *vec[:preview_dimensions].tolist()])
        mixes.extend(result["scalar_mix"])
        checks.append([scenario, result["reference"]["status"], result["reference"]["max_abs_delta"],
                       "Ya", result["metadata"]["model_sha256"], result["metadata"]["device"]])
    def full_vectors():
        for scenario in SCENARIOS:
            for stage, array in results[scenario]["vectors"].items():
                for j, (trait, *_rest) in enumerate(TRAITS):
                    for dimension, value in enumerate(array[0, j]):
                        yield [scenario, trait, stage, dimension, float(value)]
    metadata.update({
        "scope": "READ_ONLY_FORWARD_EXISTING_REFIT_EMA", "index": index,
        "row_id": row["row_id"], "code": CODE_SHA256,
        "dataset_sha256": EXPECTED_DATASET_SHA, "split_sha256": EXPECTED_SPLIT_SHA,
        "training_performed": False, "test_used": False,
        "torch": torch.__version__, "numpy": np.__version__,
        "token_full_arrays": "NPZ; token preview in Excel is deliberately limited and labeled",
    })
    npz_path = output / "Embedding_S1_S2_S3_Lengkap.npz"
    np.savez_compressed(npz_path, **arrays)
    json_path = output / "Metadata_Embedding.json"
    json_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    workbook_path = output / "Contoh_Embedding_S1_S2_S3.xlsx"
    sheets = [
        ("Cara Baca", ["Bagian", "Penjelasan"], guide),
        ("Contoh Teks", ["Bagian", "Teks"], text_rows),
        ("Perbandingan", ["Skenario", "Trait", "Tahap representasi", "Dimensi", "Mean", "SD", "Norma L2", "Keterangan"], comparisons),
        ("Prediksi", ["Skenario", "Trait", "Guru", "Prediksi normalisasi", "Prediksi poin", "Kategori", "Benar", "Error absolut poin", "Prediksi lama", "Selisih terhadap lama"], predictions),
        ("Tokenisasi", ["Skenario", "Encoder", "Window (0-based)", "Posisi", "Token ID", "Token", "Segmen"], tokens),
        ("Token Vektor", ["Skenario", "Encoder", "Window", "Posisi", "Token", "Tahap representasi", *[f"d{i}" for i in range(preview_dimensions)]], token_previews),
        ("Vektor Ringkas", ["Skenario", "Trait", "Tahap representasi", "Dimensi lengkap", *[f"d{i}" for i in range(preview_dimensions)]], brief),
        ("Vektor Lengkap", ["Skenario", "Trait", "Tahap representasi", "Indeks komponen (0-based)", "Nilai"], full_vectors()),
        ("Bobot ScalarMix", ["Skenario", "Encoder", "Trait", "Urutan layer campuran", "Bobot softmax", "Gamma"], mixes),
        ("Verifikasi", ["Skenario", "Status", "Max absolute delta poin", "Parameter tidak berubah", "Checkpoint SHA256", "Perangkat aktual"], checks),
        ("Metadata", ["Pengaturan", "Nilai konfigurasi"], [[k, v] for k, v in metadata.items()]),
    ]
    write_readable_excel(workbook_path, sheets)
    with np.load(npz_path, allow_pickle=False) as loaded:
        for key, value in arrays.items():
            if not np.array_equal(loaded[key], value):
                raise ValueError("Array hasil berubah saat disimpan: " + key)
    manifest = {p.name: {"bytes": p.stat().st_size, "sha256": digest(p)} for p in (workbook_path, npz_path, json_path)}
    manifest_path = output / "Manifest_Embedding.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    archive_path = output / "Contoh_Embedding_S1_S2_S3.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in (workbook_path, npz_path, json_path, manifest_path):
            archive.write(path, path.name)
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP ekstraksi rusak.")
    print("\nExcel dan vektor lengkap selesai:", workbook_path)
    print("Paket unduhan:", archive_path)
    return archive_path


def run_extraction(root, example_offset=0, scenario_folders=None):
    root = Path(root)
    artifacts = discover_artifacts(root, scenario_folders)
    bundle, index = choose_example(root, artifacts, example_offset)
    results = {}
    for scenario in SCENARIOS:
        results[scenario] = extract_scenario(scenario, artifacts[scenario], bundle, index)
    return export_extraction(root / "ekstraksi_embedding_s1_s2_s3", bundle, index, results)
