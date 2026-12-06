from IPython.display import display


import os


os.environ["USE_TF"] = "0"


os.environ["USE_FLAX"] = "0"


os.environ["USE_TORCH"] = "1"


os.environ.setdefault("HF_HOME", str(__import__("pathlib").Path.cwd() / ".hf_st1"))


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


import_utils._torchvision_available = False


from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup


from huggingface_hub import hf_hub_download


from sklearn.metrics import cohen_kappa_score


from sklearn.model_selection import GroupShuffleSplit


from scipy.stats import pearsonr


from openpyxl import Workbook, load_workbook


from openpyxl.styles import Font, PatternFill, Alignment


from tqdm.auto import tqdm


SCENARIOS = ("S1", "S2", "S3")


EXPERIMENT = "ST3_Dual_Rubrik_S1S2S3_Sigmoid"


CODE_SHA256 = "76dda18e0706015099910105798192849830593938864ac0d70e826378968cf2"


DATA_COMMIT = "c52626e674486bf8503bd6486774cd79a6dffd5c"


GITHUB_ROOT = "https://raw.githubusercontent.com/MalikHariyanto/Automated_Essay_Scoring/"


INPUTS = {
    "dataset": {
        "path": "skripsi_final/input/Dataset_AES.xlsx",
        "sha256": "9889f3e4046a87af89a2477648016fbf1ccb41051054cde45e55b152d4b341ad",
    },
    "rubric": {
        "path": "skripsi_final/input/Rubrik_AES.xlsx",
        "sha256": "5e36066dfa31d8b158bd54a14211046099ea752ef6f1156866f4c6a34ecf87e3",
    },
}


TRAIT_COLUMNS = ["Skor_Isi", "Skor_Organisasi", "Skor_Tata_Bahasa", "Skor_Mekanik"]


TRAIT_LIMITS = [4, 2, 2, 2]


CFG = {
    "score_min": 0,
    "score_max": 10,
    "epochs": 25,
    "folds": 5,
    "patience": 5,
    "seed": 42,
    "split_seed": 2026,
    "effective_batch": 8,
    "micro_batch": 1,
    "s3_encoder_lr": 5e-06,
    "projection_lr": 0.0001,
    "s3_mlp_lr": 0.0001,
    "s3_layers_lr": 0.0001,
    "scalar_mix_lr": 0.0001,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "gradient_clip": 1.0,
    "s3_sequence_hidden": 64,
    "pooling_attention_hidden": 64,
    "scalar_mix_layers": 4,
    "scalar_mix_gamma_init": 1.0,
    "s3_mlp_dropout": 0.1,
    "roberta_max_length": 512,
    "roberta_overlap": 128,
    "bge_max_length": 1024,
    "bge_overlap": 128,
    "context_max_tokens": 192,
    "question_max_tokens": 64,
    "input_format": "single_sequence",
    "rubric_attention_hidden": 128,
    "roberta": {
        "checkpoint": "flax-community/indonesian-roberta-base",
        "revision": "cc5ecee7de8532880ad08d802292a6f42865bc83",
    },
    "bge": {"checkpoint": "BAAI/bge-m3", "revision": "5617a9f61b028005a4858fdac845db406aefb181"},
    "target_column": "Skor_Total",
    "target_kind": "teacher_subtotal_per_answer_not_independent_holistic",
    "recipe": "ST3_dual_rubric_concat_sigmoid",
    "show_progress": True,
    "gradient_checkpointing": True,
    "refit_horizon": "maximum_cv_epochs",
    "rubric_roberta_policy": "S1_frozen_S3_online_shared_encoder",
    "output_activation": "sigmoid",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".pending")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def download_inputs(root):
    folder = Path(root) / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for kind, spec in INPUTS.items():
        path = folder / Path(spec["path"]).name
        if not path.exists() or digest(path) != spec["sha256"]:
            temp = path.with_suffix(".download")
            url = GITHUB_ROOT + DATA_COMMIT + "/" + spec["path"]
            for attempt in range(3):
                try:
                    print("Unduh GitHub:", path.name, flush=True)
                    with urlopen(
                        Request(url, headers={"User-Agent": "AES-ST2"}), timeout=120
                    ) as src, temp.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    if digest(temp) != spec["sha256"]:
                        raise ValueError("Checksum GitHub tidak cocok: " + path.name)
                    temp.replace(path)
                    break
                except Exception:
                    temp.unlink(missing_ok=True)
                    if attempt == 2:
                        raise
                    time.sleep(attempt + 1)
        paths[kind] = path
    return paths


def clean(text, normalize_punctuation=False):
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = "".join((c for c in text if c in "\n\t" or unicodedata.category(c) != "Cc"))
    if normalize_punctuation:
        text = text.translate(
            str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-"})
        ).replace("…", "...")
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
        return [r["text"] for r in self.rows]


def content_windows(text, tokenizer, maximum=512, overlap=128):
    capacity = maximum - tokenizer.num_special_tokens_to_add(pair=False)
    if not 0 <= overlap < capacity:
        raise ValueError("Overlap harus lebih kecil dari content capacity")
    ids = tokenizer.encode(text, add_special_tokens=False)
    starts = [0]
    while starts[-1] + capacity < len(ids):
        starts.append(starts[-1] + capacity - overlap)
    chunks = []
    for start in starts:
        content = ids[start : start + capacity]
        prepared = tokenizer.prepare_for_model(
            content,
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=True,
            return_token_type_ids=False,
        )
        assert len(prepared["input_ids"]) <= maximum
        chunks.append(dict(prepared))
    return (
        chunks,
        {
            "content_tokens": len(ids),
            "capacity": capacity,
            "stride": capacity - overlap,
            "starts": starts,
            "windows": len(chunks),
        },
    )


def mean_by_essay(cls, mapping, n):
    sums = cls.new_zeros((n, cls.shape[-1])).index_add(0, mapping, cls)
    counts = cls.new_zeros(n).index_add(0, mapping, cls.new_ones(len(mapping)))
    if (counts == 0).any():
        raise ValueError("Esai tanpa window")
    return sums / counts[:, None]


def context_token_ids(context, tokenizer, cfg):
    """Sisakan anggaran untuk soal dan referensi sekaligus."""
    if not isinstance(context, (tuple, list)) or len(context) != 2:
        raise ValueError("Konteks harus pasangan (soal, jawaban referensi).")
    question, reference = context
    if not all((isinstance(t, str) and t.strip() for t in context)):
        raise ValueError("Isi soal dan jawaban referensi sebelum memprediksi.")
    limit, qlimit = (cfg["context_max_tokens"], cfg["question_max_tokens"])
    if not 1 <= qlimit < limit:
        raise ValueError("Anggaran token soal harus lebih kecil daripada konteks.")
    qids = tokenizer.encode("Soal: " + question, add_special_tokens=False)
    rids = tokenizer.encode("\nJawaban referensi: " + reference, add_special_tokens=False)
    question_kept = qids[:qlimit]
    reference_kept = rids[: limit - len(question_kept)]
    return (
        question_kept + reference_kept,
        {
            "question_tokens": len(qids),
            "question_kept": len(question_kept),
            "reference_tokens": len(rids),
            "reference_kept": len(reference_kept),
            "question_truncated": len(question_kept) < len(qids),
            "reference_truncated": len(reference_kept) < len(rids),
            "context_tokens_kept": len(question_kept) + len(reference_kept),
        },
    )


def reference_context_positions(context, tok, cfg, info):
    """Posisi isi referensi dari offset karakter; ID token berulang tidak ditebak."""
    prefix = "\nJawaban referensi: "
    text = prefix + context[1]
    try:
        aligned = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    except NotImplementedError:
        if not hasattr(tok, "_aes_reference_fast"):
            spec = cfg["roberta"]
            tok._aes_reference_fast = AutoTokenizer.from_pretrained(
                spec["checkpoint"], revision=spec["revision"], use_fast=True
            )
        aligned = tok._aes_reference_fast(
            text, add_special_tokens=False, return_offsets_mapping=True
        )
    original = tok.encode(text, add_special_tokens=False)
    if list(aligned["input_ids"]) != original or len(aligned["offset_mapping"]) != len(original):
        raise ValueError("ID/offset tokenizer referensi tidak identik; posisi tidak ditebak.")
    positions = []
    for index, (start, end) in enumerate(aligned["offset_mapping"][: info["reference_kept"]]):
        if not 0 <= start <= end <= len(text):
            raise ValueError("Offset tokenizer referensi tidak sah.")
        if end > len(prefix) and text[max(start, len(prefix)) : end].strip():
            positions.append(info["question_kept"] + index)
    if not positions:
        raise ValueError(
            "Isi referensi habis oleh truncation/prefix. Tambah anggaran konteks sebelum training."
        )
    return positions


def pair_content_windows(text, context, tokenizer, maximum=512, overlap=128, cfg=None):
    """Informasi dan window sama; E22 menambah separator resmi pasangan."""
    if cfg is None or cfg.get("input_format") not in ("single_sequence", "context_pair"):
        raise ValueError("Pilih format input E21 atau E22 sebelum tokenisasi.")
    context_ids, context_info = context_token_ids(context, tokenizer, cfg)
    reference_positions = reference_context_positions(context, tokenizer, cfg, context_info)
    context_layout = [-1] * len(context_ids)
    for position in reference_positions:
        context_layout[position] = -4
    ids = tokenizer.encode(text, add_special_tokens=False)
    answer_prefix = tokenizer.encode("\nJawaban siswa:\n", add_special_tokens=False)
    if not ids:
        raise ValueError("Jawaban tidak menghasilkan token.")
    paired = cfg["input_format"] == "context_pair"
    specials = tokenizer.num_special_tokens_to_add(pair=paired)
    reserved = max(
        tokenizer.num_special_tokens_to_add(pair=False),
        tokenizer.num_special_tokens_to_add(pair=True),
    )
    capacity = maximum - len(context_ids) - len(answer_prefix) - reserved
    if not 0 <= overlap < capacity:
        raise ValueError("Konteks dan penanda jawaban menyisakan kapasitas di bawah overlap.")
    starts = [0]
    while starts[-1] + capacity < len(ids):
        starts.append(starts[-1] + capacity - overlap)
    chunks, answer_positions, reference_window_positions, segments = ([], [], [], [])
    for start in starts:
        answer = ids[start : start + capacity]
        second = answer_prefix + answer
        if paired:
            prepared = tokenizer.build_inputs_with_special_tokens(context_ids, second)
            layout = tokenizer.build_inputs_with_special_tokens(
                context_layout, [-3] * len(answer_prefix) + [-2] * len(answer)
            )
        else:
            prepared = tokenizer.build_inputs_with_special_tokens(context_ids + second)
            layout = tokenizer.build_inputs_with_special_tokens(
                context_layout + [-3] * len(answer_prefix) + [-2] * len(answer)
            )
        positions = [i for i, value in enumerate(layout) if value == -2]
        if (
            len(prepared) != len(layout)
            or len(prepared) > maximum
            or len(prepared) - len(context_ids) - len(second) != specials
            or ([prepared[i] for i in positions] != answer)
        ):
            raise ValueError("Template tokenizer tidak konsisten dengan format input.")
        chunks.append({"input_ids": prepared, "attention_mask": [1] * len(prepared)})
        answer_positions.append(positions)
        reference_window_positions.append([i for i, value in enumerate(layout) if value == -4])
        segments.append(
            [
                (
                    "Soal/referensi"
                    if v == -1
                    else (
                        "Jawaban siswa"
                        if v == -2
                        else (
                            "Penanda jawaban"
                            if v == -3
                            else "Isi referensi" if v == -4 else "Token khusus"
                        )
                    )
                )
                for v in layout
            ]
        )
    stats = {
        **context_info,
        "input_format": cfg["input_format"],
        "content_tokens": len(ids),
        "capacity": capacity,
        "stride": capacity - overlap,
        "starts": starts,
        "windows": len(chunks),
        "pair_special_tokens": specials,
        "reserved_special_tokens": reserved,
        "answer_prefix_tokens": len(answer_prefix),
        "answer_positions": answer_positions,
        "reference_positions": reference_window_positions,
        "reference_content_kept": len(reference_positions),
        "segments": segments,
        "answer_tokens_uncovered": 0,
    }
    return (chunks, stats)


def pair_batch_windows(
    texts, contexts, tokenizer, device="cpu", maximum=512, overlap=128, cfg=None
):
    """Susun batch pasangan tanpa menukar konteks antarjawaban."""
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


def answer_token_mask(windows, mapping, details, padding_side="right"):
    """Mask posisi respons saja; konteks/prefix/special/padding tidak dipool."""
    valid = windows["attention_mask"].bool()
    mask = torch.zeros_like(valid)
    flat = [
        (essay, positions)
        for essay, info in enumerate(details)
        for positions in info["answer_positions"]
    ]
    if len(flat) != len(valid) or padding_side not in ("left", "right"):
        raise ValueError("Pemetaan window/posisi jawaban tidak cocok.")
    for window, (essay, positions) in enumerate(flat):
        if int(mapping[window]) != essay or not positions:
            raise ValueError("Window harus berisi token jawaban dari esai yang benar.")
        offset = valid.shape[1] - int(valid[window].sum()) if padding_side == "left" else 0
        indices = torch.tensor(positions, dtype=torch.long, device=valid.device) + offset
        if int(indices.min()) < 0 or int(indices.max()) >= valid.shape[1]:
            raise ValueError("Posisi token jawaban keluar dari window.")
        if not bool(valid[window, indices].all()):
            raise ValueError("Token padding tidak boleh menjadi token jawaban.")
        mask[window, indices] = True
    return mask


def check_answer_pool_inputs(hidden, mask):
    if (
        hidden.ndim != 3
        or mask is None
        or mask.dtype != torch.bool
        or (tuple(mask.shape) != tuple(hidden.shape[:2]))
        or (mask.device != hidden.device)
    ):
        raise ValueError("Pooling memerlukan hidden [window,token,768] dan mask jawaban boolean.")
    if not bool(mask.any(dim=1).all()):
        raise ValueError("Setiap window harus memiliki minimal satu token jawaban.")


class AnswerBiGRUAttention(nn.Module):
    """E26: urutan token -> BiGRU -> attention atas semua output -> proyeksi768."""

    def __init__(self, hidden_size=64, attention_hidden_size=64):
        super().__init__()
        self.gru = nn.GRU(768, hidden_size, batch_first=True, bidirectional=True)
        self.attention_hidden = nn.Linear(2 * hidden_size, attention_hidden_size)
        self.attention_score = nn.Linear(attention_hidden_size, 1, bias=False)
        self.output = nn.Linear(2 * hidden_size, 768)
        self.last_weights = None
        self.last_summary = None

    def forward(self, hidden, mask):
        check_answer_pool_inputs(hidden, mask)
        sequences = [row[keep] for row, keep in zip(hidden, mask)]
        lengths = torch.tensor([len(row) for row in sequences], dtype=torch.long)
        padded = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
        packed = torch.nn.utils.rnn.pack_padded_sequence(
            padded, lengths, batch_first=True, enforce_sorted=False
        )
        packed_outputs, _ = self.gru(packed)
        outputs, _ = torch.nn.utils.rnn.pad_packed_sequence(packed_outputs, batch_first=True)
        valid = (
            torch.arange(outputs.shape[1], device=outputs.device)[None]
            < lengths.to(outputs.device)[:, None]
        )
        scores = (
            self.attention_score(torch.tanh(self.attention_hidden(outputs))).squeeze(-1).float()
        )
        weights = torch.softmax(scores.masked_fill(~valid, -torch.inf), dim=1)
        summary = (weights.unsqueeze(-1) * outputs.float()).sum(1).to(outputs.dtype)
        self.last_weights = (
            torch.zeros_like(mask, dtype=torch.float32)
            .masked_scatter(mask, weights[valid])
            .detach()
        )
        self.last_summary = summary.detach()
        return self.output(summary)


def reference_token_mask(windows, mapping, details, padding_side="right"):
    """Pemetaan posisi referensi memakai offset padding yang sama dengan respons."""
    converted = [{**info, "answer_positions": info["reference_positions"]} for info in details]
    return answer_token_mask(windows, mapping, converted, padding_side)


class AnswerBiGRUCoAttentionMeanPool(AnswerBiGRUAttention):
    """E43: BiGRU + co-attention respons–referensi, lalu masked mean token matching128."""

    def __init__(self, hidden_size=64, attention_hidden_size=64):
        super().__init__(hidden_size, attention_hidden_size)
        dim = 2 * hidden_size
        self.reference_projection = nn.Linear(768, dim)
        self.matching_projection = nn.Linear(5 * dim, dim)
        self.capture_alignment = False
        self.last_cross_attention = None
        self.last_reference_weights = None
        self.last_weights = None
        self.last_response_coattention_weights = None
        del self.attention_hidden
        del self.attention_score

    def forward(self, hidden, mask, reference_mask):
        check_answer_pool_inputs(hidden, mask)
        check_answer_pool_inputs(hidden, reference_mask)
        if bool((mask & reference_mask).any()):
            raise ValueError("Mask respons dan referensi harus terpisah.")
        responses = [row[keep] for row, keep in zip(hidden, mask)]
        references = [row[keep] for row, keep in zip(hidden, reference_mask)]
        lengths = torch.tensor([len(row) for row in responses], dtype=torch.long)
        ref_lengths = torch.tensor([len(row) for row in references], dtype=torch.long)
        padded = torch.nn.utils.rnn.pad_sequence(responses, batch_first=True)
        packed = torch.nn.utils.rnn.pack_padded_sequence(
            padded, lengths, batch_first=True, enforce_sorted=False
        )
        packed_outputs, _ = self.gru(packed)
        response, _ = torch.nn.utils.rnn.pad_packed_sequence(packed_outputs, batch_first=True)
        reference = self.reference_projection(
            torch.nn.utils.rnn.pad_sequence(references, batch_first=True)
        )
        valid = (
            torch.arange(response.shape[1], device=hidden.device)[None]
            < lengths.to(hidden.device)[:, None]
        )
        ref_valid = (
            torch.arange(reference.shape[1], device=hidden.device)[None]
            < ref_lengths.to(hidden.device)[:, None]
        )
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            response32, reference32 = (response.float(), reference.float())
            scores = torch.bmm(response32, reference32.transpose(1, 2)) / math.sqrt(
                response.shape[-1]
            )
            a_to_r = torch.softmax(scores.masked_fill(~ref_valid[:, None, :], -torch.inf), dim=-1)
            a_to_r = a_to_r.masked_fill(~valid[:, :, None], 0.0)
            r_to_a = torch.softmax(
                scores.transpose(1, 2).masked_fill(~valid[:, None, :], -torch.inf), dim=-1
            )
            r_to_a = r_to_a.masked_fill(~ref_valid[:, :, None], 0.0)
            aligned_reference = torch.bmm(a_to_r, reference32)
            round_trip = torch.bmm(a_to_r, torch.bmm(r_to_a, response32))
            matching = torch.cat(
                [
                    response32,
                    aligned_reference,
                    response32 - aligned_reference,
                    response32 * aligned_reference,
                    round_trip,
                ],
                dim=-1,
            )
        matched = torch.tanh(self.matching_projection(matching.to(response.dtype)))
        pooling_weights = valid.float() / lengths.to(hidden.device).unsqueeze(1)
        summary = (pooling_weights.unsqueeze(-1) * matched.float()).sum(1).to(response.dtype)
        self.last_weights = (
            torch.zeros_like(mask, dtype=torch.float32)
            .masked_scatter(mask, pooling_weights[valid])
            .detach()
        )
        response_importance = r_to_a.sum(1) / ref_lengths.to(hidden.device)[:, None]
        self.last_response_coattention_weights = (
            torch.zeros_like(mask, dtype=torch.float32)
            .masked_scatter(mask, response_importance[valid])
            .detach()
        )
        self.last_summary = summary.detach()
        reference_importance = a_to_r.sum(1) / lengths.to(hidden.device)[:, None]
        self.last_reference_weights = (
            torch.zeros_like(reference_mask, dtype=torch.float32)
            .masked_scatter(reference_mask, reference_importance[ref_valid])
            .detach()
        )
        self.last_cross_attention = a_to_r.detach() if self.capture_alignment else None
        return self.output(summary)


class ScalarMix(nn.Module):
    """Campurkan k layer Transformer terakhir dengan bobot global yang dipelajari."""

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


def gwet_ac2(teacher, predicted, categories):
    a = np.asarray(teacher)
    b = np.asarray(predicted)
    c = np.asarray(categories, dtype=float)
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("AC2 perlu minimal dua pasangan")
    if not np.isin(a, c).all() or not np.isin(b, c).all():
        raise ValueError("Kategori AC2 tidak sah")
    q = len(c)
    weights = 1 - ((c[:, None] - c[None, :]) / (c.max() - c.min())) ** 2
    ai = np.searchsorted(c, a)
    bi = np.searchsorted(c, b)
    pa = weights[ai, bi].mean()
    pi = (np.bincount(ai, minlength=q) + np.bincount(bi, minlength=q)) / (2 * len(a))
    pe = weights.sum() * np.sum(pi * (1 - pi)) / (q * (q - 1))
    return float((pa - pe) / (1 - pe))


def metrics(teacher, prediction, cfg):
    y, p = (np.asarray(teacher, dtype=float), np.asarray(prediction, dtype=float))
    if y.ndim != 1 or y.shape != p.shape or len(y) == 0:
        raise ValueError("Metrik satu skor memerlukan dua vektor [N] yang sama dan tidak kosong.")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Label/prediksi tidak finite.")
    cats = np.arange(cfg["score_min"], cfg["score_max"] + 1)
    if not np.isin(y, cats).all():
        raise ValueError("Skor guru harus kategori integer pada rentang yang dinyatakan.")
    clipped = np.clip(p, cfg["score_min"], cfg["score_max"])
    ordinal = cats[np.abs(clipped[:, None] - cats[None, :]).argmin(axis=1)]
    result = {
        "RMSE": float(np.sqrt(np.mean((y - p) ** 2))),
        "Pearson": None,
        "QWK": None,
        "AC2": None,
        "undefined_reasons": {},
        "out_of_range_fraction": float(np.mean((p < cats[0]) | (p > cats[-1]))),
    }
    if len(y) > 1 and np.ptp(y) > 0 and (np.ptp(p) > 0):
        result["Pearson"] = float(pearsonr(y, p).statistic)
    else:
        result["undefined_reasons"][
            "Pearson"
        ] = "Perlu minimal dua pasangan dan kedua vektor tidak konstan."
    if len(y) > 1:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            qwk = cohen_kappa_score(y, ordinal, labels=cats, weights="quadratic")
        if np.isfinite(qwk):
            result["QWK"] = float(qwk)
        else:
            result["undefined_reasons"]["QWK"] = "Expected disagreement nol; undefined, bukan nol."
        result["AC2"] = gwet_ac2(y, ordinal, cats)
    else:
        result["undefined_reasons"].update(
            QWK="Perlu minimal dua pasangan.", AC2="Perlu minimal dua pasangan."
        )
    return result


def optimizer_groups(model, cfg):
    """Lima kelompok optimizer S3; semua parameter trainable tercakup tepat sekali."""
    buckets = {"roberta": [], "projection": [], "head": [], "pooling_norm": [], "scalar_mix": []}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("roberta."):
            group = "roberta"
        elif name.startswith("scalar_mix."):
            group = "scalar_mix"
        elif name.startswith("projection."):
            group = "projection"
        elif name.startswith("head."):
            group = "head"
        else:
            group = "pooling_norm"
        buckets[group].append(parameter)
    rates = {
        "roberta": cfg["s3_encoder_lr"],
        "projection": cfg["projection_lr"],
        "head": cfg["s3_mlp_lr"],
        "pooling_norm": cfg["s3_layers_lr"],
        "scalar_mix": cfg["scalar_mix_lr"],
    }
    result = [
        {"name": name, "params": params, "lr": rates[name]}
        for name, params in buckets.items()
        if params
    ]
    ids = [id(p) for group in result for p in group["params"]]
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if len(ids) != len(set(ids)) or set(ids) != expected:
        raise ValueError("Optimizer harus mencakup setiap parameter trainable tepat sekali.")
    return result


def read_data(path):
    if digest(path) != INPUTS["dataset"]["sha256"]:
        raise ValueError("Dataset berubah.")
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        values = iter(book["Sheet1"].values)
        header = list(next(values))
        required = [
            "ID_Jawaban",
            "ID_Siswa",
            "Nama Sekolah",
            "No_Soal",
            "Pertanyaan",
            "Kunci_Jawaban",
            "Jawaban",
            "Skor_Total",
            *TRAIT_COLUMNS,
        ]
        if any((header.count(k) != 1 for k in required)):
            raise ValueError("Header wajib hilang/duplikat.")
        records = [dict(zip(header, row)) for row in values if any((x is not None for x in row))]
    finally:
        book.close()
    rows, scores, excluded, seen, ids = ([], [], [], set(), set())
    for pos, r in enumerate(records, 2):
        label = [r[k] for k in TRAIT_COLUMNS]
        if any(
            (
                isinstance(x, bool)
                or not isinstance(x, (int, float))
                or (not math.isfinite(x))
                or (int(x) != x)
                or (not 0 <= x <= hi)
                for x, hi in zip(label, TRAIT_LIMITS)
            )
        ):
            raise ValueError("Skor sumber di luar rubrik/integer: baris " + str(pos))
        if (
            isinstance(r["Skor_Total"], bool)
            or not isinstance(r["Skor_Total"], (int, float))
            or sum(label) != r["Skor_Total"]
        ):
            raise ValueError("Skor_Total tidak sama dengan jumlah empat skor guru.")
        if r["ID_Jawaban"] in ids:
            raise ValueError("ID jawaban duplikat.")
        ids.add(r["ID_Jawaban"])
        if any((x == 0 for x in label)):
            excluded.append(
                {
                    "row_id": r["ID_Jawaban"],
                    "source_row": pos,
                    "question_no": str(r["No_Soal"]),
                    "question": r["Pertanyaan"],
                    "reference": r["Kunci_Jawaban"],
                    "answer": r["Jawaban"],
                    "teacher_subtotal": float(r["Skor_Total"]),
                    "reason": "zero_pending_excluded_same_scope_as_E48",
                }
            )
            continue
        key = (r["ID_Siswa"], r["No_Soal"])
        if key in seen:
            raise ValueError("Siswa/soal duplikat.")
        seen.add(key)
        if any(
            (
                not isinstance(r[k], str) or not r[k].strip()
                for k in ["Pertanyaan", "Kunci_Jawaban", "Jawaban"]
            )
        ):
            raise ValueError("Tiga teks wajib terisi.")
        rows.append(
            {
                "row_id": r["ID_Jawaban"],
                "student": r["ID_Siswa"],
                "school": r["Nama Sekolah"],
                "response_number": str(r["No_Soal"]),
                "source_row": pos,
                "question": clean(r["Pertanyaan"]),
                "reference": clean(r["Kunci_Jawaban"]),
                "text": clean(r["Jawaban"]),
                "raw_text": r["Jawaban"],
            }
        )
        scores.append(float(r["Skor_Total"]))
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    students, texts = ({}, {})
    for i, r in enumerate(rows):
        for lookup, key in [
            (students, r["student"]),
            (texts, " ".join(r["text"].casefold().split())),
        ]:
            if key in lookup:
                parent[find(lookup[key])] = find(i)
            lookup[key] = i
    roots = {root: i for i, root in enumerate(sorted({find(i) for i in range(len(rows))}))}
    groups = np.array([roots[find(i)] for i in range(len(rows))])
    summary = {
        "before": len(records),
        "retained": len(rows),
        "students": len(students),
        "excluded": excluded,
        "connected_groups": len(roots),
        "target": "Skor_Total per jawaban, bukan Total_per_Siswa",
        "full_rubric_range": [0, 10],
        "active_training_scope": [4, 10],
        "normalization_primary_span": 10,
        "active_scope_span_for_separate_diagnostic": 6,
    }
    if (len(records), len(rows), len(students), len(excluded)) != (2690, 2688, 269, 2):
        raise ValueError("Cakupan data berubah; audit dahulu, jangan memotong otomatis.")
    return Bundle(rows, np.array(scores, dtype=np.float32), groups, digest(path), summary)


def read_rubric(path):
    if digest(path) != INPUTS["rubric"]["sha256"]:
        raise ValueError("Rubrik berubah.")
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        values = iter(book["Rubrik"].values)
        if tuple(next(values)) != ("Aspek", "Skor", "Deskriptor"):
            raise ValueError("Header rubrik tidak cocok.")
        records = [
            dict(zip(["Aspek", "Skor", "Deskriptor"], row))
            for row in values
            if any((x is not None for x in row))
        ]
    finally:
        book.close()
    expected = {
        (a, n)
        for a, m in [("isi", 4), ("organisasi", 2), ("kebahasaan", 2), ("mekanik", 2)]
        for n in range(m + 1)
    }
    if len(records) != 14 or {(r["Aspek"], r["Skor"]) for r in records} != expected:
        raise ValueError("Empat aspek/14 deskriptor rubrik tidak cocok.")
    if any((not isinstance(r["Deskriptor"], str) or not r["Deskriptor"].strip() for r in records)):
        raise ValueError("Deskriptor kosong.")
    text = "\n".join((f"{r['Aspek']} | skor {r['Skor']}: {r['Deskriptor']}" for r in records))
    return (records, text)


def make_split(bundle, cfg):
    indices = np.arange(len(bundle.rows))
    dev, test = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=cfg["split_seed"]).split(
            indices, groups=bundle.groups
        )
    )
    rng = np.random.default_rng(cfg["split_seed"])
    groups = np.unique(bundle.groups[dev])
    rng.shuffle(groups)
    groups = sorted(groups, key=lambda g: -int(np.sum(bundle.groups[dev] == g)))
    if len(groups) < cfg["folds"]:
        raise ValueError("Kelompok development kurang.")
    buckets, sizes = ([[] for _ in range(cfg["folds"])], [0] * cfg["folds"])
    for group in groups:
        f = int(np.argmin(sizes))
        buckets[f].append(int(group))
        sizes[f] += int(np.sum(bundle.groups[dev] == group))
    folds = []
    for bucket in buckets:
        val = dev[np.isin(bundle.groups[dev], bucket)]
        train = dev[~np.isin(bundle.groups[dev], bucket)]
        if set(bundle.groups[train]) & set(bundle.groups[val]):
            raise ValueError("Kebocoran fold.")
        folds.append({"train": train.tolist(), "validation": val.tolist()})
    if set(bundle.groups[dev]) & set(bundle.groups[test]):
        raise ValueError("Kebocoran holdout.")
    if sorted((i for f in folds for i in f["validation"])) != sorted(dev.tolist()):
        raise ValueError("OOF tidak lengkap.")
    result = {
        "seed": cfg["split_seed"],
        "development": dev.tolist(),
        "test": test.tolist(),
        "folds": folds,
        "row_ids": [r["row_id"] for r in bundle.rows],
        "groups": bundle.groups.tolist(),
    }
    result["split_sha256"] = identity(result)
    return result


def device_name():
    return "cuda" if torch.cuda.is_available() else "cpu"


def release():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def tokenizer(cfg, role):
    spec = cfg[role]
    if role == "bge":
        asset = hf_hub_download(spec["checkpoint"], "tokenizer.json", revision=spec["revision"])
        return AutoTokenizer.from_pretrained(
            spec["checkpoint"],
            revision=spec["revision"],
            use_fast=True,
            tokenizer_file=asset,
            from_slow=False,
        )
    return AutoTokenizer.from_pretrained(
        spec["checkpoint"], revision=spec["revision"], use_fast=False
    )


def encoder(cfg, role):
    model = AutoModel.from_pretrained(
        **{
            "pretrained_model_name_or_path": cfg[role]["checkpoint"],
            "revision": cfg[role]["revision"],
            "add_pooling_layer": False,
        }
    )
    if model.config.hidden_size != (768 if role == "roberta" else 1024):
        raise ValueError("Dimensi encoder salah.")
    model.requires_grad_(role == "roberta")
    if role == "roberta" and cfg["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def preflight(bundle, cfg, tokens):
    checks = []
    for role, tok in tokens.items():
        for index, row in enumerate(bundle.rows):
            chunks, info = pair_content_windows(
                row["text"],
                (row["question"], row["reference"]),
                tok,
                cfg[role + "_max_length"],
                cfg[role + "_overlap"],
                cfg,
            )
            size = len(tok.encode(row["text"], add_special_tokens=False))
            covered = np.zeros(size, dtype=bool)
            for start, positions in zip(info["starts"], info["answer_positions"]):
                covered[start : start + len(positions)] = True
            if not covered.all() or info["question_truncated"] or info["reference_truncated"]:
                raise ValueError(
                    "Konteks/jawaban tidak utuh; periksa sebelum training: " + row["row_id"]
                )
            checks.append(
                {
                    "role": role,
                    "row_id": row["row_id"],
                    "windows": len(chunks),
                    "answer_tokens": size,
                    "uncovered": int((~covered).sum()),
                    "context_tokens": info["context_tokens_kept"],
                }
            )
        print("Preflight", role, ":", len(bundle.rows), "jawaban utuh.", flush=True)
    return checks


def prepare_features(bundle, rubric_text, cfg, root, tok):
    contract = {
        "dataset": bundle.source_sha256,
        "rubric": INPUTS["rubric"]["sha256"],
        "texts": [(r["question"], r["reference"], r["text"]) for r in bundle.rows],
        "rubric_text": rubric_text,
        "bge": cfg["bge"],
        "encoding": {
            k: cfg[k]
            for k in [
                "bge_max_length",
                "bge_overlap",
                "context_max_tokens",
                "question_max_tokens",
                "input_format",
            ]
        },
        "pooling": "mean_window_CLS_then_L2_v1",
    }
    folder = Path(root) / "cache"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("bge_" + identity(contract) + ".npz")
    proof = path.with_suffix(".json")
    coverage = []
    if path.exists() and proof.exists():
        meta = json.loads(proof.read_text())
        if meta["contract"] != identity(contract) or meta["sha256"] != digest(path):
            raise ValueError("Cache BGE tidak valid.")
        with np.load(path, allow_pickle=False) as data:
            vectors = data["answers"]
            rubric = data["rubric"]
        coverage = meta["coverage"]
        print("Cache BGE terverifikasi dipakai ulang.", flush=True)
    else:
        model = encoder(cfg, "bge").to(device_name()).eval()
        vectors = []
        with torch.no_grad():
            for i, row in enumerate(bundle.rows):
                windows, mapping, details = pair_batch_windows(
                    [row["text"]],
                    [(row["question"], row["reference"])],
                    tok,
                    device_name(),
                    cfg["bge_max_length"],
                    cfg["bge_overlap"],
                    cfg,
                )
                parts = []
                for start in range(len(mapping)):
                    w = {k: v[start : start + 1] for k, v in windows.items()}
                    parts.append(model(**w, return_dict=True).last_hidden_state[:, 0].float())
                value = torch.nn.functional.normalize(torch.cat(parts).mean(0, keepdim=True), dim=1)
                vectors.append(value.cpu().numpy())
                coverage.append({"row_id": row["row_id"], "windows": len(mapping)})
                if (i + 1) % 100 == 0 or i + 1 == len(bundle.rows):
                    print("BGE frozen:", i + 1, "/", len(bundle.rows), flush=True)
            chunks, info = content_windows(
                rubric_text, tok, cfg["bge_max_length"], cfg["bge_overlap"]
            )
            parts = []
            for chunk in chunks:
                w = {
                    k: v.to(device_name()) for k, v in tok.pad([chunk], return_tensors="pt").items()
                }
                parts.append(model(**w, return_dict=True).last_hidden_state[:, 0].float())
            rubric = (
                torch.nn.functional.normalize(torch.cat(parts).mean(0, keepdim=True), dim=1)
                .cpu()
                .numpy()
            )
            vectors = np.concatenate(vectors).astype("float32")
            rubric = rubric.astype("float32")
        if any((p.requires_grad for p in model.parameters())):
            raise ValueError("BGE tidak frozen.")
        del model
        release()
        temp = path.with_suffix(".pending")
        with temp.open("wb") as f:
            np.savez_compressed(f, answers=vectors, rubric=rubric)
        temp.replace(path)
        dump(proof, {"contract": identity(contract), "sha256": digest(path), "coverage": coverage})
    if vectors.shape != (len(bundle.rows), 1024) or rubric.shape != (1, 1024):
        raise ValueError("Shape fitur salah.")
    if not np.isfinite(vectors).all() or not np.isfinite(rubric).all():
        raise ValueError("Fitur nonfinite.")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=0.0001) or not np.allclose(
        np.linalg.norm(rubric, axis=1), 1, atol=0.0001
    ):
        raise ValueError("Fitur BGE tidak L2.")
    return (torch.from_numpy(vectors), torch.from_numpy(rubric), coverage)


class SingleScoreModel(nn.Module):
    """S1 RoBERTa; S2 frozen BGE + trainable readout; S3 fusion ST1 unchanged."""

    def __init__(self, roberta, rubric, cfg):
        super().__init__()
        self.scenario = cfg["scenario"]
        if self.scenario not in SCENARIOS:
            raise ValueError("Skenario tidak dikenal.")
        use_roberta = self.scenario in ("S1", "S3")
        if use_roberta:
            if roberta is None:
                raise ValueError("Encoder RoBERTa diperlukan.")
            self.roberta = roberta
            roberta.requires_grad_(True)
            self.roberta_norm = nn.LayerNorm(768)
        if self.scenario in ("S2", "S3"):
            self.projection = nn.Sequential(nn.Linear(1024, 256), nn.LayerNorm(256))
        dims = {"S1": 768, "S2": 256, "S3": 1024}
        self.head = nn.Sequential(
            nn.Linear(dims[self.scenario], 256),
            nn.GELU(),
            nn.Dropout(cfg["s3_mlp_dropout"]),
            nn.Linear(256, 1),
        )
        self.register_buffer("rubric_vector", rubric.clone())
        width = cfg["rubric_attention_hidden"]
        if use_roberta:
            self.sequence_pool = AnswerBiGRUCoAttentionMeanPool(
                cfg["s3_sequence_hidden"], cfg["pooling_attention_hidden"]
            )
            self.scalar_mix = ScalarMix(cfg["scalar_mix_layers"], cfg["scalar_mix_gamma_init"])
            if roberta.config.num_hidden_layers < cfg["scalar_mix_layers"]:
                raise ValueError("Layer encoder kurang.")
            self.rubric_query = nn.Linear(768 if self.scenario == "S1" else 1024, width, bias=False)
            self.rubric_key = nn.Linear(768, width, bias=False)
            self.rubric_residual = nn.Linear(768, 768, bias=False)
        else:
            self.rubric_query = nn.Linear(1024, 256, bias=False)
            self.rubric_residual = nn.Linear(256, 256, bias=False)
        nn.init.zeros_(self.rubric_residual.weight)
        if self.scenario == "S3":
            self.register_buffer(
                "rubric_roberta_ids", torch.tensor(cfg["rubric_roberta_ids"], dtype=torch.long)
            )
            self.register_buffer(
                "rubric_roberta_mask", torch.tensor(cfg["rubric_roberta_mask"], dtype=torch.long)
            )
            with torch.random.fork_rng(devices=[]):
                old = self.rubric_query
                self.rubric_query = nn.Linear(1792, width, bias=False)
                with torch.no_grad():
                    self.rubric_query.weight[:, :1024].copy_(old.weight)
                    self.rubric_query.weight[:, 1024:].zero_()

    def forward(
        self,
        windows=None,
        mapping=None,
        n_essays=None,
        bge=None,
        answer_mask=None,
        reference_mask=None,
    ):
        if self.scenario == "S2":
            base = self.projection(bge)
            supported = base * torch.tanh(self.rubric_query(self.rubric_vector))
            features = base + self.rubric_residual(supported)
        else:
            encoded = self.roberta(**windows, output_hidden_states=True, return_dict=True)
            hidden = self.scalar_mix(encoded.hidden_states, windows["attention_mask"])
            base = self.sequence_pool(hidden, answer_mask, reference_mask)
            with torch.autocast(device_type=hidden.device.type, enabled=False):
                rubric = self.rubric_vector.float()
                if self.scenario == "S3":
                    rubric = torch.cat([rubric, self.encode_roberta_rubric()], dim=1)
                q = self.rubric_query(rubric)
                k = self.rubric_key(hidden.float())
                scores = (k * q[:, None, :]).sum(-1) / math.sqrt(q.shape[-1])
                weights = torch.softmax(scores.masked_fill(~answer_mask, -torch.inf), dim=1)
                supported = (weights[..., None] * hidden.float()).sum(1)
            rubric_context = mean_by_essay(supported, mapping, n_essays)
            essay = mean_by_essay(base, mapping, n_essays) + self.rubric_residual(
                rubric_context.to(base.dtype)
            )
            features = self.roberta_norm(essay)
            if self.scenario == "S3":
                features = torch.cat([features, self.projection(bge)], dim=1)
        prediction = self.head(features).sigmoid()
        if tuple(prediction.shape) != (n_essays, 1):
            raise ValueError("Harus satu skor per essay.")
        return prediction

    def encode_roberta_rubric(self):
        encoded = self.roberta(
            input_ids=self.rubric_roberta_ids,
            attention_mask=self.rubric_roberta_mask,
            return_dict=True,
        )
        return torch.nn.functional.normalize(
            encoded.last_hidden_state[:, 0].float().mean(0, keepdim=True), dim=1
        )


class Engine:

    def __init__(self, model, bundle, bge, cfg, tok):
        self.model, self.rows, self.bge, self.cfg, self.tok = (model, bundle.rows, bge, cfg, tok)

    def forward(self, indices):
        ids = [int(i) for i in indices]
        device = next(self.model.parameters()).device
        if self.model.scenario == "S2":
            return self.model(n_essays=len(ids), bge=self.bge[ids].to(device))
        rows = [self.rows[i] for i in ids]
        windows, mapping, details = pair_batch_windows(
            [r["text"] for r in rows],
            [(r["question"], r["reference"]) for r in rows],
            self.tok,
            device,
            self.cfg["roberta_max_length"],
            self.cfg["roberta_overlap"],
            self.cfg,
        )
        am = answer_token_mask(windows, mapping, details, self.tok.padding_side)
        rm = reference_token_mask(windows, mapping, details, self.tok.padding_side)
        features = None if self.model.scenario == "S1" else self.bge[ids].to(device)
        return self.model(windows, mapping, len(ids), features, am, rm)

    def predict(self, indices):
        self.model.eval()
        values = []
        size = 128 if self.model.scenario == "S2" else 1
        with torch.no_grad():
            for start in range(0, len(indices), size):
                values.extend(
                    self.forward(indices[start : start + size]).reshape(-1).float().cpu().tolist()
                )
        return (
            np.array(values, dtype=float) * (self.cfg["score_max"] - self.cfg["score_min"])
            + self.cfg["score_min"]
        )


def ordinal_copy(p, cfg):
    cats = np.arange(cfg["score_min"], cfg["score_max"] + 1)
    return cats[
        np.abs(np.clip(np.asarray(p), cats[0], cats[-1])[:, None] - cats[None, :]).argmin(1)
    ]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_model(cfg, rubric):
    return SingleScoreModel(
        None if cfg["scenario"] == "S2" else encoder(cfg, "roberta"), rubric, cfg
    )


def fit(bundle, bge, rubric, cfg, tok, training, validation, epochs, seed, model_factory=None):
    if validation is not None and set(training) & set(validation):
        raise ValueError("Train/val overlap.")
    seed_everything(seed)
    model = (model_factory or make_model)(cfg, rubric).to(device_name())
    engine = Engine(model, bundle, bge, cfg, tok)
    optimizer = torch.optim.AdamW(optimizer_groups(model, cfg), weight_decay=cfg["weight_decay"])
    batches = math.ceil(len(training) / cfg["effective_batch"])
    total_steps = batches * cfg["epochs"]
    warmup = min(int(cfg["warmup_ratio"] * total_steps), max(0, total_steps - 1))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, total_steps)
    cuda = device_name() == "cuda"
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and dtype == torch.float16)
    generator = torch.Generator().manual_seed(seed)
    scenario = cfg["scenario"]
    stage = cfg.get("stage_label", "CV")
    started = time.perf_counter()
    initial_rates = {group["name"]: group["lr"] for group in optimizer.param_groups}
    best_rmse = float("inf")
    best_epoch = 0
    best_state = None
    wait = 0
    history = []
    steps = 0
    skips = 0
    active = 0
    initial_residual = model.rubric_residual.weight.detach().cpu().clone()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        order = torch.randperm(len(training), generator=generator).tolist()
        order = [training[i] for i in order]
        progress = tqdm(
            range(0, len(order), cfg["effective_batch"]),
            desc=f"{scenario} | {stage} | epoch {epoch}/{epochs}",
            unit="batch",
            leave=False,
            disable=not cfg["show_progress"],
        )
        for start in progress:
            batch = order[start : start + cfg["effective_batch"]]
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(batch), cfg["micro_batch"]):
                ids = batch[offset : offset + cfg["micro_batch"]]
                target = torch.tensor(
                    (bundle.y[ids] - cfg["score_min"]) / (cfg["score_max"] - cfg["score_min"]),
                    dtype=torch.float32,
                    device=device_name(),
                ).reshape(-1, 1)
                with torch.autocast(device_type=device_name(), dtype=dtype, enabled=cuda):
                    prediction = engine.forward(ids).float()
                    if prediction.shape != target.shape:
                        raise ValueError("Broadcast target dilarang.")
                    loss = ((prediction - target) ** 2).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError("Loss nonfinite.")
                scaler.scale(loss * len(ids) / len(batch)).backward()
                loss_sum += float(loss.detach()) * len(ids)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg["gradient_clip"], error_if_nonfinite=not scaler.is_enabled()
            )
            lr_active = any((g["lr"] > 0 for g in optimizer.param_groups))
            old = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped = scaler.is_enabled() and scaler.get_scale() < old
            if skipped:
                skips += 1
            else:
                steps += 1
                active += int(lr_active)
                scheduler.step()
        row = {
            "epoch": epoch,
            "train_online_MSE_normalized": loss_sum / len(training),
            "train_online_RMSE_equivalent_raw": math.sqrt(loss_sum / len(training))
            * (cfg["score_max"] - cfg["score_min"]),
            "optimizer_steps": steps,
            "active_lr_steps": active,
            "amp_skips": skips,
            "lr_after_epoch": {g["name"]: g["lr"] for g in optimizer.param_groups},
            "elapsed_seconds": time.perf_counter() - started,
        }
        if validation is not None:
            predicted = engine.predict(validation)
            row["validation"] = score_metrics(bundle.y[validation], predicted, cfg)
            value = row["validation"]["RMSE"]
            row["validation_MSE_normalized"] = (value / (cfg["score_max"] - cfg["score_min"])) ** 2
            if value < best_rmse:
                best_rmse = value
                best_epoch = epoch
                wait = 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
            row["best_epoch_so_far"] = best_epoch
            row["epochs_without_improvement"] = wait
            qwk = row["validation"]["QWK"]
            qwk_text = "undefined" if qwk is None else f"{qwk:.4f}"
        else:
            best_epoch = epoch
        log_epoch(scenario, stage, epoch, epochs, row, best_epoch, wait, cfg)
        history.append(row)
        if validation is not None and wait >= cfg["patience"]:
            break
    if active == 0:
        raise RuntimeError("Tidak ada update dengan LR aktif.")
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    residual_changed = not torch.equal(
        initial_residual, model.rubric_residual.weight.detach().cpu()
    )
    if not residual_changed:
        raise RuntimeError("Jalur rubrik tidak belajar pada checkpoint terpilih.")
    info = {
        "history": history,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "best_validation_RMSE": None if validation is None else best_rmse,
        "rubric_residual_changed": residual_changed,
        "rubric_residual_norm": float(model.rubric_residual.weight.detach().float().norm()),
        "scalar_mix_weights": (
            None if scenario == "S2" else model.scalar_mix.weights().detach().cpu().tolist()
        ),
        "scalar_mix_gamma": (
            None if scenario == "S2" else float(model.scalar_mix.gamma.detach().cpu().item())
        ),
        "optimizer_steps": steps,
        "active_lr_steps": active,
        "amp_skips": skips,
        "schedule_horizon_epochs": cfg["epochs"],
        "device_actual": device_name(),
        "initial_learning_rates": initial_rates,
        "trainable_parameters": sum((p.numel() for p in model.parameters() if p.requires_grad)),
        "encoder_policy": "BGE frozen/cache" if scenario == "S2" else "RoBERTa fine-tuned",
    }
    return (model, engine, info)


def run_training(bundle, bge, rubric, cfg, tok, split, root, model_factory=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    contract = {
        "code": CODE_SHA256,
        "dataset": bundle.source_sha256,
        "rubric": INPUTS["rubric"]["sha256"],
        "cfg": cfg,
        "split": split["split_sha256"],
        "torch": str(torch.__version__),
        "transformers": version("transformers"),
        "device": device_name(),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "bge_features_sha256": (
            None if cfg["scenario"] == "S1" else hashlib.sha256(bge.numpy().tobytes()).hexdigest()
        ),
        "rubric_vector_sha256": hashlib.sha256(rubric.numpy().tobytes()).hexdigest(),
    }
    seal = identity(contract)
    state = root / "contract.json"
    if state.exists() and json.loads(state.read_text())["seal"] != seal:
        raise ValueError("Kontrak run berubah; jangan campur checkpoint.")
    dump(state, {"seal": seal, "contract": contract})
    report_path = root / "report.json"
    if report_path.exists():
        old = json.loads(report_path.read_text())
        if old["seal"] != seal:
            raise ValueError("Laporan beda kontrak.")
        validate_report(old, bundle, split, cfg, root)
        print(
            "Run lengkap cocok hash: laporan dipakai ulang, tanpa training/TEST ulang.", flush=True
        )
        return old
    folds = []
    oof = []
    scenario = cfg["scenario"]
    for number, part in enumerate(split["folds"], 1):
        result_path = root / f"fold_{number}_complete.json"
        if result_path.exists():
            result = json.loads(result_path.read_text())
            if result["seal"] != seal or result["validation_indices"] != part["validation"]:
                raise ValueError("Fold beda kontrak.")
            print("Reuse fold selesai:", number, flush=True)
        else:
            print(
                f"\n[{scenario}] CV fold {number}/{cfg['folds']} | TRAIN {len(part['train'])} | VALIDATION {len(part['validation'])} | TEST tidak digunakan",
                flush=True,
            )
            model, engine, info = fit(
                bundle,
                bge,
                rubric,
                {**cfg, "stage_label": f"CV {number}/{cfg['folds']}"},
                tok,
                part["train"],
                part["validation"],
                cfg["epochs"],
                cfg["seed"] + number,
                model_factory,
            )
            p = engine.predict(part["validation"])
            result = {
                "seal": seal,
                "fold": number,
                "validation_indices": part["validation"],
                "training": info,
                "metrics": score_metrics(bundle.y[part["validation"]], p, cfg),
                "predictions": prediction_rows(
                    bundle, part["validation"], p, cfg, "VALIDATION_OOF", number
                ),
            }
            dump(result_path, result)
            del model, engine
            release()
        print_stage_summary(scenario, f"CV {number}", result["metrics"], cfg)
        folds.append(result)
        oof.extend(result["predictions"])
    refit_epochs = int(math.ceil(float(np.median([f["training"]["best_epoch"] for f in folds]))))
    locked = {
        "seal": seal,
        "refit_epochs": refit_epochs,
        "scheduler_horizon_epochs": cfg["epochs"],
        "selection": "ceil median CV best epoch; min validation RMSE",
        "test_used_for_selection": False,
        "holdout_note": "same existing questions; historical holdout exploratory",
    }
    locked_path = root / "selection_locked.json"
    if locked_path.exists() and json.loads(locked_path.read_text()) != locked:
        raise ValueError("Refit lock berubah.")
    dump(locked_path, locked)
    complete = root / "refit_complete.json"
    weights = root / "model_final_refit.pt"
    if complete.exists():
        refit = json.loads(complete.read_text())
        if (
            refit["seal"] != seal
            or not weights.exists()
            or digest(weights) != refit["weights_sha256"]
        ):
            raise ValueError("Refit checkpoint rusak/berbeda.")
        model = (model_factory or make_model)(cfg, rubric).to(device_name())
        payload = torch.load(weights, map_location="cpu", weights_only=True)
        if payload["seal"] != seal:
            raise ValueError("Bobot beda run.")
        model.load_state_dict(payload["state_dict"])
        engine = Engine(model, bundle, bge, cfg, tok)
    else:
        print(
            f"\n[{scenario}] REFIT | epoch terkunci dari CV: {refit_epochs} | TEST belum digunakan",
            flush=True,
        )
        model, engine, info = fit(
            bundle,
            bge,
            rubric,
            {**cfg, "stage_label": "REFIT"},
            tok,
            split["development"],
            None,
            refit_epochs,
            cfg["seed"] + 100,
            model_factory,
        )
        temp = weights.with_suffix(".pending")
        torch.save(
            {
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "seal": seal,
                "cfg": cfg,
                "experiment": EXPERIMENT,
                "code_sha256": CODE_SHA256,
                "dataset_sha256": bundle.source_sha256,
                "rubric_sha256": INPUTS["rubric"]["sha256"],
                "split_sha256": split["split_sha256"],
                "selection": locked,
                "purpose": "one_output_subtotal_refit_not_fold_weights",
            },
            temp,
        )
        temp.replace(weights)
        refit = {"seal": seal, "training": info, "weights_sha256": digest(weights)}
        dump(complete, refit)
    test_path = root / "test_predictions_locked.json"
    if test_path.exists():
        test = json.loads(test_path.read_text())
        if test["seal"] != seal or test["weights_sha256"] != refit["weights_sha256"]:
            raise ValueError("TEST beda checkpoint.")
    else:
        print(f"[{scenario}] TEST | satu evaluasi setelah selection terkunci", flush=True)
        p = engine.predict(split["test"])
        test = {
            "seal": seal,
            "weights_sha256": refit["weights_sha256"],
            "metrics": score_metrics(bundle.y[split["test"]], p, cfg),
            "predictions": prediction_rows(bundle, split["test"], p, cfg, "TEST"),
        }
        dump(test_path, test)
    train_path = root / "development_refit_insample.json"
    if train_path.exists():
        train = json.loads(train_path.read_text())
        if train["seal"] != seal or train["weights_sha256"] != refit["weights_sha256"]:
            raise ValueError("TRAIN beda checkpoint.")
    else:
        p = engine.predict(split["development"])
        train = {
            "seal": seal,
            "weights_sha256": refit["weights_sha256"],
            "metrics": score_metrics(bundle.y[split["development"]], p, cfg),
            "predictions": prediction_rows(
                bundle, split["development"], p, cfg, "TRAIN_REFIT_IN_SAMPLE"
            ),
        }
        dump(train_path, train)
    del model, engine
    release()
    oof.sort(key=lambda r: r["row_id"])
    report = {
        "experiment": EXPERIMENT,
        "seal": seal,
        "cfg": cfg,
        "split_sha256": split["split_sha256"],
        "folds": folds,
        "selection": locked,
        "refit": refit,
        "test": test,
        "train_refit": train,
        "oof": {
            "metrics": score_metrics(
                [r["teacher_subtotal"] for r in oof], [r["prediction_raw"] for r in oof], cfg
            ),
            "predictions": oof,
        },
    }
    validate_report(report, bundle, split, cfg, root)
    dump(report_path, report)
    print_stage_summary(scenario, "POOLED OOF", report["oof"]["metrics"], cfg)
    print_stage_summary(scenario, "TEST", report["test"]["metrics"], cfg)
    return report


def prepare_roberta_rubric(text, cfg, root, tok):
    contract = {
        "text": text,
        "model": cfg["roberta"],
        "maximum": cfg["roberta_max_length"],
        "overlap": cfg["roberta_overlap"],
        "pooling": "mean_CLS_then_L2_frozen",
    }
    path = Path(root) / "cache" / ("rubric_roberta_" + identity(contract) + ".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = path.with_suffix(".json")
    if path.exists() and meta.exists():
        proof = json.loads(meta.read_text())
        if proof["contract"] != identity(contract) or proof["sha256"] != digest(path):
            raise ValueError("Cache rubric RoBERTa rusak.")
        with np.load(path, allow_pickle=False) as data:
            vec = data["vector"]
    else:
        model = encoder(cfg, "roberta").requires_grad_(False).to(device_name()).eval()
        chunks, info = content_windows(text, tok, cfg["roberta_max_length"], cfg["roberta_overlap"])
        parts = []
        with torch.no_grad():
            for chunk in chunks:
                w = {
                    k: v.to(device_name()) for k, v in tok.pad([chunk], return_tensors="pt").items()
                }
                parts.append(model(**w, return_dict=True).last_hidden_state[:, 0].float())
        vec = (
            torch.nn.functional.normalize(torch.cat(parts).mean(0, keepdim=True), dim=1)
            .cpu()
            .numpy()
            .astype("float32")
        )
        del model
        release()
        temp = path.with_suffix(".pending")
        with temp.open("wb") as f:
            np.savez_compressed(f, vector=vec)
        temp.replace(path)
        dump(meta, {"contract": identity(contract), "sha256": digest(path)})
    if (
        vec.shape != (1, 768)
        or not np.isfinite(vec).all()
        or (not np.allclose(np.linalg.norm(vec, axis=1), 1, atol=0.0001))
    ):
        raise ValueError("Rubric RoBERTa harus 1×768, finite dan L2.")
    return torch.from_numpy(vec)


def table_rows(records):
    if not records:
        return [["status"], ["Tidak ada baris"]]
    keys = list(dict.fromkeys((k for r in records for k in r)))
    return [keys] + [[r.get(k) for k in keys] for r in records]


def log_epoch(scenario, stage, epoch, epochs, row, best_epoch, wait, cfg):
    line = f"{scenario} | {stage} | epoch {epoch}/{epochs} | loss {row['train_online_MSE_normalized']:.5f} | RMSE TRAIN {row['train_online_RMSE_equivalent_raw'] / 10:.4f}"
    if "validation" in row:
        line += f" | RMSE VALIDATION {row['validation']['RMSE'] / 10:.4f} | best epoch {best_epoch} | early stopping {wait}/{cfg['patience']}"
    print(line, flush=True)


def score_metrics(y, p, cfg):
    result = metrics(y, p, cfg)
    category = ordinal_copy(p, cfg)
    result.update(n=len(y), exact_rounded=int(np.sum(np.asarray(y) == category)))
    result["exact_rounded_fraction"] = result["exact_rounded"] / len(y)
    return result


def displayed_metrics(values):
    return {
        "RMSE": values["RMSE"] / 10,
        "Pearson": values["Pearson"],
        "QWK": values["QWK"],
        "Gwet AC2": values["AC2"],
    }


def print_stage_summary(scenario, stage, values, cfg):
    print(f"\n{scenario} — {stage}")
    display(pd.DataFrame([displayed_metrics(values)]))
    print(
        f"Benar kategori: {values['exact_rounded']}/{values['n']} ({values['exact_rounded_fraction']:.1%})"
    )


def cv_metric_summary(report):
    rows = []
    for metric in ["RMSE", "Pearson", "QWK", "Gwet AC2"]:
        values = [displayed_metrics(f["metrics"])[metric] for f in report["folds"]]
        defined = [v for v in values if v is not None]
        rows.append(
            {
                "Skenario": report["cfg"]["scenario"],
                "Metrik": metric,
                "Mean": float(np.mean(defined)) if defined else None,
                "SD": float(np.std(defined, ddof=1)) if len(defined) > 1 else None,
            }
        )
    return rows


def print_cv_summary(report):
    print(report["cfg"]["scenario"], "— CV mean ± SD")
    display(pd.DataFrame(cv_metric_summary(report)))


def prediction_rows(bundle, indices, p, cfg, stage, fold=None):
    rows = []
    for index, value, category in zip(indices, p, ordinal_copy(p, cfg)):
        source = bundle.rows[index]
        teacher = float(bundle.y[index])
        rows.append(
            {
                "stage": stage,
                "fold": fold,
                "scenario": cfg["scenario"],
                "row_id": source["row_id"],
                "source_row": source["source_row"],
                "question_no": source["response_number"],
                "teacher_subtotal": teacher,
                "prediction_raw": float(value),
                "prediction_rounded": int(category),
                "teacher_normalized": teacher / 10,
                "prediction_normalized": float(value) / 10,
                "absolute_error_raw": abs(teacher - float(value)),
                "exact_rounded": bool(teacher == category),
                "question": source["question"],
                "reference": source["reference"],
                "answer": source["text"],
            }
        )
    return rows


def validate_report(report, bundle, split, cfg, root):
    if report["cfg"] != cfg or report["split_sha256"] != split["split_sha256"]:
        raise ValueError("Konfigurasi/split tidak cocok.")
    if len(report["folds"]) != cfg["folds"] or report["selection"]["test_used_for_selection"]:
        raise ValueError("Protokol training berubah.")
    for stage, indices in [
        ("oof", split["development"]),
        ("test", split["test"]),
        ("train_refit", split["development"]),
    ]:
        rows = report[stage]["predictions"]
        expected = {bundle.rows[i]["row_id"]: float(bundle.y[i]) for i in indices}
        if len(rows) != len(expected) or {r["row_id"] for r in rows} != set(expected):
            raise ValueError("Cakupan prediksi tidak cocok: " + stage)
        for row in rows:
            category = int(ordinal_copy([row["prediction_raw"]], cfg)[0])
            if (
                row["teacher_subtotal"] != expected[row["row_id"]]
                or row["prediction_rounded"] != category
                or row["exact_rounded"] != (category == row["teacher_subtotal"])
                or (row["teacher_normalized"] != row["teacher_subtotal"] / 10)
                or (row["prediction_normalized"] != row["prediction_raw"] / 10)
                or (
                    row["absolute_error_raw"]
                    != abs(row["teacher_subtotal"] - row["prediction_raw"])
                )
            ):
                raise ValueError("Label, pembulatan, atau skala laporan berubah.")
        actual = score_metrics(
            [r["teacher_subtotal"] for r in rows], [r["prediction_raw"] for r in rows], cfg
        )
        if identity(actual) != identity(report[stage]["metrics"]):
            raise ValueError("Metrik tidak cocok dengan prediksi.")
    lookup = {r["row_id"]: r for r in report["oof"]["predictions"]}
    for number, (fold, part) in enumerate(zip(report["folds"], split["folds"]), 1):
        history = fold["training"]["history"]
        if (
            fold["fold"] != number
            or fold["validation_indices"] != part["validation"]
            or fold["training"]["schedule_horizon_epochs"] != cfg["epochs"]
            or (
                fold["training"]["best_epoch"]
                != min(history, key=lambda r: r["validation"]["RMSE"])["epoch"]
            )
            or ([r["epoch"] for r in history] != list(range(1, len(history) + 1)))
        ):
            raise ValueError("Fold, history, atau checkpoint terbaik berubah.")
        rows = fold["predictions"]
        expected = {bundle.rows[i]["row_id"] for i in part["validation"]}
        if (
            len(rows) != len(expected)
            or {r["row_id"] for r in rows} != expected
            or any((r != lookup[r["row_id"]] for r in rows))
        ):
            raise ValueError("Prediksi fold tidak cocok OOF.")
        computed = score_metrics(
            [r["teacher_subtotal"] for r in rows], [r["prediction_raw"] for r in rows], cfg
        )
        if identity(computed) != identity(fold["metrics"]):
            raise ValueError("Metrik fold tidak cocok.")
    epochs = math.ceil(float(np.median([f["training"]["best_epoch"] for f in report["folds"]])))
    if (
        epochs != report["selection"]["refit_epochs"]
        or len(report["refit"]["training"]["history"]) != epochs
        or report["refit"]["training"]["schedule_horizon_epochs"] != cfg["epochs"]
        or (digest(Path(root) / "model_final_refit.pt") != report["refit"]["weights_sha256"])
    ):
        raise ValueError("Epoch, horizon refit, atau bobot tidak cocok.")
    return True


def save_rubric_vectors(cfg, root):
    payload = torch.load(Path(root) / "model_final_refit.pt", map_location="cpu", weights_only=True)
    state = payload["state_dict"]
    rubric = state["rubric_vector"]
    model = make_model(cfg, rubric).to(device_name()).eval()
    model.load_state_dict(state)
    with torch.no_grad():
        rb = model.encode_roberta_rubric() if cfg["scenario"] == "S3" else None
        vectors = {"rubric": rubric.numpy()}
        if rb is not None:
            vectors.update(
                roberta=rb.cpu().numpy(),
                concatenated=torch.cat([rubric.to(rb.device), rb], dim=1).cpu().numpy(),
            )
        np.savez_compressed(Path(root) / "rubric_final_vectors.npz", **vectors)
    del model
    release()


def export_scenario(report, bundle, split, cfg, root):
    root = Path(root)
    validate_report(report, bundle, split, cfg, root)
    summary, counts, predictions, history = ([], [], [], [])
    for stage in ["oof", "test", "train_refit"]:
        values = report[stage]["metrics"]
        summary.append({"Tahap": stage, **displayed_metrics(values)})
        counts.append(
            {
                "Tahap": stage,
                "Jumlah": values["n"],
                "Benar": values["exact_rounded"],
                "Salah": values["n"] - values["exact_rounded"],
                "Persen Benar": values["exact_rounded_fraction"],
            }
        )
        predictions.extend(report[stage]["predictions"])
    for fold in [*report["folds"], report["refit"]]:
        stage = f"CV {fold['fold']}" if "fold" in fold else "REFIT"
        for row in fold["training"]["history"]:
            history.append(
                {
                    "Tahap": stage,
                    "Epoch": row["epoch"],
                    "Loss TRAIN": row["train_online_MSE_normalized"],
                    "RMSE TRAIN online": row["train_online_RMSE_equivalent_raw"] / 10,
                    "RMSE VALIDATION": (
                        row.get("validation", {}).get("RMSE", None) / 10
                        if "validation" in row
                        else None
                    ),
                    "Best Epoch": row.get("best_epoch_so_far"),
                    "Early Stopping": row.get("epochs_without_improvement"),
                    "LR": row["lr_after_epoch"],
                    "AMP skips": row["amp_skips"],
                }
            )
    all_rows = [dict(r) for r in report["oof"]["predictions"] + report["test"]["predictions"]]
    all_rows.extend(
        ({**r, "stage": "EXCLUDED_PENDING_ZERO"} for r in bundle.summary.get("excluded", []))
    )
    tables04 = {
        "Panduan": [
            ["Keterangan"],
            ["Target: satu subtotal guru per jawaban, bukan empat trait."],
            ["RMSE dihitung dari skor dibagi 10 sesuai skala rubrik ST3 0–10."],
            ["Pearson, QWK, Gwet AC2 memakai koefisien asli; bisa negatif/undefined."],
            ["OOF dan TEST terpisah; TRAIN final adalah in-sample."],
            ["Dua label nol tetap di sumber dan dipisahkan oleh validasi label."],
        ],
        "Empat Metrik": table_rows(summary),
        "Benar Salah": table_rows(counts),
        "Prediksi Per Tahap": table_rows(predictions),
        "Semua Jawaban": table_rows(sorted(all_rows, key=lambda r: r["source_row"])),
        "Pengecualian": table_rows(bundle.summary.get("excluded", [])),
    }
    tables05 = {
        "CV Mean SD": table_rows(cv_metric_summary(report)),
        "Riwayat": table_rows(history),
        "Parameter": table_rows([{"Nama": k, "Nilai": v} for k, v in cfg.items()]),
        "Best Epoch": table_rows(
            [
                {
                    "Fold": f["fold"],
                    "Best Epoch": f["training"]["best_epoch"],
                    "Epoch Selesai": f["training"]["epochs_completed"],
                }
                for f in report["folds"]
            ]
        ),
        "Refit": table_rows([report["selection"]]),
        "Split": table_rows(
            [{"Bagian": k, "Jumlah": len(split[k])} for k in ["development", "test"]]
        ),
    }
    workbook_save(root / "04_Prediksi_dan_Evaluasi.xlsx", tables04)
    workbook_save(root / "05_Riwayat_Pelatihan.xlsx", tables05)
    save_rubric_vectors(cfg, root)
    history_chart(report, root / "Riwayat_RMSE.svg")
    dump(root / "split.json", split)
    files = [
        p
        for p in root.iterdir()
        if p.is_file()
        and p.suffix in [".xlsx", ".json", ".npz", ".svg"]
        and (p.name != "manifest.json")
    ]
    dump(
        root / "manifest.json",
        {
            "experiment": EXPERIMENT,
            "scenario": cfg["scenario"],
            "code_sha256": CODE_SHA256,
            "files": [
                {"file": p.name, "bytes": p.stat().st_size, "sha256": digest(p)} for p in files
            ],
        },
    )
    archive = root / "reports_source.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipped:
        for path in [*files, root / "manifest.json"]:
            zipped.write(path, path.name)
    return archive


def history_chart(report, path):
    stages = [(f"CV {f['fold']}", f["training"]["history"]) for f in report["folds"]]
    stages.append(("REFIT", report["refit"]["training"]["history"]))
    width, height = (960, 240 * len(stages))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f4f7f3"/>',
        "<style>text{font-family:Arial,sans-serif;fill:#29453b;font-size:13px}</style>",
    ]
    for index, (title, history) in enumerate(stages):
        top = index * 240
        values = [r["train_online_RMSE_equivalent_raw"] / 10 for r in history]
        validation = [r["validation"]["RMSE"] / 10 for r in history if "validation" in r]
        ymax = max([0.01, *values, *validation]) * 1.12
        parts.append(
            f"""<text x="55" y="{top + 24}">{report['cfg']['scenario']} — {title} | RMSE skor/10 | TRAIN online hijau, VALIDATION jingga</text>"""
        )
        parts.append(f'<path d="M55,{top + 40}V{top + 195}H920" stroke="#9fb3a7" fill="none"/>')
        for label, series, color in [
            ("TRAIN", values, "#447b67"),
            ("VALIDATION", validation, "#ba8257"),
        ]:
            if not series:
                continue
            points = " ".join(
                (
                    f"{55 + i * 865 / max(1, len(history) - 1):.2f},{top + 195 - value / ymax * 145:.2f}"
                    for i, value in enumerate(series)
                )
            )
            parts.append(
                f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>'
            )
            for i, value in enumerate(series):
                parts.append(
                    f'<circle cx="{55 + i * 865 / max(1, len(history) - 1):.2f}" cy="{top + 195 - value / ymax * 145:.2f}" r="3" fill="{color}"><title>{label} epoch{i + 1}: {value:.6f}</title></circle>'
                )
        parts.append(
            f'<text x="55" y="{top + 218}">Epoch1</text><text x="835" y="{top + 218}">Epoch{len(history)}</text>'
        )
        parts.append(
            f'<text x="8" y="{top + 55}">{ymax:.2f}</text><text x="20" y="{top + 195}">0</text>'
        )
    parts.append("</svg>")
    Path(path).write_text("".join(parts))


def workbook_save(path, sheets):
    book = Workbook()
    book.remove(book.active)
    from openpyxl.utils import get_column_letter

    for title, rows in sheets.items():
        sheet = book.create_sheet(title)
        for values in rows:
            converted = []
            for value in values:
                if isinstance(value, (dict, list, tuple)):
                    value = json.dumps(value, ensure_ascii=False, allow_nan=False)
                if isinstance(value, str):
                    value = re.sub("[\\x00-\\x08\\x0B\\x0C\\x0E-\\x1F]", "", value)
                    if len(value) > 32767:
                        raise ValueError("Teks melampaui kapasitas Excel; tidak dipotong.")
                    if value.startswith(("=", "+", "-", "@")):
                        value = "'" + value
                converted.append(value)
            sheet.append(converted)
        for cell in sheet[1]:
            cell.fill = PatternFill("solid", fgColor="32594D")
            cell.font = Font(bold=True, color="FFFFFF")
        headers = {c.value: c.column for c in sheet[1]}
        for name, col in headers.items():
            sheet.column_dimensions[get_column_letter(col)].width = (
                48 if name in ["question", "reference", "answer"] else 22
            )
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(vertical="top", wrap_text=True)
                if isinstance(cell.value, float):
                    cell.number_format = "0.0000"
            if "exact_rounded" in headers and row[headers["exact_rounded"] - 1].value is False:
                for cell in row:
                    cell.font = Font(bold=True, color="9E2923")
            if "Persen Benar" in headers:
                row[headers["Persen Benar"] - 1].number_format = "0.00%"
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
    book.save(path)


def export_comparison(reports, root):
    if set(reports) != set(SCENARIOS):
        raise ValueError("Ketiga hasil skenario harus lengkap.")
    rows, cv = ([], [])
    for scenario, report in reports.items():
        cv.extend(cv_metric_summary(report))
        for stage in ["oof", "test", "train_refit"]:
            rows.append(
                {
                    "Skenario": scenario,
                    "Tahap": stage,
                    **displayed_metrics(report[stage]["metrics"]),
                }
            )
    path = Path(root) / "Perbandingan_S1_S2_S3.xlsx"
    workbook_save(path, {"Empat Metrik": table_rows(rows), "CV Mean SD": table_rows(cv)})
    archive = path.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(path, path.name)
    display(pd.DataFrame(rows))
    return archive


def predict_new(question, reference, answer, cfg, root, tok):
    payload = torch.load(Path(root) / "model_final_refit.pt", map_location="cpu", weights_only=True)
    model = make_model(cfg, payload["state_dict"]["rubric_vector"]).to(device_name()).eval()
    model.load_state_dict(payload["state_dict"])
    row = {
        "row_id": "NEW",
        "student": "NEW",
        "school": "",
        "response_number": "1",
        "source_row": 0,
        "question": clean(question),
        "reference": clean(reference),
        "text": clean(answer),
        "raw_text": answer,
    }
    data = Bundle([row], np.zeros(1, np.float32), np.array([0]), "inference", {})
    features = None
    if cfg["scenario"] != "S1":
        bge_model = encoder(cfg, "bge").to(device_name()).eval()
        bge_tok = tokenizer(cfg, "bge")
        windows, mapping, details = pair_batch_windows(
            [answer],
            [(question, reference)],
            bge_tok,
            device_name(),
            cfg["bge_max_length"],
            cfg["bge_overlap"],
            cfg,
        )
        with torch.no_grad():
            parts = [
                bge_model(**{k: v[i : i + 1] for k, v in windows.items()}, return_dict=True)
                .last_hidden_state[:, 0]
                .float()
                for i in range(len(mapping))
            ]
            features = torch.nn.functional.normalize(
                torch.cat(parts).mean(0, keepdim=True), dim=1
            ).cpu()
        del bge_model
        release()
    value = float(Engine(model, data, features, cfg, tok).predict([0])[0])
    del model
    release()
    return {
        "Skenario": cfg["scenario"],
        "Subtotal": value,
        "Kategori": int(ordinal_copy([value], cfg)[0]),
    }


def download_final_result(paths):
    from google.colab import files

    paths = [Path(path) for path in paths]
    for path in paths:
        print(path.name, round(path.stat().st_size / 1000000, 2), "MB", str(path))
    try:
        import ipywidgets as widgets

        options = widgets.Dropdown(options=[(p.name, str(p)) for p in paths], description="File:")
        button = widgets.Button(description="Download file terpilih")
        button.on_click(lambda _: files.download(options.value))
        display(widgets.VBox([options, button]))
        print(
            "Pilih satu file, lalu klik Download. Simpan paket bobot tiap model dalam folder sendiri."
        )
    except Exception as error:
        print("Tombol widget tidak tersedia:", type(error).__name__)
        print("Unduh file lain dari panel Files Colab → folder portable_output → Download.")
    report = next((p for p in paths if "_Report_" in p.name), None)
    if report is not None:
        files.download(str(report))


def package_final_results(archive_path, file_limit=30000000, scenario="S3"):
    archive_path = Path(archive_path)
    folder = archive_path.parent / "portable_output"
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive_path) as z:
        names = [n for n in z.namelist() if not n.endswith(".pt")]
        manifest = json.loads(z.read("manifest.json"))
        manifest["files"] = [x for x in manifest["files"] if not x["file"].endswith(".pt")]
        manifest["scope"] = "reports only; trained weights stored separately"
        blobs = {n: z.read(n) for n in names if n != "manifest.json"}
    blobs["manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=2).encode()
    paths = []
    current = {}
    budget = file_limit - 100000

    def save_report(items, index):
        p = folder / f"{scenario}_Report_{index:03d}.zip"
        recs = [
            {"file": n, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
            for n, b in items.items()
        ]
        with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
            for n, b in items.items():
                z.writestr(n, b)
            z.writestr("PACKAGE_MANIFEST.json", json.dumps(recs, indent=2))
        with zipfile.ZipFile(p) as z:
            if z.testzip() is not None:
                raise ValueError("Report CRC gagal.")
            for r in recs:
                if hashlib.sha256(z.read(r["file"])).hexdigest() != r["sha256"]:
                    raise ValueError("Report SHA gagal.")
        if p.stat().st_size > file_limit:
            raise ValueError("Report melebihi batas.")
        return p

    for name, blob in blobs.items():
        if len(blob) > budget:
            raise ValueError(
                "Satu file laporan terlalu besar; pisahkan tabel/file utuh sebelum download."
            )
        if sum(map(len, current.values())) + len(blob) > budget:
            paths.append(save_report(current, len(paths) + 1))
            current = {}
        current[name] = blob
    if current:
        paths.append(save_report(current, len(paths) + 1))
    payload = torch.load(
        archive_path.parent / "model_final_refit.pt", map_location="cpu", weights_only=True
    )
    state = payload["state_dict"]
    metadata = {k: v for k, v in payload.items() if k != "state_dict"}
    cap = min(24000000, file_limit - 200000)
    records = []
    chunks = {}
    size = 0

    def flush():
        nonlocal chunks, size
        if not chunks:
            return
        number = len(records) + 1
        p = folder / f"{scenario}_Weights_{number:03d}.zip"
        pt = folder / "tensor_chunks.pt"
        torch.save(chunks, pt)
        rec = {"file": p.name, "payload_sha256": digest(pt), "chunks": []}
        for key, value in chunks.items():
            name, offset = key.rsplit("::", 1)
            rec["chunks"].append(
                {
                    "key": key,
                    "tensor": name,
                    "offset": int(offset),
                    "numel": value.numel(),
                    "sha256": hashlib.sha256(
                        value.contiguous().view(torch.uint8).numpy().tobytes()
                    ).hexdigest(),
                }
            )
        with zipfile.ZipFile(p, "w", zipfile.ZIP_STORED) as z:
            z.write(pt, "tensor_chunks.pt")
            z.writestr("PACKAGE_MANIFEST.json", json.dumps(rec, indent=2))
        pt.unlink()
        if p.stat().st_size > file_limit:
            raise ValueError("Weight package exceeds cap.")
        with zipfile.ZipFile(p) as z:
            if z.testzip() is not None:
                raise ValueError("Weights CRC gagal.")
        records.append(rec)
        paths.append(p)
        chunks = {}
        size = 0

    tensors = []
    for name, t in state.items():
        flat = t.detach().cpu().contiguous().reshape(-1)
        stride = max(1, cap // max(1, t.element_size()))
        tensors.append(
            {
                "name": name,
                "shape": list(t.shape),
                "dtype": str(t.dtype),
                "numel": t.numel(),
                "sha256": hashlib.sha256(flat.view(torch.uint8).numpy().tobytes()).hexdigest(),
            }
        )
        for start in range(0, max(1, flat.numel()), stride):
            value = flat[start : start + stride].clone()
            nb = value.numel() * value.element_size()
            if chunks and size + nb > cap:
                flush()
            chunks[f"{name}::{start}"] = value
            size += nb
    flush()
    index = {
        "tensors": tensors,
        "packages": records,
        "metadata": metadata,
        "original_file_sha256": digest(archive_path.parent / "model_final_refit.pt"),
    }
    p = folder / f"{scenario}_Weights_Index.zip"
    helper = RECONSTRUCT_AES_Dual_Rubrik
    with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("WEIGHTS_INDEX.json", json.dumps(index, indent=2))
        z.writestr("reconstruct_final.py", helper)
    paths.append(p)
    print("Laporan/bobot:", folder)
    return paths


RECONSTRUCT_AES_Dual_Rubrik = "import io,json,hashlib,zipfile\nfrom pathlib import Path\nimport torch\nroot=Path(__file__).resolve().parent\nindex=json.loads((root/'WEIGHTS_INDEX.json').read_text());pieces={}\nfor rec in index['packages']:\n    with zipfile.ZipFile(root/rec['file']) as z:\n        assert z.testzip() is None\n        b=z.read('tensor_chunks.pt');assert hashlib.sha256(b).hexdigest()==rec['payload_sha256']\n        part=torch.load(io.BytesIO(b),map_location='cpu',weights_only=True)\n    assert set(part)=={x['key'] for x in rec['chunks']}\n    for c in rec['chunks']:\n        t=part[c['key']];assert t.numel()==c['numel']\n        assert hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()==c['sha256']\n        pieces.setdefault(c['tensor'],[]).append((c['offset'],t))\nstate={}\nfor rec in index['tensors']:\n    parts=sorted(pieces.pop(rec['name']));position=0\n    for start,t in parts:assert start==position;position+=t.numel()\n    assert position==rec['numel']\n    t=torch.cat([v for _,v in parts]).reshape(rec['shape']);assert str(t.dtype)==rec['dtype']\n    assert hashlib.sha256(t.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()==rec['sha256']\n    state[rec['name']]=t\nassert not pieces\ntorch.save({**index['metadata'],'state_dict':state},root/'model_final_refit.pt')\n(root/'RECONSTRUCTION_PROOF.json').write_text(json.dumps({'tensor_hashes_verified':True,'note':'torch.save file bytes may differ; tensor values verified'},indent=2))\nprint('Verified all tensors; reconstructed model_final_refit.pt')\n"
