import os, sys, subprocess
from importlib import metadata
from packaging.requirements import Requirement

os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["USE_TORCH"] = "1"
core = {
    "torch": "torch>=2.6",
    "numpy": "numpy>=1.26,<3",
    "pandas": "pandas>=2,<3",
    "scipy": "scipy>=1.10,<2",
    "scikit-learn": "scikit-learn>=1.2,<2",
}
requirements = ["transformers==4.48.3", "openpyxl>=3.1,<4"]
needed = []
import importlib.util
import os, sys, json, math, hashlib, random, warnings, re, itertools, unicodedata, zipfile, subprocess, gc, logging, html
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.functional import normalize
from torch.utils.data import DataLoader


def configure_text_only_transformers():
    """Hindari import vision ops yang tidak diperlukan oleh RoBERTa/BGE."""
    import os

    os.environ["USE_TORCH"] = "1"
    os.environ["USE_TF"] = "0"
    os.environ["USE_FLAX"] = "0"
    from transformers.utils import import_utils

    if not hasattr(import_utils, "_torchvision_available"):
        raise RuntimeError("Versi Transformers berbeda dari versi notebook yang didukung.")
    import_utils._torchvision_available = False
    return {"transformers_backend": "pytorch_text_only", "torchvision_enabled": False}


configure_text_only_transformers()
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from scipy.stats import pearsonr
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from openpyxl import Workbook, load_workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

SCENARIOS = ("S1", "S2", "S3")
from IPython.display import display, HTML
from copy import deepcopy
import io, time, platform, urllib.request
from collections import defaultdict
import shutil
from huggingface_hub import hf_hub_download

CODE_SHA256 = "f55d5be76e7de5cae9cdac292c9d1f47e84182a20776534db872978f0c424899"
TRAITS = (("isi", "Skor_Isi", 0, 4), ("organisasi", "Skor_Organisasi", 0, 2), ("kebahasaan", "Skor_Tata_Bahasa", 0, 2), ("mekanik", "Skor_Mekanik", 0, 2))
OUTPUT_NAMES = ["isi", "organisasi", "kebahasaan", "mekanik", "subtotal"]
JOINT_MIN = np.zeros(5, dtype=np.float32)
JOINT_SPAN = np.array([4, 2, 2, 2, 10], dtype=np.float32)
SCORE_MIN = JOINT_MIN[:4]
SCORE_SPAN = JOINT_SPAN[:4]
SCORE_MIN = JOINT_MIN[:4]
SCORE_SPAN = JOINT_SPAN[:4]
RUBRIC = {
    "traits": [
        {"name": name, "min": lo, "max": hi, "categories": list(range(lo, hi + 1))}
        for name, _, lo, hi in TRAITS
    ]
}
METRICS = ["RMSE", "Pearson", "QWK", "Gwet AC2"]
INPUT_COMMIT = "c52626e674486bf8503bd6486774cd79a6dffd5c"
INPUT_FILES = {
    "dataset": {
        "file": "Dataset_AES.xlsx",
        "sha256": "9889f3e4046a87af89a2477648016fbf1ccb41051054cde45e55b152d4b341ad",
    },
    "rubric": {
        "file": "Rubrik_AES.xlsx",
        "sha256": "5e36066dfa31d8b158bd54a14211046099ea752ef6f1156866f4c6a34ecf87e3",
    },
}
BASE_CONFIG = {
    "scenario": "S3",
    "candidate": "E48_00_control",
    "seed": 42,
    "epochs": 25,
    "early_stopping_patience": 5,
    "effective_batch": 8,
    "micro_batch": 1,
    "s3_encoder_lr": 5e-06,
    "encoder_lr": 5e-06,
    "projection_lr": 0.0001,
    "head_lr": 0.0001,
    "s3_mlp_lr": 0.0001,
    "s3_layers_lr": 0.0001,
    "total_head_lr": 0.0001,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "gradient_clip": 1.0,
    "dropout": 0.1,
    "s3_mlp_dropout": 0.2,
    "organization_loss_ratio": 1.2,
    "total_loss_weight": 0.5,
    "ema_maximum_decay": 0.99,
    "ema_offset": 10,
    "inference_weights": "ema",
    "roberta": {
        "checkpoint": "flax-community/indonesian-roberta-base",
        "revision": "cc5ecee7de8532880ad08d802292a6f42865bc83",
    },
    "bge": {"checkpoint": "BAAI/bge-m3", "revision": "5617a9f61b028005a4858fdac845db406aefb181"},
    "roberta_max_length": 512,
    "roberta_overlap": 128,
    "bge_max_length": 1024,
    "bge_overlap": 128,
    "bge_batch": 4,
    "input_format": "single_sequence",
    "input_policy": "three_texts_all_scenarios_v1",
    "device": "auto",
    "scalar_mix_layers": 4,
    "scalar_mix_gamma_initial": 1.0,
    "fusion_layer_norm": True,
    "s3_fusion": "concat",
    "trait_hidden": 64,
    "output_parameterization": "categorical_expected_score",
}
BASELINE_HISTORY = [
    {
        "Skenario": "S1",
        "Dimensi": "Isi",
        "RMSE": 0.1762522260348002,
        "Pearson": 0.5683842039145156,
        "QWK": 0.5049531387679902,
        "Gwet AC2": 0.9141175183843634,
        "Tahap": "TEST historis E47",
    },
    {
        "Skenario": "S1",
        "Dimensi": "Organisasi",
        "RMSE": 0.2397660464048386,
        "Pearson": 0.3060990587778565,
        "QWK": 0.2152275627392599,
        "Gwet AC2": 0.9159493190338347,
        "Tahap": "TEST historis E47",
    },
    {
        "Skenario": "S1",
        "Dimensi": "Kebahasaan",
        "RMSE": 0.2803245782852173,
        "Pearson": 0.406795453097454,
        "QWK": 0.3540669856459331,
        "Gwet AC2": 0.879123092983645,
        "Tahap": "TEST historis E47",
    },
    {
        "Skenario": "S1",
        "Dimensi": "Mekanik",
        "RMSE": 0.3160910308361053,
        "Pearson": 0.3979577257937217,
        "QWK": 0.2905507832238504,
        "Gwet AC2": 0.8187045900623257,
        "Tahap": "TEST historis E47",
    },
    {
        "Skenario": "S2",
        "Dimensi": "Isi",
        "RMSE": 0.19714581966400146,
        "Pearson": 0.3942136142757831,
        "QWK": 0.2931260176878132,
        "Gwet AC2": 0.8960696207318316,
        "Tahap": "TEST historis E47",
    },
    {
        "Skenario": "S2",
        "Dimensi": "Organisasi",
        "RMSE": 0.232672318816185,
        "Pearson": 0.1892715107714721,
        "QWK": 0.0,
        "Gwet AC2": 0.9392025510231876,
        "Tahap": "TEST historis E47",
    },
    {
        "Skenario": "S2",
        "Dimensi": "Kebahasaan",
        "RMSE": 0.2871190309524536,
        "Pearson": 0.308839042282213,
        "QWK": 0.0,
        "Gwet AC2": 0.8917485707369381,
        "Tahap": "TEST historis E47",
    },
    {
        "Skenario": "S2",
        "Dimensi": "Mekanik",
        "RMSE": 0.3238116502761841,
        "Pearson": 0.3096574285914065,
        "QWK": 0.0,
        "Gwet AC2": 0.8548616101947448,
        "Tahap": "TEST historis E47",
    },
]
BASE_CONFIG.update(input_policy="joint_four_fields_sliding_v1", input_format="single_sequence")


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


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".pending")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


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
        "input_order": "Soal + Kunci jawaban + Empat rubrik + Jawaban siswa",
        "teacher_scores_are_targets_not_features": True,
    }
    if (len(records), len(rows), len(students), len(excluded)) != (2690, 2690, 269, 0):
        raise ValueError("Jumlah sumber/acuan berubah; audit sebelum melanjutkan training.")
    return Bundle(rows, np.asarray(labels, dtype=np.float32), groups, digest(path), summary)


def download_inputs(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, record in INPUT_FILES.items():
        path = folder / record["file"]
        if not path.exists():
            url = f"https://raw.githubusercontent.com/MalikHariyanto/Automated_Essay_Scoring/{INPUT_COMMIT}/skripsi_final/input/{record['file']}"
            with urllib.request.urlopen(url, timeout=90) as response:
                content = response.read()
            pending = path.with_suffix(".pending")
            pending.write_bytes(content)
            if digest(pending) != record["sha256"]:
                raise ValueError("Versi input tidak cocok: " + name)
            pending.replace(path)
        if digest(path) != record["sha256"]:
            raise ValueError("Input berubah: " + name)
        paths[name] = path
    return paths


def validate_dataset(path):
    bundle = read_joint_data(path, INPUT_FILES["dataset"]["sha256"])
    counts = Counter(row["student"] for row in bundle.rows)
    bundle.summary.update(
        excluded_records=[],
        source_answers_per_student=dict(Counter(counts.values())),
        analyzed_answers_per_student=dict(Counter(counts.values())),
        exclusion_policy="Semua 2690 jawaban digunakan; skor 0 adalah kategori rubrik yang sah.",
        label_validation="Skor harus integer, sesuai kategori rubrik, dan subtotal cocok dengan jumlah empat trait.",
    )
    return bundle


def make_joint_split(bundle, seed=42, folds=5):
    indices = np.arange(len(bundle.rows))
    dev, test = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(
            indices, groups=bundle.groups
        )
    )
    rng = np.random.default_rng(seed)
    groups = np.unique(bundle.groups[dev])
    rng.shuffle(groups)
    groups = sorted(groups, key=lambda g: -int(np.sum(bundle.groups[dev] == g)))
    if len(groups) < folds:
        raise ValueError("Kelompok development tidak cukup untuk lima fold.")
    buckets, sizes = ([[] for _ in range(folds)], [0] * folds)
    for group in groups:
        f = int(np.argmin(sizes))
        buckets[f].append(int(group))
        sizes[f] += int(np.sum(bundle.groups[dev] == group))
    partitions = []
    for bucket in buckets:
        val = dev[np.isin(bundle.groups[dev], bucket)]
        train = dev[~np.isin(bundle.groups[dev], bucket)]
        assert not set(bundle.groups[train]) & set(bundle.groups[val])
        partitions.append({"train": train.tolist(), "validation": val.tolist()})
    assert not set(bundle.groups[dev]) & set(bundle.groups[test])
    assert sorted((i for f in partitions for i in f["validation"])) == sorted(dev.tolist())
    result = {
        "seed": seed,
        "development": dev.tolist(),
        "test": test.tolist(),
        "folds": partitions,
        "row_ids": [r["row_id"] for r in bundle.rows],
        "groups": bundle.groups.tolist(),
    }
    result["split_sha256"] = identity(result)
    return result


def contexts_from_bundle(bundle):
    contexts = []
    for row in bundle.rows:
        question, reference = (row.get("question"), row.get("reference"))
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Context pair memerlukan soal yang tidak kosong.")
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError("Context pair memerlukan jawaban referensi yang tidak kosong.")
        contexts.append((clean(question), clean(reference)))
    return contexts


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
    rubric = cfg.get("rubric_texts", {})
    if set(rubric) != {name for name, *_ in TRAITS}:
        raise ValueError("Empat teks rubrik harus tersedia sebelum tokenisasi.")
    sections = [
        ("question", "Soal:\n", context[0]),
        ("reference", "\nKunci jawaban:\n", context[1]),
        ("rubric", "\nRubrik penilaian:\n", "\n\n".join(rubric[name] for name, *_ in TRAITS)),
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
        "input_policy": "joint_four_fields_sliding_v1",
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


def prompt_answer_masks(details, width, padding_side, device):
    questions, contents = [], []
    for detail in details:
        for segment, content, question in zip(
            detail["segments"], detail["all_content_positions"], detail["question_positions"]
        ):
            offset = width - len(segment) if padding_side == "left" else 0
            # Window tanpa soal memakai CLS sebagai representasi konteks.
            question = question or [0]
            questions.append([i - offset in question for i in range(width)])
            contents.append([i - offset in content for i in range(width)])
    return (
        torch.tensor(questions, dtype=torch.bool, device=device),
        torch.tensor(contents, dtype=torch.bool, device=device),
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


def show_input_example(bundle, cfg, tok):
    row = bundle.rows[0]
    windows, mapping, details = pair_batch_windows(
        [row["text"]],
        [(row["question"], row["reference"])],
        tok,
        "cpu",
        cfg["roberta_max_length"],
        cfg["roberta_overlap"],
        cfg,
    )
    print("Urutan input: soal → kunci → empat rubrik → jawaban siswa.")
    print("RoBERTa memakai tokenizer sendiri; BGE memakai tokenizer BGE.")
    print("Contoh:", len(mapping), "window; token:", tuple(windows["input_ids"].shape))
    print("Token tidak tercakup:", details[0]["all_tokens_uncovered"])


def paired_pretrained_values(bundle, cfg, role):
    device = device_name(cfg)
    model, tok = (encoder(cfg, role).to(device), tokenizer(cfg, role))
    model.eval()
    vectors, window_vectors, ids, coverage = ([], [], [], [])
    with torch.no_grad():
        for index, (text, context) in enumerate(zip(bundle.texts, contexts_from_bundle(bundle))):
            windows, mapping, details = pair_batch_windows(
                [text],
                [context],
                tok,
                device,
                cfg[role + "_max_length"],
                cfg[role + "_overlap"],
                cfg,
            )
            cls_parts = []
            for start in range(0, len(mapping), cfg["bge_batch"]):
                part = {k: v[start : start + cfg["bge_batch"]] for k, v in windows.items()}
                cls_parts.append(model(**part).last_hidden_state[:, 0, :].float())
            cls = torch.cat(cls_parts, dim=0)
            value = mean_by_essay(cls, mapping, 1)
            if role == "bge":
                value = torch.nn.functional.normalize(value, dim=1)
            vectors.append(value.cpu().numpy())
            window_vectors.append(cls.cpu().numpy())
            row_id = bundle.rows[index].get("row_id", f"inference_{index}")
            ids.extend((f"{row_id}_window_{j}" for j in range(len(cls))))
            coverage.append(
                {
                    k: v
                    for k, v in details[0].items()
                    if k not in ("answer_positions", "reference_positions", "segments", "all_content_positions", "question_positions")
                }
            )
            if (index + 1) % 25 == 0 or index + 1 == len(bundle.rows):
                print(
                    f"{role}: input soal/kunci/rubrik/jawaban {index + 1}/{len(bundle.rows)} jawaban selesai.",
                    flush=True,
                )
    values = np.concatenate(vectors).astype(np.float32)
    if role == "bge" and any((p.requires_grad for p in model.parameters())):
        raise ValueError("Encoder BGE harus frozen.")
    del model, tok
    release()
    return (values, np.concatenate(window_vectors), ids, coverage)


def bge_features(bundle, cfg, output):
    contexts = contexts_from_bundle(bundle)
    contract = {
        "model": cfg["bge"],
        "texts": bundle.texts,
        "contexts": contexts,
        "maximum": cfg["bge_max_length"],
        "overlap": cfg["bge_overlap"],
        "policy": "joint_four_fields_sliding_v1",
        "rubric_texts": cfg["rubric_texts"],
        "rubric_sha256": cfg["rubric_descriptors_sha256"],
        "input_format": cfg["input_format"],
    }
    key = hashlib.sha256(
        json.dumps(contract, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()[:20]
    cache = Path(cfg["output"]) / "cache" / f"bge_three_inputs_{key}.npz"
    metadata = cache.with_suffix(".json")
    if cache.exists() and metadata.exists():
        proof = json.loads(metadata.read_text())
        if proof["file_sha256"] != hashlib.sha256(cache.read_bytes()).hexdigest():
            raise ValueError("Cache BGE berubah; tidak dipakai.")
        with np.load(cache, allow_pickle=False) as data:
            values = data["features"]
        reused = True
    else:
        values, _, _, coverage = paired_pretrained_values(bundle, cfg, "bge")
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, features=values)
        proof = {
            "model": cfg["bge"],
            "shape": list(values.shape),
            "frozen": True,
            "pooling": "mean joint-input window CLS then L2",
            "max_length": cfg["bge_max_length"],
            "feature_source": "Pertanyaan + Kunci_Jawaban + Rubrik + Jawaban",
            "input_format": cfg["input_format"],
            "answer_tokens_uncovered": sum((s["answer_tokens_uncovered"] for s in coverage)),
            "rubric_tokens_uncovered": sum((s["rubric_tokens_uncovered"] for s in coverage)),
            "all_tokens_uncovered": sum((s["all_tokens_uncovered"] for s in coverage)),
            "context_truncated_rows": sum(
                (s["question_truncated"] or s["reference_truncated"] for s in coverage)
            ),
            "file_sha256": hashlib.sha256(cache.read_bytes()).hexdigest(),
        }
        dump(metadata, proof)
        reused = False
    if (
        values.shape != (len(bundle.rows), 1024)
        or not np.isfinite(values).all()
        or (not np.allclose(np.linalg.norm(values, axis=1), 1, atol=0.0001))
    ):
        raise ValueError("Fitur BGE shape/normalisasi tidak sah.")
    dump(Path(output) / "bge_encoding.json", {**proof, "reused": reused})
    return torch.from_numpy(values)


def split_rubric_sections(text):
    names = [name for name, *_ in TRAITS]
    sections = {name: [] for name in names}
    aliases = {
        "isi": "isi",
        "organisasi": "organisasi",
        "kebahasaan": "kebahasaan",
        "tata bahasa": "kebahasaan",
        "tata_bahasa": "kebahasaan",
        "mekanik": "mekanik",
    }
    heading = re.compile(
        "^\\s*(?:\\d+[.)]?\\s*)?(?:(?:aspek|dimensi)\\s+)?(tata bahasa|tata_bahasa|kebahasaan|organisasi|mekanik|isi)\\b",
        re.I,
    )
    current = None
    for line in text.splitlines():
        if re.match("^\\s*TOTAL\\b", line, re.I):
            current = None
            continue
        match = heading.match(line)
        if match:
            current = aliases[match.group(1).lower()]
        if current is not None and line.strip():
            sections[current].append(line)
    return {name: "\n".join(lines) for name, lines in sections.items()}


def read_rubric_descriptors(path, source, texts):
    if path:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            raise ValueError("JSON rubrik harus berupa objek dengan source dan traits.")
        source, texts = (record.get("source"), record.get("traits"))
    names = [name for name, *_ in TRAITS]
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Isi RUBRIC_SOURCE dengan asal pedoman penilaian guru asli.")
    if not isinstance(texts, dict) or set(texts) != set(names):
        raise ValueError("Rubrik harus memuat tepat isi, organisasi, kebahasaan, mekanik.")
    if any((not isinstance(texts[name], str) or not texts[name].strip() for name in names)):
        raise ValueError(
            "Deskriptor rubrik masih kosong. Isi teks guru asli pada cell Rubrik sebelum training."
        )
    texts = {name: clean(texts[name]).strip() for name in names}
    if any((not value for value in texts.values())):
        raise ValueError("Deskriptor kosong setelah pembersihan karakter kontrol.")
    contract = {"source": source.strip(), "traits": texts}
    identity = hashlib.sha256(
        json.dumps(contract, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    return (texts, identity)


def rubric_excel_descriptors(content):
    import io

    book = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    names = [name for name, *_ in TRAITS]
    records = {name: [] for name in names}
    current, columns = (None, None)
    try:
        sheets = [s for s in book if s.title.strip().casefold() == "rubrik"]
        if len(sheets) != 1:
            raise ValueError(
                "Gunakan Excel dengan satu sheet bernama Rubrik; jawaban dan nilai tidak dibaca."
            )
        for row in sheets[0].values:
            headers = {
                str(value).strip().casefold(): i for i, value in enumerate(row) if value is not None
            }
            if all((name in headers for name in ("aspek", "skor", "deskriptor"))):
                columns = {key: headers[key] for key in ("aspek", "skor", "deskriptor")}
                continue
            if columns is None:
                continue

            def cell(name):
                i = columns[name]
                return row[i] if i < len(row) else None

            aspect = str(cell("aspek") or "").strip()
            if aspect.upper().startswith("TOTAL"):
                break
            if aspect:
                probe = split_rubric_sections(aspect)
                found = [name for name, value in probe.items() if value]
                if len(found) != 1:
                    raise ValueError("Nama aspek pada sheet Rubrik belum dikenali: " + aspect)
                current = found[0]
            score, descriptor = (cell("skor"), cell("deskriptor"))
            if descriptor is None or not str(descriptor).strip():
                continue
            if current is None:
                raise ValueError("Deskriptor pada Rubrik tidak mempunyai aspek.")
            try:
                numeric = float(score)
            except (TypeError, ValueError) as error:
                raise ValueError("Skor kategori pada sheet Rubrik harus numerik.") from error
            if not math.isfinite(numeric):
                raise ValueError("Skor rubrik harus berhingga.")
            records[current].append((numeric, str(descriptor).strip()))
    finally:
        book.close()
    if any((not records[name] for name in names)):
        raise ValueError("Sheet Rubrik harus memiliki deskriptor untuk empat aspek.")
    print("Rubrik dibaca dari sheet Rubrik saja:", {name: len(records[name]) for name in names})
    return {
        name: name + "\n" + "\n".join((f"Skor {score:g}: {text}" for score, text in records[name]))
        for name in names
    }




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


class IndependentTraitHeads(nn.Module):

    def __init__(self, dropout):
        super().__init__()
        self.heads = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(1024, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1)
                )
                for name, *_ in TRAITS
            }
        )

    def forward(self, fusion):
        return torch.cat([self.heads[name](fusion) for name, *_ in TRAITS], dim=1)


class PromptAwareHeads(IndependentTraitHeads):
    def __init__(self, dropout):
        super().__init__(dropout)
        self.question_query = nn.Linear(768, 4 * 64, bias=False)
        self.answer_key = nn.Linear(768, 64, bias=False)
        self.prompt_residual = nn.Linear(768, 64, bias=False)
        self.trait_residual = nn.Linear(64, 64, bias=False)
        nn.init.zeros_(self.prompt_residual.weight)
        nn.init.zeros_(self.trait_residual.weight)

    def trait_state(self, fusion, tokens, question_mask, answer_mask, mapping, index):
        name = TRAITS[index][0]
        linear, activation, dropout, _ = self.heads[name]
        state = linear(fusion)
        if name != "organisasi":
            prompt = (tokens * question_mask.unsqueeze(-1)).sum(1) / question_mask.sum(
                1, keepdim=True
            )
            query = self.question_query(prompt).reshape(len(tokens), 4, 64)[:, index : index + 1]
            keys = self.answer_key(tokens)
            logits = query.float() @ keys.float().transpose(1, 2) / 8
            weights = logits.masked_fill(~answer_mask[:, None, :], float("-inf")).softmax(-1)
            pooled = (weights.to(tokens.dtype) @ tokens).squeeze(1)
            context = mean_by_essay(pooled, mapping, len(fusion))
            state = state + self.prompt_residual(context)
        return dropout(activation(state))

    def finish(self, states, return_distribution=False):
        hidden = torch.stack(states, dim=1)
        logits = hidden.float() @ hidden.float().transpose(1, 2) / 8
        diagonal = torch.eye(4, dtype=torch.bool, device=hidden.device)
        weights = logits.masked_fill(diagonal, float("-inf")).softmax(-1)
        updated = hidden + self.trait_residual(weights.to(hidden.dtype) @ hidden)
        category_logits = tuple(
            self.heads[name][3](updated[:, i]).float() for i, (name, *_) in enumerate(TRAITS)
        )
        scores = []
        for values in category_logits:
            positions = torch.linspace(0, 1, values.shape[1], device=values.device)
            scores.append((values.softmax(-1) * positions).sum(-1))
        prediction = torch.stack(scores, dim=1)
        return (prediction, category_logits) if return_distribution else prediction


class MultiTraitModel(nn.Module):
    def __init__(
        self, scenario, roberta, s3_mlp_dropout=0.2, scalar_mix_layers=4, gamma_initial=1.0
    ):
        super().__init__()
        self.scenario, self.roberta = scenario, roberta
        self.roberta.requires_grad_(True)
        self.roberta_norm = nn.LayerNorm(768)
        self.projection = nn.Sequential(nn.Linear(1024, 256), nn.LayerNorm(256))
        self.head = nn.Sequential(
            nn.Linear(1024, 256), nn.GELU(), nn.Dropout(s3_mlp_dropout), nn.Linear(256, 4)
        )
        with torch.random.fork_rng(devices=[]):
            self.head = PromptAwareHeads(s3_mlp_dropout)
        self.scalar_mix = nn.ModuleDict(
            {name: ScalarMix(scalar_mix_layers, gamma_initial) for name, *_ in TRAITS}
        )
        with torch.random.fork_rng(devices=[]):
            for name, _, low, high in TRAITS:
                layer = nn.Linear(64, int(high - low + 1))
                nn.init.normal_(layer.weight, mean=0.0, std=0.02)
                nn.init.zeros_(layer.bias)
                self.head.heads[name][3] = layer

    def forward(
        self,
        windows,
        mapping,
        n_essays,
        bge,
        question_mask,
        answer_mask,
        return_features=False,
        return_distribution=False,
    ):
        encoded = self.roberta(**windows, output_hidden_states=True, return_dict=True)
        projected = self.projection(bge)
        states, features = [], {}
        for index, (name, *_) in enumerate(TRAITS):
            hidden = self.scalar_mix[name](encoded.hidden_states, windows["attention_mask"])
            cls = mean_by_essay(hidden[:, 0, :], mapping, n_essays)
            fusion = torch.cat([self.roberta_norm(cls), projected], dim=1)
            states.append(
                self.head.trait_state(fusion, hidden, question_mask, answer_mask, mapping, index)
            )
            if return_features:
                features[f"roberta_{name}"] = cls
                features[f"concat_{name}"] = fusion
        prediction = self.head.finish(states, return_distribution=return_distribution)
        if return_features and return_distribution:
            raise ValueError("Pilih satu jenis keluaran inspeksi.")
        if return_features:
            features.update(bge=bge, projection=projected)
            return prediction, features
        return prediction


class FusionJoint(MultiTraitModel):
    def __init__(self, roberta, cfg):
        super().__init__(
            "S3",
            roberta,
            cfg["s3_mlp_dropout"],
            cfg["scalar_mix_layers"],
            cfg["scalar_mix_gamma_initial"],
        )
        self.total_head = nn.Sequential(
            nn.Linear(1024, 64),
            nn.GELU(),
            nn.Dropout(cfg["s3_mlp_dropout"]),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, windows, mapping, n_essays, bge, question_mask, answer_mask, **unused):
        traits, features = super().forward(
            windows, mapping, n_essays, bge, question_mask, answer_mask, return_features=True
        )
        fusion = torch.stack([features["concat_" + name] for name, *_ in TRAITS]).mean(0)
        return torch.cat([traits, self.total_head(fusion)], dim=1)


class JointEngine:

    def __init__(self, model, bundle, bge, cfg, tok=None):
        self.model, self.bundle, self.bge, self.cfg = (model, bundle, bge, cfg)
        self.device = next(model.parameters()).device
        self.tok = tok or (tokenizer(cfg, "roberta") if cfg["scenario"] != "S2" else None)

    def forward(self, indices):
        ids = list(map(int, indices))
        kwargs = {"n_essays": len(ids)}
        if self.cfg["scenario"] != "S1":
            kwargs["bge"] = self.bge[ids].to(self.device)
        if self.cfg["scenario"] != "S2":
            rows = [self.bundle.rows[i] for i in ids]
            windows, mapping, detail = pair_batch_windows(
                [r["text"] for r in rows],
                [(r["question"], r["reference"]) for r in rows],
                self.tok,
                str(self.device),
                self.cfg["roberta_max_length"],
                self.cfg["roberta_overlap"],
                self.cfg,
            )
            qm, am = prompt_answer_masks(
                detail, windows["input_ids"].shape[1], self.tok.padding_side, str(self.device)
            )
            kwargs.update(windows=windows, mapping=mapping, question_mask=qm, answer_mask=am)
        return self.model(**kwargs)

    def predict(self, indices):
        self.model.eval()
        with torch.no_grad():
            values = [
                self.forward(indices[i : i + self.cfg["micro_batch"]]).float().cpu().numpy()
                for i in range(0, len(indices), self.cfg["micro_batch"])
            ]
        if not values:
            raise ValueError("Tidak ada jawaban untuk diprediksi.")
        scaled = np.concatenate(values)
        if scaled.shape != (len(indices), 5) or not np.isfinite(scaled).all():
            raise ValueError("Prediksi harus finite dan berbentuk [jumlah jawaban,5].")
        return scaled * JOINT_SPAN + JOINT_MIN


class SingleEncoderJoint(nn.Module):
    def __init__(self, scenario, roberta, cfg):
        super().__init__()
        self.scenario, self.roberta = scenario, roberta
        width = 768 if scenario == "S1" else 1024
        self.norm = nn.LayerNorm(width)
        self.trait_heads = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(width, cfg["simple_hidden"]),
                    nn.GELU(),
                    nn.Dropout(cfg["simple_dropout"]),
                    nn.Linear(cfg["simple_hidden"], 1),
                )
                for name, *_ in TRAITS
            }
        )
        # Subtotal tetap tugas tambahan, terpisah dari empat MLP trait.
        self.total_head = nn.Sequential(
            nn.Linear(width, cfg["simple_hidden"]),
            nn.GELU(),
            nn.Dropout(cfg["simple_dropout"]),
            nn.Linear(cfg["simple_hidden"], 1),
        )

    def forward(self, windows=None, mapping=None, n_essays=None, bge=None, **unused):
        if self.scenario == "S1":
            hidden = self.roberta(**windows, return_dict=True).last_hidden_state
            features = mean_by_essay(hidden[:, 0], mapping, n_essays)
        else:
            features = bge
        features = self.norm(features)
        traits = torch.cat([self.trait_heads[name](features) for name, *_ in TRAITS], dim=1)
        return torch.cat([traits, self.total_head(features)], dim=1).sigmoid()




def make_joint_model(cfg, rubric_vectors):
    # Rubrik sudah berada dalam teks input; argumen dipertahankan untuk API training.
    if cfg["scenario"] == "S3":
        return FusionJoint(encoder(cfg, "roberta"), cfg)
    if cfg["scenario"] == "S1":
        return SingleEncoderJoint("S1", encoder(cfg, "roberta"), cfg)
    return SingleEncoderJoint("S2", None, cfg)


class WeightEMA:

    def __init__(self, model, maximum_decay, offset):
        self.model = deepcopy(model).eval().requires_grad_(False)
        self.maximum_decay, self.offset = (maximum_decay, offset)
        self.updates, self.decay = (0, 0.0)

    @torch.no_grad()
    def update(self, online):
        self.updates += 1
        self.decay = (
            0.0
            if self.updates == 1
            else min(self.maximum_decay, (1.0 + self.updates) / (self.offset + self.updates))
        )
        for target, source in zip(self.model.parameters(), online.parameters()):
            if self.updates == 1:
                target.copy_(source)
            else:
                target.lerp_(source.detach(), 1.0 - self.decay)
        for target, source in zip(self.model.buffers(), online.buffers()):
            target.copy_(source)


def optimizer_groups(model, cfg):
    buckets = {"roberta": [], "projection": [], "head": [], "pooling_norm": []}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("roberta."):
            group = "roberta"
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
    }
    result = [
        {"name": name, "params": params, "lr": rates[name]}
        for name, params in buckets.items()
        if params
    ]
    ids = [id(p) for group in result for p in group["params"]]
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if len(ids) != len(set(ids)) or set(ids) != expected:
        raise ValueError("Cakupan optimizer tidak lengkap atau duplikat.")
    return result


def organization_loss_weights(labels, ratio):
    scores = np.asarray(labels)
    if scores.ndim != 1 or not len(scores) or not np.isin(scores, (0, 1, 2)).all():
        raise ValueError("Skor Organisasi harus 0, 1 atau 2 sesuai rubrik.")
    if ratio != 1:
        raise ValueError("Versi ini memakai bobot kategori seragam, rasio harus 1.")
    return [
        {"skor": value, "n_training": int((scores == value).sum()), "bobot_loss": 1.0}
        for value in (0, 1, 2)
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


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def joint_loss(prediction, targets, raw, cfg, org_weights):
    if prediction.shape != targets.shape or prediction.shape[1] != 5:
        raise ValueError("Prediksi dan target harus [batch,5].")
    squared = (prediction.float() - targets).square()
    trait_loss = squared[:, :4].mean()
    total_loss = squared[:, 4].mean()
    weight = cfg["total_loss_weight"]
    return (trait_loss + weight * total_loss) / (1 + weight), trait_loss, total_loss


def selection_score(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if actual.shape != predicted.shape or actual.ndim != 2 or actual.shape[1] < 4:
        raise ValueError("Pemilihan epoch memerlukan empat prediksi trait.")
    error = (actual[:, :4] - predicted[:, :4]) / SCORE_SPAN
    return float(np.sqrt(np.mean(error**2)))


def category_values(values, low, high):
    cats = np.arange(low, high + 1)
    return cats[np.abs(np.clip(values, low, high)[:, None] - cats).argmin(1)]


def e48_optimizer_groups(model, cfg):
    groups = optimizer_groups(model, cfg)
    total_ids = {
        id(p)
        for n, p in model.named_parameters()
        if n.startswith("total_head.") and p.requires_grad
    }
    if not total_ids:
        raise ValueError("Head subtotal S3 tidak ditemukan.")
    result = []
    for group in groups:
        remaining = [p for p in group["params"] if id(p) not in total_ids]
        if remaining:
            result.append({**group, "params": remaining})
    result.append(
        {
            "name": "total_head",
            "params": [p for p in model.parameters() if id(p) in total_ids],
            "lr": cfg["total_head_lr"],
        }
    )
    actual = [id(p) for g in result for p in g["params"]]
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("Cakupan optimizer E48 tidak lengkap/duplikat.")
    return result


def four_metrics(actual, predicted, low, high):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    categories = category_values(predicted, low, high)
    rmse = float(np.sqrt(np.mean(((actual - predicted) / (high - low)) ** 2)))
    pearson = (
        float(np.corrcoef(actual, predicted)[0, 1])
        if len(actual) > 1 and np.ptp(actual) > 0 and (np.ptp(predicted) > 0)
        else None
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        qwk = cohen_kappa_score(
            actual, categories, labels=list(range(low, high + 1)), weights="quadratic"
        )
    return {
        "RMSE": rmse,
        "Pearson": pearson,
        "QWK": float(qwk) if np.isfinite(qwk) else None,
        "Gwet AC2": (
            gwet_ac2(actual, categories, list(range(low, high + 1))) if len(actual) > 1 else None
        ),
    }


def evaluation_table(actual, predicted):
    return pd.DataFrame(
        [
            {
                "Dimensi": name.capitalize(),
                **four_metrics(actual[:, j], predicted[:, j], int(low), int(low + span)),
            }
            for j, (name, low, span) in enumerate(zip(OUTPUT_NAMES, JOINT_MIN, JOINT_SPAN))
        ]
    )


def metric_records(table):
    return [
        {k: None if pd.isna(v) else v for k, v in row.items()} for row in table.to_dict("records")
    ]


def show_result(actual, prediction, title):
    table = evaluation_table(actual, prediction)
    print(title)
    display(table.iloc[:4].round(6).fillna("NA"))
    values = table.iloc[:4][METRICS]
    means = {
        name: float(values[name].mean()) if values[name].notna().all() else None for name in METRICS
    }
    print(
        "Rata-rata empat dimensi:",
        {k: None if v is None else round(v, 6) for k, v in means.items()},
    )


def fit_identity(cfg, training, validation, epochs, seed):
    return identity(
        {
            "code": CODE_SHA256,
            "cfg": cfg,
            "train": list(map(int, training)),
            "validation": None if validation is None else list(map(int, validation)),
            "epochs": epochs,
            "seed": seed,
        }
    )


def cached_training(folder, bundle, training, validation, bge, cfg, rubric, epochs, seed):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    contract = fit_identity(cfg, training, validation, epochs, seed)
    marker = folder / "complete.json"
    if marker.exists():
        record = json.loads(marker.read_text())
        if record["contract"] != contract:
            raise ValueError("Konfigurasi cache berbeda; gunakan folder hasil baru.")
        for name, expected in record["files"].items():
            if digest(folder / name) != expected:
                raise ValueError("File hasil tidak cocok: " + name)
        p = (
            None
            if validation is None
            else np.load(folder / "validation.npz", allow_pickle=False)["prediction"]
        )
        return (p, record["info"])
    state, prediction, info = train_joint(
        bundle, training, validation, bge, cfg, rubric, epochs, seed
    )
    names = []
    online = info.pop("online_last")
    np.savez_compressed(folder / "train_online_last.npz", **online)
    names.append("train_online_last.npz")
    if validation is None:
        torch.save(
            {"state_dict": state, "cfg": cfg, "code": CODE_SHA256, "inference_weights": "ema"},
            folder / "model_final_refit.pt",
        )
        names.append("model_final_refit.pt")
    else:
        np.savez_compressed(folder / "validation.npz", prediction=prediction)
        names.append("validation.npz")
    dump(
        marker,
        {"contract": contract, "files": {n: digest(folder / n) for n in names}, "info": info},
    )
    return (prediction, info)


def run_cross_validation(bundle, split, bge, cfg, rubric, output):
    folds = []
    for number, part in enumerate(split["folds"], 1):
        print(f"\n{cfg['scenario']} | CV fold {number}/5")
        print("TRAIN:", len(part["train"]), "| VALIDATION:", len(part["validation"]))
        prediction, info = cached_training(
            Path(output) / f"fold_{number}",
            bundle,
            part["train"],
            part["validation"],
            bge,
            {**cfg, "stage": "CV"},
            rubric,
            cfg["epochs"],
            cfg["seed"],
        )
        show_result(
            raw_joint_targets(bundle, part["validation"]),
            prediction,
            f"Fold {number} selesai | Best epoch: {info['best_epoch']}",
        )
        folds.append(
            {"fold": number, "indices": part["validation"], "prediction": prediction, "info": info}
        )
    indices = np.concatenate([f["indices"] for f in folds])
    prediction = np.concatenate([f["prediction"] for f in folds])
    if sorted(indices.tolist()) != sorted(split["development"]):
        raise ValueError("OOF harus mencakup development tepat sekali.")
    result = {
        "folds": folds,
        "indices": indices,
        "prediction": prediction,
        "refit_epochs": int(math.ceil(np.median([f["info"]["best_epoch"] for f in folds]))),
    }
    np.savez_compressed(
        Path(output) / "oof_predictions.npz", indices=indices, prediction=prediction
    )
    seal = {
        "code": CODE_SHA256,
        "cfg": cfg,
        "split_sha256": split["split_sha256"],
        "refit_epochs": result["refit_epochs"],
        "oof_sha256": digest(Path(output) / "oof_predictions.npz"),
        "test_used_for_selection": False,
        "criterion": "Minimum RMSE normalisasi gabungan empat trait validasi; subtotal tidak memilih epoch.",
    }
    dump(Path(output) / "selection_locked.json", seal)
    return result


def raw_joint_targets(bundle, indices):
    four = bundle.y[np.asarray(indices, dtype=int)]
    return np.column_stack([four, four.sum(axis=1)]).astype(np.float32)


def train_joint(bundle, training, validation, bge, cfg, rubric_vectors, epochs, seed):
    started = time.monotonic()
    seed_everything(seed)
    device = device_name(cfg)
    model = make_joint_model(cfg, rubric_vectors).to(device)
    engine = JointEngine(model, bundle, bge, cfg)
    ema = WeightEMA(model, cfg["ema_maximum_decay"], cfg["ema_offset"])
    evaluation = JointEngine(ema.model, bundle, bge, cfg, engine.tok)
    groups = joint_optimizer_groups(model, cfg)
    counts = {g["name"]: sum((p.numel() for p in g["params"])) for g in groups}
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    loader = DataLoader(
        list(map(int, training)),
        batch_size=cfg["effective_batch"],
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=0,
    )
    steps = len(loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, min(int(steps * cfg["warmup_ratio"]), steps - 1), steps
    )
    cuda = device == "cuda"
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and dtype == torch.float16)
    organization = organization_loss_weights(bundle.y[training, 1], cfg["organization_loss_ratio"])
    org_weights = [r["bobot_loss"] for r in organization]
    best, best_epoch, best_state, best_prediction = (float("inf"), 0, None, None)
    history, stale, active_updates = ([], 0, 0)
    for epoch in range(1, epochs + 1):
        model.train()
        online_parts, online_ids = ([], [])
        updates_epoch, amp_skips = (0, 0)
        sums = np.zeros(3, dtype=float)
        for batch in loader:
            ids = batch.tolist()
            optimizer.zero_grad(set_to_none=True)
            for start in range(0, len(ids), cfg["micro_batch"]):
                micro = ids[start : start + cfg["micro_batch"]]
                raw = torch.tensor(raw_joint_targets(bundle, micro), device=device)
                target = (raw - torch.as_tensor(JOINT_MIN, device=device)) / torch.as_tensor(
                    JOINT_SPAN, device=device
                )
                with torch.autocast(device_type=device, dtype=dtype, enabled=cuda):
                    pred = engine.forward(micro)
                    loss, tl, sl = joint_loss(pred, target, raw, cfg, org_weights)
                if not torch.isfinite(loss):
                    raise RuntimeError("Loss nonfinite; training dihentikan.")
                online_parts.append(pred.detach().float().cpu().numpy() * JOINT_SPAN + JOINT_MIN)
                online_ids.extend(micro)
                scaler.scale(loss * len(micro) / len(ids)).backward()
                sums += np.array([loss.item(), tl.item(), sl.item()]) * len(micro)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"])
            active = any((g["lr"] > 0 for g in optimizer.param_groups))
            previous = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped = scaler.is_enabled() and scaler.get_scale() < previous
            amp_skips += int(skipped)
            updates_epoch += int(not skipped)
            if not skipped:
                if active:
                    ema.update(model)
                    active_updates += 1
                scheduler.step()
        row = {
            "epoch": epoch,
            "loss": sums[0] / len(training),
            "trait_loss": sums[1] / len(training),
            "subtotal_loss": sums[2] / len(training),
            "ema_updates": ema.updates,
            "learning_rates_end": {g["name"]: g["lr"] for g in optimizer.param_groups},
        }
        online_indices = np.asarray(online_ids, dtype=np.int64)
        online_prediction = np.concatenate(online_parts)
        online_actual = raw_joint_targets(bundle, online_indices)
        row["train_metrics"] = metric_records(evaluation_table(online_actual, online_prediction))
        row["train_RMSE_log"] = selection_score(online_actual, online_prediction)
        row["optimizer_updates"] = updates_epoch
        row["AMP_skips"] = amp_skips
        row["elapsed_seconds"] = time.monotonic() - started
        if not active_updates:
            raise RuntimeError("Belum ada pembaruan bobot dengan LR aktif.")
        if validation is not None:
            prediction = evaluation.predict(validation)
            objective = selection_score(raw_joint_targets(bundle, validation), prediction)
            row["validation_normalized_RMSE_4traits"] = objective
            row["validation_RMSE_log"] = objective
            row["validation_metrics"] = metric_records(
                evaluation_table(raw_joint_targets(bundle, validation), prediction)
            )
            if objective < best:
                best, best_epoch, stale = (objective, epoch, 0)
                best_prediction = prediction.copy()
                best_state = {
                    k: v.detach().cpu().clone() for k, v in ema.model.state_dict().items()
                }
            else:
                stale += 1
        else:
            best_epoch = epoch
        row["best_epoch_so_far"] = best_epoch
        row["early_stopping_counter"] = stale
        history.append(row)
        if validation is not None:
            print(
                f"Epoch {epoch}/{epochs} | Loss: {row['loss']:.5f} | RMSE 4 trait latih: {row['train_RMSE_log']:.5f} | RMSE 4 trait validasi: {objective:.5f} | Early stopping: {stale}/{cfg['early_stopping_patience']}",
                flush=True,
            )
        else:
            print(
                f"Epoch {epoch}/{epochs} | Loss: {row['loss']:.5f} | RMSE 4 trait latih: {row['train_RMSE_log']:.5f}",
                flush=True,
            )
        if validation is not None and stale >= cfg["early_stopping_patience"]:
            break
    if best_state is not None:
        ema.model.load_state_dict(best_state)
    final = {k: v.detach().cpu().clone() for k, v in ema.model.state_dict().items()}
    info = {
        "online_last": {"indices": online_indices, "prediction": online_prediction},
        "organization_weights": organization,
        "scheduler_horizon_epochs": epochs,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "history": history,
        "seconds": time.monotonic() - started,
        "optimizer_counts": counts,
        "optimizer_rates_initial": {g["name"]: g["initial_lr"] for g in groups},
        "ema_updates": ema.updates,
        "inference_weights": "ema",
        "training_indices": list(map(int, training)),
        "BGE_encoder_trained": False,
        "amp_dtype": str(dtype) if cuda else "float32",
        "accelerator": torch.cuda.get_device_name() if cuda else "CPU",
    }
    del evaluation, engine, ema, optimizer, scheduler, model
    release()
    return (final, best_prediction, info)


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


def evaluate_saved_model(stage, indices, bundle, bge, cfg, rubric, output):
    output = Path(output)
    folder = output / "refit"
    model_path = folder / "model_final_refit.pt"
    contract = identity(
        {
            "code": CODE_SHA256,
            "selection": digest(output / "selection_locked.json"),
            "weights": digest(model_path),
            "stage": stage,
            "indices": list(map(int, indices)),
        }
    )
    cache = output / (stage.lower() + ".npz")
    proof = cache.with_suffix(".json")
    if proof.exists():
        record = json.loads(proof.read_text())
        if record["contract"] != contract or digest(cache) != record["sha256"]:
            raise ValueError("Prediksi tersimpan berbeda dari model/data.")
        return np.load(cache, allow_pickle=False)["prediction"]
    started = time.monotonic()
    model = load_final_model(folder, cfg, rubric)
    engine = JointEngine(model, bundle, bge, cfg)
    prediction = engine.predict(indices)
    if prediction.shape != (len(indices), 5) or not np.isfinite(prediction).all():
        raise ValueError("Keluaran model tidak valid.")
    np.savez_compressed(cache, indices=indices, prediction=prediction)
    dump(
        proof,
        {
            "contract": contract,
            "sha256": digest(cache),
            "stage": stage,
            "n": len(indices),
            "seconds": time.monotonic() - started,
            "test_used_for_selection": False,
            "model_sha256": digest(model_path),
        },
    )
    del engine, model
    release()
    return prediction


def check_report_inputs(split, cfg, result, train_prediction, test_prediction, output):
    output = Path(output)
    selection = json.loads((output / "selection_locked.json").read_text())
    if (
        selection["code"] != CODE_SHA256
        or selection["cfg"] != cfg
        or selection["split_sha256"] != split["split_sha256"]
    ):
        raise ValueError("Konfigurasi laporan berbeda dari pemilihan model.")
    if digest(output / "oof_predictions.npz") != selection["oof_sha256"]:
        raise ValueError("File OOF berubah.")
    for file, indices, prediction in [
        ("oof_predictions.npz", result["indices"], result["prediction"]),
        ("train_model_final.npz", split["development"], train_prediction),
        ("test.npz", split["test"], test_prediction),
    ]:
        with np.load(output / file, allow_pickle=False) as data:
            if not np.array_equal(data["indices"], indices) or not np.array_equal(
                data["prediction"], prediction
            ):
                raise ValueError("Prediksi laporan tidak cocok dengan hasil tersimpan: " + file)
        if prediction.shape != (len(indices), 5) or not np.isfinite(prediction).all():
            raise ValueError("Prediksi tidak valid.")
    for folder in [output / f"fold_{i}" for i in range(1, 6)] + [output / "refit"]:
        record = json.loads((folder / "complete.json").read_text())
        for name, expected in record["files"].items():
            if digest(folder / name) != expected:
                raise ValueError("Hasil fit berubah: " + name)


def frame_predictions(bundle, indices, prediction, stage):
    actual = raw_joint_targets(bundle, indices)
    rows = []
    for k, index in enumerate(indices):
        source = bundle.rows[int(index)]
        row = {
            "Tahap": stage,
            "ID_Jawaban": source["row_id"],
            "ID_Siswa": source["student"],
            "Sekolah": source["school"],
            "No_Soal": source["response_number"],
            "Soal": source["question"],
            "Kunci_Jawaban": source["reference"],
            "Jawaban": source["raw_text"],
        }
        correct = []
        for j, (name, low, span) in enumerate(zip(OUTPUT_NAMES, JOINT_MIN, JOINT_SPAN)):
            score = float(prediction[k, j])
            gold = float(actual[k, j])
            category = int(category_values([score], int(low), int(low + span))[0])
            good = category == gold
            row.update(
                {
                    name + "_guru": gold,
                    name + "_prediksi": score,
                    name + "_kategori": category,
                    name + "_error": abs(score - gold),
                    name + "_benar": good,
                }
            )
            if j < 4:
                correct.append(good)
        row["Jumlah_trait_benar"] = sum(correct)
        row["Empat_trait_benar"] = all(correct)
        row["subtotal_jumlah_trait"] = float(prediction[k, :4].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def write_workbook(path, tables):
    path = Path(path)
    book = Workbook()
    book.remove(book.active)
    for title, frame in readable_tables(path, tables).items():
        frame = frame if isinstance(frame, pd.DataFrame) else pd.DataFrame(frame)
        ws = book.create_sheet(title)
        if not len(frame.columns):
            frame = pd.DataFrame(columns=["Keterangan"])
        ws.append(list(frame.columns))
        for row in frame.itertuples(index=False, name=None):
            values = []
            for value in row:
                if isinstance(value, np.generic):
                    value = value.item()
                if isinstance(value, (dict, list, tuple)):
                    value = json.dumps(value, ensure_ascii=False)
                if value is pd.NA or (isinstance(value, float) and not math.isfinite(value)):
                    value = None
                if isinstance(value, (bool, np.bool_)):
                    value = "Ya" if value else "Tidak"
                if isinstance(value, str):
                    value = clean(value)
                    if len(value) > 32767:
                        raise ValueError("Teks melebihi batas Excel; tidak dipotong.")
                    if value.startswith(("=", "+", "-", "@")):
                        value = "'" + value
                values.append(value)
            ws.append(values)
        headers = {cell.value: cell.column for cell in ws[1]}
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="365A51")
            cell.alignment = Alignment(wrap_text=True, vertical="center")
        ws.row_dimensions[1].height = 32
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for name, col in headers.items():
            long = name in [
                "Soal",
                "Kunci jawaban",
                "Jawaban",
                "Penjelasan",
                "Deskriptor",
                "Arsitektur",
                "Dasar",
                "Batas penerapan",
                "Sumber",
            ]
            ws.column_dimensions[get_column_letter(col)].width = 65 if long else 23
            for cells in ws.iter_rows(min_row=2, min_col=col, max_col=col):
                cell = cells[0]
                cell.alignment = Alignment(wrap_text=long, vertical="top")
                if isinstance(cell.value, (int, float)):
                    cell.number_format = (
                        "0.0000"
                        if any(
                            m in name
                            for m in [
                                "RMSE",
                                "Pearson",
                                "QWK",
                                "AC2",
                                "Loss",
                                "prediksi",
                                "selisih",
                            ]
                        )
                        else "0.##"
                    )
                if name.endswith("(%)"):
                    cell.number_format = '0.00"%"'
                if name.startswith("LR "):
                    cell.number_format = "0.00E+00"
        for row in ws.iter_rows(min_row=2):
            wrong = False
            for name, *_ in TRAITS:
                prefix = name.capitalize()
                flag = headers.get(prefix + " benar")
                if flag and row[flag - 1].value == "Tidak":
                    wrong = True
                    for suffix in [" prediksi", " kategori", " selisih absolut", " benar"]:
                        index = headers.get(prefix + suffix)
                        if index:
                            row[index - 1].font = Font(bold=True, color="A02E2E")
            if wrong and "Jawaban" in headers:
                row[headers["Jawaban"] - 1].font = Font(bold=True, color="A02E2E")
    book.save(path)
    book.close()


def curve_svg(result, refit, path, kind="RMSE"):
    fits = [(f"Validasi fold {f['fold']}", f["info"]["history"]) for f in result["folds"]] + [
        ("REFIT", refit["history"])
    ]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="850"><rect width="1100" height="850" fill="#f6f9f7"/>',
        f'<text x="30" y="30" font-size="18">{kind} — Latih saat training (hijau), validasi (biru)</text>',
    ]
    for number, (title, hist) in enumerate(fits):
        x = 30 + number % 2 * 540
        y = 65 + number // 2 * 255

        def get_value(h, validation):
            if kind == "RMSE":
                return h.get("validation_RMSE_log" if validation else "train_RMSE_log")
            if kind == "Loss":
                return None if validation else h["loss"]
            records = h.get("validation_metrics" if validation else "train_metrics", [])[:4]
            values = [r[kind] for r in records if r[kind] is not None]
            return sum(values) / len(values) if len(values) == 4 else None

        lower = -1 if kind in ["Pearson", "QWK", "Gwet AC2"] else 0
        upper = max([get_value(h, False) for h in hist] + [1.0]) if kind == "Loss" else 1
        out.append(
            f'<text x="{x}" y="{y}" font-size="15">{title} | sumbu {lower}–{upper:.2f}</text>'
        )
        for validation, color in [(False, "#37856b"), (True, "#5776a1")]:
            points = " ".join(
                (
                    f"{x + i * 470 / max(1, len(hist) - 1):.2f},{y + 215 - (float(get_value(h, validation)) - lower) * 190 / (upper - lower):.2f}"
                    for i, h in enumerate(hist)
                    if get_value(h, validation) is not None
                )
            )
            if points:
                out.append(
                    f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>'
                )
    Path(path).write_text("".join(out) + "</svg>", encoding="utf-8")


def save_joint_input_audit(cfg, output, folder):
    dump(
        Path(folder) / "joint_input_encoding.json",
        {
            "code": CODE_SHA256,
            "scenario": cfg["scenario"],
            "input_policy": cfg["input_policy"],
            "order": ["question", "reference", "rubric", "answer"],
            "rubric_sha256": cfg["rubric_descriptors_sha256"],
            "encoder_paths": (
                ["roberta"]
                if cfg["scenario"] == "S1"
                else ["bge"] if cfg["scenario"] == "S2" else ["roberta", "bge"]
            ),
            "roberta_max_length": cfg["roberta_max_length"],
            "bge_max_length": cfg["bge_max_length"],
            "overlap": {"roberta": cfg["roberta_overlap"], "bge": cfg["bge_overlap"]},
            "rubric_standalone_encoder_calls": 0,
            "pooling": "mean window CLS; S3 per-trait ScalarMix and concat",
            "labels": "teacher scores are targets for the supervised loss",
        },
    )


def export_report(
    bundle, split, bge, rubric, cfg, result, refit, train_final, test_prediction, output
):
    check_report_inputs(split, cfg, result, train_final, test_prediction, output)
    output = Path(output)
    folder = output / "reports"
    folder.mkdir(exist_ok=True)
    summaries = []
    metrics = []
    counts = []
    frames = []
    per_question = []
    student_totals = []
    stages = [
        ("OOF", result["indices"], result["prediction"]),
        ("TEST", split["test"], test_prediction),
        ("TRAIN_MODEL_FINAL", split["development"], train_final),
    ]
    for stage, indices, prediction in stages:
        actual = raw_joint_targets(bundle, indices)
        frame = frame_predictions(bundle, indices, prediction, stage)
        frames.append(frame)
        table = evaluation_table(actual, prediction)
        table.insert(0, "Tahap", stage)
        metrics.append(table)
        vals = table.iloc[:4][METRICS]
        summaries.append(
            {
                "Tahap": stage,
                **{m: float(vals[m].mean()) if vals[m].notna().all() else None for m in METRICS},
            }
        )
        n = len(frame)
        yes = int(frame["Jumlah_trait_benar"].sum())
        joint = int(frame["Empat_trait_benar"].sum())
        counts.append(
            {
                "Tahap": stage,
                "Jumlah jawaban": n,
                "Jumlah skor trait": 4 * n,
                "Skor trait benar": yes,
                "Skor trait salah": 4 * n - yes,
                "Skor trait benar (%)": 100 * yes / (4 * n),
                "Skor trait salah (%)": 100 * (4 * n - yes) / (4 * n),
                "Jawaban empat trait benar": joint,
                "Jawaban minimal satu salah": n - joint,
                "Empat trait benar (%)": 100 * joint / n,
            }
        )
        for q in sorted(frame.No_Soal.unique(), key=int):
            positions = np.flatnonzero(frame.No_Soal.to_numpy() == q)
            t = evaluation_table(actual[positions], prediction[positions]).iloc[:4]
            for row in t.to_dict("records"):
                per_question.append(
                    {"Tahap": stage, "Soal": q, "Jumlah jawaban": len(positions), **row}
                )
        if stage in ["OOF", "TEST"]:
            for student, group in frame.groupby("ID_Siswa", sort=False):
                complete = len(group) == 10 and set(group.No_Soal.astype(str)) == set(
                    map(str, range(1, 11))
                )
                student_totals.append(
                    {
                        "Tahap": stage,
                        "ID_Siswa": student,
                        "Jumlah jawaban dianalisis": len(group),
                        "Lengkap 10 soal": complete,
                        "Total guru": float(group.subtotal_guru.sum()) if complete else None,
                        "Total prediksi head": (
                            float(group.subtotal_prediksi.sum()) if complete else None
                        ),
                        "Total penjumlahan trait": (
                            float(group.subtotal_jumlah_trait.sum()) if complete else None
                        ),
                    }
                )
    pred = pd.concat(frames[:2], ignore_index=True)
    guide = reading_guide()
    online = np.load(output / "refit" / "train_online_last.npz", allow_pickle=False)
    online_frame = frame_predictions(
        bundle, online["indices"], online["prediction"], "TRAIN_ONLINE_AKHIR"
    )
    tables04 = {
        "Panduan Baca": guide,
        "Ringkasan Utama": pd.DataFrame(summaries),
        "Empat Metrik": pd.concat(metrics, ignore_index=True),
        "Jumlah Prediksi Benar": pd.DataFrame(counts),
        "Prediksi per Jawaban": pred,
        "TRAIN Model Final": frames[2],
        "TRAIN Online Akhir": online_frame,
        "Metrik per Soal": pd.DataFrame(per_question),
        "Total Siswa": pd.DataFrame(student_totals),
        "Baseline Historis": pd.DataFrame(BASELINE_HISTORY),
    }
    tables04["Semua Jawaban"] = pred.copy()
    total_metrics = []
    total_frame = pd.DataFrame(student_totals)
    for stage, group in total_frame[total_frame["Lengkap 10 soal"]].groupby("Tahap", sort=False):
        for column in ["Total prediksi head", "Total penjumlahan trait"]:
            total_metrics.append(
                {
                    "Tahap": stage,
                    "Keluaran": column,
                    "Jumlah siswa lengkap": len(group),
                    **four_metrics(
                        group["Total guru"].to_numpy(), group[column].to_numpy(), 0, 100
                    ),
                }
            )
    tables04["Metrik Total Siswa"] = pd.DataFrame(total_metrics)
    history = []
    training_metrics = []
    validation_metrics = []
    folds = []
    cv_metric_values = defaultdict(list)
    weight_rows = []
    for f in result["folds"]:
        info = f["info"]
        folds.append(
            {
                "Fold": f["fold"],
                "Best epoch": info["best_epoch"],
                "Epoch dijalankan": info["epochs_completed"],
                "Durasi (menit)": info["seconds"] / 60,
                "Jumlah latih": len(info["training_indices"]),
                "Jumlah validasi": len(f["indices"]),
                "Jumlah uji": len(split["test"]),
            }
        )
        actual = raw_joint_targets(bundle, f["indices"])
        table = evaluation_table(actual, f["prediction"]).iloc[:4]
        for row in table.to_dict("records"):
            for metric in METRICS:
                if row[metric] is not None and pd.notna(row[metric]):
                    cv_metric_values[row["Dimensi"], metric].append(row[metric])
        for h in info["history"]:
            history.append(
                {
                    "Fold": f["fold"],
                    **{
                        k: v
                        for k, v in h.items()
                        if k not in ["train_metrics", "validation_metrics"]
                    },
                }
            )
            training_metrics.extend(
                ({"Fold": f["fold"], "Epoch": h["epoch"], **r} for r in h["train_metrics"])
            )
            validation_metrics.extend(
                ({"Fold": f["fold"], "Epoch": h["epoch"], **r} for r in h["validation_metrics"])
            )
        weight_rows.extend(
            ({"Tahap": "CV", "Fold": f["fold"], **r} for r in info["organization_weights"])
        )
    cv_summary = []
    for name, _, _, _ in TRAITS:
        row = {"Dimensi": name.capitalize()}
        for metric in METRICS:
            values = cv_metric_values[name.capitalize(), metric]
            row[metric + " rata-rata"] = float(np.mean(values)) if values else None
            row[metric + " SD"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            if len(values) != 5:
                row[metric + " fold terdefinisi"] = len(values)
        cv_summary.append(row)
    weight_rows.extend(
        ({"Tahap": "REFIT", "Fold": None, **r} for r in refit["organization_weights"])
    )
    refit_history = [{k: v for k, v in h.items() if k != "train_metrics"} for h in refit["history"]]
    training_metrics.extend(
        (
            {"Fold": "REFIT", "Epoch": h["epoch"], **r}
            for h in refit["history"]
            for r in h["train_metrics"]
        )
    )
    splitrows = [
        {
            "ID_Jawaban": bundle.rows[i]["row_id"],
            "ID_Siswa": bundle.rows[i]["student"],
            "Kelompok": int(bundle.groups[i]),
            "Tahap": "DEVELOPMENT" if i in set(split["development"]) else "TEST",
        }
        for i in range(len(bundle.rows))
    ]
    testproof = json.loads((output / "test.json").read_text())
    tables05 = {
        "Panduan Baca": guide,
        "Ringkasan Lima Fold": pd.DataFrame(folds),
        "CV Mean SD": pd.DataFrame(cv_summary),
        "Riwayat CV": pd.DataFrame(history),
        "Riwayat Refit": pd.DataFrame(refit_history),
        "Metrik TRAIN Online": pd.DataFrame(training_metrics),
        "Metrik VALIDATION": pd.DataFrame(validation_metrics),
        "Riwayat TEST": pd.DataFrame([testproof]),
        "Bobot Loss TRAIN": pd.DataFrame(weight_rows),
        "Konfigurasi": pd.DataFrame([{"Pengaturan": k, "Nilai": v} for k, v in cfg.items()]),
        "Split": pd.DataFrame(splitrows),
        "Pemilihan Model": pd.DataFrame(
            [json.loads((output / "selection_locked.json").read_text())]
        ),
        "Rubrik": pd.DataFrame(
            [{"Dimensi": name, "Deskriptor": cfg["rubric_texts"][name]} for name, _, _, _ in TRAITS]
        ),
    }
    scenario_settings = scenario_settings_table(BASE_CONFIG)
    tables05["Parameter Skenario"] = scenario_settings
    tables05["Ringkasan Refit"] = pd.DataFrame([{
        "Tahap": "Refit", "Fold": None, "Best epoch": None,
        "Epoch refit": result["refit_epochs"], "Epoch dijalankan": refit["epochs_completed"],
        "Jumlah latih": len(split["development"]), "Jumlah validasi": 0,
        "Jumlah uji": len(split["test"]), "Durasi (menit)": refit["seconds"] / 60,
    }])
    tables05["Pengaturan Ringkas"] = concise_settings(cfg)
    tables05["Dasar Pemeriksaan Label"] = label_references()
    tables04.pop("Baseline Historis", None)
    write_workbook(folder / "04_Prediksi_dan_Evaluasi.xlsx", tables04)
    write_workbook(folder / "05_Riwayat_Pelatihan.xlsx", tables05)
    curve_svg(result, refit, folder / "Kurva_Training_Validasi.svg")
    for kind in ["Loss", "Pearson", "QWK", "Gwet AC2"]:
        curve_svg(result, refit, folder / ("Kurva_" + kind.replace(" ", "_") + ".svg"), kind)
    dump(
        folder / "summary.json",
        {
            "source": bundle.summary,
            "metrics": summaries,
            "counts": counts,
            "code": CODE_SHA256,
            "parent": cfg["parent_recipe"],
            "rerun_not_identical_results_guaranteed": True,
            "epoch_selection_traits": 4,
        },
    )
    dump(folder / "configuration.json", cfg)
    dump(folder / "split.json", split)
    if cfg["scenario"] != "S1":
        np.savez_compressed(
            folder / "frozen_bge_for_audit.npz",
            features=bge.numpy(),
            row_ids=np.array([r["row_id"] for r in bundle.rows]),
        )
    for name in [
        "oof_predictions.npz",
        "selection_locked.json",
        "test.npz",
        "test.json",
        "train_model_final.npz",
        "train_model_final.json",
    ]:
        shutil.copyfile(output / name, folder / name)
    for i in range(1, 6):
        shutil.copyfile(
            output / f"fold_{i}" / "complete.json", folder / f"cv_fold_{i}_complete.json"
        )
    shutil.copyfile(output / "refit" / "complete.json", folder / "refit_complete.json")
    shutil.copyfile(output / "refit" / "train_online_last.npz", folder / "train_online_last.npz")
    save_joint_input_audit(cfg, output, folder)
    files = sorted(
        (
            p
            for p in folder.iterdir()
            if p.is_file()
            and p.name not in ["manifest.json", "AES_Final_Empat_Trait_Laporan_Sederhana_Backup.zip"]
        )
    )
    manifest = {
        "experiment": "AES_FINAL_RUBRIC_PER_SCENARIO",
        "code": CODE_SHA256,
        "files": [{"file": p.name, "bytes": p.stat().st_size, "sha256": digest(p)} for p in files],
    }
    dump(folder / "manifest.json", manifest)
    print("Laporan selesai:", folder)
    return folder





def download_final_result(path):
    from google.colab import files

    path = Path(path)
    if not path.is_file() or path.suffix != ".zip":
        raise ValueError("Paket ZIP belum tersedia.")
    print("Mengunduh satu paket lengkap:", path.name)
    files.download(str(path))




def predict_answer(question, reference, answer, cfg, rubric, output):
    if not all((isinstance(t, str) and t.strip() for t in [question, reference, answer])):
        raise ValueError("Isi soal, kunci dan jawaban siswa.")
    row = {
        "row_id": "PREDIKSI_BARU",
        "student": "PREDIKSI_BARU",
        "school": "",
        "response_number": "1",
        "question": clean(question),
        "reference": clean(reference),
        "text": clean(answer),
        "raw_text": answer,
    }
    bundle = Bundle([row], np.zeros((1, 4), np.float32), np.array([0]), "INFERENCE_ONLY", {})
    features = None if cfg["scenario"] == "S1" else bge_features(bundle, cfg, output)
    model = load_final_model(Path(output) / "refit", cfg, rubric)
    prediction = JointEngine(model, bundle, features, cfg).predict([0])[0]
    rows = [
        {
            "Dimensi": name.capitalize(),
            "Prediksi": float(prediction[i]),
            "Kategori": int(category_values([prediction[i]], int(low), int(low + span))[0]),
        }
        for i, (name, low, span) in enumerate(zip(OUTPUT_NAMES, JOINT_MIN, JOINT_SPAN))
    ]
    del model
    release()
    return pd.DataFrame(rows)


def joint_optimizer_groups(model, cfg):
    if cfg["scenario"] == "S3":
        return e48_optimizer_groups(model, cfg)
    groups = {"roberta": [], "head": []}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            group = "roberta" if name.startswith("roberta.") else "head"
            groups[group].append(parameter)
    rates = {"roberta": cfg["encoder_lr"], "head": cfg["head_lr"]}
    return [
        {"name": name, "params": params, "lr": rates[name]}
        for name, params in groups.items()
        if params
    ]


def configure_scenario(shared, scenario):
    if scenario not in SCENARIOS:
        raise ValueError("Skenario harus S1, S2, atau S3.")
    cfg = {**shared, "scenario": scenario}
    cfg.update(
        candidate=scenario + "_combined_rubric_input",
        encoder_lr=5e-6,
        s3_encoder_lr=5e-6,
        head_lr=1e-4,
        projection_lr=1e-4,
        s3_mlp_lr=1e-4,
        s3_layers_lr=1e-4,
        total_head_lr=1e-4,
        weight_decay=0.03,
        warmup_ratio=0.10,
        total_loss_weight=0.25,
        organization_loss_ratio=1.0,
        input_policy="joint_four_fields_sliding_v1",
        input_format="single_sequence",
        rubric_encoder={
            "S1": "RoBERTa joint input",
            "S2": "BGE-M3 joint input",
            "S3": "RoBERTa + BGE-M3 joint input",
        }[scenario],
        parent_recipe="standard_lr_combined_rubric_input",
        training_parameter_source="fixed_encoder_5e-6_head_1e-4",
    )
    if scenario in ("S1", "S2"):
        cfg.update(simple_dropout=0.30, simple_hidden=256,
                   single_encoder_architecture="four_independent_trait_mlps_v1")
    else:
        cfg.update(s3_mlp_dropout=0.30)
    return cfg


def scenario_settings_table(shared):
    return pd.DataFrame(
        [
            {
                "Skenario": "S1",
                "Arsitektur": "RoBERTa → rata-rata CLS → empat MLP trait 768–256–1; subtotal terpisah",
                "Encoder dilatih": "RoBERTa",
                "Input": "Soal, kunci, empat rubrik, jawaban",
            },
            {
                "Skenario": "S2",
                "Arsitektur": "BGE frozen → rata-rata CLS + L2 → empat MLP trait 1024–256–1; subtotal terpisah",
                "Encoder dilatih": "Tidak ada; MLP dilatih",
                "Input": "Soal, kunci, empat rubrik, jawaban",
            },
            {
                "Skenario": "S3",
                "Arsitektur": "RoBERTa + ScalarMix per trait; BGE frozen → proyeksi → concat → head per trait",
                "Encoder dilatih": "RoBERTa",
                "Input": "Soal, kunci, empat rubrik, jawaban",
            },
        ]
    )


def comparison_reports(archives, folder):
    if set(archives) != {"S1", "S2", "S3"}:
        raise ValueError("Selesaikan ketiga skenario dahulu.")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    collected = {
        "Ringkasan": [],
        "Metrik per Trait": [],
        "Benar dan Salah": [],
        "Ringkasan Pelatihan": [],
    }
    for scenario in SCENARIOS:
        reports = Path(archives[scenario])
        for sheet, target in collected.items():
            file = (
                "05_Riwayat_Pelatihan.xlsx"
                if sheet == "Ringkasan Pelatihan"
                else "04_Prediksi_dan_Evaluasi.xlsx"
            )
            frame = pd.read_excel(reports / file, sheet_name=sheet)
            frame.insert(0, "Skenario", scenario)
            target.append(frame)
    path = folder / "Ringkasan_Penelitian.xlsx"
    tables = {"Cara Baca": reading_guide(), "Skenario": scenario_settings_table(BASE_CONFIG)}
    tables.update({name: pd.concat(parts, ignore_index=True) for name, parts in collected.items()})
    tables["Data dan Rubrik"] = label_references()
    write_workbook(path, tables)
    display(tables["Ringkasan"].round(4).fillna("Tidak terdefinisi"))
    return path


def validate_rubric_categories(texts):
    for name, _, low, high in TRAITS:
        categories = {int(v) for v in re.findall(r"Skor\s+(\d+)\s*:", texts[name])}
        if categories != set(range(low, high + 1)):
            raise ValueError("Kategori model tidak sesuai rubrik resmi: " + name)
    print("Kategori rubrik: Isi 0–4; Organisasi, Kebahasaan dan Mekanik 0–2.")
    print("Skor nol diterima seperti kategori lain; tidak dihapus atau diganti.")

def reading_guide():
    return pd.DataFrame(
        [
            ("Hasil utama", "Empat trait: Isi, Organisasi, Kebahasaan dan Mekanik."),
            (
                "Rata-rata 4 trait",
                "Rata-rata aritmetika metrik empat trait. Subtotal tidak dihitung.",
            ),
            (
                "RMSE (0–1)",
                "Error dinormalisasi terhadap rentang masing-masing trait. Semakin kecil semakin baik.",
            ),
            (
                "Pearson, QWK, Gwet AC2",
                "Koefisien asli; nilai negatif sah. Kosong berarti metrik tidak terdefinisi.",
            ),
            (
                "Validasi gabungan (OOF)",
                "Gabungan prediksi lima fold; setiap jawaban diprediksi model yang tidak melatih jawaban itu.",
            ),
            (
                "CV rata-rata dan SD",
                "Rata-rata dan simpangan baku hasil lima fold. Berbeda dari metrik gabungan OOF.",
            ),
            (
                "Uji",
                "Prediksi model final pada data uji. Data uji tidak memilih epoch; holdout historis sudah pernah diamati.",
            ),
            (
                "Latih model akhir",
                "Prediksi model final pada data latihnya sendiri; bukan bukti generalisasi.",
            ),
            (
                "Latih saat training",
                "Prediksi online saat bobot berubah selama epoch; berbeda dari model final.",
            ),
            (
                "Best epoch",
                "RMSE normalisasi gabungan empat trait validasi terendah; subtotal tidak ikut.",
            ),
            (
                "RMSE pemilihan epoch",
                "Akar rata-rata kuadrat error semua jawaban dan empat trait ternormalisasi. Berbeda dari rata-rata empat RMSE pada ringkasan metrik.",
            ),
            (
                "Kategori label",
                "Mengikuti rubrik guru: Isi 0–4 dan tiga trait lain 0–2. Nol merupakan skor yang sah; seluruh 2690 jawaban dipakai.",
            ),
            (
                "Epoch refit",
                "Pembulatan ke atas median best epoch lima fold; tanpa pemilihan memakai data uji.",
            ),
            (
                "Subtotal",
                "Keluaran tambahan. Loss subtotal tetap berbobot 0,25, tetapi subtotal tidak memilih epoch.",
            ),
            (
                "Prediksi dan kategori",
                "Prediksi adalah angka kontinu; kategori adalah skor rubrik terdekat. Titik tengah memilih kategori lebih rendah.",
            ),
            (
                "Warna merah",
                "Prediksi kategori yang salah dan teks jawaban terkait ditandai merah tebal.",
            ),
            (
                "Berkas teknis",
                "Konfigurasi, hash, split dan prediksi NPZ disimpan untuk pemeriksaan ulang.",
            ),
        ],
        columns=["Bagian", "Penjelasan"],
    )

def readable_frame(frame):
    frame = frame.copy()
    stages = {
        "OOF": "Validasi gabungan (OOF)",
        "TEST": "Uji",
        "TRAIN_MODEL_FINAL": "Latih model akhir",
        "TRAIN_ONLINE_AKHIR": "Latih saat training",
        "REFIT": "Refit",
        "DIKECUALIKAN_LABEL": "Menunggu verifikasi label",
    }
    for column in ("Tahap", "Fold"):
        if column in frame:
            frame[column] = frame[column].replace(stages)
    names = {
        "ID_Jawaban": "ID jawaban",
        "ID_Siswa": "ID siswa",
        "No_Soal": "Nomor soal",
        "Kunci_Jawaban": "Kunci jawaban",
        "Dimensi": "Trait",
        "RMSE": "RMSE (0–1)",
        "Jumlah_trait_benar": "Jumlah trait benar",
        "Empat_trait_benar": "Semua trait benar",
        "subtotal_jumlah_trait": "Jumlah prediksi 4 trait",
        "Durasi detik": "Durasi (detik)",
    }
    for name, *_ in TRAITS:
        for suffix, label in [
            ("guru", "guru"),
            ("prediksi", "prediksi"),
            ("kategori", "kategori"),
            ("error", "selisih absolut"),
            ("benar", "benar"),
        ]:
            names[name + "_" + suffix] = name.capitalize() + " " + label
    for suffix, label in [
        ("guru", "Subtotal guru"),
        ("prediksi", "Subtotal prediksi head"),
        ("kategori", "Subtotal kategori"),
        ("error", "Subtotal selisih absolut"),
        ("benar", "Subtotal benar"),
    ]:
        names["subtotal_" + suffix] = label
    return frame.rename(columns=names)

def readable_history(frame):
    records = []
    for row in frame.to_dict("records"):
        record = {}
        for old, new in [
            ("Fold", "Fold"),
            ("epoch", "Epoch"),
            ("loss", "Loss gabungan"),
            ("trait_loss", "Loss 4 trait"),
            ("subtotal_loss", "Loss subtotal tambahan"),
            ("train_RMSE_log", "RMSE 4 trait latih"),
            ("validation_RMSE_log", "RMSE 4 trait validasi"),
            ("best_epoch_so_far", "Epoch terbaik saat itu"),
            ("early_stopping_counter", "Epoch tanpa perbaikan"),
            ("elapsed_seconds", "Waktu berjalan (detik)"),
            ("optimizer_updates", "Langkah optimizer"),
            ("AMP_skips", "Langkah AMP dilewati"),
        ]:
            if old in row:
                record[new] = row[old]
        for group, rate in row.get("learning_rates_end", {}).items():
            record["LR " + group.replace("_", " ")] = rate
        records.append(record)
    return pd.DataFrame(records)

def readable_tables(path, tables):
    if path.name == "04_Prediksi_dan_Evaluasi.xlsx":
        all_predictions = tables["Prediksi per Jawaban"]
        trait_columns = [c for c in all_predictions if not c.startswith("subtotal_")]
        metrics = tables["Empat Metrik"]
        primary = metrics[metrics.Dimensi.isin([n.capitalize() for n, *_ in TRAITS])]
        extra = metrics[~metrics.Dimensi.isin([n.capitalize() for n, *_ in TRAITS])]
        pred = readable_frame(all_predictions[trait_columns])
        final = tables["TRAIN Model Final"]
        total_columns = ["Tahap", "ID_Jawaban", "ID_Siswa", "No_Soal"] + [
            c for c in all_predictions if c.startswith("subtotal_")
        ]
        return {
            "Cara Baca": reading_guide(),
            "Ringkasan": readable_frame(tables["Ringkasan Utama"]).assign(
                Trait="Rata-rata 4 trait"
            ),
            "Metrik per Trait": readable_frame(primary),
            "Prediksi Validasi": pred[pred.Tahap == "Validasi gabungan (OOF)"],
            "Prediksi Uji": pred[pred.Tahap == "Uji"],
            "Prediksi Data Latih": readable_frame(
                final[[c for c in final if not c.startswith("subtotal_")]]
            ),
            "Benar dan Salah": readable_frame(tables["Jumlah Prediksi Benar"]),
            "Hasil per Soal": readable_frame(tables["Metrik per Soal"]),
            "Semua Jawaban": readable_frame(tables["Semua Jawaban"]),
            "Subtotal Tambahan": readable_frame(all_predictions[total_columns]),
            "Metrik Subtotal": readable_frame(extra),
            "Total per Siswa": readable_frame(tables["Total Siswa"]),
        }
    if path.name == "05_Riwayat_Pelatihan.xlsx":
        folds = tables["Ringkasan Lima Fold"].copy()
        folds.insert(0, "Tahap", "CV")
        folds["Epoch refit"] = None
        return {
            "Cara Baca": reading_guide(),
            "Ringkasan Pelatihan": pd.concat([folds, tables["Ringkasan Refit"]], ignore_index=True),
            "CV Rata-rata dan SD": readable_frame(tables["CV Mean SD"]),
            "Riwayat CV": readable_history(tables["Riwayat CV"]),
            "Riwayat Refit": readable_history(tables["Riwayat Refit"]),
            "Metrik Latih per Epoch": readable_frame(
                tables["Metrik TRAIN Online"].query("Dimensi != 'Subtotal'")
            ),
            "Metrik Validasi per Epoch": readable_frame(
                tables["Metrik VALIDATION"].query("Dimensi != 'Subtotal'")
            ),
            "Pengaturan": tables["Pengaturan Ringkas"],
            "Pembagian Data": readable_frame(tables["Split"]),
            "Rubrik": readable_frame(tables["Rubrik"]),
            "Data dan Rubrik": tables["Dasar Pemeriksaan Label"],
        }
    return tables

def concise_settings(cfg):
    return pd.DataFrame(
        [
            ("Skenario", cfg["scenario"]),
            ("Seed", cfg["seed"]),
            (
                "Pengacakan fold",
                "Seed 42 untuk split, setiap fold dan refit; bukan eksperimen multi-seed",
            ),
            ("Epoch maksimum", cfg["epochs"]),
            ("Patience", cfg["early_stopping_patience"]),
            ("Batch efektif", cfg["effective_batch"]),
            ("Microbatch", cfg["micro_batch"]),
            ("LR RoBERTa", cfg["encoder_lr"] if cfg["scenario"] != "S2" else "BGE frozen"),
            ("LR modul lain", cfg["head_lr"]),
            ("Weight decay", cfg["weight_decay"]),
            (
                "Dropout head",
                cfg["s3_mlp_dropout"] if cfg["scenario"] == "S3" else cfg["simple_dropout"],
            ),
            ("Warmup", cfg["warmup_ratio"]),
            ("Bobot loss subtotal", cfg["total_loss_weight"]),
            ("Pemilihan epoch", "RMSE normalisasi gabungan empat trait validasi; tanpa subtotal"),
            ("Bobot untuk evaluasi", "EMA"),
            ("Perangkat", device_name(cfg)),
        ],
        columns=["Pengaturan", "Nilai"],
    )

def label_references():
    return pd.DataFrame(
        [
            {
                "Sumber": "Rubrik_AES.xlsx — sheet Rubrik",
                "Dasar": "File arsip memuat deskriptor skor 0 untuk semua trait.",
                "Batas penerapan": "Isi memakai kategori 0–4; tiga trait lainnya 0–2. Seluruh 2690 jawaban digunakan tanpa perlakuan khusus untuk nol.",
            },
            {
                "Sumber": "Breck, E., Zinkevich, M., Polyzotis, N., Whang, S. E., & Roy, S. (2019). Data Validation for Machine Learning. SysML 2019. https://mlsys.org/Conferences/2019/doc/2019/167.pdf",
                "Dasar": "Pemeriksaan kesesuaian data terhadap skema/domain yang ditetapkan.",
                "Batas penerapan": "Domain kategori harus berasal dari rubrik resmi; paper tidak menentukan bahwa skor 0 pada data ini harus dibuang.",
            },
            {
                "Sumber": "Northcutt, C. G., Jiang, L., & Chuang, I. L. (2021). Confident Learning: Estimating Uncertainty in Dataset Labels. JAIR, 70, 1373–1411. https://doi.org/10.1613/jair.1.12125",
                "Dasar": "Label dapat mengandung kesalahan dan perlu diperiksa.",
                "Batas penerapan": "Algoritme confident learning tidak dijalankan di notebook ini; tidak menjadi pembenaran otomatis menghapus skor nol.",
            },
        ]
    )

def package_all_results(root, results, comparison):
    root = Path(root)
    if set(results) != set(SCENARIOS):
        raise ValueError("Hasil S1, S2 dan S3 belum lengkap.")
    members = []
    for scenario in SCENARIOS:
        output = Path(results[scenario]["folder"])
        reports = output / "reports"
        weight = output / "refit/model_final_refit.pt"
        if not weight.is_file():
            raise ValueError("Bobot final belum tersedia: " + scenario)
        for source in sorted(output.rglob("*")):
            if not source.is_file() or source.suffix in [".zip", ".pending"]:
                continue
            # Bobot final sudah ada di folder refit; hindari salinan yang sama dalam reports.
            if source == reports / "model_final_refit.pt":
                continue
            members.append((source, scenario + "/" + source.relative_to(output).as_posix()))
    members.append((Path(comparison), "Ringkasan_Penelitian.xlsx"))
    for directory in [root / "input", root / "inputs", root / "cache"]:
        if directory.exists():
            for source in sorted(directory.rglob("*")):
                if source.is_file() and source.suffix not in [".zip", ".pending"]:
                    members.append(
                        (source, "Data_dan_Cache/" + source.relative_to(root).as_posix())
                    )
    if len({name for _, name in members}) != len(members):
        raise ValueError("Nama file di paket bertabrakan.")
    manifest = {
        "code": CODE_SHA256,
        "files": [
            {"file": name, "bytes": source.stat().st_size, "sha256": digest(source)}
            for source, name in members
        ],
    }
    archive = root / "Hasil_AES_S1_S2_S3.zip"
    pending = archive.with_suffix(".zip.pending")
    with zipfile.ZipFile(pending, "w", allowZip64=True) as z:
        for source, name in members:
            method = (
                zipfile.ZIP_STORED
                if source.suffix in [".pt", ".npz", ".xlsx"]
                else zipfile.ZIP_DEFLATED
            )
            z.write(source, name, compress_type=method)
        z.writestr("Daftar_File.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    with zipfile.ZipFile(pending) as z:
        if z.testzip() is not None:
            raise ValueError("ZIP hasil rusak.")
        for record in manifest["files"]:
            h = hashlib.sha256()
            with z.open(record["file"]) as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    h.update(chunk)
            if h.hexdigest() != record["sha256"]:
                raise ValueError("Isi ZIP berbeda: " + record["file"])
    pending.replace(archive)
    print("Semua hasil tersimpan:", archive)
    print("Ukuran paket:", round(archive.stat().st_size / 1024**2, 1), "MB")
    return archive
